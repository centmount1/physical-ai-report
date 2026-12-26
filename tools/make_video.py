"""撮影した動画（iPhone）と実行ログから、提出用の動画を作る。字幕だけで、ナレーションは入れない。

    uv run python tools/make_video.py --camera media/video/<撮影>.mov --run logs/<日時>

構成（約 2 分 25 秒）:
  タイトル → しくみ → 本番（左: カメラの映像、右: 解析画面、下: 字幕） → 結果（図 2 枚） → おわり

- 本番の映像と曲は、カメラの音声と曲ファイルの立ち上がりを相互相関で比べて自動で合わせる
  （tools/mic_check.py の遅れの測定と同じ方法）。音声は元の曲ファイルに差し替える。
- 解析画面（推定 BPM、拍のランプ、小節の位置、技、テンポの推移）は、その回のログ（motion.csv など）から描く。
  ログの時刻と曲の時刻は playback.json（曲が鳴り始めた時刻）で合わせる。
- 映像は1コマずつ描いて ffmpeg に渡すので、iPhone の動画の位置情報などのメタデータは入らない。
- --camera を省くと、カメラの映像の代わりに灰色の画面で作る（撮影前に解析画面と字幕を確かめる用）。
"""

from __future__ import annotations

import argparse
import glob
import json
import subprocess
import sys
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import _figstyle as fs  # noqa: E402
from mic_check import onset_envelope  # noqa: E402
from plot_logs import playback_offset, read_csv, sync_table  # noqa: E402

from reachy_music.moves import ANTENNA_MOVES, BODY_MOVES, HEAD_MOVES  # noqa: E402

W, H, FPS = 1920, 1080, 30
CAM_W = 1440  # 左のカメラ映像（4:3 に切り出す）
PANEL_W = W - CAM_W
BG = (247, 247, 247)
WHITE = (255, 255, 255)


def _rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


INK, INK2, GRID, AXIS = _rgb(fs.INK), _rgb(fs.INK2), _rgb(fs.GRID), _rgb(fs.AXIS)
BLUE, ORANGE = _rgb(fs.CATEGORICAL[0]), _rgb(fs.CATEGORICAL[1])


# ============================================================================ 文字
@lru_cache(maxsize=None)
def _font_path(bold: bool) -> str:
    want = "ヒラギノ角ゴシック W6.ttc" if bold else "ヒラギノ角ゴシック W3.ttc"
    for path in glob.glob("/System/Library/Fonts/*.ttc"):
        if unicodedata.normalize("NFC", Path(path).name) == want:
            return path
    import matplotlib.font_manager as fm  # ヒラギノがなければ matplotlib が見つける日本語フォント

    return fm.findfont(fm.FontProperties(family=fs.JP_FONTS, weight="bold" if bold else "normal"))


@lru_cache(maxsize=None)
def font(size: int, bold: bool = False):
    from PIL import ImageFont

    return ImageFont.truetype(_font_path(bold), size)


def text_size(draw, text: str, f) -> tuple[int, int]:
    x0, y0, x1, y1 = draw.textbbox((0, 0), text, font=f)
    return x1 - x0, y1 - y0


def fit_font(draw, text: str, max_w: float, size: int, bold: bool = False, min_size: int = 16):
    """The largest font (up to `size`) in which every line of `text` is at most `max_w` wide."""
    while size > min_size and max(text_size(draw, line, font(size, bold))[0] for line in text.split("\n")) > max_w:
        size -= 2
    return font(size, bold)


def center_text(draw, cx: float, y: float, text: str, f, fill) -> None:
    for i, line in enumerate(text.split("\n")):
        w, _ = text_size(draw, line, f)
        draw.text((cx - w / 2, y + i * f.size * 1.35), line, font=f, fill=fill)


# ============================================================================ 曲と映像を合わせる
def find_song_start(cam: np.ndarray, song: np.ndarray, sr: int) -> tuple[float, float]:
    """Where the song starts in the camera audio [s], and how clear the match is (peak / next best peak)."""
    hop = sr // 100  # 10 ms
    ec, es = onset_envelope(cam, sr, hop), onset_envelope(song, sr, hop)
    ec = (ec - ec.mean()) / (ec.std() + 1e-12)
    es = (es - es.mean()) / (es.std() + 1e-12)
    n = 1 << int(np.ceil(np.log2(len(ec) + len(es))))
    corr = np.fft.irfft(np.fft.rfft(ec, n) * np.conj(np.fft.rfft(es, n)), n)
    lags = np.arange(n)
    lags[lags > n // 2] -= n  # 負の遅れ（曲がカメラより先に始まっている）
    ok = (lags > -len(es) // 2) & (lags < len(ec))
    k = int(np.argmax(np.where(ok, corr, -np.inf)))
    best = corr[k]
    away = ok & (np.abs(lags - lags[k]) > 50)  # 0.5 秒以上離れたところの最大
    clarity = float(best / max(np.max(corr[away]), 1e-9)) if away.any() else float("inf")
    # 1 ms の細かさで詰める
    fine = sr // 1000
    fc, fs_ = onset_envelope(cam, sr, fine), onset_envelope(song, sr, fine)
    fc = (fc - fc.mean()) / (fc.std() + 1e-12)
    fs_ = (fs_ - fs_.mean()) / (fs_.std() + 1e-12)
    coarse = lags[k] * 10
    best_lag, best_c = coarse, -np.inf
    for lag in range(coarse - 15, coarse + 16):
        a0, b0 = max(0, lag), max(0, -lag)
        m = min(len(fc) - a0, len(fs_) - b0)
        if m <= 0:
            continue
        c = float(np.dot(fc[a0:a0 + m], fs_[b0:b0 + m]))
        if c > best_c:
            best_lag, best_c = lag, c
    return best_lag / 1000.0, clarity


def read_audio_track(path: Path, sr: int) -> np.ndarray:
    """Mono audio of any media file (e.g. the iPhone video), resampled to `sr`, through ffmpeg."""
    cmd = ["ffmpeg", "-loglevel", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    out = subprocess.run(cmd, check=True, capture_output=True).stdout
    return np.frombuffer(out, dtype=np.float32)


# ============================================================================ ログ
@dataclass
class Frame:
    bpm: float
    phase: float
    beat_index: int
    bar_pos: int
    beats_per_bar: int
    confidence: float
    style: str


class Timeline:
    """The run's logs on the song's time axis (0 = the first sample of the song file)."""

    def __init__(self, run: Path, truth: Path) -> None:
        d, rows = read_csv(run / "motion.csv")
        self.offset = playback_offset(run)  # ログの t − 曲の時刻
        self.t = d["t"] - self.offset
        self.d = d
        self.style = [r.get("style", "") for r in rows]
        es, _ = read_csv(run / "estimates.csv")
        self.est_t, self.est_bpm = es["t"] - self.offset, es["bpm"]
        self.est_meter = es["beats_per_bar"].astype(int)
        tr, _ = read_csv(truth)
        self.truth_t, self.truth_bpm = tr["t_s"], tr["bpm"]
        self.song_end = float(tr["t_s"][-1] + 60.0 / tr["bpm"][-1])

    def at(self, song_t: float) -> Frame | None:
        i = int(np.searchsorted(self.t, song_t, side="right")) - 1
        if i < 0:
            return None
        d = self.d
        return Frame(float(d["bpm"][i]), float(d["phase"][i]), int(d["beat_index"][i]), int(d["bar_pos"][i]),
                     int(d["beats_per_bar"][i]), float(d["confidence"][i]), self.style[i])

    def true_bpm(self, song_t: float) -> float | None:
        if song_t < self.truth_t[0] or song_t > self.song_end:
            return None
        i = max(0, int(np.searchsorted(self.truth_t, song_t, side="right")) - 1)
        return float(self.truth_bpm[i])

    def switches(self) -> list[tuple[float, str]]:
        """Style changes after the first estimate (before it, the default style is shown, not a choice)."""
        first = self.est_t[0] if len(self.est_t) else np.inf
        out, prev = [], self.style[0] if self.style else ""
        for t, s in zip(self.t, self.style):
            if s != prev:
                if t >= first:
                    out.append((float(t), s))
                prev = s
        return out

    def estimate_at(self, song_t: float) -> tuple[float, int]:
        i = int(np.searchsorted(self.est_t, song_t, side="right")) - 1
        if i < 0:
            return float("nan"), 0
        return float(self.est_bpm[i]), int(self.est_meter[i])


# ============================================================================ 字幕
def captions(tl: Timeline, pre: float, post: float) -> list[tuple[float, float, str]]:
    """(start, end, text) on the song's time axis."""
    caps = [(-pre, 6.0, "曲は Mac で再生し、その音声を\nAI（beat_this）がその場で解析しています\n1テイク・倍速なし")]
    for k, (t, _style) in enumerate(tl.switches()):
        bpm, meter = tl.estimate_at(t)
        true = tl.true_bpm(t)
        head = "拍をとらえた → 踊り始める" if k == 0 else "曲が変わった → 技を切り替え"
        info = f"AI の推定 {bpm:.0f} BPM" + ("・3拍子" if meter == 3 else "")
        if true is not None:
            info += f"（正解 {true:.0f} BPM）"
        caps.append((t, t + 5.0, f"{head}\n{info}"))
    caps.append((tl.song_end + 0.5, tl.song_end + post, "曲が終わると、寝る姿勢に戻ります"))
    caps.sort()
    out = []
    for i, (a, b, text) in enumerate(caps):  # 次の字幕が出たら前の字幕は消す
        if i + 1 < len(caps):
            b = min(b, caps[i + 1][0])
        if b > a:
            out.append((a, b, text))
    return out


@lru_cache(maxsize=32)
def caption_layer(text: str) -> tuple[np.ndarray, np.ndarray]:
    """RGB and alpha of a caption band (white text on a translucent dark box), CAM_W wide."""
    from PIL import Image, ImageDraw

    probe = ImageDraw.Draw(Image.new("RGBA", (8, 8)))
    f = fit_font(probe, text, CAM_W - 160, 44, bold=True)
    lines = text.split("\n")
    h = int(len(lines) * f.size * 1.35 + 48)
    img = Image.new("RGBA", (CAM_W, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    widths = [text_size(draw, line, f)[0] for line in lines]
    box_w = max(widths) + 64
    x0 = (CAM_W - box_w) // 2
    draw.rounded_rectangle((x0, 0, x0 + box_w, h), radius=18, fill=(0, 0, 0, 165))
    center_text(draw, CAM_W / 2, 20, text, f, (255, 255, 255, 255))
    arr = np.asarray(img).astype(np.float32)
    return arr[..., :3], arr[..., 3:] / 255.0


def put_caption(frame: np.ndarray, text: str) -> None:
    rgb, a = caption_layer(text)
    h = rgb.shape[0]
    y0 = H - 60 - h
    region = frame[y0:y0 + h, :CAM_W].astype(np.float32)
    frame[y0:y0 + h, :CAM_W] = (region * (1 - a) + rgb * a).astype(np.uint8)


# ============================================================================ 解析画面
class Panel:
    """The right-hand panel: tempo, beat lamp, bar position, dance style, tempo history."""

    GX0, GX1, GY0, GY1 = 40, PANEL_W - 24, 880, 1040  # テンポの推移のグラフ
    BPM_LO, BPM_HI = 80.0, 170.0

    def __init__(self, tl: Timeline) -> None:
        from PIL import Image, ImageDraw

        self.tl = tl
        self.t_max = tl.song_end
        base = Image.new("RGB", (PANEL_W, H), BG)
        draw = ImageDraw.Draw(base)
        draw.text((32, 36), "AI の推定テンポ", font=font(30), fill=INK2)
        draw.text((32, 330), "拍（AI の拍の時計）", font=font(26), fill=INK2)
        draw.text((32, 610), "いまの技", font=font(26), fill=INK2)
        draw.text((32, 822), "テンポの推移", font=font(26), fill=INK2)
        # グラフの枠と正解
        for bpm in (100, 125, 150):
            y = self._gy(bpm)
            draw.line((self.GX0, y, self.GX1, y), fill=GRID, width=2)
            draw.text((self.GX0 - 4, y - 12), f"{bpm}", font=font(18), fill=INK2, anchor="ra")
        pts = []
        for i, (t, b) in enumerate(zip(tl.truth_t, tl.truth_bpm)):
            t1 = tl.truth_t[i + 1] if i + 1 < len(tl.truth_t) else tl.song_end
            pts += [(self._gx(t), self._gy(b)), (self._gx(t1), self._gy(b))]
        draw.line(pts, fill=INK, width=3)
        draw.text((self.GX1, self.GY1 + 8), "正解（黒）と AI の推定（青）", font=font(18), fill=INK2, anchor="ra")
        self.base = base

    def _gx(self, t: float) -> float:
        return self.GX0 + (self.GX1 - self.GX0) * min(max(t / self.t_max, 0.0), 1.0)

    def _gy(self, bpm: float) -> float:
        v = (bpm - self.BPM_LO) / (self.BPM_HI - self.BPM_LO)
        return self.GY1 - (self.GY1 - self.GY0) * min(max(v, 0.0), 1.0)

    def draw(self, song_t: float) -> np.ndarray:
        from PIL import ImageDraw

        img = self.base.copy()
        draw = ImageDraw.Draw(img)
        fr = self.tl.at(song_t)
        first = self.tl.est_t[0] if len(self.tl.est_t) else np.inf
        locked = fr is not None and fr.confidence > 0 and fr.beat_index > 0 and song_t >= first
        # テンポ
        if locked:
            num, unit = f"{fr.bpm:.1f}", font(38, bold=True)
            big = fit_font(draw, num, PANEL_W - 64 - 12 - text_size(draw, "BPM", unit)[0], 132, bold=True)
            draw.text((32, 84 + (132 - big.size) * 0.8), num, font=big, fill=INK)
            w, _ = text_size(draw, num, big)
            draw.text((44 + w, 172), "BPM", font=unit, fill=INK2)
        else:
            draw.text((32, 120), "聴いています…", font=font(56, bold=True), fill=INK2)
        true = self.tl.true_bpm(song_t)
        if true is not None:
            draw.text((32, 262), f"正解 {true:.0f} BPM", font=font(34), fill=INK2)
        # 拍のランプ（拍の瞬間に光って、すぐ消える。小節の頭は橙）
        cx, cy, r = PANEL_W / 2, 470, 92
        if locked:
            flash = float(np.exp(-fr.phase * 6.0))
            on = ORANGE if fr.bar_pos == 1 else BLUE
            col = tuple(int(BG[i] * (1 - flash) + on[i] * flash) for i in range(3))
            draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=col, outline=AXIS, width=3)
            if fr.bar_pos > 0:
                center_text(draw, cx, cy - 52, str(fr.bar_pos), font(84, bold=True), WHITE if flash > 0.35 else AXIS)
            # 小節の位置
            n = fr.beats_per_bar
            if n > 0:
                gap = 54
                x0 = cx - gap * (n - 1) / 2
                for k in range(n):
                    x = x0 + gap * k
                    fill = (ORANGE if k == 0 else BLUE) if k + 1 == fr.bar_pos else GRID
                    draw.ellipse((x - 15, 585 - 15 - 10, x + 15, 585 + 15 - 10), fill=fill)
                draw.text((PANEL_W - 32, 336), f"{n}拍子", font=font(26, bold=True), fill=INK, anchor="ra")
        else:
            draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=BG, outline=AXIS, width=3)
        # 技
        if locked and fr.style:
            head, antenna, body = (fr.style.split("/") + ["", "", ""])[:3]
            y = 652
            for part, name, table in (("首", head, HEAD_MOVES), ("アンテナ", antenna, ANTENNA_MOVES),
                                      ("体", body, BODY_MOVES)):
                label = f"{part}：{table[name].label if name in table else name}"
                draw.text((32, y), label, font=fit_font(draw, label, PANEL_W - 56, 27, bold=True), fill=INK)
                y += 50
        # テンポの推移
        k = self.tl.est_t <= song_t
        if k.sum() >= 2:
            pts = [(self._gx(t), self._gy(b)) for t, b in zip(self.tl.est_t[k], self.tl.est_bpm[k])]
            draw.line(pts, fill=BLUE, width=4)
        x = self._gx(song_t)
        draw.line((x, self.GY0 - 6, x, self.GY1), fill=AXIS, width=2)
        return np.asarray(img)


# ============================================================================ スライド
def slide(title: str, lines: list[str] = (), image: Path | None = None, note: str = "") -> np.ndarray:
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (W, H), WHITE)
    draw = ImageDraw.Draw(img)
    if image is None:
        center_text(draw, W / 2, 330, title, font(76, bold=True), INK)
        y = 330 + 76 * 1.35 * len(title.split("\n")) + 50
        for line in lines:
            center_text(draw, W / 2, y, line, font(40), INK2)
            y += 40 * 1.35 + 16
    else:
        draw.text((90, 60), title, font=font(54, bold=True), fill=INK)
        fig = Image.open(image).convert("RGB")
        note_h = (38 * 1.35 * len(note.split("\n")) + 40) if note else 0
        scale = min((W - 180) / fig.width, (H - 160 - 70 - note_h - 20) / fig.height)
        fig = fig.resize((int(fig.width * scale), int(fig.height * scale)), Image.LANCZOS)
        img.paste(fig, ((W - fig.width) // 2, 160))
        if note:
            f = fit_font(draw, note, W - 160, 38)
            center_text(draw, W / 2, H - 70 - f.size * 1.35 * len(note.split("\n")), note, f, INK)
    return np.asarray(img)


def system_slide(lead_s: float) -> np.ndarray:
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (W, H), WHITE)
    draw = ImageDraw.Draw(img)
    draw.text((90, 60), "しくみ", font=font(54, bold=True), fill=INK)
    boxes = [("曲の音声", "Mac で再生", "した音"), ("AI（beat_this）", "拍・小節の頭・拍子", "0.5 秒ごとに推定"),
             ("拍の時計（PLL）", "なめらかな拍に", f"{lead_s:.2f} 秒先読み"), ("振付", "首・アンテナ・体の", "技を組み合わせる"),
             ("Reachy Mini", "50 Hz で指令", "（Wi-Fi）")]
    bw, bh, gap = 300, 230, 62
    x0 = (W - (bw * len(boxes) + gap * (len(boxes) - 1))) / 2
    y0 = 360
    for i, (a, b, c) in enumerate(boxes):
        x = x0 + i * (bw + gap)
        accent = BLUE if i in (1, 2) else AXIS
        draw.rounded_rectangle((x, y0, x + bw, y0 + bh), radius=22, outline=accent, width=5, fill=WHITE)
        center_text(draw, x + bw / 2, y0 + 38, a, font(34, bold=True), INK)
        center_text(draw, x + bw / 2, y0 + 108, f"{b}\n{c}", font(28), INK2)
        if i + 1 < len(boxes):
            ax, ay = x + bw + 10, y0 + bh / 2
            draw.line((ax, ay, ax + gap - 22, ay), fill=INK2, width=5)
            draw.polygon([(ax + gap - 20, ay - 14), (ax + gap - 20, ay + 14), (ax + gap - 4, ay)], fill=INK2)
    center_text(draw, W / 2, 720, "ロボットは指令から 0.16〜0.2 秒遅れて動く（実測。体も回すと遅れが増える）。\n"
                f"その分だけ（この動画では {lead_s:.2f} 秒）先に指令を出して、頭が拍ちょうどに来るようにする。",
                font(38), INK)
    return np.asarray(img)


# ============================================================================ 組み立て
def camera_frames(path: Path | None, start: float, n: int, crop_x: float):
    """`n` frames (CAM_W x H) of the camera video starting at `start` seconds (gray frames without a camera)."""
    blank = np.full((H, CAM_W, 3), 90, dtype=np.uint8)
    if path is None:
        from PIL import Image, ImageDraw

        img = Image.fromarray(blank)
        center_text(ImageDraw.Draw(img), CAM_W / 2, H / 2 - 40, "（カメラの映像）", font(56), (200, 200, 200))
        blank = np.asarray(img)
        for _ in range(n):
            yield blank
        return
    pad = int(round(max(0.0, -start) * FPS))  # カメラの録画開始が遅かった分は黒
    for _ in range(min(pad, n)):
        yield np.zeros_like(blank)
    # 4:3 に切り出す（横長の動画なら左右を、縦長なら上下を切る）。crop_x は左右の位置（0 = 左端、1 = 右端）
    vf = (f"crop='min(iw,ih*4/3)':'min(ih,iw*3/4)':'(iw-min(iw,ih*4/3))*{crop_x}':'(ih-min(ih,iw*3/4))/2',"
          f"scale={CAM_W}:{H},fps={FPS}")
    cmd = ["ffmpeg", "-loglevel", "error", "-ss", f"{max(0.0, start):.3f}", "-i", str(path), "-vf", vf,
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    size = CAM_W * H * 3
    last = np.zeros_like(blank)
    try:
        for _ in range(n - pad):
            buf = proc.stdout.read(size)
            if len(buf) == size:
                last = np.frombuffer(buf, dtype=np.uint8).reshape(H, CAM_W, 3)
            yield last  # 動画が足りなければ最後のコマのまま
    finally:
        proc.kill()
        proc.wait()


def build(args: argparse.Namespace) -> Path:
    import soundfile as sf
    import soxr

    tl = Timeline(args.run, args.truth)
    song, song_sr = sf.read(str(args.song), dtype="float32", always_2d=True)
    song = song[:, :2] if song.shape[1] >= 2 else np.repeat(song, 2, axis=1)

    # 曲がカメラ映像の何秒目から始まるか
    cam_audio = None
    song_in_cam = 0.0
    if args.camera is not None:
        if args.song_start is not None:
            song_in_cam = args.song_start
            print(f"曲の始まり: カメラの {song_in_cam:.3f} 秒（指定）")
        else:
            sr = 16000
            cam_audio = read_audio_track(args.camera, sr)
            ref = soxr.resample(song.mean(axis=1), song_sr, sr).astype(np.float32)
            song_in_cam, clarity = find_song_start(cam_audio, ref, sr)
            print(f"曲の始まり: カメラの {song_in_cam:.3f} 秒（相関のはっきりさ {clarity:.1f}。1.3 未満なら映像で確かめ、ずれていれば --song-start で指定）")

    seg_t0, seg_t1 = -args.pre, tl.song_end + args.post  # 本番の区間（曲の時刻）
    lead_s = json.loads((args.run / "config.json").read_text())["sync"]["lead_s"]
    sync_note = "技を1つに固定した回（図）：頭が一番下がる時刻は、4曲すべてで拍から ±6 ms 以内"
    nods = [r["true_meas_pitch_ms"] for r in sync_table(args.run, args.truth)
            if "true_meas_pitch_ms" in r and r["meas_pitch_amp"] >= 1.0]  # うなずきが拍の動きになっている曲
    if nods:
        sync_note += f"\nこの動画の回：うなずきは本当の拍から ±{max(abs(v) for v in nods):.0f} ms 以内（{len(nods)}曲）"
    caps = captions(tl, args.pre, args.post)
    panel = Panel(tl)

    slides_before = [(slide("音楽を聴いて踊る Reachy Mini\nAI による拍の推定と、遅れを先回りする同期",
                            ["PAI最終課題_centmount2"]), args.title_s),
                     (system_slide(lead_s), args.system_s)]
    fig_dir = args.figures
    slides_after = [
        (slide("結果：拍との同期", image=fig_dir / "fig_sync.png", note=sync_note), args.result_s),
        (slide("結果：テンポの追従", image=fig_dir / "fig_tempo.png",
               note="テンポや拍子が変わっても追従し、曲が変わるたびに技を切り替える"), args.result_s),
        (slide("コード", ["https://github.com/centmount1/physical-ai-report",
                        "使用: beat_this（CPJKU）、Reachy Mini SDK（Pollen Robotics）、PyTorch",
                        "曲: 自作の合成曲 ／ 開発支援: Claude Code"]), args.end_s),
    ]
    if args.only == "main":
        slides_before, slides_after = [], []

    n_before = sum(int(round(d * FPS)) for _, d in slides_before)
    n_main = int(round((seg_t1 - seg_t0) * FPS))
    n_after = sum(int(round(d * FPS)) for _, d in slides_after)
    total = n_before + n_main + n_after

    # 音声: スライドの間は無音、本番は元の曲（必要ならカメラの音を少し混ぜる）
    out_sr = song_sr
    audio = np.zeros((int(np.ceil(total / FPS * out_sr)) + out_sr, 2), dtype=np.float32)
    i0 = int(round((n_before / FPS + args.pre) * out_sr))
    audio[i0:i0 + len(song)] += song[: max(0, len(audio) - i0)]
    if args.room_audio > 0 and args.camera is not None:
        room = read_audio_track(args.camera, out_sr)
        c0 = int(round((song_in_cam - args.pre) * out_sr))
        a0 = int(round(n_before / FPS * out_sr))
        seg = room[max(0, c0): max(0, c0) + int(n_main / FPS * out_sr)]
        a0 += max(0, -c0)
        audio[a0:a0 + len(seg)] += args.room_audio * seg[:, None]
    audio = audio[: int(round(total / FPS * out_sr))]
    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    if peak > 0.99:
        audio *= 0.99 / peak
    tmp = ROOT / ".cache" / "video"
    tmp.mkdir(parents=True, exist_ok=True)
    wav = tmp / "audio.wav"
    sf.write(str(wav), audio, out_sr)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    enc = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
         "-i", "-", "-i", str(wav), "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-preset", "medium",
         "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-shortest",
         "-map_metadata", "-1", "-map_chapters", "-1", "-movflags", "+faststart", str(args.out)],
        stdin=subprocess.PIPE)
    done = 0

    def write(frame: np.ndarray) -> None:
        nonlocal done
        enc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
        done += 1
        if done % (FPS * 10) == 0:
            print(f"  {done / FPS:5.0f} / {total / FPS:.0f} 秒", flush=True)

    for img, dur in slides_before:
        for _ in range(int(round(dur * FPS))):
            write(img)
    frame = np.empty((H, W, 3), dtype=np.uint8)
    cams = camera_frames(args.camera, song_in_cam + seg_t0, n_main, args.crop_x)
    for i, cam in enumerate(cams):
        song_t = seg_t0 + i / FPS
        frame[:, :CAM_W] = cam
        frame[:, CAM_W:] = panel.draw(song_t)
        for a, b, text in caps:
            if a <= song_t < b:
                put_caption(frame, text)
                break
        write(frame)
    for img, dur in slides_after:
        for _ in range(int(round(dur * FPS))):
            write(img)
    enc.stdin.close()
    if enc.wait() != 0:
        raise SystemExit("ffmpeg で書き出せませんでした")
    print(f"できあがり: {args.out}（{total / FPS:.0f} 秒）")
    return args.out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True, help="撮影した回のログ（logs/<日時>）")
    ap.add_argument("--camera", type=Path, help="iPhone で撮った動画（省くと灰色の画面で試作）")
    ap.add_argument("--song", type=Path, default=ROOT / "media" / "songs" / "medley_demo.wav")
    ap.add_argument("--truth", type=Path, help="正解の拍（既定は <曲>.beats.csv）")
    ap.add_argument("--out", type=Path, default=ROOT / "media" / "video" / "PAI最終課題_centmount2.mp4")
    ap.add_argument("--figures", type=Path, default=ROOT / "docs" / "report" / "figures", help="結果の図のフォルダ")
    ap.add_argument("--song-start", type=float, help="曲がカメラ映像の何秒目から始まるか（自動で合わないとき）")
    ap.add_argument("--pre", type=float, default=4.0, help="曲の前に入れる秒数（起き上がるところ）")
    ap.add_argument("--post", type=float, default=5.0, help="曲の後に入れる秒数（寝るところ）")
    ap.add_argument("--crop-x", type=float, default=0.5, help="4:3 に切り出す左右の位置（0 = 左端、0.5 = 中央、1 = 右端）")
    ap.add_argument("--room-audio", type=float, default=0.0, help="カメラの音（部屋の音）を混ぜる大きさ（0〜1）")
    ap.add_argument("--only", choices=["all", "main"], default="all", help="main: 本番の部分だけ作る（確認用）")
    ap.add_argument("--title-s", type=float, default=6.0)
    ap.add_argument("--system-s", type=float, default=14.0)
    ap.add_argument("--result-s", type=float, default=10.0)
    ap.add_argument("--end-s", type=float, default=8.0)
    args = ap.parse_args()
    args.truth = args.truth or args.song.with_name(args.song.stem + ".beats.csv")
    build(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
