"""マイク入力の確認: 音量、AI で取れる BPM、入力の遅れ（タイムスタンプのずれ）。

    uv run python tools/mic_check.py --source host_mic --play media/synth_110bpm.wav
    uv run python tools/mic_check.py --source reachy   --play media/synth_110bpm.wav   # ロボットは動かさない
    uv run python tools/mic_check.py --source reachy   --probe                             # 遅れだけを正確に測る
    uv run python tools/mic_check.py --list                                             # Mac の入力デバイス一覧

--play を付けると、Mac のスピーカーで曲を鳴らしながら録音する。再生した音（DAC 時刻つき）と
録れた音（録音時刻つき）の立ち上がりを相互相関で比べ、録音側のタイムスタンプが何秒遅れているか
（= audio.input_latency_s に入れる値）を求める。
--save で録音を WAV に保存する（logs/ 以下、git 管理外）。

遅れは全体の1つの値のほかに、2 秒ずつの区間ごとにも測る。途中で音声が抜けると（WebRTC のパケットが
受信バッファに間に合わない）、届いた分だけがつながって音声の時間が縮むので、区間ごとの遅れが
抜けた分ずつ階段状に減っていく。その傾き（ms/s）が、失われた音声の割合になる。
保存した録音（--save --play の .npz）は --analyze で後から調べられる:

    uv run python tools/mic_check.py --analyze logs/mic_reachy_<日時>.npz
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reachy_music.audio_sources import FileSource, make_audio_source  # noqa: E402
from reachy_music.config import load_config  # noqa: E402
from reachy_music.ring_buffer import RingBuffer  # noqa: E402

log = logging.getLogger("mic_check")


def onset_envelope(audio: np.ndarray, sr: int, hop: int, n_fft: int = 512) -> np.ndarray:
    """Spectral flux (positive log-magnitude change summed over bins), one value per `hop` samples."""
    audio = np.asarray(audio, dtype=np.float64)
    audio = audio / (np.sqrt(np.mean(audio**2)) + 1e-12)  # 音量をそろえる（対数圧縮の効き方を同じにする）
    n = 1 + max(0, (len(audio) - n_fft) // hop)
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n)[:, None]
    frames = audio[idx] * np.hanning(n_fft)
    mag = np.log1p(100.0 * np.abs(np.fft.rfft(frames, axis=1)))
    return np.maximum(0.0, np.diff(mag, axis=0, prepend=mag[:1])).sum(axis=1)


def write_probe(path: Path, seconds: float, sr: int = 44100, seed: int = 0) -> Path:
    """Clicks at random intervals (0.25-0.85 s): no periodicity, so the latency peak is unambiguous."""
    import soundfile as sf

    rng = np.random.default_rng(seed)
    x = np.zeros(int(seconds * sr), dtype=np.float32)
    n = int(0.015 * sr)
    burst = (rng.standard_normal(n) * np.exp(-np.arange(n) / (0.003 * sr))).astype(np.float32)
    t = 0.3
    while t < seconds - 0.1:
        i = int(t * sr)
        x[i : i + n] += 0.8 * burst[: len(x) - i]
        t += rng.uniform(0.25, 0.85)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), x, sr)
    return path


def estimate_offset(ref: np.ndarray, ref_t_end: float, mic: np.ndarray, mic_t_end: float, sr: int,
                    min_lag: float = -0.3, max_lag: float = 1.0) -> tuple[float, float]:
    """How late [s] the mic timestamps are relative to the played audio, and the correlation peak."""
    hop, n_fft = sr // 200, 512  # 5 ms
    er, em = onset_envelope(ref, sr, hop, n_fft), onset_envelope(mic, sr, hop, n_fft)

    def frame_times(env: np.ndarray, n_samples: int, t_end: float) -> np.ndarray:
        centers = np.arange(len(env)) * hop + n_fft / 2  # 各フレームの中心のサンプル位置
        return t_end - (n_samples - 1 - centers) / sr

    tr, tm = frame_times(er, len(ref), ref_t_end), frame_times(em, len(mic), mic_t_end)
    lo, hi = max(tr[0], tm[0] - min_lag), min(tr[-1], tm[-1] - max_lag)
    if hi - lo < 2.0:
        raise RuntimeError("再生と録音の重なりが短すぎます（--seconds を長くしてください）")
    grid = np.arange(lo, hi, 0.001)
    r = np.interp(grid, tr, er)
    r = (r - r.mean()) / (r.std() + 1e-12)
    best, best_c = 0.0, -np.inf
    for lag in np.arange(min_lag, max_lag, 0.001):
        m = np.interp(grid + lag, tm, em)
        c = float(np.mean(r * (m - m.mean()) / (m.std() + 1e-12)))
        if c > best_c:
            best, best_c = float(lag), c
    return best, best_c


def local_lags(ref: np.ndarray, ref_t_end: float, mic: np.ndarray, mic_t_end: float, sr: int,
               win_s: float = 2.0, step_s: float = 0.5, max_lag: float = 0.6, min_corr: float = 0.3) -> dict:
    """Latency measured in short windows along the recording, and its trend.

    Returns the window start times [s from the start of the reference], the lag of each window [s], its correlation,
    and `drift` = slope of the lag [s/s] over windows that correlate well (negative = mic audio is being lost).
    """
    hop, n_fft = sr // 200, 512
    er, em = onset_envelope(ref, sr, hop, n_fft), onset_envelope(mic, sr, hop, n_fft)

    def frame_times(env: np.ndarray, n_samples: int, t_end: float) -> np.ndarray:
        return t_end - (n_samples - 1 - (np.arange(len(env)) * hop + n_fft / 2)) / sr

    tr, tm = frame_times(er, len(ref), ref_t_end), frame_times(em, len(mic), mic_t_end)
    rows = []
    lags = np.arange(-0.1, max_lag, 0.001)
    for w0 in np.arange(tr[0] + 0.5, tr[-1] - win_s - 0.5, step_s):
        grid = np.arange(w0, w0 + win_s, 0.001)
        r = np.interp(grid, tr, er)
        r = (r - r.mean()) / (r.std() + 1e-12)
        best, best_c = np.nan, -np.inf
        for lag in lags:
            if grid[0] + lag < tm[0] or grid[-1] + lag > tm[-1]:
                continue
            m = np.interp(grid + lag, tm, em)
            c = float(np.mean(r * (m - m.mean()) / (m.std() + 1e-12)))
            if c > best_c:
                best, best_c = float(lag), c
        if np.isfinite(best):
            rows.append((w0 - tr[0], best, best_c))
    a = np.array(rows, dtype=np.float64).reshape(-1, 3)
    good = a[a[:, 2] >= min_corr]
    drift = float(np.polyfit(good[:, 0], good[:, 1], 1)[0]) if len(good) >= 4 else float("nan")
    return {"t": a[:, 0], "lag": a[:, 1], "corr": a[:, 2], "good": a[:, 2] >= min_corr, "drift": drift}


def print_local_lags(res: dict) -> None:
    lag_ms = np.round(res["lag"][res["good"]] * 1000).astype(int)
    if len(lag_ms) == 0:
        print("区間ごとの遅れ: 測れませんでした")
        return
    print(f"区間ごとの遅れ（2 秒ずつ）: {lag_ms.min()}〜{lag_ms.max()} ms、{' '.join(map(str, lag_ms))}")
    if np.isfinite(res["drift"]):
        print(f"  遅れの傾き {res['drift'] * 1000:+.1f} ms/s → 失われた音声 約 {max(0.0, -res['drift']) * 100:.1f}%"
              "（負 = 時間が縮んでいる）")


def analyze(path: Path) -> int:
    d = np.load(path)
    sr = int(d["sr"])
    lag, corr = estimate_offset(d["ref"], float(d["ref_t_end"]), d["mic"], float(d["mic_t_end"]), sr)
    print(f"{path.name}: 全体の遅れ {lag * 1000:.0f} ms（相関 {corr:.2f}）")
    print_local_lags(local_lags(d["ref"], float(d["ref_t_end"]), d["mic"], float(d["mic_t_end"]), sr))
    if "gap_stats" in d.files:
        print(f"  受信の記録: {d['gap_stats'].item()}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["host_mic", "reachy"], default="host_mic")
    ap.add_argument("--seconds", type=float, default=12.0, help="録音する時間 [s]")
    ap.add_argument("--play", help="録音中に Mac のスピーカーで鳴らす音声ファイル")
    ap.add_argument("--probe", action="store_true",
                    help="ランダムな間隔のクリック音を鳴らす（周期性がないので遅れを一意に測れる）")
    ap.add_argument("--device", help="Mac の入力デバイス（番号または名前の一部）")
    ap.add_argument("--host", help="実機のホスト名または IP（--source reachy）")
    ap.add_argument("--save", action="store_true", help="録音を logs/ に WAV で保存する")
    ap.add_argument("--no-ai", action="store_true", help="beat_this で BPM を推定しない")
    ap.add_argument("--list", action="store_true", help="Mac の入力デバイスを表示して終わる")
    ap.add_argument("--jitter-ms", type=int,
                    help="ロボットのマイクの受信バッファ [ms]（robot.webrtc_latency_ms を上書き。SDK の既定は 10）")
    ap.add_argument("--fill", action=argparse.BooleanOptionalAction, default=None,
                    help="失われた音声を無音で埋める / 埋めない（audio.fill_gaps を上書き。比較用）")
    ap.add_argument("--analyze", type=Path, help="保存した録音（.npz）の遅れを調べて終わる")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    if args.analyze:
        return analyze(args.analyze)

    if args.list:
        import sounddevice as sd

        print(sd.query_devices())
        return 0

    if args.probe:
        args.play = str(write_probe(ROOT / ".cache" / "mic_probe.wav", args.seconds + 3.0))
        args.no_ai = True
    cfg = load_config([ROOT / "config" / "default.yaml", ROOT / "config" / "local.yaml"])
    cfg.audio.source = args.source
    cfg.audio.input_latency_s = 0.0  # 生のずれを測る
    if args.jitter_ms is not None:
        cfg.robot.webrtc_latency_ms = args.jitter_ms
    if args.fill is not None:
        cfg.audio.fill_gaps = args.fill
    if args.device is not None:
        cfg.audio.host_mic.device = int(args.device) if args.device.isdigit() else args.device
    sr = cfg.audio.sample_rate
    ring_s = args.seconds + 2.0

    bridge = None
    if args.source == "reachy":
        from reachy_music.robot_bridge import ReachyBridge

        cfg.robot.mode = "real"
        if args.host:
            cfg.robot.host = args.host
        bridge = ReachyBridge(cfg.robot, use_media=True)
        bridge.connect()  # 接続するだけで、ロボットは動かさない

    mic_ring, ref_ring = RingBuffer(ring_s, sr), RingBuffer(ring_s, sr)
    mic = make_audio_source(cfg.audio, bridge)
    if hasattr(mic, "trace"):
        mic.trace = True
    player = None
    try:
        mic.start(mic_ring)
        time.sleep(0.5)
        if args.play:
            cfg.audio.file.path = args.play
            cfg.audio.file.play = True
            player = FileSource(cfg.audio)
            player.start(ref_ring)
        t0 = time.monotonic()
        print(f"{args.seconds:.0f} 秒録音します（{args.source}）", flush=True)
        while (el := time.monotonic() - t0) < args.seconds:
            time.sleep(1.0)
            last, _ = mic_ring.latest(1.0)
            peak = float(np.max(np.abs(last))) if len(last) else 0.0
            rms = float(np.sqrt(np.mean(last.astype(np.float64) ** 2))) if len(last) else 0.0
            print(f"  {el:4.1f}s  peak {peak:.4f}  rms {rms:.4f}  {'#' * int(min(40, peak * 80))}", flush=True)
    finally:
        if player is not None:
            player.stop()
        mic.stop()
        if bridge is not None:
            bridge.close()

    audio, t_end = mic_ring.latest(args.seconds)
    gaps = getattr(mic, "gaps", None)
    if args.source == "reachy":
        latency = cfg.robot.webrtc_latency_ms
        print(f"受信バッファ {latency if latency is not None else 'SDK の既定'} ms、"
              f"抜けの補完 {'あり' if cfg.audio.fill_gaps else 'なし（数えるだけ）'}")
        if gaps is not None:
            print(f"  受信の記録: {gaps.summary()}")
    if t_end is None or len(audio) == 0:
        print("結果: 音声が1サンプルも届きませんでした")
        return 1
    peak = float(np.max(np.abs(audio)))
    rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))
    print(f"結果: {len(audio) / sr:.1f} 秒、peak {peak:.4f}、rms {rms:.4f}")
    if rms < cfg.audio.silence_rms:
        print("  → 全ゼロです（マイクの不具合。SDK issue #770 を参照）")
    elif peak < 0.01:
        print("  → 音が小さすぎます（peak < 0.01）。スピーカーの音量を上げるか、近づけてください")
    else:
        print("  → OK（peak ≥ 0.01）")

    if args.save:
        import soundfile as sf

        out = ROOT / cfg.log.dir / f"mic_{args.source}_{datetime.now():%Y%m%d_%H%M%S}.wav"
        out.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out), audio, sr)
        print(f"保存: {out.relative_to(ROOT)}")
        if args.play:
            ref, ref_t_end = ref_ring.latest(args.seconds)
            extra = {}
            if gaps is not None:
                extra["gap_stats"] = np.array({**gaps.stats.as_dict(), "fill": gaps.fill,
                                               "jitter_ms": cfg.robot.webrtc_latency_ms}, dtype=object)
                if gaps.trace:
                    extra["pts_trace"] = np.array(gaps.trace)  # (PTS, 予想とのずれ, サンプル数)
            np.savez_compressed(out.with_suffix(".npz"), mic=audio, mic_t_end=t_end, ref=ref, ref_t_end=ref_t_end, sr=sr,
                                **extra)

    if args.play:
        ref, ref_t_end = ref_ring.latest(args.seconds)
        try:
            lag, corr = estimate_offset(ref, ref_t_end, audio, t_end, sr)
            print(f"入力の遅れ: {lag * 1000:.0f} ms（相関 {corr:.2f}）→ audio.input_latency_s の目安")
        except RuntimeError as e:
            print(f"入力の遅れ: 測れませんでした（{e}）")
        print_local_lags(local_lags(ref, ref_t_end, audio, t_end, sr))

    if not args.no_ai and peak >= 0.01:
        from reachy_music.beat_backends import make_backend
        from reachy_music.beat_tracker import BeatTracker

        backend = make_backend(cfg.tracker)
        window = audio[-int(cfg.tracker.window_s * sr):]
        est = BeatTracker(backend, cfg.tracker, sr).process(window, t_end, time.monotonic())
        if est is None:
            print("AI の推定: 拍が取れませんでした")
        else:
            meter = f"{est.beats_per_bar}拍子" if est.beats_per_bar else "拍子不明"
            print(f"AI の推定: {est.bpm:.1f} BPM、信頼度 {est.confidence:.2f}、{meter}（推論 {est.infer_ms:.0f} ms）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
