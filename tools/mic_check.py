"""マイク入力の確認: 音量、AI で取れる BPM、入力の遅れ（タイムスタンプのずれ）。

    uv run python tools/mic_check.py --source host_mic --play media/synth_110bpm.wav
    uv run python tools/mic_check.py --source reachy   --play media/synth_110bpm.wav   # ロボットは動かさない
    uv run python tools/mic_check.py --source reachy   --probe                             # 遅れだけを正確に測る
    uv run python tools/mic_check.py --list                                             # Mac の入力デバイス一覧

--play を付けると、Mac のスピーカーで曲を鳴らしながら録音する。再生した音（DAC 時刻つき）と
録れた音（録音時刻つき）の立ち上がりを相互相関で比べ、録音側のタイムスタンプが何秒遅れているか
（= audio.input_latency_s に入れる値）を求める。
--save で録音を WAV に保存する（logs/ 以下、git 管理外）。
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
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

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
            np.savez_compressed(out.with_suffix(".npz"), mic=audio, mic_t_end=t_end, ref=ref, ref_t_end=ref_t_end, sr=sr)

    if args.play:
        ref, ref_t_end = ref_ring.latest(args.seconds)
        try:
            lag, corr = estimate_offset(ref, ref_t_end, audio, t_end, sr)
            print(f"入力の遅れ: {lag * 1000:.0f} ms（相関 {corr:.2f}）→ audio.input_latency_s の目安")
        except RuntimeError as e:
            print(f"入力の遅れ: 測れませんでした（{e}）")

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
