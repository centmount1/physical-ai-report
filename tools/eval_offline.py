"""曲ファイルに対して、拍推定（本番と同じ窓推論）を時間順に走らせ、正解の拍と比べる。ロボット不要。

    uv run python tools/eval_offline.py media/songs/song4_tempo_steps.wav
    uv run python tools/eval_offline.py media/songs/*.wav

正解は <曲>.beats.csv（tools/make_songs.py が書き出す）。結果は logs/eval/<曲>.csv に保存し、
要約（区間ごとの BPM 誤差、±5 BPM に入った割合、拍子、位相の誤差、テンポが変わってから追いつくまでの時間）を表示する。
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reachy_music.beat_backends import make_backend  # noqa: E402
from reachy_music.beat_tracker import BeatTracker  # noqa: E402
from reachy_music.config import load_config, set_dotted  # noqa: E402


def load_truth(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Beat times, the meter in force at each beat, and the tempo of each beat."""
    rows = list(csv.DictReader(path.open()))
    t = np.array([float(r["t_s"]) for r in rows])
    bpm = np.array([float(r["bpm"]) for r in rows])
    if "beats_per_bar" in rows[0]:
        meter = np.array([int(r["beats_per_bar"]) for r in rows])
    else:
        meter = np.full(len(rows), max(int(r["beat"]) for r in rows))
    return t, meter, bpm


def truth_bpm_at(t: float, beats: np.ndarray, bpm: np.ndarray) -> float:
    i = int(np.searchsorted(beats, t, side="right")) - 1
    return float(bpm[max(0, min(i, len(bpm) - 1))])


def segments(bpm: np.ndarray, beats: np.ndarray) -> list[tuple[float, float, float, float]]:
    """Runs of (start_s, end_s, bpm_start, bpm_end) where the tempo is constant or changes smoothly."""
    out, start = [], 0
    for i in range(1, len(bpm) + 1):
        if i == len(bpm) or abs(bpm[i] - bpm[i - 1]) > 3.0:
            end_t = beats[i] if i < len(beats) else beats[-1] + 60.0 / bpm[-1]
            out.append((beats[start], end_t, bpm[start], bpm[i - 1]))
            start = i
    return out


def evaluate(wav: Path, cfg, backend, out_dir: Path) -> None:
    import soundfile as sf
    import soxr

    truth_path = wav.with_name(wav.stem + ".beats.csv")
    if not truth_path.exists():
        raise SystemExit(f"正解ファイルがありません: {truth_path}")
    beats, meter_at_beat, bpm = load_truth(truth_path)
    meters = sorted(set(meter_at_beat.tolist()))
    audio, sr0 = sf.read(str(wav), dtype="float32", always_2d=True)
    sr = cfg.audio.sample_rate
    audio = soxr.resample(audio.mean(axis=1), sr0, sr)
    tracker = BeatTracker(backend, cfg.tracker, sr)

    rows = []
    t = cfg.tracker.min_window_s
    while t <= len(audio) / sr:
        start = max(0.0, t - cfg.tracker.window_s)
        window = audio[int(start * sr): int(t * sr)]
        est = tracker.process(window, t_end=t, now=t)
        true_bpm = truth_bpm_at(t, beats, bpm)
        true_meter = int(truth_bpm_at(t, beats, meter_at_beat))
        if est is None:
            rows.append((t, true_bpm, true_meter, np.nan, np.nan, 0, np.nan, 0.0))
        else:
            k = int(np.argmin(np.abs(beats - est.t_beat_ref)))
            phase_ms = (est.t_beat_ref - beats[k]) * 1000.0
            rows.append((t, true_bpm, true_meter, est.bpm, est.confidence, est.beats_per_bar, phase_ms, est.infer_ms))
        t += cfg.tracker.hop_s
    arr = np.array(rows, dtype=np.float64)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / f"{wav.stem}.csv"
    with out_csv.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["t_s", "true_bpm", "true_beats_per_bar", "est_bpm", "confidence", "beats_per_bar", "phase_err_ms",
                    "infer_ms"])
        w.writerows([[f"{v:.4f}" if isinstance(v, float) else v for v in r] for r in arr.tolist()])

    tt, tb, tm, eb, meter, ph = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 5], arr[:, 6]
    print(f"\n{wav.name}  （{len(audio) / sr:.0f} 秒、{'/'.join(map(str, meters))}拍子、窓 {len(arr)} 回、"
          f"推論の中央値 {np.median(arr[:, 7]):.0f} ms）")
    for s0, s1, b0, b1 in segments(bpm, beats):
        steady = (tt >= s0 + cfg.tracker.window_s) & (tt <= s1)
        label = f"{b0:.0f}" if abs(b1 - b0) < 3 else f"{b0:.0f}→{b1:.0f}"
        line = f"  区間 {s0:5.1f}–{s1:5.1f} 秒  正解 {label:>8s} BPM："
        if steady.any():
            err = eb - tb
            ok = np.abs(err) <= 5
            line += (f" 誤差の中央値 {np.nanmedian(err[steady]):+.1f}、±5 以内 {100 * np.mean(ok[steady]):.0f}%、"
                     f"拍子の正解 {100 * np.mean(meter[steady] == tm[steady]):.0f}%")
            if (steady & ok).any():
                line += f"、位相の誤差 {np.nanmedian(np.abs(ph[steady & ok])):.0f} ms"
        else:
            line += " （窓が区間に収まらないので評価なし）"
        # 区間が始まってから推定が追いつく（±3 BPM 以内が 3 回続く）までの時間
        after = np.flatnonzero(tt >= s0)
        good = np.abs(eb - tb) <= 3
        for i in after:
            if i + 2 < len(good) and good[i:i + 3].all() and tt[i] <= s1:
                line += f"、追いつくまで {tt[i] - s0:.1f} 秒"
                break
        print(line)
    try:
        shown = out_csv.relative_to(ROOT)
    except ValueError:
        shown = out_csv
    print(f"  保存: {shown}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("wavs", nargs="+", type=Path)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "logs" / "eval")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="設定の上書き（例: tracker.tempo_fit=quadratic）")
    args = ap.parse_args()
    cfg = load_config([ROOT / "config" / "default.yaml", ROOT / "config" / "local.yaml"])
    for item in args.set:
        key, _, value = item.partition("=")
        set_dotted(cfg, key.strip(), yaml.safe_load(value))
    backend = make_backend(cfg.tracker)
    backend.warmup(cfg.audio.sample_rate)
    t0 = time.perf_counter()
    for wav in args.wavs:
        evaluate(wav, cfg, backend, args.out_dir)
    print(f"\n所要時間 {time.perf_counter() - t0:.0f} 秒")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
