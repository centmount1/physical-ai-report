"""デモ・評価用の曲を合成する（自作なので著作権の心配がない。拍の正解つき）。

    uv run python tools/make_songs.py                 # media/songs/ に全曲
    uv run python tools/make_songs.py --only song4_tempo_steps

各曲について <名前>.wav と <名前>.beats.csv（拍の時刻・小節・拍・その拍のテンポ）を書き出す。
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reachy_music.synth import Section, SongSpec, render_song  # noqa: E402

SONGS: tuple[SongSpec, ...] = (
    SongSpec("song1_pop_96", "ゆったりポップ 96 BPM", "pop", (Section(24, 96),), key=60, seed=1),
    SongSpec("song2_house_128", "ハウス 128 BPM", "house", (Section(32, 128),), key=60,
             progression=((9, "min"), (5, "maj"), (0, "maj"), (7, "maj")), seed=2),
    SongSpec("song3_waltz_108", "ワルツ 3拍子 108 BPM", "waltz", (Section(28, 108),), beats_per_bar=3, key=67,
             progression=((0, "maj"), (9, "min"), (5, "maj"), (7, "maj")), seed=3),
    SongSpec("song4_tempo_steps", "テンポが段階的に変わる 90 → 130 → 105 BPM", "pop",
             (Section(12, 90), Section(12, 130), Section(12, 105)), key=62, seed=4),
    SongSpec("song5_accelerando", "だんだん速くなる 90 → 150 BPM", "house",
             (Section(32, 90, 150), Section(8, 150)), key=64,
             progression=((0, "maj"), (5, "maj"), (9, "min"), (7, "maj")), seed=5),
)


def describe(spec: SongSpec) -> str:
    parts = []
    for s in spec.sections:
        parts.append(f"{s.bpm:g}" if s.bpm_end is None else f"{s.bpm:g}→{s.bpm_end:g}")
    return " | ".join(parts) + " BPM"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "media" / "songs")
    ap.add_argument("--only", help="作る曲の名前（カンマ区切り）")
    ap.add_argument("--sample-rate", type=int, default=44100)
    args = ap.parse_args()

    names = {n.strip() for n in args.only.split(",")} if args.only else None
    specs = [s for s in SONGS if names is None or s.name in names]
    if names and len(specs) != len(names):
        raise SystemExit(f"unknown song: {sorted(names - {s.name for s in specs})}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for spec in specs:
        song = render_song(spec, args.sample_rate)
        wav = args.out_dir / f"{spec.name}.wav"
        sf.write(str(wav), song.signal, song.sample_rate)
        with (args.out_dir / f"{spec.name}.beats.csv").open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["t_s", "bar", "beat", "bpm"])
            for i, (t, bpm) in enumerate(zip(song.beats_s, song.bpm_at_beat)):
                w.writerow([f"{t:.4f}", i // spec.beats_per_bar + 1, i % spec.beats_per_bar + 1, f"{bpm:.2f}"])
        print(f"{spec.name:20s} {song.seconds:5.1f} 秒  {spec.beats_per_bar}拍子  {describe(spec):24s} {spec.title}")
    try:
        shown = args.out_dir.relative_to(ROOT)
    except ValueError:
        shown = args.out_dir
    print(f"保存先: {shown}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
