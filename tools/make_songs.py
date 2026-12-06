"""デモ・評価用の曲を合成する（自作なので著作権の心配がない。拍の正解つき）。

    uv run python tools/make_songs.py                 # media/songs/ に全曲
    uv run python tools/make_songs.py --only medley_demo

各曲について <名前>.wav と <名前>.beats.csv（拍の時刻・小節・拍・その拍のテンポ・拍子・何曲目か）を書き出す。
メドレーは、曲調とテンポの違う短い曲を、最後の和音と短い間をはさんでつないだもの（デモ動画用）。
"""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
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


@dataclass(frozen=True)
class Medley:
    name: str
    title: str
    parts: tuple[SongSpec, ...]


MEDLEYS: tuple[Medley, ...] = (
    Medley("medley_demo", "4曲メドレー: ポップ 96 → ハウス 128 → ワルツ 108 → 速いポップ 150", (
        SongSpec("part1", "ポップ 96 BPM", "pop", (Section(8, 96),), key=60, seed=11),
        SongSpec("part2", "ハウス 128 BPM", "house", (Section(12, 128),), key=60,
                 progression=((9, "min"), (5, "maj"), (0, "maj"), (7, "maj")), seed=12),
        SongSpec("part3", "ワルツ 108 BPM", "waltz", (Section(12, 108),), beats_per_bar=3, key=67,
                 progression=((0, "maj"), (9, "min"), (5, "maj"), (7, "maj")), seed=13),
        SongSpec("part4", "速いポップ 150 BPM", "pop", (Section(12, 150),), key=62, seed=14),
    )),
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

    items = [Medley(spec.name, spec.title, (spec,)) for spec in SONGS] + list(MEDLEYS)
    names = {n.strip() for n in args.only.split(",")} if args.only else None
    items = [m for m in items if names is None or m.name in names]
    if names and len(items) != len(names):
        raise SystemExit(f"unknown song: {sorted(names - {m.name for m in items})}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for item in items:
        signals, rows, offset, bar0 = [], [], 0.0, 0
        for part_no, spec in enumerate(item.parts, 1):
            song = render_song(spec, args.sample_rate)
            bpb = spec.beats_per_bar
            for i, (t, bpm) in enumerate(zip(song.beats_s, song.bpm_at_beat)):
                rows.append([f"{offset + t:.4f}", bar0 + i // bpb + 1, i % bpb + 1, f"{bpm:.2f}", bpb, part_no])
            signals.append(song.signal)
            offset += song.seconds
            bar0 += len(song.beats_s) // bpb
            if len(item.parts) > 1:
                print(f"  {part_no}. {offset - song.seconds:5.1f}–{offset:5.1f} 秒  {bpb}拍子  {describe(spec):12s} {spec.title}")
        signal = np.concatenate(signals)
        sf.write(str(args.out_dir / f"{item.name}.wav"), signal, args.sample_rate)
        with (args.out_dir / f"{item.name}.beats.csv").open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["t_s", "bar", "beat", "bpm", "beats_per_bar", "part"])
            w.writerows(rows)
        meters = sorted({spec.beats_per_bar for spec in item.parts})
        tempo = describe(item.parts[0]) if len(item.parts) == 1 else f"{len(item.parts)}曲"
        print(f"{item.name:20s} {len(signal) / args.sample_rate:5.1f} 秒  {'/'.join(map(str, meters))}拍子  {tempo:24s} {item.title}")
    try:
        shown = args.out_dir.relative_to(ROOT)
    except ValueError:
        shown = args.out_dir
    print(f"保存先: {shown}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
