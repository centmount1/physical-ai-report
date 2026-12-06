"""Write a synthetic test track (drum loop + chords, or an accented click) with known tempo and meter.

例: uv run python tools/make_click_wav.py --bpm 120 --meter 4 --seconds 60 --out media/synth_120.wav
著作権の心配がない音源なので、開発や実機の初期確認に使える。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import soundfile as sf

from reachy_music.synth import make_track


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bpm", type=float, default=120.0)
    p.add_argument("--meter", type=int, default=4, help="beats per bar")
    p.add_argument("--seconds", type=float, default=60.0)
    p.add_argument("--style", choices=["drums", "click"], default="drums")
    p.add_argument("--sample-rate", type=int, default=44100)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    track = make_track(args.bpm, args.meter, args.seconds, args.sample_rate, args.style)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(args.out, track.signal, track.sample_rate)
    print(f"wrote {args.out} ({args.seconds:.0f} s, {args.bpm:g} BPM, {args.meter}/4, {args.style})")


if __name__ == "__main__":
    main()
