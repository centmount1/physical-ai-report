"""End-to-end runs of the whole pipeline in dry-run mode (no robot, no sound output)."""

import csv
import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from reachy_music.app import config_from_args, build_parser, run
from reachy_music.synth import make_track


def _read(path: Path) -> list[dict]:
    with path.open() as fh:
        return list(csv.DictReader(fh))


def test_metronome_dry_run(tmp_path):
    args = build_parser().parse_args(["--backend", "metronome", "--bpm", "100", "--robot", "dry",
                                      "--set", f"log.dir={tmp_path}"])
    cfg = config_from_args(args)
    assert run(cfg, duration=2.0) == 0
    run_dir = next(tmp_path.iterdir())
    rows = _read(run_dir / "motion.csv")
    assert len(rows) > 80  # about 50 Hz for 2 s
    assert float(rows[-1]["bpm"]) == pytest.approx(100, abs=0.5)
    assert float(rows[-1]["confidence"]) > 0.9


@pytest.mark.skipif(
    not (Path(os.environ.get("TORCH_HOME", "")) / "hub" / "checkpoints" / "beat_this-final0.ckpt").exists(),
    reason="beat_this checkpoint not downloaded",
)
def test_file_dry_run_with_beat_this(tmp_path):
    track = make_track(bpm=128, beats_per_bar=4, seconds=9.0, sample_rate=22050)
    wav = tmp_path / "synth.wav"
    sf.write(wav, track.signal, track.sample_rate)
    args = build_parser().parse_args(["--wav", str(wav), "--no-play", "--robot", "dry",
                                      "--set", f"log.dir={tmp_path / 'logs'}"])
    cfg = config_from_args(args)
    assert run(cfg) == 0
    run_dir = next((tmp_path / "logs").iterdir())
    est = _read(run_dir / "estimates.csv")
    assert len(est) >= 5
    bpms = np.array([float(r["bpm"]) for r in est])
    assert np.all(np.abs(bpms - 128) < 5)
    motion = _read(run_dir / "motion.csv")
    assert float(motion[-1]["confidence"]) > 0.5
    assert {int(r["bar_pos"]) for r in motion[-100:]} == {1, 2, 3, 4}
