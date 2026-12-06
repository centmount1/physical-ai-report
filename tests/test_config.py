import dataclasses
from pathlib import Path

import pytest

from reachy_music.config import Config, load_config, set_dotted

ROOT = Path(__file__).resolve().parents[1]


def test_default_yaml_matches_dataclass_defaults():
    assert dataclasses.asdict(load_config([ROOT / "config" / "default.yaml"])) == dataclasses.asdict(Config())


def test_override_and_dotted_set(tmp_path):
    extra = tmp_path / "x.yaml"
    extra.write_text("sync:\n  lead_s: 0.2\nchoreo:\n  sway_yaw_deg: 20\n")
    cfg = load_config([extra])
    assert cfg.sync.lead_s == 0.2
    assert isinstance(cfg.choreo.sway_yaw_deg, float) and cfg.choreo.sway_yaw_deg == 20.0
    set_dotted(cfg, "tracker.metronome.bpm", 90)
    assert cfg.tracker.metronome.bpm == 90.0


def test_unknown_key_is_rejected(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("sync:\n  lead: 0.2\n")
    with pytest.raises(KeyError):
        load_config([bad])
