import math
from dataclasses import fields

import pytest

from reachy_music.choreography import SafetyLimiter, accent_impulse, choreograph
from reachy_music.config import ChoreoCfg, SafetyCfg
from reachy_music.types import MotionTarget, SyncState


def state(phase=0.0, beat_index=0, bar_pos=1, bpb=4, period=0.5, conf=1.0, energy=1.0) -> SyncState:
    return SyncState(
        phase=phase,
        beat_index=beat_index,
        bar_pos=bar_pos,
        beats_per_bar=bpb,
        period_s=period,
        confidence=conf,
        since_beat_s=phase * period,
        is_downbeat=bar_pos == 1,
        energy=energy,
    )


def test_deterministic():
    cfg = ChoreoCfg()
    s = state(phase=0.3, beat_index=5, bar_pos=2)
    assert choreograph(s, 1.23, cfg) == choreograph(s, 1.23, cfg)


def test_downbeat_accent_is_stronger():
    cfg = ChoreoCfg()
    down = choreograph(state(phase=0.0, bar_pos=1), 0.0, cfg)
    other = choreograph(state(phase=0.0, bar_pos=2), 0.0, cfg)
    assert down.antenna_right_rad > other.antenna_right_rad > 0
    assert accent_impulse(state(bar_pos=1), cfg) == pytest.approx(cfg.downbeat_gain * accent_impulse(state(bar_pos=2), cfg))


def test_sway_reaches_alternate_sides_on_beats():
    cfg = ChoreoCfg()
    even = choreograph(state(phase=0.0, beat_index=2, bar_pos=3), 0.0, cfg)
    odd = choreograph(state(phase=0.0, beat_index=3, bar_pos=4), 0.0, cfg)
    assert even.yaw_deg == pytest.approx(cfg.sway_yaw_deg)
    assert odd.yaw_deg == pytest.approx(-cfg.sway_yaw_deg)


def test_head_is_lowest_on_the_beat():
    cfg = ChoreoCfg()
    on = choreograph(state(phase=0.0, bar_pos=2), 0.0, cfg)
    mid = choreograph(state(phase=0.5, bar_pos=2), 0.0, cfg)
    assert on.z_mm < mid.z_mm


def test_zero_confidence_only_breathes():
    cfg = ChoreoCfg()
    m = choreograph(state(phase=0.0, conf=0.0), 1.0, cfg)
    assert m.yaw_deg == 0 and m.roll_deg == 0 and m.pitch_deg == 0 and m.body_yaw_rad == 0
    assert abs(m.z_mm) <= cfg.idle_breath_mm + 1e-9


def test_limiter_clamps_every_axis():
    cfg = SafetyCfg()
    lim = SafetyLimiter(cfg)
    huge = MotionTarget(**{f.name: 1e3 for f in fields(MotionTarget)})
    out = lim.apply(huge, dt=0.0)
    assert out.yaw_deg == cfg.max_yaw_deg
    assert out.z_mm == cfg.max_z_mm
    assert out.body_yaw_rad == pytest.approx(math.radians(cfg.max_body_yaw_deg))
    assert out.antenna_left_rad == pytest.approx(math.radians(cfg.max_antenna_deg))


def test_limiter_rate_limits():
    cfg = SafetyCfg(max_rate_deg_s=100.0, max_rate_mm_s=50.0)
    lim = SafetyLimiter(cfg)
    lim.reset(MotionTarget())
    out = lim.apply(MotionTarget(yaw_deg=30.0, z_mm=10.0), dt=0.02)
    assert out.yaw_deg == pytest.approx(2.0)
    assert out.z_mm == pytest.approx(1.0)


def test_full_beat_cycle_stays_within_limits():
    ccfg, scfg = ChoreoCfg(), SafetyCfg()
    lim = SafetyLimiter(scfg)
    for i in range(400):
        beat = i // 25
        s = state(phase=(i % 25) / 25, beat_index=beat, bar_pos=beat % 4 + 1)
        out = lim.apply(choreograph(s, i * 0.02, ccfg), 0.02)
        assert abs(out.yaw_deg) <= scfg.max_yaw_deg
        assert abs(out.pitch_deg) <= scfg.max_pitch_deg
        assert abs(out.z_mm) <= scfg.max_z_mm
