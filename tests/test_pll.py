import math

import pytest

from reachy_music.config import SyncCfg
from reachy_music.pll import PhaseTracker, lookahead, wrap_half
from reachy_music.types import BeatEstimate

DT = 0.02


def grid_estimate(now: float, period: float, offset: float = 0.0, bpb: int = 4, conf: float = 0.9) -> BeatEstimate:
    """Perfect estimate of a beat grid with beats at offset + k*period (beat k=0 is a downbeat)."""
    k = math.floor((now - offset) / period)
    return BeatEstimate(
        t_wall=now,
        period_s=period,
        t_beat_ref=offset + k * period,
        bar_pos_ref=k % bpb + 1,
        beats_per_bar=bpb,
        confidence=conf,
    )


def true_phase(now: float, period: float, offset: float = 0.0) -> float:
    return ((now - offset) / period) % 1.0


def run(tracker: PhaseTracker, t0: float, t1: float, period: float, offset: float = 0.0, hop: float = 0.5):
    t = t0
    next_est = t0
    state = None
    while t < t1:
        if t >= next_est:
            tracker.update(grid_estimate(t, period, offset), t)
            next_est += hop
        state = tracker.step(t)
        t += DT
    return state, t


def test_wrap_half():
    assert wrap_half(0.9) == pytest.approx(-0.1)
    assert wrap_half(-0.6) == pytest.approx(0.4)
    assert wrap_half(0.25) == pytest.approx(0.25)
    assert wrap_half(0.5) == pytest.approx(-0.5)


def test_locks_on_first_estimate_and_tracks():
    tr = PhaseTracker(SyncCfg())
    state, t = run(tr, 0.0, 10.0, period=0.5, offset=0.13)
    assert tr.locked
    assert abs(wrap_half(state.phase - true_phase(t - DT, 0.5, 0.13))) < 0.02
    assert abs(state.bpm - 120.0) < 0.5
    assert state.confidence > 0.8


def test_converges_after_tempo_change():
    tr = PhaseTracker(SyncCfg())
    run(tr, 0.0, 5.0, period=0.5)
    state, t = run(tr, 5.0, 20.0, period=0.4, offset=0.05)  # 120 -> 150 BPM and a phase jump
    assert abs(state.bpm - 150.0) < 1.0
    assert abs(wrap_half(state.phase - true_phase(t - DT, 0.4, 0.05))) < 0.03


def test_phase_correction_is_clamped():
    cfg = SyncCfg(kp_phase=1.0, max_phase_step=0.05, alpha_period=0.0)
    tr = PhaseTracker(cfg)
    tr.update(grid_estimate(0.0, 0.5), 0.0)
    before = tr.step(0.0).phase
    # 位相が 0.4 ずれた推定を与えても、1回の補正は max_phase_step まで
    tr.update(grid_estimate(0.0, 0.5, offset=-0.2), 0.0)
    after = tr.step(0.0).phase
    assert abs(wrap_half(after - before)) <= 0.05 + 1e-9


def test_bar_position_follows_downbeats():
    tr = PhaseTracker(SyncCfg())
    state, t = run(tr, 0.0, 6.0, period=0.5)
    k = math.floor((t - DT) / 0.5)
    assert state.beats_per_bar == 4
    assert state.bar_pos == k % 4 + 1


def test_confidence_fades_when_estimates_stop():
    cfg = SyncCfg(hold_s=1.0, fade_s=1.0)
    tr = PhaseTracker(cfg)
    run(tr, 0.0, 3.0, period=0.5)
    assert tr.step(3.5).confidence > 0.8  # within hold_s
    assert 0.0 < tr.step(4.5).confidence < 0.8  # fading
    assert tr.step(5.5).confidence == 0.0


def test_low_confidence_estimates_are_ignored():
    tr = PhaseTracker(SyncCfg(min_confidence=0.5))
    tr.update(grid_estimate(0.0, 0.5, conf=0.2), 0.0)
    assert not tr.locked
    assert tr.step(0.1).confidence == 0.0


def test_lookahead_crosses_beats_and_bars():
    tr = PhaseTracker(SyncCfg())
    tr.update(grid_estimate(0.0, 0.5), 0.0)  # bar position 1, phase 0
    s = tr.step(0.4)  # phase 0.8 of beat 1
    ahead = lookahead(s, 0.2)  # +0.4 beats -> phase 0.2 of beat 2
    assert abs(ahead.phase - 0.2) < 1e-6
    assert ahead.beat_index == s.beat_index + 1
    assert ahead.bar_pos == 2
    assert not ahead.is_downbeat
