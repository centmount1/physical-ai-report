import itertools
import math
from dataclasses import fields, replace

import pytest

from reachy_music.choreography import Choreographer, Style, choreograph
from reachy_music.config import ChoreoCfg, SafetyCfg
from reachy_music.moves import ANTENNA_MOVES, BODY_MOVES, HEAD_MOVES
from reachy_music.types import MotionTarget, SyncState

ALL_STYLES = [Style(h, a, b) for h, a, b in itertools.product(HEAD_MOVES, ANTENNA_MOVES, BODY_MOVES)]


def sync(phase: float, beat_index: int, bpb: int = 4, period: float = 0.5, conf: float = 1.0) -> SyncState:
    bar_pos = beat_index % bpb + 1
    return SyncState(phase=phase, beat_index=beat_index, bar_pos=bar_pos, beats_per_bar=bpb, period_s=period,
                     confidence=conf, since_beat_s=phase * period, is_downbeat=bar_pos == 1)


def limits(cfg: SafetyCfg) -> dict[str, float]:
    return {
        "x_mm": cfg.max_x_mm, "y_mm": cfg.max_y_mm, "z_mm": cfg.max_z_mm,
        "roll_deg": cfg.max_roll_deg, "pitch_deg": cfg.max_pitch_deg, "yaw_deg": cfg.max_yaw_deg,
        "antenna_right_rad": math.radians(cfg.max_antenna_deg), "antenna_left_rad": math.radians(cfg.max_antenna_deg),
        "body_yaw_rad": math.radians(cfg.max_body_yaw_deg),
    }


@pytest.mark.parametrize("bpb", [3, 4])
def test_every_style_stays_inside_the_safety_limits(bpb):
    """The limiter should be a safety net, not something the choreography leans on."""
    cfg, lim = ChoreoCfg(), limits(SafetyCfg())
    worst = {k: 0.0 for k in lim}
    for style in ALL_STYLES:
        for n in range(2 * bpb):
            for i in range(50):
                m = choreograph(sync(i / 50, n, bpb), 0.0, cfg, style)
                for k in lim:
                    worst[k] = max(worst[k], abs(getattr(m, k)))
    for k, v in worst.items():
        assert v <= lim[k] + 1e-9, f"{k}: {v:.3f} > {lim[k]:.3f}"


@pytest.mark.parametrize("bpb", [3, 4])
def test_moves_are_continuous_across_beats_and_bars(bpb):
    """Without the (intentionally impulsive) accents, no move jumps at a beat or bar boundary."""
    cfg = ChoreoCfg(accent_pitch_deg=0.0, accent_antenna_deg=0.0)
    for style in ALL_STYLES:
        for n in range(2 * bpb + 1):
            before = choreograph(sync(1.0 - 1e-6, n, bpb), 0.0, cfg, style)
            after = choreograph(sync(0.0, n + 1, bpb), 0.0, cfg, style)
            for f in fields(MotionTarget):
                assert getattr(before, f.name) == pytest.approx(getattr(after, f.name), abs=1e-3), (style, n, f.name)


def tempo_schedule(segments, rate_hz=50.0, bpb_list=None):
    """Yield (t, SyncState) for consecutive (seconds, bpm[, bpb]) segments with a continuous beat count."""
    t, beats = 0.0, 0.0
    for seg in segments:
        seconds, bpm = seg[0], seg[1]
        bpb = seg[2] if len(seg) > 2 else 4
        period = 60.0 / bpm
        for _ in range(int(seconds * rate_hz)):
            n = int(beats)
            yield t, sync(beats - n, n, bpb, period)
            t += 1.0 / rate_hz
            beats += 1.0 / rate_hz / period


def run(cfg, segments):
    ch = Choreographer(cfg)
    styles, switch_states, targets = [], [], []
    for t, st in tempo_schedule(segments):
        before = ch.changes
        targets.append(ch.step(st, t))
        if ch.changes != before:
            styles.append(ch.style)
            switch_states.append((t, st))
    return ch, styles, switch_states, targets


def test_new_style_when_the_tempo_changes_on_a_downbeat():
    ch, styles, switches, _ = run(ChoreoCfg(seed=1), [(10.0, 96), (10.0, 128)])
    assert len(styles) == 2  # 最初のロックと、曲が変わったとき
    t_switch, st = switches[1]
    assert t_switch >= 10.0 + ChoreoCfg().switch_hold_s
    assert st.bar_pos == 1 and st.phase < 0.05
    assert styles[0].head != styles[1].head and styles[0].antenna != styles[1].antenna


def test_small_tempo_wobble_does_not_switch():
    _, styles, _, _ = run(ChoreoCfg(seed=1), [(5.0, 120), (5.0, 124), (5.0, 117), (5.0, 121)])
    assert len(styles) == 1


def test_meter_change_switches():
    _, styles, switches, _ = run(ChoreoCfg(seed=2), [(8.0, 108, 4), (8.0, 108, 3)])
    assert len(styles) == 2
    assert switches[1][1].beats_per_bar == 3


def test_fixed_mode_never_switches():
    cfg = ChoreoCfg(style_mode="fixed", head_move="circle", antenna_move="wave", body_move="still")
    ch, styles, _, _ = run(cfg, [(5.0, 90), (5.0, 140), (5.0, 100, 3)])
    assert styles == [] and ch.style == Style("circle", "wave", "still")


def test_fast_songs_avoid_fine_grained_moves():
    ch = Choreographer(ChoreoCfg(seed=0))
    for _ in range(200):
        style = ch._pick(150.0)
        assert HEAD_MOVES[style.head].max_bpm >= 150 and ANTENNA_MOVES[style.antenna].max_bpm >= 150
        ch.style = style


def test_same_seed_same_choreography():
    segs = [(6.0, 96), (6.0, 128), (6.0, 108, 3), (6.0, 150)]
    a = run(ChoreoCfg(seed=5), segs)[1]
    b = run(ChoreoCfg(seed=5), segs)[1]
    assert a == b and len(a) == 4


def test_crossfade_has_no_jump():
    """At 50 Hz, consecutive targets around a style switch move by less than the safety rate limits."""
    cfg = ChoreoCfg(seed=3, accent_pitch_deg=0.0, accent_antenna_deg=0.0)
    _, _, switches, targets = run(cfg, [(8.0, 100), (8.0, 140)])
    i = int(switches[1][0] * 50)
    safety, dt = SafetyCfg(), 1 / 50
    for a, b in zip(targets[i - 5:i + 30], targets[i - 4:i + 31]):
        for name in ("roll_deg", "pitch_deg", "yaw_deg"):
            assert abs(getattr(b, name) - getattr(a, name)) <= safety.max_rate_deg_s * dt
        assert abs(b.z_mm - a.z_mm) <= safety.max_rate_mm_s * dt


def test_unknown_move_name_is_rejected():
    with pytest.raises(ValueError):
        Choreographer(replace(ChoreoCfg(), head_move="moonwalk"))


def test_duple_meter_confusion_does_not_switch():
    """beat_this sometimes reports 2/4 before settling on 4/4: that is not a new song."""
    _, styles, _, _ = run(ChoreoCfg(seed=4), [(5.0, 96, 2), (8.0, 96, 4)])
    assert len(styles) == 1


def test_one_switch_for_a_gradual_tempo_transition():
    """While the estimate glides from 96 to 128 BPM, wait until it settles, then switch once."""
    ramp = [(0.25, 96 + (128 - 96) * k / 20) for k in range(1, 21)]
    _, styles, switches, _ = run(ChoreoCfg(seed=6), [(8.0, 96), *ramp, (8.0, 128)])
    assert len(styles) == 2
    assert switches[1][1].bpm == pytest.approx(128, abs=0.5)


def test_brief_meter_blip_between_songs_does_not_switch():
    """On the real robot the meter estimate flickered to 3/4 for ~1 s in the gap between two 4/4 songs."""
    _, styles, _, _ = run(ChoreoCfg(seed=7), [(8.0, 96, 4), (1.2, 96, 3), (8.0, 96, 4)])
    assert len(styles) == 1
