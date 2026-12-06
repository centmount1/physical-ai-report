"""Phase tracker (a simple phase-locked loop) that turns sparse beat estimates into a 50 Hz beat clock.

推定は約 0.5 秒ごとにしか届かず、遅れもある。そこで制御側で連続した位相を自分で進め、
推定が届くたびに位相を少しずつ引き込み（kp）、周期を平滑化（alpha）する。
時刻はすべて引数で受け取るので、テストでは決定的に動かせる。
"""

from __future__ import annotations

import math
from dataclasses import replace

from reachy_music.config import SyncCfg
from reachy_music.types import BeatEstimate, SyncState


def wrap_half(x: float) -> float:
    """Wrap a phase difference into [-0.5, 0.5)."""
    return (x + 0.5) % 1.0 - 0.5


def _advance_bar(bar_pos: int, beats_per_bar: int, n: int) -> int:
    if bar_pos <= 0 or beats_per_bar <= 0:
        return 0
    return (bar_pos - 1 + n) % beats_per_bar + 1


class PhaseTracker:
    def __init__(self, cfg: SyncCfg, initial_period_s: float = 0.5) -> None:
        self.cfg = cfg
        self.phase = 0.0
        self.period = initial_period_s
        self.beat_index = 0
        self.bar_pos = 0
        self.beats_per_bar = 0
        self.locked = False
        self.energy = 1.0
        self._est_confidence = 0.0
        self._last_est_t: float | None = None
        self._last_now: float | None = None
        self._bar_mismatch = 0
        self.last_phase_error = 0.0

    # ------------------------------------------------------------------ estimates
    def update(self, est: BeatEstimate, now: float) -> None:
        """Fold a new beat estimate into the beat clock. `now` is the current monotonic time."""
        self._advance_to(now)
        self.energy = est.energy
        if est.confidence < self.cfg.min_confidence or est.period_s <= 0:
            return
        self._est_confidence = est.confidence
        self._last_est_t = now
        phi_meas = ((now - est.t_beat_ref) / est.period_s) % 1.0

        if not self.locked:
            # 初回は推定にそのまま合わせる
            self.phase = phi_meas
            self.period = est.period_s
            self.locked = True
            self.last_phase_error = 0.0
            self.beats_per_bar = est.beats_per_bar
            self.bar_pos = self._measured_bar_pos(est, now)
            return

        err = wrap_half(phi_meas - self.phase)
        self.last_phase_error = err
        step = max(-self.cfg.max_phase_step, min(self.cfg.max_phase_step, self.cfg.kp_phase * err))
        self._shift_phase(step)
        self.period += self.cfg.alpha_period * (est.period_s - self.period)
        self._align_bar(est, now)

    def _measured_bar_pos(self, est: BeatEstimate, now: float) -> int:
        """Bar position of the beat our clock is currently in, according to the estimate."""
        if est.bar_pos_ref <= 0 or est.beats_per_bar <= 0:
            return 0
        t_current_beat = now - self.phase * self.period
        k = round((t_current_beat - est.t_beat_ref) / est.period_s)
        return _advance_bar(est.bar_pos_ref, est.beats_per_bar, k)

    def _align_bar(self, est: BeatEstimate, now: float) -> None:
        measured = self._measured_bar_pos(est, now)
        if measured == 0:
            return
        if est.beats_per_bar != self.beats_per_bar or measured != self.bar_pos:
            self._bar_mismatch += 1
            if self._bar_mismatch >= self.cfg.bar_switch_count or self.bar_pos == 0:
                self.beats_per_bar = est.beats_per_bar
                self.bar_pos = measured
                self._bar_mismatch = 0
        else:
            self._bar_mismatch = 0

    # ------------------------------------------------------------------ clock
    def _shift_phase(self, delta: float) -> None:
        self.phase += delta
        while self.phase >= 1.0:
            self.phase -= 1.0
            self._on_beat(+1)
        while self.phase < 0.0:
            self.phase += 1.0
            self._on_beat(-1)

    def _on_beat(self, n: int) -> None:
        self.beat_index += n
        self.bar_pos = _advance_bar(self.bar_pos, self.beats_per_bar, n)

    def _advance_to(self, now: float) -> None:
        if self._last_now is None:
            self._last_now = now
            return
        dt = max(0.0, now - self._last_now)
        self._last_now = now
        if self.period > 0:
            self._shift_phase(dt / self.period)

    def confidence(self, now: float) -> float:
        """Estimate confidence, faded out when estimates stop arriving."""
        if self._last_est_t is None:
            return 0.0
        stale = now - self._last_est_t - self.cfg.hold_s
        if stale <= 0:
            return self._est_confidence
        if self.cfg.fade_s <= 0:
            return 0.0
        return self._est_confidence * max(0.0, 1.0 - stale / self.cfg.fade_s)

    def step(self, now: float) -> SyncState:
        """Advance the clock to `now` and return the current state."""
        self._advance_to(now)
        return SyncState(
            phase=self.phase,
            beat_index=self.beat_index,
            bar_pos=self.bar_pos,
            beats_per_bar=self.beats_per_bar,
            period_s=self.period,
            confidence=self.confidence(now),
            since_beat_s=self.phase * self.period,
            is_downbeat=self.bar_pos == 1,
            energy=self.energy,
        )


def lookahead(state: SyncState, lead_s: float) -> SyncState:
    """Return the state `lead_s` seconds in the future, assuming the current tempo holds."""
    if lead_s <= 0 or state.period_s <= 0:
        return state
    p = state.phase + lead_s / state.period_s
    n = math.floor(p)
    phase = p - n
    bar_pos = _advance_bar(state.bar_pos, state.beats_per_bar, n)
    return replace(
        state,
        phase=phase,
        beat_index=state.beat_index + n,
        bar_pos=bar_pos,
        since_beat_s=phase * state.period_s,
        is_downbeat=bar_pos == 1,
    )
