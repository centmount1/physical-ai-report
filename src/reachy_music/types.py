"""Plain data types shared between the audio, tracking, sync and motion stages."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BeatEstimate:
    """One beat-grid estimate produced by the tracker from an audio window.

    Times are `time.monotonic()` seconds so they can be compared with the control loop clock.
    """

    t_wall: float  # when the estimate was produced
    period_s: float  # beat period (60 / BPM)
    t_beat_ref: float  # time of the most recent reliable beat
    bar_pos_ref: int  # bar position of that beat, 1..beats_per_bar (0 = unknown)
    beats_per_bar: int  # 0 = unknown
    confidence: float  # 0..1
    energy: float = 1.0  # 0..1 loudness of the window
    infer_ms: float = 0.0  # model inference time, for logging

    @property
    def bpm(self) -> float:
        return 60.0 / self.period_s


@dataclass(frozen=True)
class SyncState:
    """Output of the phase tracker at one control tick."""

    phase: float  # 0..1 within the current beat (0 = on the beat)
    beat_index: int  # beats counted since start
    bar_pos: int  # 1..beats_per_bar (0 = unknown)
    beats_per_bar: int  # 0 = unknown
    period_s: float
    confidence: float  # 0..1
    since_beat_s: float  # time since the last beat
    is_downbeat: bool  # whether the last beat was a downbeat
    energy: float = 1.0

    @property
    def bpm(self) -> float:
        return 60.0 / self.period_s


@dataclass(frozen=True)
class MotionTarget:
    """Head pose (translation in mm, rotation in degrees), antennas and body yaw (radians)."""

    x_mm: float = 0.0
    y_mm: float = 0.0
    z_mm: float = 0.0
    roll_deg: float = 0.0
    pitch_deg: float = 0.0
    yaw_deg: float = 0.0
    antenna_right_rad: float = 0.0
    antenna_left_rad: float = 0.0
    body_yaw_rad: float = 0.0


NEUTRAL = MotionTarget()
