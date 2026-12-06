"""Motion generation: layered choreography driven by the beat clock, plus a safety limiter.

レイヤ合成:
  ① 周期   : 2拍で1往復する首振り・拍ごとのうなずきと上下・小節で1往復する体の回転
  ② アクセント: 拍ごとに減衰インパルスでアンテナを跳ね上げ、うなずきを強める（ダウンビートは倍率を掛ける）
  ③ エネルギー: 音量で全体の振幅を変える（任意）
信頼度が低いときは振幅を下げ、小さな「呼吸」の動きに切り替える。
"""

from __future__ import annotations

import math
from dataclasses import fields

from reachy_music.config import ChoreoCfg, SafetyCfg
from reachy_music.types import MotionTarget, SyncState


def smoothstep(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * (3.0 - 2.0 * x)


def accent_impulse(state: SyncState, cfg: ChoreoCfg) -> float:
    """Decaying impulse after each beat, doubled (by default) on downbeats."""
    gain = cfg.downbeat_gain if state.is_downbeat else 1.0
    return gain * math.exp(-state.since_beat_s / cfg.accent_decay_s)


def choreograph(state: SyncState, t: float, cfg: ChoreoCfg) -> MotionTarget:
    """Pure function: beat clock state (+ wall time for the idle motion) -> motion target."""
    beats_per_bar = state.beats_per_bar if state.beats_per_bar > 0 else 4
    beat_in_bar = (state.bar_pos - 1) if state.bar_pos > 0 else state.beat_index % beats_per_bar
    two_pi_phase = 2.0 * math.pi * state.phase

    # ① 周期レイヤ
    # 首振りは拍の瞬間に左右の端に来る（偶数拍で右、奇数拍で左）
    sway = math.cos(math.pi * ((state.beat_index % 2) + state.phase))
    bob = math.cos(two_pi_phase)  # 拍の瞬間に 1
    bar_phase = (beat_in_bar + state.phase) / beats_per_bar
    yaw = cfg.sway_yaw_deg * sway
    roll = -cfg.sway_roll_deg * sway
    z = -0.5 * cfg.bob_z_mm * bob
    pitch = cfg.pitch_sign * 0.5 * cfg.nod_pitch_deg * bob
    body = math.radians(cfg.body_yaw_deg) * math.sin(2.0 * math.pi * bar_phase)
    antenna = math.radians(cfg.antenna_base_deg) * math.sin(two_pi_phase)

    # ② アクセントレイヤ
    imp = accent_impulse(state, cfg)
    pitch += cfg.pitch_sign * cfg.accent_pitch_deg * imp
    antenna_accent = math.radians(cfg.accent_antenna_deg) * imp

    # ③ エネルギーレイヤ（任意）
    scale = 1.0
    if cfg.use_energy:
        scale = cfg.energy_min_scale + (1.0 - cfg.energy_min_scale) * max(0.0, min(1.0, state.energy))

    # 信頼度で「踊り」と「待機の呼吸」を混ぜる
    amp = smoothstep(state.confidence) * scale
    breath = cfg.idle_breath_mm * math.sin(2.0 * math.pi * t / cfg.idle_period_s)
    idle = 1.0 - smoothstep(state.confidence)

    return MotionTarget(
        z_mm=amp * z + idle * breath,
        roll_deg=amp * roll,
        pitch_deg=amp * pitch,
        yaw_deg=amp * yaw,
        # 左右のアンテナは鏡像に動かし、アクセントでは両方とも外側に跳ね上げる
        antenna_right_rad=amp * (antenna + antenna_accent),
        antenna_left_rad=-amp * (antenna + antenna_accent),
        body_yaw_rad=amp * body,
    )


class SafetyLimiter:
    """Clamp every axis to its limit and rate-limit changes between ticks."""

    _ROT = ("roll_deg", "pitch_deg", "yaw_deg")
    _TRANS = ("x_mm", "y_mm", "z_mm")
    _ANT = ("antenna_right_rad", "antenna_left_rad")

    def __init__(self, cfg: SafetyCfg) -> None:
        self.cfg = cfg
        self._prev: MotionTarget | None = None
        self._limits = {
            "x_mm": cfg.max_x_mm,
            "y_mm": cfg.max_y_mm,
            "z_mm": cfg.max_z_mm,
            "roll_deg": cfg.max_roll_deg,
            "pitch_deg": cfg.max_pitch_deg,
            "yaw_deg": cfg.max_yaw_deg,
            "antenna_right_rad": math.radians(cfg.max_antenna_deg),
            "antenna_left_rad": math.radians(cfg.max_antenna_deg),
            "body_yaw_rad": math.radians(cfg.max_body_yaw_deg),
        }

    def reset(self, current: MotionTarget | None = None) -> None:
        self._prev = current

    def _max_delta(self, name: str, dt: float) -> float:
        if name in self._TRANS:
            return self.cfg.max_rate_mm_s * dt
        if name in self._ANT:
            return math.radians(self.cfg.max_antenna_rate_deg_s) * dt
        if name == "body_yaw_rad":
            return math.radians(self.cfg.max_rate_deg_s) * dt
        return self.cfg.max_rate_deg_s * dt

    def apply(self, target: MotionTarget, dt: float) -> MotionTarget:
        values = {}
        for f in fields(MotionTarget):
            v = getattr(target, f.name)
            lim = self._limits[f.name]
            v = max(-lim, min(lim, v))
            if self._prev is not None and dt > 0:
                prev = getattr(self._prev, f.name)
                d = self._max_delta(f.name, dt)
                v = max(prev - d, min(prev + d, v))
            values[f.name] = v
        out = MotionTarget(**values)
        self._prev = out
        return out
