"""CSV logging of the beat clock, motion commands, measured head pose and tracker estimates.

レポートのグラフ（BPM の推移、位相誤差、指令 vs 実測）を作るための記録。
ロボットの IP などのネットワーク情報は書き出さない。
"""

from __future__ import annotations

import csv
import dataclasses
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np

from reachy_music.config import Config
from reachy_music.types import BeatEstimate, MotionTarget, SyncState

MOTION_FIELDS = [
    "t",
    "bpm",
    "phase",
    "beat_index",
    "bar_pos",
    "beats_per_bar",
    "confidence",
    "phase_error",
    "cmd_z_mm",
    "cmd_roll_deg",
    "cmd_pitch_deg",
    "cmd_yaw_deg",
    "cmd_antenna_r_rad",
    "cmd_antenna_l_rad",
    "cmd_body_yaw_rad",
    "meas_z_mm",
    "meas_roll_deg",
    "meas_pitch_deg",
    "meas_yaw_deg",
    "style",
]
ESTIMATE_FIELDS = ["t", "bpm", "t_beat_ref", "bar_pos_ref", "beats_per_bar", "confidence", "energy", "infer_ms"]


def pose_to_zrpy(pose: np.ndarray) -> tuple[float, float, float, float]:
    """4x4 head pose -> (z [mm], roll, pitch, yaw [deg]) using the ZYX (yaw-pitch-roll) convention."""
    r = pose[:3, :3]
    yaw = math.degrees(math.atan2(r[1, 0], r[0, 0]))
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, -r[2, 0]))))
    roll = math.degrees(math.atan2(r[2, 1], r[2, 2]))
    return float(pose[2, 3]) * 1000.0, roll, pitch, yaw


def _sanitized_config(cfg: Config) -> dict:
    data = dataclasses.asdict(cfg)
    data["robot"].pop("host", None)  # ネットワーク情報は残さない
    data["audio"]["file"]["path"] = Path(cfg.audio.file.path).name if cfg.audio.file.path else ""
    return data


class Recorder:
    def __init__(self, cfg: Config, run_name: str | None = None) -> None:
        name = run_name or datetime.now().strftime("%Y%m%d_%H%M%S")
        self.dir = Path(cfg.log.dir) / name
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "config.json").write_text(json.dumps(_sanitized_config(cfg), indent=2, ensure_ascii=False))
        self._t0: float | None = None
        self._motion_fh = (self.dir / "motion.csv").open("w", newline="")
        self._est_fh = (self.dir / "estimates.csv").open("w", newline="")
        self._motion = csv.writer(self._motion_fh)
        self._est = csv.writer(self._est_fh)
        self._motion.writerow(MOTION_FIELDS)
        self._est.writerow(ESTIMATE_FIELDS)

    def set_origin(self, t0: float) -> None:
        self._t0 = t0

    def _rel(self, t: float) -> float:
        return t - (self._t0 or 0.0)

    def relative(self, t: float) -> float:
        """A monotonic time as seconds from the start of the control loop (the `t` of the CSV logs)."""
        return self._rel(t)

    def motion(self, now: float, state: SyncState, target: MotionTarget, phase_error: float, meas: np.ndarray | None,
               style: str = "") -> None:
        mz = mr = mp = my = ""
        if meas is not None:
            mz, mr, mp, my = (f"{v:.3f}" for v in pose_to_zrpy(meas))
        self._motion.writerow(
            [
                f"{self._rel(now):.4f}",
                f"{state.bpm:.2f}",
                f"{state.phase:.4f}",
                state.beat_index,
                state.bar_pos,
                state.beats_per_bar,
                f"{state.confidence:.3f}",
                f"{phase_error:.4f}",
                f"{target.z_mm:.3f}",
                f"{target.roll_deg:.3f}",
                f"{target.pitch_deg:.3f}",
                f"{target.yaw_deg:.3f}",
                f"{target.antenna_right_rad:.4f}",
                f"{target.antenna_left_rad:.4f}",
                f"{target.body_yaw_rad:.4f}",
                mz,
                mr,
                mp,
                my,
                style,
            ]
        )

    def estimate(self, est: BeatEstimate) -> None:
        self._est.writerow(
            [
                f"{self._rel(est.t_wall):.4f}",
                f"{est.bpm:.2f}",
                f"{self._rel(est.t_beat_ref):.4f}",
                est.bar_pos_ref,
                est.beats_per_bar,
                f"{est.confidence:.3f}",
                f"{est.energy:.3f}",
                f"{est.infer_ms:.1f}",
            ]
        )

    def write_json(self, name: str, data: dict) -> None:
        (self.dir / name).write_text(json.dumps(data, indent=2, ensure_ascii=False))

    def close(self) -> None:
        self._motion_fh.close()
        self._est_fh.close()
