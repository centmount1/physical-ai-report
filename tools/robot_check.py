"""実機（またはシミュレーター）の動作確認と、指令→実測の遅れの計測。

    uv run python tools/robot_check.py --robot real            # 起床 → 正面で静止 → 首振り（遅れ計測）→ 就寝
    uv run python tools/robot_check.py --robot real --poses    # 各軸を1つずつ動かして向き（符号）を確認する
    uv run python tools/robot_check.py --robot real --poses pitch,antenna --hold 3 --pause 2 --no-sweep
    uv run python tools/robot_check.py --robot sim             # scripts/sim.sh で起動したシミュレーター

首振りは yaw = A·sin(2πft) を 50Hz で送り、デーモンから返ってくる頭の姿勢と相互相関をとって遅れを求める。
返り値は「Wi-Fi の往路 + モーター + 復路」の往復なので、sync.lead_s の上限の目安になる。
結果は logs/robot_check_<日時>/ に CSV と JSON で保存する（ホスト名・IP は保存しない）。
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import sys
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reachy_music.choreography import SafetyLimiter  # noqa: E402
from reachy_music.config import load_config  # noqa: E402
from reachy_music.recorder import pose_to_zrpy  # noqa: E402
from reachy_music.robot_bridge import ReachyBridge  # noqa: E402
from reachy_music.types import NEUTRAL, MotionTarget  # noqa: E402

log = logging.getLogger("robot_check")
RATE_HZ = 50.0


def hold(bridge: ReachyBridge, target: MotionTarget, seconds: float) -> None:
    dt = 1.0 / RATE_HZ
    t0 = time.monotonic()
    k = 0
    while time.monotonic() - t0 < seconds:
        bridge.send(target)
        k += 1
        time.sleep(max(0.0, t0 + k * dt - time.monotonic()))


JOINT_NAMES = ["body_rotation"] + [f"stewart_{i}" for i in range(1, 7)]


def sweep(bridge: ReachyBridge, limiter: SafetyLimiter, amp_deg: float, freq_hz: float, seconds: float) -> np.ndarray:
    """Send a yaw sine (1 s fade in/out); rows are (t, cmd_yaw, meas_yaw, 7 measured head joints [deg])."""
    dt = 1.0 / RATE_HZ
    rows = []
    limiter.reset(NEUTRAL)
    t0 = time.monotonic()
    k = 0
    while (t := time.monotonic() - t0) < seconds:
        env = min(1.0, t / 1.0, max(0.0, (seconds - t) / 1.0))
        cmd = replace(NEUTRAL, yaw_deg=amp_deg * env * math.sin(2.0 * math.pi * freq_hz * t))
        cmd = limiter.apply(cmd, dt)
        bridge.send(cmd)
        pose = bridge.read_head_pose()
        meas_yaw = pose_to_zrpy(pose)[3] if pose is not None else float("nan")
        rows.append((t, cmd.yaw_deg, meas_yaw, *np.degrees(bridge.read_joints())))
        k += 1
        time.sleep(max(0.0, t0 + k * dt - time.monotonic()))
    return np.asarray(rows)


def estimate_lag(rows: np.ndarray, skip_s: float = 1.0, max_lag_s: float = 0.5) -> tuple[float, float]:
    """Lag [s] maximising the correlation of measured vs commanded yaw, and the amplitude ratio."""
    t, cmd, meas = rows[:, 0], rows[:, 1], rows[:, 2]
    ok = np.isfinite(meas)
    t, cmd, meas = t[ok], cmd[ok], meas[ok]
    grid = np.arange(t[0] + skip_s, t[-1] - skip_s - max_lag_s, 0.002)
    m = np.interp(grid, t, meas)
    m = m - m.mean()
    best_lag, best_corr = 0.0, -np.inf
    for lag in np.arange(0.0, max_lag_s, 0.002):
        c = np.interp(grid - lag, t, cmd)
        c = c - c.mean()
        corr = float(np.dot(m, c) / (np.linalg.norm(m) * np.linalg.norm(c) + 1e-12))
        if corr > best_corr:
            best_lag, best_corr = float(lag), corr
    c = np.interp(grid - best_lag, t, cmd)
    gain = float(np.std(m) / (np.std(c) + 1e-12))
    return best_lag, gain


def lag_gain(t: np.ndarray, cmd: np.ndarray, meas: np.ndarray) -> tuple[float, float]:
    return estimate_lag(np.column_stack([t, cmd, meas]))


def analyze_joints(rows: np.ndarray) -> dict:
    """Bypass the daemon's on-line FK: compare measured joints with IK(command), and re-run FK to convergence."""
    from reachy_mini.kinematics import AnalyticalKinematics
    from reachy_mini.utils import create_head_pose

    t, cmd_yaw, joints = rows[:, 0], rows[:, 1], rows[:, 3:10]
    kin = AnalyticalKinematics(automatic_body_yaw=False)
    cmd_joints = np.degrees([kin.ik(create_head_pose(yaw=y, degrees=True), body_yaw=0.0) for y in cmd_yaw])
    per_joint = [lag_gain(t, cmd_joints[:, i], joints[:, i]) for i in range(1, 7)]
    fk_yaw = np.array([pose_to_zrpy(kin.fk(np.radians(j), no_iterations=20))[3] for j in joints])
    fk_lag, fk_gain = lag_gain(t, cmd_yaw, fk_yaw)
    return {
        "joint_lag_s": float(np.median([lg for lg, _ in per_joint])),
        "joint_gain": float(np.median([g for _, g in per_joint])),
        "fk20_yaw_lag_s": fk_lag,
        "fk20_yaw_gain": fk_gain,
    }


POSES = {
    "pitch": ("うなずき pitch +15°", dict(pitch_deg=15.0)),
    "roll": ("首かしげ roll +10°", dict(roll_deg=10.0)),
    "yaw": ("首振り yaw +25°", dict(yaw_deg=25.0)),
    "z": ("頭の上下 z +10 mm", dict(z_mm=10.0)),
    "antenna": ("アンテナ 右 +40° / 左 -40°（振付と同じ左右対称）",
                dict(antenna_right_rad=math.radians(40), antenna_left_rad=-math.radians(40))),
    "body": ("体の回転 body_yaw +20°", dict(body_yaw_rad=math.radians(20))),
}


def pose_demo(bridge: ReachyBridge, names: list[str], hold_s: float, pause_s: float) -> None:
    """Move one axis at a time (positive direction, then back) so a person can check each sign by eye."""
    for i, name in enumerate(names, 1):
        label, kwargs = POSES[name]
        print(f"  [{i}/{len(names)}] {label}", flush=True)
        bridge.goto(replace(NEUTRAL, **kwargs), 1.0)
        time.sleep(hold_s)
        bridge.goto(NEUTRAL, 1.0)
        time.sleep(pause_s)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", choices=["sim", "real"], default="real")
    ap.add_argument("--host", help="実機のホスト名または IP（既定は config の robot.host）")
    ap.add_argument("--amp", type=float, default=10.0, help="首振りの振幅 [deg]")
    ap.add_argument("--freqs", default="1.0,2.0", help="首振りの周波数 [Hz]（カンマ区切り）")
    ap.add_argument("--seconds", type=float, default=6.0, help="1つの周波数あたりの時間 [s]")
    ap.add_argument("--no-sweep", action="store_true", help="首振り（遅れ計測）をしない")
    ap.add_argument("--poses", nargs="?", const=",".join(POSES), default=None, metavar="AXES",
                    help=f"各軸を1つずつ動かして向きを確認する（カンマ区切りで選択: {','.join(POSES)}）")
    ap.add_argument("--hold", type=float, default=1.5, help="--poses で各姿勢を保つ時間 [s]")
    ap.add_argument("--pause", type=float, default=1.0, help="--poses で次の軸までの間 [s]")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    cfg = load_config([ROOT / "config" / "default.yaml", ROOT / "config" / "local.yaml"])
    cfg.robot.mode = args.robot
    if args.host:
        cfg.robot.host = args.host
    out_dir = ROOT / cfg.log.dir / f"robot_check_{datetime.now():%Y%m%d_%H%M%S}"

    bridge = ReachyBridge(cfg.robot)
    summary: dict = {"robot": args.robot, "amp_deg": args.amp, "sweeps": []}
    try:
        bridge.connect()
        print("起き上がって正面を向きます", flush=True)
        bridge.start()
        hold(bridge, NEUTRAL, 2.0)
        pose = bridge.read_head_pose()
        if pose is not None:
            z, r, p, y = pose_to_zrpy(pose)
            print(f"正面の実測: z={z:.1f}mm roll={r:.1f}° pitch={p:.1f}° yaw={y:.1f}°", flush=True)
            summary["neutral_meas"] = {"z_mm": z, "roll_deg": r, "pitch_deg": p, "yaw_deg": y}
        if args.poses:
            names = [n.strip() for n in args.poses.split(",") if n.strip()]
            unknown = [n for n in names if n not in POSES]
            if unknown:
                raise SystemExit(f"unknown axis: {unknown}（{','.join(POSES)} から選ぶ）")
            print("各軸を1つずつ動かします", flush=True)
            hold(bridge, NEUTRAL, args.pause)
            pose_demo(bridge, names, args.hold, args.pause)
        if not args.no_sweep:
            out_dir.mkdir(parents=True, exist_ok=True)
            limiter = SafetyLimiter(cfg.safety)
            for f in (float(x) for x in args.freqs.split(",")):
                print(f"首振り ±{args.amp:.0f}° / {f:.1f}Hz を {args.seconds:.0f} 秒", flush=True)
                rows = sweep(bridge, limiter, args.amp, f, args.seconds)
                lag, gain = estimate_lag(rows)
                hz = (len(rows) - 1) / (rows[-1, 0] - rows[0, 0])
                print(f"  → 遅れ {lag * 1000:.0f} ms、振幅比 {gain:.2f}、送信 {hz:.1f} Hz（デーモンの頭姿勢）", flush=True)
                joint = analyze_joints(rows)
                print(f"  → 関節角: 遅れ {joint['joint_lag_s'] * 1000:.0f} ms、振幅比 {joint['joint_gain']:.2f} ／ "
                      f"FK 再計算の yaw: 遅れ {joint['fk20_yaw_lag_s'] * 1000:.0f} ms、振幅比 {joint['fk20_yaw_gain']:.2f}",
                      flush=True)
                summary["sweeps"].append({"freq_hz": f, "lag_s": lag, "gain": gain, "send_hz": hz, **joint})
                with (out_dir / f"sweep_{f:.1f}hz.csv").open("w", newline="") as fh:
                    w = csv.writer(fh)
                    w.writerow(["t", "cmd_yaw_deg", "meas_yaw_deg", *(f"meas_{n}_deg" for n in JOINT_NAMES)])
                    w.writerows(rows.tolist())
                hold(bridge, NEUTRAL, 0.5)
    except KeyboardInterrupt:
        print("中断しました", flush=True)
    finally:
        print("寝る姿勢に戻ります", flush=True)
        bridge.stop()
        bridge.close()
    if summary["sweeps"]:
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
        print(f"保存: {out_dir.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
