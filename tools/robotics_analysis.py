"""ロボット工学の観点（座標系・運動学・動力学）から、振付とロボットの応答を調べる。ロボット不要。

    uv run python tools/robotics_analysis.py
    uv run python tools/robotics_analysis.py --logs logs/<実機のダンス> ... --sweeps logs/robot_check_<日時>

1. 座標系: SDK の頭の姿勢（4x4 の同次変換行列）の軸の向き、回転の順序、体の回転との関係を数値で確かめる。
2. 運動学: スチュワート機構（モーター6個で頭の6自由度を動かす）の逆運動学 IK のヤコビアンと条件数、
   順運動学 FK（ニュートン法）の収束、全スタイルの振付で必要になるモーターの角度・角速度。
3. 動力学: SDK 付属の MuJoCo モデル（質量・慣性つき）で振付を再生し、モーターのトルク（重力を支える分と、
   テンポを上げたときの慣性の分）と周波数応答を求める。
   実機のログ（指令と実測）があれば、周波数ごとの振幅比と遅れを測り、「むだ時間 + 一次遅れ」のモデルを当てはめる。

結果は --out-dir（既定 logs/analysis）に robotics_summary.json と図（PNG）で保存する。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import fields, replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import _figstyle as fs  # noqa: E402
from reachy_music.choreography import SafetyLimiter, Style, choreograph  # noqa: E402
from reachy_music.config import ChoreoCfg, SafetyCfg  # noqa: E402
from reachy_music.moves import BODY_MOVES, HEAD_MOVES  # noqa: E402
from reachy_music.recorder import pose_to_zrpy  # noqa: E402
from reachy_music.types import MotionTarget, SyncState  # noqa: E402

RATE_HZ = 50.0  # 制御周期（本番と同じ）
PHYS_DT = 0.002  # MuJoCo の刻み（SDK のシミュレーターと同じ 500 Hz）
POSE_AXES = ("x", "y", "z", "roll", "pitch", "yaw")
FAST_BPM = 150.0  # 調べる最速のテンポ（デモの最速の曲）
DEFAULT_SERVO_TAU_S = 0.07  # 実機ログがないときのサーボの一次遅れ（実機で同定した値）


# ============================================================================ 共通
def beat_clock(bpm: float, bars: float, bpb: int = 4):
    """一定テンポの拍の時計を 50 Hz で返す: (t, SyncState)。"""
    period = 60.0 / bpm
    for i in range(int(bars * bpb * period * RATE_HZ)):
        t = i / RATE_HZ
        beats = t / period
        k = int(beats)
        ph = beats - k
        bar_pos = k % bpb + 1
        yield t, SyncState(phase=ph, beat_index=k, bar_pos=bar_pos, beats_per_bar=bpb, period_s=period,
                           confidence=1.0, since_beat_s=ph * period, is_downbeat=bar_pos == 1)


def dance(style: Style, bpm: float, bars: float, cfg: ChoreoCfg) -> list[MotionTarget]:
    """本番と同じく、振付 → 安全リミッタ（範囲と速度の制限）を通した指令の列。"""
    limiter = SafetyLimiter(SafetyCfg())
    return [limiter.apply(choreograph(st, t, cfg, style), 1.0 / RATE_HZ) for t, st in beat_clock(bpm, bars)]


def lockin(t: np.ndarray, cmd: np.ndarray, meas: np.ndarray, f: float) -> tuple[float, float]:
    """周波数 f の成分どうしの比: (振幅比, 遅れ [s])。遅れは -1/4 周期 〜 3/4 周期に収める。"""
    e = np.exp(-2j * np.pi * f * t)
    h = ((meas - meas.mean()) @ e) / ((cmd - cmd.mean()) @ e)
    lag = -np.angle(h) / (2 * np.pi * f)
    period = 1.0 / f
    lag = (lag + 0.25 * period) % period - 0.25 * period
    return float(abs(h)), float(lag)


def first_order_delay(f: np.ndarray, delay_s: float, tau_s: float) -> np.ndarray:
    """G(jω) = e^{-jωL} / (1 + jωT)"""
    w = 2 * np.pi * f
    return np.exp(-1j * w * delay_s) / (1 + 1j * w * tau_s)


# ============================================================================ 運動学（SDK）
class Kin:
    """SDK のスチュワート機構の運動学。IK は解析解、FK はニュートン法（どちらも Rust 実装）。"""

    def __init__(self) -> None:
        from reachy_mini.kinematics import AnalyticalKinematics
        from reachy_mini.utils import create_head_pose

        self._new = lambda: AnalyticalKinematics(automatic_body_yaw=False)
        self.kin = self._new()
        self._create = create_head_pose

    def T(self, p) -> np.ndarray:
        """p = (x, y, z [mm], roll, pitch, yaw [deg]) → 4x4 の同次変換行列（世界座標）。"""
        x, y, z, r, pi, ya = p
        return self._create(x=x, y=y, z=z, roll=r, pitch=pi, yaw=ya, mm=True, degrees=True)

    def ik(self, p, body_deg: float = 0.0) -> np.ndarray:
        """→ 7 関節 [rad]: 体の回転, スチュワート 1..6"""
        return np.asarray(self.kin.ik(self.T(p), body_yaw=math.radians(body_deg)))

    def stewart_deg(self, p, body_deg: float = 0.0) -> np.ndarray:
        return np.degrees(self.ik(p, body_deg)[1:])

    def jacobian(self, p, body_deg: float = 0.0, h: float = 0.25) -> np.ndarray:
        """∂θ/∂p（6x6）。列は x, y, z [deg/mm]・roll, pitch, yaw [deg/deg]。中心差分。"""
        p = np.asarray(p, dtype=float)
        J = np.zeros((6, 6))
        for i in range(6):
            e = np.zeros(6)
            e[i] = h
            J[:, i] = (self.stewart_deg(p + e, body_deg) - self.stewart_deg(p - e, body_deg)) / (2 * h)
        return J

    def fresh(self):
        return self._new()


def pose_vec(m: MotionTarget) -> tuple[np.ndarray, float]:
    return np.array([m.x_mm, m.y_mm, m.z_mm, m.roll_deg, m.pitch_deg, m.yaw_deg]), math.degrees(m.body_yaw_rad)


def check_frames(k: Kin) -> dict:
    """軸の向き・回転の順序・頭の姿勢が世界座標であることを確かめる。"""
    out: dict = {}
    T = k.T((0, 0, 0, 0, 10, 0))
    out["pitch_plus_nose_down"] = bool(T[2, 0] < 0)  # 鼻（x 軸）が下を向く
    T = k.T((0, 0, 0, 10, 0, 0))
    out["roll_plus_tilts_right"] = bool(T[2, 1] > 0)  # 左（y 軸）が上がる＝右に傾く
    T = k.T((0, 0, 0, 0, 0, 10))
    out["yaw_plus_looks_left"] = bool(T[1, 0] > 0)  # 鼻が +y（左）を向く
    # 回転の順序: R = Rz(yaw)·Ry(pitch)·Rx(roll)（固定軸 x→y→z）
    r, p, y = np.radians([7.0, -11.0, 23.0])
    Rx = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
    Ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
    Rz = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]])
    out["R_is_Rz_Ry_Rx_err"] = float(np.abs(Rz @ Ry @ Rx - k.T((0, 0, 0, 7, -11, 23))[:3, :3]).max())
    # 頭の姿勢は世界座標: 体を 10° 回し、頭も yaw 10° にすると、スチュワートの角度は正面と同じ
    neutral = k.stewart_deg(np.zeros(6))
    out["neutral_stewart_deg"] = neutral.round(2).tolist()
    out["head_yaw10_body10_vs_neutral_deg"] = float(np.abs(k.stewart_deg((0, 0, 0, 0, 0, 10), 10) - neutral).max())
    out["head_yaw0_body10_vs_neutral_deg"] = float(np.abs(k.stewart_deg(np.zeros(6), 10) - neutral).max())
    out["head_z_offset_m"] = float(k.kin.head_z_offset)
    return out


def check_kinematics(k: Kin) -> dict:
    out: dict = {}
    J = k.jacobian(np.zeros(6))
    s = np.linalg.svd(J, compute_uv=False)
    out["jacobian_neutral"] = J.round(4).tolist()
    out["singular_values"] = s.round(4).tolist()
    out["cond_neutral"] = float(s[0] / s[-1])
    corner = (0, 0, SafetyCfg().max_z_mm, SafetyCfg().max_roll_deg, SafetyCfg().max_pitch_deg, SafetyCfg().max_yaw_deg)
    out["cond_limit_corner"] = float(np.linalg.cond(k.jacobian(corner)))

    # FK（ニュートン法）の収束: 寝た姿勢から解き始めたとき、繰り返し回数ごとの誤差
    p_test = np.array([0.0, 0.0, 4.0, -5.0, 8.0, 12.0])
    q = k.ik(p_test)
    truth = np.array(pose_to_zrpy(k.T(p_test)))
    conv = {}
    for n in (1, 2, 3, 5, 10, 20):
        est = np.array(pose_to_zrpy(k.fresh().fk(q, no_iterations=n)))
        conv[n] = float(np.abs(est - truth).max())
    out["fk_cold_start_max_err"] = conv  # z [mm] と角度 [deg] の大きいほう
    return out


def scan_styles(k: Kin) -> dict:
    """首の技 × 体の技の全組み合わせを、使われうる最速のテンポで2小節再生し、モーターに必要な量を調べる。"""
    cfg = ChoreoCfg()
    neutral = k.stewart_deg(np.zeros(6))
    rows = []
    for h, hm in HEAD_MOVES.items():
        bpm = min(FAST_BPM, hm.max_bpm)
        for b in BODY_MOVES:
            targets = dance(Style(h, "mirror", b), bpm, 2.0, cfg)
            th = np.array([k.stewart_deg(*pose_vec(m)) for m in targets])
            vel = np.gradient(th, 1.0 / RATE_HZ, axis=0)
            conds = [np.linalg.cond(k.jacobian(*pose_vec(m))) for m in targets[::5]]
            # デーモンと同じ FK（前の周期の解から 3 回だけ繰り返す）で、実測の姿勢がどれだけずれるか
            fk = k.fresh()
            q0 = k.ik(*pose_vec(targets[0]))
            fk.fk(q0, no_iterations=20)
            fk_err = 0.0
            for m in targets[1:]:
                p, body = pose_vec(m)
                est = np.array(pose_to_zrpy(fk.fk(k.ik(p, body), no_iterations=3)))
                fk_err = max(fk_err, float(np.abs(est - np.array(pose_to_zrpy(k.T(p)))).max()))
            rows.append({
                "head": h, "body": b, "bpm": bpm,
                "max_motor_offset_deg": float(np.abs(th - neutral).max()),
                "max_motor_speed_deg_s": float(np.abs(vel).max()),
                "max_cond": float(max(conds)),
                "fk3_warm_max_err": fk_err,
            })
    worst = {key: max(rows, key=lambda r: r[key]) for key in
             ("max_motor_offset_deg", "max_motor_speed_deg_s", "max_cond", "fk3_warm_max_err")}
    return {"rows": rows, "worst": {k2: {"value": v[k2], "style": f"{v['head']}/{v['body']}", "bpm": v["bpm"]}
                                    for k2, v in worst.items()}}


# ============================================================================ 動力学（MuJoCo）
class MjHead:
    """SDK 付属の MuJoCo モデルを、デーモンを介さずに直接動かす（500 Hz で計算、50 Hz で指令）。"""

    def __init__(self, k: Kin) -> None:
        from importlib.resources import files

        import mujoco
        import reachy_mini

        self.mj, self.k = mujoco, k
        root = files(reachy_mini).joinpath("descriptions/reachy_mini/mjcf/")
        self.m = mujoco.MjModel.from_xml_path(str(root / "scenes" / "empty.xml"))
        self.m.opt.timestep = PHYS_DT
        names = [mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(self.m.nu)]
        self.names = names
        self.qadr = [self.m.jnt_qposadr[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in names]
        self.site = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, "head")
        head_body = self.m.site_bodyid[self.site]
        self.info = {
            "total_mass_kg": float(self.m.body_subtreemass[0]),
            "head_subtree_mass_kg": float(self.m.body_subtreemass[head_body]),
            "actuator_kp": float(self.m.actuator_gainprm[1, 0]),
            "actuator_forcerange": self.m.actuator_forcerange[1].tolist(),
            "actuators": names,
        }
        self.d = None

    def reset(self) -> None:
        from reachy_mini.reachy_mini import SLEEP_ANTENNAS_JOINT_POSITIONS, SLEEP_HEAD_JOINT_POSITIONS

        mj, m = self.mj, self.m
        self.d = d = mj.MjData(m)
        sleep = list(SLEEP_HEAD_JOINT_POSITIONS) + [SLEEP_ANTENNAS_JOINT_POSITIONS[1], SLEEP_ANTENNAS_JOINT_POSITIONS[0]]
        d.qpos[self.qadr] = sleep
        d.ctrl[:] = sleep
        mj.mj_forward(m, d)
        for _ in range(200):
            mj.mj_step(m, d)
        q0, qn = d.ctrl[:7].copy(), self.k.ik(np.zeros(6))
        n = int(1.5 * RATE_HZ)
        for i in range(n):  # 起床と同じく、ゆっくり正面へ
            w = (i + 1) / n
            self._step((1 - w) * q0 + w * qn, d.ctrl[7:].copy())
        for _ in range(int(1.0 * RATE_HZ)):
            self._step(qn, d.ctrl[7:].copy())

    def _step(self, head_q: np.ndarray, ant: np.ndarray) -> np.ndarray:
        d = self.d
        d.ctrl[:7] = head_q
        d.ctrl[7:9] = ant
        peak = np.zeros(7)
        for _ in range(round(1.0 / RATE_HZ / PHYS_DT)):
            self.mj.mj_step(self.m, d)
            peak = np.maximum(peak, np.abs(d.actuator_force[:7]))
        return peak

    def tick(self, m: MotionTarget) -> tuple[np.ndarray, np.ndarray]:
        """1 制御周期: 指令 → IK → 位置制御。戻り値は (頭の z, roll, pitch, yaw, 7 関節のトルクの最大 [N·m])。"""
        p, body = pose_vec(m)
        # デーモンと同じく、アンテナは符号を反転して渡す
        peak = self._step(self.k.ik(p, body), -np.array([m.antenna_right_rad, m.antenna_left_rad]))
        return np.array(self.head_zrpy()), peak

    def head_zrpy(self) -> tuple[float, float, float, float]:
        T = np.eye(4)
        T[:3, :3] = self.d.site_xmat[self.site].reshape(3, 3)
        T[:3, 3] = self.d.site_xpos[self.site]
        T[2, 3] -= self.k.kin.head_z_offset
        return pose_to_zrpy(T)

    def head_props(self) -> dict:
        """頭（＋アンテナ）を1つの剛体とみなした質量・重心・慣性テンソル（頭の座標系）。正面の姿勢で求める。

        頭はロッド6の子として木構造に入り、残り5本のロッドは等式拘束で閉じている。アーム（各 3.7 g）と
        ロッド（各 5 g）は軽いので含めない。
        """
        m, d = self.m, self.d
        head = self.m.site_bodyid[self.site]

        def in_head(b: int) -> bool:
            while b > 0:
                if b == head:
                    return True
                b = m.body_parentid[b]
            return False

        ids = [b for b in range(m.nbody) if in_head(b)]
        mass = float(sum(m.body_mass[b] for b in ids))
        com = sum(m.body_mass[b] * d.xipos[b] for b in ids) / mass
        inertia = np.zeros((3, 3))
        for b in ids:
            R = d.ximat[b].reshape(3, 3)
            r = d.xipos[b] - com
            inertia += R @ np.diag(m.body_inertia[b]) @ R.T + m.body_mass[b] * (r @ r * np.eye(3) - np.outer(r, r))
        Rh = d.site_xmat[self.site].reshape(3, 3)
        return {"mass_kg": mass, "com_in_head_m": (Rh.T @ (com - d.site_xpos[self.site])).tolist(),
                "inertia_at_com_kgm2": (Rh.T @ inertia @ Rh).tolist(),
                "bodies": [self.mj.mj_id2name(m, self.mj.mjtObj.mjOBJ_BODY, b) or "-" for b in ids]}


# ============================================================================ 動力学（ニュートン・オイラー + ヤコビアンの転置）
GRAVITY = np.array([0.0, 0.0, -9.81])


def _skew_vee(W: np.ndarray) -> np.ndarray:
    return 0.5 * np.array([W[2, 1] - W[1, 2], W[0, 2] - W[2, 0], W[1, 0] - W[0, 1]])


def motor_torques(k: Kin, props: dict, targets: list[MotionTarget]) -> tuple[np.ndarray, np.ndarray]:
    """指令どおりに頭が動いたとき、モーター6個に必要なトルク [N·m]: (全体, うち重力の分)。

    1. ニュートン・オイラー: 頭を動かすのに必要な力 F = m(a_G - g)、重心まわりのモーメント
       M_G = I·α + ω × (I·ω)。これを頭の原点まわりに移す: M_O = M_G + (r_G - r_O) × F
    2. 姿勢の座標 p = (x, y, z, roll, pitch, yaw) に対応する一般化力 w = [F, Eᵀ·M_O]
       （E は roll・pitch・yaw の変化率を角速度に直す行列）
    3. 仮想仕事の原理 τᵀδθ = wᵀδp と δθ = J δp から、τ = J⁻ᵀ w
    """
    dt = 1.0 / RATE_HZ
    m = props["mass_kg"]
    r_c = np.array(props["com_in_head_m"])
    I_h = np.array(props["inertia_at_com_kgm2"])
    poses = [pose_vec(t) for t in targets]
    Ts = np.array([k.T(p) for p, _ in poses])
    o, R = Ts[:, :3, 3], Ts[:, :3, :3]
    c = o + np.einsum("nij,j->ni", R, r_c)
    a_c = np.gradient(np.gradient(c, dt, axis=0), dt, axis=0)
    Rdot = np.gradient(R, dt, axis=0)
    w = np.array([_skew_vee(Rdot[i] @ R[i].T) for i in range(len(R))])
    alpha = np.gradient(w, dt, axis=0)
    si = np.array([1e-3, 1e-3, 1e-3, math.pi / 180, math.pi / 180, math.pi / 180])  # mm, deg → m, rad
    tau, tau_g = [], []
    for i, (p, body) in enumerate(poses):
        J = k.jacobian(p, body) * (math.pi / 180) / si[None, :]  # rad / (m | rad)
        yaw, pitch = math.radians(p[5]), math.radians(p[4])
        Rz = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
        Ry = np.array([[math.cos(pitch), 0, math.sin(pitch)], [0, 1, 0], [-math.sin(pitch), 0, math.cos(pitch)]])
        E = np.column_stack([Rz @ Ry @ np.array([1.0, 0, 0]), Rz @ np.array([0, 1.0, 0]), np.array([0, 0, 1.0])])
        I_w = R[i] @ I_h @ R[i].T
        for acc, ang, store in ((a_c[i], True, tau), (np.zeros(3), False, tau_g)):
            F = m * (acc - GRAVITY)
            M_c = I_w @ alpha[i] + np.cross(w[i], I_w @ w[i]) if ang else np.zeros(3)
            M_o = M_c + np.cross(c[i] - o[i], F)
            store.append(np.linalg.solve(J.T, np.concatenate([F, E.T @ M_o])))
    return np.array(tau), np.array(tau_g)


def first_order_filter(targets: list[MotionTarget], tau_s: float) -> list[MotionTarget]:
    """指令を一次遅れに通す（実機のサーボが急な変化をならす様子の近似）。"""
    if tau_s <= 0:
        return targets
    a = (1.0 / RATE_HZ) / (tau_s + 1.0 / RATE_HZ)
    names = [f.name for f in fields(MotionTarget)]
    y = np.array([getattr(targets[0], n) for n in names])
    out = []
    for t in targets:
        y = y + a * (np.array([getattr(t, n) for n in names]) - y)
        out.append(MotionTarget(**dict(zip(names, y.tolist()))))
    return out


def dynamics_by_move(k: Kin, props: dict, tau_s: float) -> dict:
    """首の技ごとに、使われうる最速のテンポで、重力の分と慣性の分のトルクを比べる。"""
    smooth = replace(ChoreoCfg(), accent_pitch_deg=0.0, accent_antenna_deg=0.0)
    rows = []
    neutral_g = motor_torques(k, props, [MotionTarget()] * 5)[1][2]
    for h, hm in HEAD_MOVES.items():
        bpm = min(FAST_BPM, hm.max_bpm)
        res = {"head": h, "label": hm.label, "bpm": bpm}
        for key, cfg in (("smooth", smooth), ("accent", ChoreoCfg())):
            targets = first_order_filter(dance(Style(h, "mirror", "still"), bpm, 3.0, cfg), tau_s)
            tau, tau_g = motor_torques(k, props, targets)
            sl = slice(len(targets) // 3, -2)  # 1小節目（立ち上がり）と端（数値微分）を除く
            res[f"{key}_total"] = float(np.abs(tau[sl]).max())
            res[f"{key}_gravity"] = float(np.abs(tau_g[sl]).max())
            res[f"{key}_inertial"] = float(np.abs(tau[sl] - tau_g[sl]).max())
        rows.append(res)
    return {"neutral_gravity_Nm": neutral_g.round(4).tolist(), "filter_tau_s": tau_s, "rows": rows}


def sim_freq_response(sim: MjHead, freqs=(0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0)) -> dict:
    out = {}
    for axis, amp in (("pitch", 4.0), ("yaw", 10.0)):
        pts = []
        for f in freqs:
            sim.reset()
            cycles = max(4, math.ceil(4.0 * f))
            n = int((cycles + 1) / f * RATE_HZ)
            t = np.arange(n) / RATE_HZ
            cmd = amp * np.sin(2 * np.pi * f * t)
            meas = np.array([sim.tick(MotionTarget(**{f"{axis}_deg": c}))[0][2 if axis == "pitch" else 3]
                             for c in cmd])
            k = t >= 1.0 / f  # 最初の1周期は除く（区間はちょうど整数周期）
            g, lag = lockin(t[k], cmd[k], meas[k], f)
            pts.append({"f_hz": f, "gain": g, "lag_s": lag})
        out[axis] = pts
    return out


# ============================================================================ 実機のログ
def _read_motion(path: Path) -> tuple[dict[str, np.ndarray], list[str]]:
    with path.open() as fh:
        rows = list(csv.DictReader(fh))
    cols = {k: np.array([float(r[k]) if r[k] not in ("", "nan") else np.nan for r in rows])
            for k in rows[0] if k != "style"}
    return cols, [r.get("style", "") for r in rows]


# 軸ごとの (指令の列, 実測の列, 使う区間の指令の振幅の下限)。yaw は体の回転（body_yaw）を打ち消す
# スチュワートの動きの遅れが実測に混ざるので、首振りが小さい区間（5° 未満）は使わない。
AXIS_COLS = {"pitch": ("cmd_pitch_deg", "meas_pitch_deg", 2.0), "z": ("cmd_z_mm", "meas_z_mm", 1.5),
             "yaw": ("cmd_yaw_deg", "meas_yaw_deg", 5.0)}


def real_points(run_dirs: list[Path]) -> list[dict]:
    """ダンスのログを、テンポと振付が一定の区間に分け、各軸の主な周波数で指令と実測を比べる。

    実測（デーモンの FK による頭の姿勢）は 10 Hz で記録しているので、周波数は 50 Hz の指令から求め、
    比較は実測のあるサンプルだけで行う。測った遅れは「Wi-Fi の往路 + モーター + 実測の復路」の往復。
    """
    pts = []
    for run in run_dirs:
        d, style = _read_motion(run / "motion.csv")
        t = d["t"]
        bpm = np.round(d["bpm"] / 2) * 2
        edges = [0] + [i for i in range(1, len(t)) if style[i] != style[i - 1] or abs(bpm[i] - bpm[i - 1]) > 3]
        edges.append(len(t))
        for a, z in zip(edges[:-1], edges[1:]):
            if t[z - 1] - t[a] < 6.0:
                continue
            a2 = a + int(1.0 * RATE_HZ)  # 切り替え直後の1秒（クロスフェード）は除く
            for axis, (ck, mk, min_amp) in AXIS_COLS.items():
                c_all = d[ck][a2:z] - np.nanmean(d[ck][a2:z])
                amp = float(np.sqrt(2) * np.nanstd(c_all))
                if amp < min_amp:
                    continue
                n = len(c_all)
                spec = np.abs(np.fft.rfft(np.nan_to_num(c_all) * np.hanning(n)))
                f = float(np.fft.rfftfreq(n, 1.0 / RATE_HZ)[1 + np.argmax(spec[1:])])
                ok = np.isfinite(d[ck][a2:z]) & np.isfinite(d[mk][a2:z])
                g, lag = lockin(t[a2:z][ok], d[ck][a2:z][ok], d[mk][a2:z][ok], f)
                pts.append({"run": run.name, "t0": float(t[a]), "t1": float(t[z - 1]),
                            "bpm": float(np.nanmedian(d["bpm"][a:z])), "style": style[a], "axis": axis,
                            "f_hz": f, "amp": amp, "gain": g, "lag_s": lag})
    return pts


def sweep_points(dirs: list[Path]) -> list[dict]:
    """tools/robot_check.py の首振り（yaw の正弦波）を同じ方法で解析する。"""
    pts = []
    for d in dirs:
        for path in sorted(d.glob("sweep_*hz.csv")):
            f = float(path.stem.split("_")[1].removesuffix("hz"))
            a = np.genfromtxt(path, delimiter=",", names=True)
            k = (a["t"] >= 1.0) & (a["t"] <= a["t"][-1] - 1.0)
            g, lag = lockin(a["t"][k], a["cmd_yaw_deg"][k], a["meas_yaw_deg"][k], f)
            pts.append({"run": d.name, "axis": "yaw", "f_hz": f, "gain": g, "lag_s": lag,
                        "amp": float(np.abs(a["cmd_yaw_deg"]).max())})
    return pts


def fit_model(pts: list[dict]) -> dict:
    """振幅比と遅れの組（複素数の周波数応答）に、むだ時間 L と一次遅れの時定数 T を最小二乗で当てはめる。"""
    f = np.array([p["f_hz"] for p in pts])
    h = np.array([p["gain"] * np.exp(-2j * np.pi * p["f_hz"] * p["lag_s"]) for p in pts])
    grid = np.arange(0.0, 0.301, 0.002)
    best = (np.inf, 0.0, 0.0)
    for L in grid:
        for T in grid:
            err = float(np.sum(np.abs(h - first_order_delay(f, L, T)) ** 2))
            if err < best[0]:
                best = (err, L, T)
    _, L, T = best
    resid = h - first_order_delay(f, L, T)
    return {"delay_s": float(L), "tau_s": float(T), "n_points": len(pts),
            "f_range_hz": [float(f.min()), float(f.max())],
            "rms_residual": float(np.sqrt(np.mean(np.abs(resid) ** 2)))}


# ============================================================================ 図
def fig_jacobian(J: np.ndarray, cond: float, out: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    lim = float(np.abs(J).max())
    ax.imshow(J, cmap=fs.DIVERGING, vmin=-lim, vmax=lim, aspect="auto")
    ax.grid(False)
    ax.set_xticks(range(6), ["x", "y", "z", "roll", "pitch", "yaw"])
    ax.xaxis.tick_top()
    ax.set_yticks(range(6), [f"モーター {i}" for i in range(1, 7)])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    for i in range(6):
        for j in range(6):
            v = J[i, j]
            ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=8,
                    color="#ffffff" if abs(v) > 0.6 * lim else fs.INK)
    ax.set_title("頭を各方向へ少し動かしたときの、モーター角度の変化（正面でのヤコビアン）", pad=22)
    ax.set_xlabel(f"x, y, z は 1 mm あたり、roll, pitch, yaw は 1° あたりのモーターの回転 [°]。条件数 {cond:.1f}",
                  fontsize=8)
    fs.save(fig, out)


def fig_freq_response(real: list[dict], sweeps: list[dict], sim: dict | None, model: dict | None, out: Path) -> None:
    import matplotlib.pyplot as plt

    color = {"pitch": fs.CATEGORICAL[0], "z": fs.CATEGORICAL[1], "yaw": fs.CATEGORICAL[2]}
    name = {"pitch": "pitch（うなずき）", "z": "z（上下）", "yaw": "yaw（首振り）"}
    fig, (ax_g, ax_l) = plt.subplots(2, 1, figsize=(6.4, 5.8), sharex=True)
    fmax = 4.2
    if model:
        ff = np.linspace(model["f_range_hz"][0], model["f_range_hz"][1], 100)
        G = first_order_delay(ff, model["delay_s"], model["tau_s"])
        lag = -np.unwrap(np.angle(G)) / (2 * np.pi * ff)
        lbl = f"モデル: むだ時間 {model['delay_s'] * 1000:.0f} ms + 一次遅れ {model['tau_s'] * 1000:.0f} ms"
        ax_g.plot(ff, np.abs(G), color=fs.INK, lw=1.2, label=lbl)
        ax_l.plot(ff, lag * 1000, color=fs.INK, lw=1.2)
    if sim:
        for axis, pts in sim.items():
            f = [p["f_hz"] for p in pts]
            ax_g.plot(f, [p["gain"] for p in pts], color=color[axis], lw=1.6, alpha=0.9,
                      label=f"MuJoCo {name[axis]}")
            ax_l.plot(f, [p["lag_s"] * 1000 for p in pts], color=color[axis], lw=1.6, alpha=0.9)
    for axis in ("pitch", "z", "yaw"):
        pts = [p for p in real if p["axis"] == axis]
        if pts:
            kw = dict(s=30, color=color[axis], edgecolors="white", linewidths=1.0, zorder=3)
            ax_g.scatter([p["f_hz"] for p in pts], [p["gain"] for p in pts], label=f"実機 {name[axis]}", **kw)
            ax_l.scatter([p["f_hz"] for p in pts], [p["lag_s"] * 1000 for p in pts], **kw)
    if sweeps:
        kw = dict(s=34, facecolors="white", edgecolors=color["yaw"], linewidths=1.6, zorder=3)
        ax_g.scatter([p["f_hz"] for p in sweeps], [p["gain"] for p in sweeps], label="実機 yaw（首振り計測）", **kw)
        ax_l.scatter([p["f_hz"] for p in sweeps], [p["lag_s"] * 1000 for p in sweeps], **kw)
    ax_g.axhline(1.0, color=fs.AXIS, lw=0.8)
    ax_g.set_ylabel("振幅比（実測 / 指令）")
    ax_g.set_ylim(0, 1.3)
    ax_l.set_ylabel("遅れ [ms]")
    ax_l.set_xlabel("周波数 [Hz]")
    ax_l.set_xlim(0, fmax)
    ax_l.set_ylim(0, 260)
    ax_g.set_title("指令に対する頭の応答: 点は実機、色の線は MuJoCo、黒い線は実機に当てはめたモデル")
    fig.legend(*ax_g.get_legend_handles_labels(), loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.1))
    fs.save(fig, out)


def fig_torque(dyn: dict, out: Path) -> None:
    import matplotlib.pyplot as plt

    rows = dyn["rows"]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    y = np.arange(len(rows))[::-1]
    h = 0.34
    grav = [r["accent_gravity"] for r in rows]
    iner = [r["accent_inertial"] for r in rows]
    ax.barh(y + h / 2, grav, height=h - 0.04, color=fs.CATEGORICAL[0], label="重力を支える分")
    ax.barh(y - h / 2, iner, height=h - 0.04, color=fs.CATEGORICAL[1], label="速く動かすための慣性の分")
    for yy, g, i in zip(y, grav, iner):
        ax.text(g, yy + h / 2, f" {g:.3f}", va="center", fontsize=7.5, color=fs.INK2)
        ax.text(i, yy - h / 2, f" {i:.3f}", va="center", fontsize=7.5, color=fs.INK2)
    ax.set_yticks(y, [f"{r['head']}（{r['bpm']:.0f} BPM）" for r in rows])
    ax.set_xlabel("モーター6個のうち最大のトルク [N·m]（ニュートン・オイラー + ヤコビアンの転置）")
    ax.set_xlim(0, max(grav + iner) * 1.18)
    ax.grid(axis="y", visible=False)
    ax.set_title("首の技ごとの必要トルク（アクセントあり、サーボの一次遅れでならした動き）")
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.08))
    fs.save(fig, out)


# ============================================================================ main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "logs" / "analysis")
    ap.add_argument("--logs", type=Path, nargs="*", default=[], help="実機のダンスのログ（logs/<日時>）")
    ap.add_argument("--sweeps", type=Path, nargs="*", default=[], help="tools/robot_check.py の結果（logs/robot_check_<日時>）")
    ap.add_argument("--no-sim", action="store_true", help="MuJoCo の計算を省く")
    args = ap.parse_args()
    fs.setup()
    k = Kin()
    summary: dict = {}

    print("1. 座標系")
    fr = summary["frames"] = check_frames(k)
    print(f"  pitch + で下を向く: {fr['pitch_plus_nose_down']}、roll + で右に傾く: {fr['roll_plus_tilts_right']}、"
          f"yaw + で左を向く: {fr['yaw_plus_looks_left']}")
    print(f"  R = Rz(yaw)·Ry(pitch)·Rx(roll) との差: {fr['R_is_Rz_Ry_Rx_err']:.1e}")
    print(f"  体 10° + 頭 yaw 10° のときのモーター角と正面との差: {fr['head_yaw10_body10_vs_neutral_deg']:.3f}°"
          f"（体だけ 10° 回すと {fr['head_yaw0_body10_vs_neutral_deg']:.2f}° 動いて頭を正面に保つ）")

    print("2. 運動学")
    kn = summary["kinematics"] = check_kinematics(k)
    print(f"  正面でのヤコビアンの条件数 {kn['cond_neutral']:.2f}、可動範囲の隅で {kn['cond_limit_corner']:.2f}")
    print("  FK（寝た姿勢から解き始め）の誤差: " + "、".join(f"{n}回 {e:.3g}" for n, e in kn["fk_cold_start_max_err"].items()))
    sc = summary["style_scan"] = scan_styles(k)
    for key, lbl in (("max_motor_offset_deg", "モーター角の振れ [°]"), ("max_motor_speed_deg_s", "モーターの角速度 [°/s]"),
                     ("max_cond", "条件数"), ("fk3_warm_max_err", "FK 3回（前の解から）の誤差")):
        w = sc["worst"][key]
        print(f"  最大の{lbl}: {w['value']:.3g}（{w['style']}、{w['bpm']:.0f} BPM）")
    fig_jacobian(np.array(kn["jacobian_neutral"]), kn["cond_neutral"], args.out_dir / "fig_jacobian.png")

    real = real_points(args.logs) if args.logs else []
    sweeps = sweep_points(args.sweeps) if args.sweeps else []
    model = None
    if real or sweeps:
        print("3. 実機の応答（指令 → 実測）")
        summary["real_points"], summary["sweep_points"] = real, sweeps
        for p in real + sweeps:
            print(f"  {p['run']} {p.get('style', '') or '-':20s} {p['axis']:5s} {p['f_hz']:.2f} Hz 振幅 {p['amp']:4.1f}: "
                  f"比 {p['gain']:.2f}、遅れ {p['lag_s'] * 1000:.0f} ms")
        fit_pts = [p for p in real if p["axis"] in ("pitch", "z")]
        if len(fit_pts) >= 3:
            model = summary["model_pitch_z"] = fit_model(fit_pts)
            print(f"  pitch と z に当てはめたモデル: むだ時間 {model['delay_s'] * 1000:.0f} ms、"
                  f"一次遅れ {model['tau_s'] * 1000:.0f} ms（{model['n_points']} 点、"
                  f"{model['f_range_hz'][0]:.1f}〜{model['f_range_hz'][1]:.1f} Hz、残差 {model['rms_residual']:.2f}）")

    sim_fr = None
    if not args.no_sim:
        print("4. 動力学")
        sim = MjHead(k)
        sim.reset()
        props = summary["head_rigid_body"] = sim.head_props()
        summary["mujoco_model"] = sim.info
        I = np.array(props["inertia_at_com_kgm2"])
        print(f"  MuJoCo モデル: 全体 {sim.info['total_mass_kg']:.2f} kg。頭（{'・'.join(props['bodies'])}）"
              f" {props['mass_kg']:.3f} kg、重心は頭の原点から {np.round(np.array(props['com_in_head_m']) * 1000, 1).tolist()} mm、"
              f"慣性モーメント（対角） {np.round(np.diag(I) * 1e4, 2).tolist()} ×10⁻⁴ kg·m²")
        tau_s = model["tau_s"] if model else DEFAULT_SERVO_TAU_S
        dyn = summary["torque"] = dynamics_by_move(k, props, tau_s)
        sim.reset()
        for _ in range(int(3.0 * RATE_HZ)):  # 正面で3秒保って落ち着かせる
            sim.tick(MotionTarget())
        mj_static = summary["mujoco_static_Nm"] = sim.d.actuator_force[1:7].round(4).tolist()
        print(f"  正面で静止（重力だけ）: ヤコビアンの転置 {np.round(dyn['neutral_gravity_Nm'], 3).tolist()} N·m、"
              f"MuJoCo {np.round(mj_static, 3).tolist()} N·m（アーム・ロッドの重さと摩擦の分だけ MuJoCo が大きい）")
        for r in dyn["rows"]:
            print(f"  {r['head']:7s} {r['bpm']:4.0f} BPM: 重力 {r['smooth_gravity']:.3f}、慣性 {r['smooth_inertial']:.3f}"
                  f"（アクセントあり: 重力 {r['accent_gravity']:.3f}、慣性 {r['accent_inertial']:.3f}、"
                  f"合計 {r['accent_total']:.3f}） N·m")
        fig_torque(dyn, args.out_dir / "fig_torque.png")
        sim_fr = summary["sim_freq_response"] = sim_freq_response(sim)
        print(f"  MuJoCo の応答（アクチュエータの比例ゲイン {sim.info['actuator_kp']:.0f} N·m/rad）")
        for axis, pts in sim_fr.items():
            print(f"    {axis}: " + "、".join(f"{p['f_hz']:g} Hz 比 {p['gain']:.2f} 遅れ {p['lag_s'] * 1000:.0f} ms"
                                           for p in pts))
    if real or sweeps or sim_fr:
        fig_freq_response(real, sweeps, sim_fr, model, args.out_dir / "fig_freq_response.png")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "robotics_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
