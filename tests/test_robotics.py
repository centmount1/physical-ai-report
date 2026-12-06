"""座標系・運動学・動力学の性質（tools/robotics_analysis.py）。SDK の運動学と MuJoCo モデルを使う。"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

ra = pytest.importorskip("robotics_analysis")
from reachy_music.types import MotionTarget  # noqa: E402


@pytest.fixture(scope="module")
def kin():
    return ra.Kin()


def test_axis_conventions(kin):
    fr = ra.check_frames(kin)
    assert fr["pitch_plus_nose_down"] and fr["roll_plus_tilts_right"] and fr["yaw_plus_looks_left"]
    assert fr["R_is_Rz_Ry_Rx_err"] < 1e-12
    # 頭の姿勢は世界座標: 体と頭を同じだけ回すとスチュワートは正面と同じ、体だけ回すと打ち消すように動く
    assert fr["head_yaw10_body10_vs_neutral_deg"] < 1e-6
    assert fr["head_yaw0_body10_vs_neutral_deg"] > 1.0


def test_jacobian_structure_at_neutral(kin):
    J = kin.jacobian(np.zeros(6))
    z, yaw = J[:, 2], J[:, 5]
    assert np.allclose(yaw, yaw[0], atol=1e-3) and yaw[0] > 0  # yaw は全モーターが同じ向きに同じだけ
    assert np.allclose(np.abs(z), abs(z[0]), atol=1e-3)  # z は全モーターが同じ大きさで、
    assert np.all(np.sign(z[::2]) == -np.sign(z[1::2]))  # 鏡写しの取り付けなので向きは交互
    assert np.linalg.cond(J) < 6.0


def test_every_dance_stays_far_from_singularities(kin):
    scan = ra.scan_styles(kin)
    assert scan["worst"]["max_cond"]["value"] < 8.0
    assert scan["worst"]["fk3_warm_max_err"]["value"] < 1.0  # デーモンと同じ FK の誤差は 1° 未満


def test_gravity_torque_matches_mujoco(kin):
    """ヤコビアンの転置で求めた重力トルクが、MuJoCo で正面に静止させたときのトルクと合う。"""
    sim = ra.MjHead(kin)
    sim.reset()
    for _ in range(150):
        sim.tick(MotionTarget())
    mujoco_tau = sim.d.actuator_force[1:7]
    _, tau_g = ra.motor_torques(kin, sim.head_props(), [MotionTarget()] * 5)
    assert np.all(np.sign(mujoco_tau) == np.sign(tau_g[2]))
    assert np.allclose(np.abs(tau_g[2]), np.abs(mujoco_tau), rtol=0.3)


def test_model_fit_recovers_a_known_response():
    rng = np.random.default_rng(0)
    pts = []
    for f in np.linspace(0.5, 3.0, 12):
        h = ra.first_order_delay(np.array([f]), 0.1, 0.07)[0] * (1 + 0.02 * rng.standard_normal())
        lag = -np.angle(h) / (2 * np.pi * f)
        pts.append({"f_hz": f, "gain": abs(h), "lag_s": lag})
    fit = ra.fit_model(pts)
    assert fit["delay_s"] == pytest.approx(0.1, abs=0.01)
    assert fit["tau_s"] == pytest.approx(0.07, abs=0.01)


def test_lockin_measures_gain_and_delay():
    t = np.arange(0, 6, 0.02)
    f = 1.5
    cmd = 4.0 * np.sin(2 * np.pi * f * t)
    meas = 0.7 * 4.0 * np.sin(2 * np.pi * f * (t - 0.12)) + 0.5
    gain, lag = ra.lockin(t, cmd, meas, f)
    assert gain == pytest.approx(0.7, abs=0.01)
    assert lag == pytest.approx(0.12, abs=0.005)
