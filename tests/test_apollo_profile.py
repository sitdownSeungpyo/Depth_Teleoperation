"""Apptronik Apollo simulation profile (config/apollo.yaml, models/apollo/apollo_upperbody.xml).

Mirrors tests/test_g1_profile.py. Sim only: the hardware publishers stay pinned to the
UBP and must refuse the Apollo IK model; the profile must start with the sim
publishers; the operator -> Apollo frame map must keep sides and directions. Plus the
model itself: Apollo's own shoulder order (roll -> yaw -> pitch) and axes are kept, the
elbow re-parameterisation places every body exactly as the source model, and the IK
arm points (shoulder at the axis intersection, elbow, wrist) are pose-independent.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from core.config import load_config
from core.robot_model import RobotModel
from core.safety import SafetyLayer
from core.teleop_step import TeleopStep, build_filter, build_safety_config, check_publisher_model

ROOT = Path(__file__).resolve().parents[1]


def _cfg() -> dict:
    cfg = load_config(ROOT / "config" / "apollo.yaml")
    cfg["robot"]["model_path"] = str(ROOT / cfg["robot"]["model_path"])
    return cfg


@pytest.fixture(scope="module")
def apollo_robot() -> RobotModel:
    """One loaded Apollo model for the module: loading its 51.8 MB of meshes takes
    ~1.1 GB working set, so the tests share one RobotModel (the frame-map tests reset
    qpos and targets in reach()) and its MjModel."""
    pytest.importorskip("mujoco")
    return RobotModel(dict(_cfg()["robot"]))


@pytest.fixture(scope="module")
def apollo_model(apollo_robot: RobotModel):  # noqa: ANN201
    return apollo_robot.model


class _Pub:
    def set_target(self, command: object) -> None:
        pass


@pytest.mark.parametrize("kind", ["dynamixel", "udp", "pybullet"])
@pytest.mark.parametrize("mode", ["numik", "analytic"])
def test_apollo_profile_refused_by_non_apollo_publishers(kind: str, mode: str) -> None:
    with pytest.raises(ValueError, match="does not match"):
        check_publisher_model(_cfg(), kind, mode)


@pytest.mark.parametrize("kind", ["mock", "mujoco"])
def test_apollo_profile_starts_numik_with_sim_publishers(kind: str) -> None:
    pytest.importorskip("mujoco")
    cfg = _cfg()
    build_filter(cfg)
    # mode="numik": mock drives nothing, so its backstop uses the IK model (as run_eval).
    sc = replace(build_safety_config(cfg, 1 / 60, False, kind, mode="numik"), watchdog_thread=False)
    assert sc.self_collision is not None
    assert Path(sc.self_collision.model_path).name == "apollo_upperbody.json"
    step = TeleopStep(cfg, SafetyLayer(_Pub(), sc), cycle_dt=1 / 30, mode="numik", publisher_kind=kind)
    upper, fore = step._rm.link_lengths()["right"]  # noqa: SLF001
    assert upper == pytest.approx(0.318575, abs=1e-5) and fore == pytest.approx(0.264244, abs=1e-5)


def test_apollo_mechanical_limits_match_the_model(apollo_model) -> None:  # noqa: ANN001
    import mujoco

    cfg = _cfg()
    m = apollo_model
    mech = cfg["filter"]["mechanical_limits"]
    assert m.njnt == 12
    for j in range(m.njnt):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)[: -len("_joint")]
        lo, hi = mech[name]
        # within the model range, rounded inward by at most 1e-5 rad (never widened)
        assert m.jnt_range[j][0] <= lo <= m.jnt_range[j][0] + 1e-5, name
        assert m.jnt_range[j][1] - 1e-5 <= hi <= m.jnt_range[j][1], name


def test_apollo_keeps_its_own_shoulder_order_and_axes(apollo_model) -> None:  # noqa: ANN001
    """roll (x) -> yaw (z) -> pitch (y tilted 15 deg about z) -> elbow, base to tip;
    the three shoulder axes meet in the origin of the shoulder_aa link."""
    import mujoco

    m = apollo_model
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    for p, s in (("r", -1.0), ("l", 1.0)):
        ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{p}_{n}_joint")
               for n in ("shoulder_roll", "shoulder_yaw", "shoulder_pitch", "elbow")]
        bodies = [int(m.jnt_bodyid[j]) for j in ids]
        for parent, child in zip(bodies, bodies[1:]):
            assert int(m.body_parentid[child]) == parent  # one chain, in this order
        tilt = np.radians(15.0)
        np.testing.assert_allclose(d.xaxis[ids[0]], [1, 0, 0], atol=1e-6)
        np.testing.assert_allclose(d.xaxis[ids[1]], [0, 0, 1], atol=1e-6)
        np.testing.assert_allclose(d.xaxis[ids[2]], [s * np.sin(tilt), np.cos(tilt), 0], atol=1e-6)
        sh = d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{p}_shoulder_aa_link")]
        for j in ids[:3]:  # every shoulder axis passes through the shoulder point
            assert np.linalg.norm(np.cross(sh - d.xanchor[j], d.xaxis[j])) < 1e-6


def test_apollo_model_matches_the_menagerie_source_kinematics(apollo_model) -> None:  # noqa: ANN001
    """Canonical joint q places every body as Apollo at q (elbow: -q). Uses the
    vendored model only: the elbow hinge is the source hinge with its axis negated,
    so FK of +c about -y equals FK of -c about +y (no body rotation was added)."""
    import mujoco

    m = apollo_model
    for p in "rl":
        j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{p}_elbow_joint")
        np.testing.assert_allclose(m.jnt_axis[j], [0, -1, 0])
        np.testing.assert_allclose(m.jnt_range[j], [-0.174533, 2.61799])
        b = int(m.jnt_bodyid[j])
        np.testing.assert_allclose(m.body_quat[b], [1, 0, 0, 0])
        a = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{p}_elbow_act")
        np.testing.assert_allclose(m.actuator_ctrlrange[a], [-0.174533, 2.61799])


def test_apollo_arm_points_are_pose_independent(apollo_model) -> None:  # noqa: ANN001
    """|elbow - shoulder| and |wrist - elbow| (the configured bodies) do not depend on
    the four IK joints (random poses within the joint ranges)."""
    import mujoco

    cfg = _cfg()
    m = apollo_model
    d = mujoco.MjData(m)
    rng = np.random.default_rng(7)
    for side, arm in cfg["robot"]["arms"].items():
        del side
        ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in arm["joints"]]
        sb, eb, wb = (mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, arm[k])
                      for k in ("shoulder_body", "elbow_body", "wrist_body"))
        up, fo = [], []
        for _ in range(100):
            d.qpos[:] = 0.0
            for j in ids:
                d.qpos[m.jnt_qposadr[j]] = rng.uniform(*m.jnt_range[j])
            mujoco.mj_forward(m, d)
            up.append(np.linalg.norm(d.xpos[eb] - d.xpos[sb]))
            fo.append(np.linalg.norm(d.xpos[wb] - d.xpos[eb]))
        assert max(up) - min(up) < 1e-6 and max(fo) - min(fo) < 1e-9


@pytest.mark.parametrize("side", ["right", "left"])
def test_apollo_frame_map_keeps_sides_and_directions(side: str, apollo_robot: RobotModel) -> None:
    rm = apollo_robot
    out = 1.0 if side == "right" else -1.0  # operator frame T: +x = operator's right

    def reach(d_upper: tuple[float, float, float], d_fore: tuple[float, float, float]) -> tuple:
        sh = np.array([0.18 * out, 0.0, 0.0])
        el = sh + 0.28 * np.asarray(d_upper, float)
        wr = el + 0.25 * np.asarray(d_fore, float)
        rm.data.qpos[:] = rm.model.qpos0
        rm._last_targets = {}  # noqa: SLF001
        for _ in range(30):  # warm-started frames, as the pipeline runs it
            rm.solve_arm(side, sh, el, wr)
        ik = rm.arms[side].ik
        s, e, w = (ik.body_pos(rm.data, n) for n in ("shoulder", "elbow", "wrist"))
        return (e - s) / np.linalg.norm(e - s), (w - e) / np.linalg.norm(w - e), s

    # Apollo world: +x forward, +y left, +z up; r_* arm on -y.
    u, f, s = reach((out, 0, 0), (out, 0, 0))  # arm straight out to the operator's side
    assert np.sign(s[1]) == -out
    assert u[1] * -out > 0.99 and f[1] * -out > 0.99
    u, f, _ = reach((0, 0, 1), (0, 0, 1))  # straight forward
    assert u[0] > 0.99 and f[0] > 0.99
    u, f, _ = reach((0, -1, 0), (0, 0, 1))  # upper arm down, forearm forward
    assert u[2] < -0.99 and f[0] > 0.99


def test_apollo_safe_pose_keeps_the_avoidance_margin() -> None:
    """Apollo's safe pose (stand keyframe arms) is clear of the body and of its own arm by
    at least the avoidance margin, so avoidance leaves it unchanged (as G1's)."""
    from core.self_collision import CollisionModel

    cfg = load_config(ROOT / "config" / "apollo.yaml")
    margin = float(cfg["self_collision"]["avoidance"]["margin_m"])
    m = CollisionModel.load(ROOT / "models" / "collision" / "apollo_upperbody.json")
    assert min(m.group_clearance(cfg["safety"]["safe_pose"]).values()) >= margin
