"""PAL Robotics TALOS simulation profile (config/talos.yaml, models/talos/talos_upperbody.xml).

Mirrors tests/test_apollo_profile.py. Sim only: the hardware publishers stay pinned to the
UBP and must refuse the TALOS IK model; the profile must start with the sim publishers;
the operator -> TALOS frame map must keep sides and directions. Plus the model itself:
TALOS's own shoulder order (arm_1 z -> arm_2 x -> arm_3 z, named pitch -> roll -> yaw)
and axes are kept, the elbow re-parameterisation keeps the source placement, the IK arm
lengths are pose-independent, and the IK shoulder point (arm_2 / arm_3 axis intersection)
moves only with shoulder_pitch (arm_1), on a circle about its axis.
"""

from __future__ import annotations

from dataclasses import replace
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest

from core.config import load_config
from core.robot_model import RobotModel
from core.safety import SafetyLayer
from core.teleop_step import TeleopStep, build_filter, build_safety_config, check_publisher_model

ROOT = Path(__file__).resolve().parents[1]
# |shoulder (arm_2 origin) - arm_1 axis|, measured on the generated model (README).
SHOULDER_OFFSET_M = 0.136589


def _cfg() -> dict:
    cfg = load_config(ROOT / "config" / "talos.yaml")
    cfg["robot"]["model_path"] = str(ROOT / cfg["robot"]["model_path"])
    return cfg


@pytest.fixture(scope="module")
def talos_robot() -> RobotModel:
    """One loaded TALOS model for the module (the frame-map tests reset qpos and
    targets in reach())."""
    pytest.importorskip("mujoco")
    return RobotModel(dict(_cfg()["robot"]))


@pytest.fixture(scope="module")
def talos_model(talos_robot: RobotModel):  # noqa: ANN201
    return talos_robot.model


class _Pub:
    def set_target(self, command: object) -> None:
        pass


@pytest.mark.parametrize("kind", ["dynamixel", "udp", "pybullet"])
@pytest.mark.parametrize("mode", ["numik", "analytic"])
def test_talos_profile_refused_by_non_talos_publishers(kind: str, mode: str) -> None:
    with pytest.raises(ValueError, match="does not match"):
        check_publisher_model(_cfg(), kind, mode)


# No TALOS self-collision model yet (models/talos/README.md "Self-collision model": no capsule
# fit met the margin / arming / cost targets). Until one is registered, these fail as expected.
WAITING_FOR_COLLISION_MODEL = "waits for models/collision/talos_upperbody.json (models/talos/README.md)"


@pytest.mark.parametrize("kind", ["mock", "mujoco"])
def test_talos_profile_starts_numik_with_sim_publishers(kind: str) -> None:
    """Starts without a self-collision model: no backstop, avoidance off (sim only)."""
    pytest.importorskip("mujoco")
    cfg = _cfg()
    build_filter(cfg)
    # mode="numik": mock drives nothing, so its backstop uses the IK model (as run_eval).
    sc = replace(build_safety_config(cfg, 1 / 60, False, kind, mode="numik"), watchdog_thread=False)
    assert sc.self_collision is None
    step = TeleopStep(cfg, SafetyLayer(_Pub(), sc), cycle_dt=1 / 30, mode="numik", publisher_kind=kind)
    assert step._avoid is None  # noqa: SLF001
    upper, fore = step._rm.link_lengths()["right"]  # noqa: SLF001
    assert upper == pytest.approx(0.278918, abs=1e-5) and fore == pytest.approx(0.265056, abs=1e-5)


@pytest.mark.xfail(raises=AssertionError, strict=True, reason=WAITING_FOR_COLLISION_MODEL)
@pytest.mark.parametrize("kind", ["mock", "mujoco"])
def test_talos_profile_registers_a_collision_model(kind: str) -> None:
    sc = build_safety_config(_cfg(), 1 / 60, False, kind, mode="numik")
    assert sc.self_collision is not None
    assert Path(sc.self_collision.model_path).name == "talos_upperbody.json"


def test_talos_mechanical_limits_match_the_model(talos_model) -> None:  # noqa: ANN001
    import mujoco

    cfg = _cfg()
    m = talos_model
    mech = cfg["filter"]["mechanical_limits"]
    assert m.njnt == 12
    for j in range(m.njnt):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)[: -len("_joint")]
        lo, hi = mech[name]
        # within the model range, rounded inward by at most 1e-5 rad (never widened)
        assert m.jnt_range[j][0] <= lo <= m.jnt_range[j][0] + 1e-5, name
        assert m.jnt_range[j][1] - 1e-5 <= hi <= m.jnt_range[j][1], name


def test_talos_keeps_its_own_shoulder_order_and_axes(talos_model) -> None:  # noqa: ANN001
    """pitch (arm_1, z) -> roll (arm_2, x) -> yaw (arm_3, z) -> elbow (arm_4, -y), base
    to tip; roll and yaw axes meet in the arm_2_link origin (the IK shoulder point), the
    pitch axis misses it by SHOULDER_OFFSET_M."""
    import mujoco

    m = talos_model
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    for p, side in (("r", "right"), ("l", "left")):
        ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{p}_{n}_joint")
               for n in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow")]
        bodies = [int(m.jnt_bodyid[j]) for j in ids]
        assert [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in bodies] == [
            f"arm_{side}_{i}_link" for i in (1, 2, 3, 4)]
        for parent, child in pairwise(bodies):
            assert int(m.body_parentid[child]) == parent  # one chain, in this order
        np.testing.assert_allclose(d.xaxis[ids[0]], [0, 0, 1], atol=1e-9)
        np.testing.assert_allclose(d.xaxis[ids[1]], [1, 0, 0], atol=1e-9)
        np.testing.assert_allclose(d.xaxis[ids[2]], [0, 0, 1], atol=1e-9)
        np.testing.assert_allclose(d.xaxis[ids[3]], [0, -1, 0], atol=1e-9)
        sh = d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"arm_{side}_2_link")]
        off = [float(np.linalg.norm(np.cross(sh - d.xanchor[j], d.xaxis[j]))) for j in ids[:3]]
        assert off[0] == pytest.approx(SHOULDER_OFFSET_M, abs=1e-6)
        assert off[1] < 1e-9 and off[2] < 1e-9


def test_talos_model_matches_the_menagerie_source_kinematics(talos_model) -> None:  # noqa: ANN001
    """Canonical elbow q places every body as TALOS at -q: the elbow hinge is the source
    hinge (axis +y) with its axis negated and range negated / swapped, no body rotation
    added; the elbow actuator's ctrlrange is negated likewise."""
    import mujoco

    m = talos_model
    for p in "rl":
        j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{p}_elbow_joint")
        np.testing.assert_allclose(m.jnt_axis[j], [0, -1, 0])
        np.testing.assert_allclose(m.jnt_range[j], [0.00349066, 2.23402])
        b = int(m.jnt_bodyid[j])
        np.testing.assert_allclose(m.body_quat[b], [1, 0, 0, 0])
        a = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{p}_elbow_act")
        np.testing.assert_allclose(m.actuator_ctrlrange[a], [0.003490658503988659, 2.234021442552742])


def test_talos_elbow_is_straight_at_zero_and_flexes_forward(talos_model) -> None:  # noqa: ANN001
    """0 = (nearly) straight: 8.44 deg hyper-extended by the +-0.02 m elbow offsets; +
    flexes the forearm toward +x (forward)."""
    import mujoco

    m = talos_model
    d = mujoco.MjData(m)
    for side, p in (("right", "r"), ("left", "l")):
        ej = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{p}_elbow_joint")
        s, e, w = (mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"arm_{side}_{i}_link")
                   for i in (2, 4, 5))
        for q, fx in ((0.0, -0.075456), (1.5, 0.989314)):
            d.qpos[:] = 0.0
            d.qpos[m.jnt_qposadr[ej]] = q
            mujoco.mj_forward(m, d)
            f = (d.xpos[w] - d.xpos[e]) / np.linalg.norm(d.xpos[w] - d.xpos[e])
            assert f[0] == pytest.approx(fx, abs=1e-5)


def test_talos_arm_points_are_pose_independent(talos_model) -> None:  # noqa: ANN001
    """|elbow - shoulder| and |wrist - elbow| (the configured bodies) do not depend on
    the four IK joints (random poses within the joint ranges)."""
    import mujoco

    cfg = _cfg()
    m = talos_model
    d = mujoco.MjData(m)
    rng = np.random.default_rng(7)
    for arm in cfg["robot"]["arms"].values():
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
        assert max(up) - min(up) < 1e-9 and max(fo) - min(fo) < 1e-9


def test_talos_shoulder_point_moves_only_with_shoulder_pitch(talos_model) -> None:  # noqa: ANN001
    """The IK shoulder point is not fixed to the torso (the TALOS shoulder axes do not
    meet): it stays put under roll / yaw / elbow and moves on a SHOULDER_OFFSET_M circle
    about the arm_1 axis with shoulder_pitch. core/robot_model.py reads it every frame."""
    import mujoco

    cfg = _cfg()
    m = talos_model
    d = mujoco.MjData(m)
    rng = np.random.default_rng(11)
    for arm in cfg["robot"]["arms"].values():
        ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in arm["joints"]]
        sb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, arm["shoulder_body"])
        for _ in range(50):
            d.qpos[:] = 0.0
            q1 = rng.uniform(*m.jnt_range[ids[0]])
            d.qpos[m.jnt_qposadr[ids[0]]] = q1
            mujoco.mj_forward(m, d)
            ref = d.xpos[sb].copy()
            r = np.linalg.norm(np.cross(ref - d.xanchor[ids[0]], d.xaxis[ids[0]]))
            assert r == pytest.approx(SHOULDER_OFFSET_M, abs=1e-6)
            for j in ids[1:]:
                d.qpos[m.jnt_qposadr[j]] = rng.uniform(*m.jnt_range[j])
            mujoco.mj_forward(m, d)
            assert np.linalg.norm(d.xpos[sb] - ref) < 1e-12


def test_talos_left_right_mirror(talos_model) -> None:  # noqa: ANN001
    """The right arm is the left mirrored about the sagittal plane (y -> -y): with
    q_r = -q_l for the shoulder / wrist joints (z or x axes) and q_r = q_l for the elbow
    (y axis), every right arm body is at the mirrored left body position."""
    import mujoco

    m = talos_model
    d = mujoco.MjData(m)
    names = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_yaw", "wrist_pitch")
    sign = {n: (1.0 if n == "elbow" else -1.0) for n in names}
    rng = np.random.default_rng(3)
    M = np.diag([1.0, -1.0, 1.0])
    for n in names:
        lj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"l_{n}_joint")
        rj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"r_{n}_joint")
        np.testing.assert_allclose(np.sort(sign[n] * m.jnt_range[lj]), m.jnt_range[rj])
    for _ in range(50):
        d.qpos[:] = 0.0
        for n in names:
            lj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"l_{n}_joint")
            rj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"r_{n}_joint")
            q = rng.uniform(*m.jnt_range[lj])
            d.qpos[m.jnt_qposadr[lj]] = q
            d.qpos[m.jnt_qposadr[rj]] = sign[n] * q
        mujoco.mj_forward(m, d)
        for i in range(1, 8):
            lb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"arm_left_{i}_link")
            rb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"arm_right_{i}_link")
            np.testing.assert_allclose(M @ d.xpos[lb], d.xpos[rb], atol=1e-12)


@pytest.mark.parametrize("side", ["right", "left"])
def test_talos_frame_map_keeps_sides_and_directions(side: str, talos_robot: RobotModel) -> None:
    rm = talos_robot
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

    # TALOS world: +x forward, +y left, +z up; arm_right_* on -y.
    u, f, s = reach((out, 0, 0), (out, 0, 0))  # arm straight out to the operator's side
    assert np.sign(s[1]) == -out
    assert u[1] * -out > 0.99 and f[1] * -out > 0.99
    u, f, _ = reach((0, 0, 1), (0, 0, 1))  # straight forward
    assert u[0] > 0.99 and f[0] > 0.99
    u, f, _ = reach((0, -1, 0), (0, 0, 1))  # upper arm down, forearm forward
    assert u[2] < -0.99 and f[0] > 0.99


@pytest.mark.xfail(raises=FileNotFoundError, strict=True, reason=WAITING_FOR_COLLISION_MODEL)
def test_talos_safe_pose_is_collision_free() -> None:
    """TALOS's safe pose (talos_position.xml walk_pose arms) clears the collision model
    by more than the arming gate tolerance. Needs models/collision/talos_upperbody.json."""
    from core.self_collision import CollisionModel

    cfg = load_config(ROOT / "config" / "talos.yaml")
    tol = float(cfg["self_collision"]["gate"]["tolerance_m"])
    m = CollisionModel.load(ROOT / "models" / "collision" / "talos_upperbody.json")
    worst = min(m.group_clearance(cfg["safety"]["safe_pose"]).values())
    assert worst > tol
