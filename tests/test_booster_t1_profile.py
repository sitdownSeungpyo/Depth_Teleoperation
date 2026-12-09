"""Booster Robotics T1 simulation profile (config/booster_t1.yaml,
models/booster_t1/booster_t1_upperbody.xml).

Mirrors tests/test_talos_profile.py. Sim only: the hardware publishers stay pinned to the
UBP and must refuse the T1 IK model; the profile must start with the sim publishers; the
operator -> T1 frame map must keep sides and directions. Plus the model itself: T1's own
arm order (Shoulder_Pitch y -> Shoulder_Roll x -> Elbow_Pitch y (upper-arm twist, named
shoulder_yaw) -> Elbow_Yaw z (elbow)) and axes are kept, the left elbow re-parameterisation
keeps the source placement, the IK arm lengths are pose-independent and the IK shoulder
point (pitch / roll axis intersection) is fixed. T1 has no wrist joints: the IK wrist point
is the added massless *_hand_tip marker body.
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
from core.types import REQUIRED_LIMIT_JOINTS

ROOT = Path(__file__).resolve().parents[1]
# Measured on the generated model (models/booster_t1/README.md).
UPPER_M = 0.2076
FORE_M = 0.24646
TWIST_OFFSET_M = 0.00025  # |shoulder point - shoulder_yaw (twist) axis|


def _cfg() -> dict:
    cfg = load_config(ROOT / "config" / "booster_t1.yaml")
    cfg["robot"]["model_path"] = str(ROOT / cfg["robot"]["model_path"])
    return cfg


@pytest.fixture(scope="module")
def t1_robot() -> RobotModel:
    """One loaded T1 model for the module (the frame-map tests reset qpos and targets
    in reach())."""
    pytest.importorskip("mujoco")
    return RobotModel(dict(_cfg()["robot"]))


@pytest.fixture(scope="module")
def t1_model(t1_robot: RobotModel):  # noqa: ANN201
    return t1_robot.model


class _Pub:
    def set_target(self, command: object) -> None:
        pass


@pytest.mark.parametrize("kind", ["dynamixel", "udp", "pybullet"])
@pytest.mark.parametrize("mode", ["numik", "analytic"])
def test_t1_profile_refused_by_non_t1_publishers(kind: str, mode: str) -> None:
    with pytest.raises(ValueError, match="does not match"):
        check_publisher_model(_cfg(), kind, mode)


@pytest.mark.parametrize("kind", ["mock", "mujoco"])
def test_t1_profile_starts_numik_with_sim_publishers(kind: str) -> None:
    """Needs the self-collision registration (models/collision/booster_t1_upperbody.json,
    config/self_collision.yaml)."""
    pytest.importorskip("mujoco")
    cfg = _cfg()
    build_filter(cfg)
    # mode="numik": mock drives nothing, so its backstop uses the IK model (as run_eval).
    sc = replace(build_safety_config(cfg, 1 / 60, False, kind, mode="numik"), watchdog_thread=False)
    assert sc.self_collision is not None
    assert Path(sc.self_collision.model_path).name == "booster_t1_upperbody.json"
    step = TeleopStep(cfg, SafetyLayer(_Pub(), sc), cycle_dt=1 / 30, mode="numik", publisher_kind=kind)
    upper, fore = step._rm.link_lengths()["right"]  # noqa: SLF001
    assert upper == pytest.approx(UPPER_M, abs=1e-5) and fore == pytest.approx(FORE_M, abs=1e-5)


def test_t1_wristless_profile_builds_the_filter(t1_model) -> None:  # noqa: ANN001
    """T1 has no wrist / neck / head joints: their REQUIRED_LIMIT_JOINTS entries come from
    joint_limit.yaml (not commanded by Mode N), the safe pose (home keyframe arms with the
    roll at +-1.1 instead of +-1.4, see config/booster_t1.yaml) lies in the mechanical
    limits, and the model has only the 8 arm joints."""
    import mujoco

    cfg = _cfg()
    build_filter(cfg)  # raises on a missing REQUIRED_LIMIT_JOINTS entry
    mech = cfg["filter"]["mechanical_limits"]
    assert all(j in mech for j in REQUIRED_LIMIT_JOINTS)
    names = {mujoco.mj_id2name(t1_model, mujoco.mjtObj.mjOBJ_JOINT, j)[: -len("_joint")]
             for j in range(t1_model.njnt)}
    assert not any(n.endswith(("wrist_yaw", "wrist_pitch")) or n in ("neck_yaw", "head_pitch")
                   for n in names)
    for j, v in cfg["safety"]["safe_pose"].items():
        lo, hi = mech[j]
        assert lo <= v <= hi, j
    safe = cfg["safety"]["safe_pose"]
    assert (safe["r_shoulder_roll"], safe["l_shoulder_roll"]) == (1.1, -1.1)
    assert (safe["r_elbow"], safe["l_elbow"]) == (0.4, 0.4)


def test_t1_mechanical_limits_match_the_model(t1_model) -> None:  # noqa: ANN001
    import mujoco

    cfg = _cfg()
    m = t1_model
    mech = cfg["filter"]["mechanical_limits"]
    assert m.njnt == 8
    for j in range(m.njnt):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)[: -len("_joint")]
        lo, hi = mech[name]
        # within the model range, rounded inward by at most 1e-5 rad (never widened)
        assert m.jnt_range[j][0] <= lo <= m.jnt_range[j][0] + 1e-5, name
        assert m.jnt_range[j][1] - 1e-5 <= hi <= m.jnt_range[j][1], name


def test_t1_keeps_its_own_arm_order_and_axes(t1_model) -> None:  # noqa: ANN001
    """pitch (Shoulder_Pitch, y) -> roll (Shoulder_Roll, x) -> yaw (Elbow_Pitch, y = along
    the T-pose upper arm) -> elbow (Elbow_Yaw, z; left -z), base to tip; pitch and roll
    axes meet in the AL2 / AR2 origin (the IK shoulder point), the twist axis passes
    TWIST_OFFSET_M from it, parallel to the pitch axis at zero (T-pose singularity)."""
    import mujoco

    m = t1_model
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    for p, side, s in (("r", "right", "R"), ("l", "left", "L")):
        ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{p}_{n}_joint")
               for n in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow")]
        bodies = [int(m.jnt_bodyid[j]) for j in ids]
        assert [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in bodies] == [
            f"A{s}1", f"A{s}2", f"A{s}3", f"{side}_hand_link"]
        for parent, child in pairwise(bodies):
            assert int(m.body_parentid[child]) == parent  # one chain, in this order
        np.testing.assert_allclose(m.jnt_axis[ids[0]], [0, 1, 0])
        np.testing.assert_allclose(m.jnt_axis[ids[1]], [1, 0, 0])
        np.testing.assert_allclose(m.jnt_axis[ids[2]], [0, 1, 0])
        np.testing.assert_allclose(m.jnt_axis[ids[3]], [0, 0, 1] if p == "r" else [0, 0, -1])
        # world axes at zero (AL1 / AR1 are tilted 0.00088 rad about y in the source)
        np.testing.assert_allclose(d.xaxis[ids[0]], [0, 1, 0], atol=1e-3)
        np.testing.assert_allclose(d.xaxis[ids[1]], [1, 0, 0], atol=1e-3)
        np.testing.assert_allclose(d.xaxis[ids[2]], [0, 1, 0], atol=1e-3)
        sh = d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"A{s}2")]
        off = [float(np.linalg.norm(np.cross(sh - d.xanchor[j], d.xaxis[j]))) for j in ids[:3]]
        assert off[0] < 1e-9 and off[1] < 1e-9
        assert off[2] == pytest.approx(TWIST_OFFSET_M, abs=1e-7)
        assert abs(float(d.xaxis[ids[0]] @ d.xaxis[ids[2]])) == pytest.approx(1.0, abs=1e-12)


def test_t1_model_matches_the_menagerie_source_kinematics(t1_model) -> None:  # noqa: ANN001
    """Canonical left elbow q places every body as T1 at -q: the source hinge (axis +z)
    with its axis negated and range [-2.44, 0] negated / swapped, no body rotation added;
    the right elbow is the source joint; the actuators inherit the (new) joint range."""
    import mujoco

    m = t1_model
    for p in "rl":
        j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{p}_elbow_joint")
        np.testing.assert_allclose(m.jnt_range[j], [0.0, 2.44])
        b = int(m.jnt_bodyid[j])
        np.testing.assert_allclose(m.body_quat[b], [1, 0, 0, 0])
        a = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{p}_elbow_act")
        np.testing.assert_allclose(m.actuator_ctrlrange[a], [0.0, 2.44])
    for side in ("left", "right"):
        t = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{side}_hand_tip")
        assert m.body_mass[t] == 0.0 and m.body_jntnum[t] == 0 and m.body_geomnum[t] == 0


def test_t1_elbow_is_straight_at_zero_and_flexes_forward(t1_model) -> None:  # noqa: ANN001
    """0 = straight (forearm along the T-pose upper arm); + flexes the forearm toward +x
    (forward) on both sides."""
    import mujoco

    m = t1_model
    d = mujoco.MjData(m)
    for side, p in (("right", "r"), ("left", "l")):
        ej = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{p}_elbow_joint")
        e, w = (mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{side}_{n}")
                for n in ("hand_link", "hand_tip"))
        for q, fx in ((0.0, 0.0), (1.5, 0.997495)):
            d.qpos[:] = 0.0
            d.qpos[m.jnt_qposadr[ej]] = q
            mujoco.mj_forward(m, d)
            f = (d.xpos[w] - d.xpos[e]) / np.linalg.norm(d.xpos[w] - d.xpos[e])
            assert f[0] == pytest.approx(fx, abs=1e-5)


def test_t1_arm_points_are_pose_independent(t1_model) -> None:  # noqa: ANN001
    """|elbow - shoulder| and |wrist - elbow| (the configured bodies) do not depend on
    the four IK joints, and the shoulder point does not move (random poses within the
    joint ranges)."""
    import mujoco

    cfg = _cfg()
    m = t1_model
    d = mujoco.MjData(m)
    rng = np.random.default_rng(7)
    for arm in cfg["robot"]["arms"].values():
        ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in arm["joints"]]
        sb, eb, wb = (mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, arm[k])
                      for k in ("shoulder_body", "elbow_body", "wrist_body"))
        d.qpos[:] = 0.0
        mujoco.mj_forward(m, d)
        sh0 = d.xpos[sb].copy()
        up, fo = [], []
        for _ in range(100):
            d.qpos[:] = 0.0
            for j in ids:
                d.qpos[m.jnt_qposadr[j]] = rng.uniform(*m.jnt_range[j])
            mujoco.mj_forward(m, d)
            up.append(np.linalg.norm(d.xpos[eb] - d.xpos[sb]))
            fo.append(np.linalg.norm(d.xpos[wb] - d.xpos[eb]))
            assert np.linalg.norm(d.xpos[sb] - sh0) < 1e-12
        assert max(up) - min(up) < 1e-9 and max(fo) - min(fo) < 1e-9
        assert up[0] == pytest.approx(UPPER_M, abs=1e-5) and fo[0] == pytest.approx(FORE_M, abs=1e-9)


def test_t1_left_right_mirror(t1_model) -> None:  # noqa: ANN001
    """The right arm is the left mirrored about the sagittal plane (y -> -y): with
    q_r = -q_l for roll (x axis) and q_r = q_l for pitch / twist (y axes) and the
    canonical elbow, every right arm body is at the mirrored left body position."""
    import mujoco

    m = t1_model
    d = mujoco.MjData(m)
    sign = {"shoulder_pitch": 1.0, "shoulder_roll": -1.0, "shoulder_yaw": 1.0, "elbow": 1.0}
    rng = np.random.default_rng(3)
    M = np.diag([1.0, -1.0, 1.0])
    for n, s in sign.items():
        lj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"l_{n}_joint")
        rj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"r_{n}_joint")
        np.testing.assert_allclose(np.sort(s * m.jnt_range[lj]), m.jnt_range[rj])
    pairs = [(f"AL{i}", f"AR{i}") for i in (1, 2, 3)] + [
        (f"left_{n}", f"right_{n}") for n in ("hand_link", "hand_tip")]
    for _ in range(50):
        d.qpos[:] = 0.0
        for n, s in sign.items():
            lj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"l_{n}_joint")
            rj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"r_{n}_joint")
            q = rng.uniform(*m.jnt_range[lj])
            d.qpos[m.jnt_qposadr[lj]] = q
            d.qpos[m.jnt_qposadr[rj]] = s * q
        mujoco.mj_forward(m, d)
        for ln, rn in pairs:
            lb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, ln)
            rb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, rn)
            np.testing.assert_allclose(M @ d.xpos[lb], d.xpos[rb], atol=1e-12)


@pytest.mark.parametrize("side", ["right", "left"])
def test_t1_frame_map_keeps_sides_and_directions(side: str, t1_robot: RobotModel) -> None:
    """Seeded from safety.safe_pose (home keyframe arms, roll +-1.1), not qpos0: T1's zero pose is a
    T-pose where the pitch and twist axes coincide, and a straight-forward reach seeded
    there stops at the joint limits (28 deg off, IK probe in models/booster_t1/README.md)."""
    import mujoco

    rm = t1_robot
    safe = _cfg()["safety"]["safe_pose"]
    out = 1.0 if side == "right" else -1.0  # operator frame T: +x = operator's right

    def reach(d_upper: tuple[float, float, float], d_fore: tuple[float, float, float]) -> tuple:
        sh = np.array([0.18 * out, 0.0, 0.0])
        el = sh + 0.28 * np.asarray(d_upper, float)
        wr = el + 0.25 * np.asarray(d_fore, float)
        rm.data.qpos[:] = rm.model.qpos0
        for n, v in safe.items():
            j = mujoco.mj_name2id(rm.model, mujoco.mjtObj.mjOBJ_JOINT, n + "_joint")
            if j >= 0:
                rm.data.qpos[rm.model.jnt_qposadr[j]] = v
        mujoco.mj_forward(rm.model, rm.data)
        rm._last_targets = {}  # noqa: SLF001
        for _ in range(30):  # warm-started frames, as the pipeline runs it
            rm.solve_arm(side, sh, el, wr)
        ik = rm.arms[side].ik
        s, e, w = (ik.body_pos(rm.data, n) for n in ("shoulder", "elbow", "wrist"))
        return (e - s) / np.linalg.norm(e - s), (w - e) / np.linalg.norm(w - e), s

    # T1 world: +x forward, +y left, +z up; AR* (right arm) on -y.
    u, f, s = reach((out, 0, 0), (out, 0, 0))  # arm straight out to the operator's side
    assert np.sign(s[1]) == -out
    assert u[1] * -out > 0.99 and f[1] * -out > 0.99
    # Straight forward and straight down need roll +-1.57 (upper arm along the trunk side);
    # the IK-only roll limit (+-1.2, config/booster_t1.yaml robot.joint_limits) keeps the upper
    # arm >= 90 deg - 1.2 rad (21.25 deg) out from the trunk side: direction cosine <= sin(1.2).
    cap = float(np.sin(1.2)) - 1e-3
    u, f, _ = reach((0, 0, 1), (0, 0, 1))  # straight forward (forearm measured 0.968)
    assert u[0] > cap and f[0] > 0.96
    u, f, _ = reach((0, -1, 0), (0, 0, 1))  # upper arm down, forearm forward
    assert u[2] < -cap and f[0] > 0.99


def test_t1_arms_down_then_forward_does_not_stall_with_avoidance(t1_model) -> None:  # noqa: ANN001
    """Scripted operator through TeleopStep + SafetyLayer (mock publisher, avoidance and
    backstop on, 30 Hz): arms hanging 1 s, a 1 s move to both arms straight forward, held
    1 s. Without the IK-only shoulder-roll limit (config/booster_t1.yaml robot.joint_limits,
    right <= 1.2 / left >= -1.2) the arm stopped near roll 1.2 / pitch 0, 85.94 deg off the
    forward direction (T1's forward solution, roll 1.566, is -0.5 mm from the trunk capsules).
    With it: 21.25 deg off at the end (the roll cap's tilt), +23.5 / +23.7 mm clearance
    (models/booster_t1/README.md)."""
    import mujoco

    from core.self_collision import CollisionModel
    from core.types import SkeletonFrame

    cfg = _cfg()
    dt = 1 / 30
    clock = [0.0]

    class Pub:
        def __init__(self) -> None:
            self.sent: list[dict[str, float]] = []

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def set_target(self, command) -> None:  # noqa: ANN001
            self.sent.append(dict(command.positions))

    pub = Pub()
    sc = replace(build_safety_config(cfg, dt, False, "mock", mode="numik"), watchdog_thread=False)
    assert sc.self_collision is not None and cfg["self_collision"]["avoidance"]["enabled"]
    safety = SafetyLayer(pub, sc, None, clock=lambda: clock[0])
    step = TeleopStep(cfg, safety, cycle_dt=dt, mode="numik", publisher_kind="mock")
    safety.start()
    # Camera frame (+x image right = operator's left, +y down, +z away); operator faces the camera.
    sh = {"right": np.array([-0.18, 0.0, 2.0]), "left": np.array([0.18, 0.0, 2.0])}
    down, fwd = np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, -1.0])
    try:
        for i in range(90):
            clock[0] = i * dt
            s = min(max((i - 30) / 30, 0.0), 1.0)
            d = (1 - s) * down + s * fwd
            d = d / np.linalg.norm(d)
            kp = {"head": np.array([0.0, -0.3, 2.0]), "left_hip": np.array([0.12, 0.5, 2.0]),
                  "right_hip": np.array([-0.12, 0.5, 2.0])}
            for side, p in sh.items():
                kp[f"{side}_shoulder"] = p
                kp[f"{side}_elbow"] = p + 0.28 * d
                kp[f"{side}_wrist"] = p + 0.53 * d
            res = step.on_frame(SkeletonFrame(timestamp=clock[0], keypoints=kp,
                                              confidence={k: 0.9 for k in kp}),
                                now=clock[0], gravity_up=None)
            assert res.stage == "cmd", (i, res.stage)
            safety.watchdog_tick()
    finally:
        safety.stop()
    last = pub.sent[-1]
    assert last["r_shoulder_roll"] <= 1.2 + 1e-9 and last["l_shoulder_roll"] >= -1.2 - 1e-9
    m = t1_model
    data = mujoco.MjData(m)
    for j, v in last.items():
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j + "_joint")
        if jid >= 0:
            data.qpos[m.jnt_qposadr[jid]] = v
    mujoco.mj_kinematics(m, data)
    for side, s_ in (("right", "R"), ("left", "L")):
        u = (data.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{side}_hand_link")]
             - data.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"A{s_}2")])
        err = float(np.degrees(np.arccos(np.clip(u[0] / np.linalg.norm(u), -1.0, 1.0))))
        assert err < 25.0, (side, err)  # T1 world +x = forward; stalled: 85.94 deg
    cm = CollisionModel.load(ROOT / "models" / "collision" / "booster_t1_upperbody.json")
    margin = float(cfg["self_collision"]["avoidance"]["margin_m"])
    assert min(cm.group_clearance(last).values()) >= margin


def test_t1_safe_pose_keeps_the_avoidance_margin() -> None:
    """T1's safe pose clears the body and the other arm by at least the avoidance margin, so
    avoidance leaves it unchanged (as G1's / Apollo's). Measured on
    models/collision/booster_t1_upperbody.json: worst group clearance +22.4 mm (right) /
    +22.9 mm (left), upper arm vs trunk. Upstream `home` (roll +-1.4) gives only +2.5 / +2.6 mm
    (upper arm mesh 13.9 mm from the trunk mesh), hence roll +-1.1 (config/booster_t1.yaml)."""
    from core.self_collision import CollisionModel

    cfg = load_config(ROOT / "config" / "booster_t1.yaml")
    margin = float(cfg["self_collision"]["avoidance"]["margin_m"])
    m = CollisionModel.load(ROOT / "models" / "collision" / "booster_t1_upperbody.json")
    assert min(m.group_clearance(cfg["safety"]["safe_pose"]).values()) >= margin
