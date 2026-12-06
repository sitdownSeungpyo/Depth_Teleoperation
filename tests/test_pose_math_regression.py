"""Regression tests for the human-pose -> robot-joint math (audit fixes).

Offline and deterministic (seeded RNGs). Covers: aligner handedness (T = +x
right, +y up, +z FORWARD), exact analytic decomposition on both repo models
(FK reproduces upper-arm / forearm / palm directions), left/right sign table,
numerical IK on reachable targets and at the hanging-arm stall, rest-offset
policy, _wrap_pi, zero/conf-0 keypoint rejection, HaMeR crop normalisation.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from core.aligner import AlignedFrame, AlignmentError, align_to_torso
from core.retarget import (
    Calibration,
    CalibrationCollector,
    RobotGeometry,
    _wrap_pi,
    retarget_arm,
    retarget_full_upper_body,
)
from core.types import SkeletonFrame

mujoco = pytest.importorskip("mujoco")

from core.robot_model import RobotModel  # noqa: E402

UP_CAM = np.array([0.0, -1.0, 0.0])
Z0 = 2.0
# T -> model world. upperbody_sim: root euler (pi/2,0,0). ubp: (-z, -x, y), forced
# by ubp's elbow axis (+y_ubp flexes the forearm toward -x_ubp = forward).
MODELS = {
    "upperbody_sim": ("models/upperbody_sim.xml", np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float),
                      "{p}_shoulder_pitch_link"),
    "ubp": ("models/ubp.xml", np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]], float),
            "{p}_shoulder_pr_link"),
}
ARM_JOINTS = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow")
ALL_ARM_JOINTS = ARM_JOINTS + ("wrist_yaw", "wrist_pitch")


def _rot(axis, angle: float) -> np.ndarray:
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * (k @ k)


def _ang(a: np.ndarray, b: np.ndarray) -> float:
    c = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


class _Fk:
    def __init__(self, kin: str) -> None:
        path, self.M, self.sh_body = MODELS[kin]
        self.m = mujoco.MjModel.from_xml_path(path)
        self.d = mujoco.MjData(self.m)
        mujoco.mj_forward(self.m, self.d)
        self.hand0 = {p: self.d.xmat[self._b(f"{p}_hand_link")].reshape(3, 3).copy() for p in "rl"}

    def _b(self, n: str) -> int:
        return mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, n)

    def run(self, joints: dict[str, float]) -> None:
        self.d.qpos[:] = 0
        for name, v in joints.items():
            jid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, f"{name}_joint")
            if jid >= 0:
                self.d.qpos[self.m.jnt_qposadr[jid]] = v
        mujoco.mj_forward(self.m, self.d)

    def dirs(self, p: str) -> tuple[np.ndarray, np.ndarray]:
        """(upper-arm, forearm) directions mapped back into T."""
        s = self.d.xpos[self._b(self.sh_body.format(p=p))]
        e = self.d.xpos[self._b(f"{p}_elbow_link")]
        w = self.d.xpos[self._b(f"{p}_hand_link")]
        return self.M.T @ (e - s), self.M.T @ (w - e)

    def hand_frame(self, p: str, local_t: np.ndarray) -> np.ndarray:
        """A zero-pose T direction carried by the hand body, back in T."""
        r = self.d.xmat[self._b(f"{p}_hand_link")].reshape(3, 3)
        return self.M.T @ (r @ self.hand0[p].T @ (self.M @ local_t))


def _anatomical(rng: np.random.Generator, side: str):
    """Random anatomical right-arm pose in T (mirrored in x for the left):
    upper arm u, forearm f, palm-across p, hand direction h."""
    flex, abd, tw, el = (math.radians(rng.uniform(0, 120)), math.radians(rng.uniform(10, 80)),
                         math.radians(rng.uniform(-40, 40)), math.radians(rng.uniform(20, 130)))
    fwd, out, up = np.array([0, 0, 1.0]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    rs = _rot(-out, flex) @ _rot(fwd, abd) @ _rot(-up, tw)
    re = rs @ _rot(-out, el)
    u, f = rs @ (-up), re @ (-up)
    p = _rot(f, math.radians(rng.uniform(-80, 80))) @ (re @ out)  # forearm twist
    h = _rot(p, math.radians(rng.uniform(-50, 50))) @ f  # wrist flexion
    if side == "left":
        u, f, p, h = (v * np.array([-1.0, 1, 1]) for v in (u, f, p, h))
    return u, f, p, h


def _arm_frame(side: str, u, f, p=None, h=None) -> AlignedFrame:
    sh = np.array([0.18 if side == "right" else -0.18, 0.0, 0.0])
    e = sh + 0.29 * u
    w = e + 0.26 * f
    kp = {f"{side}_shoulder": sh, f"{side}_elbow": e, f"{side}_wrist": w}
    if p is not None:
        kp[f"{side}_hand_middle_mcp"] = w + 0.08 * h
        kp[f"{side}_hand_index_mcp"] = w + 0.07 * h + 0.02 * p
        kp[f"{side}_hand_pinky_mcp"] = w + 0.07 * h - 0.02 * p
    return AlignedFrame(kp, np.eye(3), (0.0, 0.0, 0.0))


# ------------------------------------------------------------------ aligner
def _camera_operator(r_elbow: np.ndarray, r_wrist: np.ndarray) -> SkeletonFrame:
    """Camera optical frame (x right, y down, z away); operator 2 m away facing
    the camera, so his right shoulder is at image-left (-x) and his forward is -z."""
    kp = {
        "head": np.array([0, -0.30, Z0]),
        "right_shoulder": np.array([-0.18, 0.0, Z0]),
        "left_shoulder": np.array([0.18, 0.0, Z0]),
        "right_hip": np.array([-0.10, 0.50, Z0]),
        "left_hip": np.array([0.10, 0.50, Z0]),
        "left_elbow": np.array([0.18, 0.26, Z0]),
        "left_wrist": np.array([0.18, 0.50, Z0]),
        "right_elbow": r_elbow,
        "right_wrist": r_wrist,
    }
    return SkeletonFrame(0.0, kp, {k: 1.0 for k in kp})


RS = np.array([-0.18, 0.0, Z0])
CURL = (RS + [0, 0.26, 0], RS + [0, 0.26, -0.24])  # upper arm down, forearm toward camera
REACH = (RS + [0, 0, -0.26], RS + [0, 0, -0.50])  # straight arm toward camera


@pytest.mark.parametrize("gravity", [None, UP_CAM])
def test_camera_forward_curl_points_forearm_to_plus_z(gravity) -> None:
    a = align_to_torso(_camera_operator(*CURL), gravity_up=gravity)
    k = a.keypoints
    fore = k["right_wrist"] - k["right_elbow"]
    upper = k["right_elbow"] - k["right_shoulder"]
    assert fore[2] > 0.2 and abs(fore[0]) < 1e-9 and abs(fore[1]) < 1e-9
    assert upper[1] < -0.2
    assert np.linalg.det(a.rotation) == pytest.approx(1.0)


def test_camera_forward_curl_numik_forearm_error_below_5_deg() -> None:
    from core.config import load_config

    cfg = dict(load_config("config/ubp.yaml")["robot"])
    rm = RobotModel(cfg)
    k = align_to_torso(_camera_operator(*CURL), gravity_up=UP_CAM).keypoints
    for _ in range(10):
        rm.solve_arm("right", k["right_shoulder"], k["right_elbow"], k["right_wrist"])
    ik = rm.arms["right"].ik
    s, e, w = (ik.body_pos(rm.data, n) for n in ("shoulder", "elbow", "wrist"))
    R = rm.frame_R
    assert _ang(e - s, R @ (k["right_elbow"] - k["right_shoulder"])) < 5.0
    assert _ang(w - e, R @ (k["right_wrist"] - k["right_elbow"])) < 5.0


@pytest.mark.parametrize("kin", list(MODELS))
def test_camera_forward_reach_analytic_pitch_moves_arm_forward_on_model(kin: str) -> None:
    a = align_to_torso(_camera_operator(*REACH), gravity_up=UP_CAM)
    out = retarget_arm(a, "right", RobotGeometry(0.25, 0.25, (0, 0, 0), kinematics=kin),
                       Calibration(0.5))
    fk = _Fk(kin)
    # shoulder pitch alone (roll/yaw/elbow at 0) must swing the arm toward +z_T
    # on ubp (pure flexion axis); on upperbody_sim pitch is a vertical azimuth,
    # so check the full command instead.
    if kin == "ubp":
        assert out["r_shoulder_pitch"] == pytest.approx(-math.pi / 2, abs=1e-9)
        fk.run({"r_shoulder_pitch": out["r_shoulder_pitch"]})
    else:
        fk.run(out)
    upper, _ = fk.dirs("r")
    assert _ang(upper, np.array([0, 0, 1.0])) < 1e-3


@pytest.mark.parametrize("kin", list(MODELS))
@pytest.mark.parametrize("side", ["right", "left"])
def test_analytic_fk_reproduces_random_bent_poses(kin: str, side: str) -> None:
    fk = _Fk(kin)
    geo = RobotGeometry(0.25, 0.25, (0, 0, 0), kinematics=kin)
    rng = np.random.default_rng(20261129 + (side == "left"))
    p = side[0]
    worst = np.zeros(4)
    for _ in range(200):
        u, f, palm, h = _anatomical(rng, side)
        out = retarget_arm(_arm_frame(side, u, f, palm, h), side, geo, Calibration(0.55))
        fk.run(out)
        uu, ff = fk.dirs(p)
        # palm-across: zero-pose palm-across (= +-x_T) carried by the hand body
        p0 = np.array([1.0 if side == "right" else -1.0, 0, 0])
        palm_fk = fk.hand_frame(p, p0)
        palm_perp = palm - np.dot(palm, f) * f
        # hand direction: only flexion about the wrist-pitch axis is representable
        h_fk = fk.hand_frame(p, np.array([0, -1.0, 0]))
        h_flex = h - np.dot(h, palm_fk) * palm_fk
        worst = np.maximum(worst, [_ang(uu, u), _ang(ff, f), _ang(palm_fk, palm_perp),
                                   _ang(h_fk, h_flex)])
    assert worst[0] < 0.5 and worst[1] < 0.5, worst
    assert worst[2] < 0.5 and worst[3] < 0.5, worst


@pytest.mark.parametrize("kin", list(MODELS))
def test_left_right_sign_table(kin: str) -> None:
    """Moving only the left arm changes only l_* joints, with the same signs
    the right arm gets for the mirrored motion for pitch/roll/elbow (both repo
    models mirror those axes between the arms) and the OPPOSITE sign for
    shoulder yaw (both models use the same yaw axis vector for both arms, so a
    mirrored motion is a yaw of the other sign; only visible once the
    straight-arm yaw reference made it nonzero)."""
    geo = RobotGeometry(0.25, 0.25, (0, 0, 0), kinematics=kin)
    cal = Calibration(0.55)

    def frame(l_u, l_f):
        r_sh, l_sh = np.array([0.18, 0, 0]), np.array([-0.18, 0, 0])
        kp = {
            "right_shoulder": r_sh, "right_elbow": r_sh + [0.01, -0.29, 0.02],
            "right_wrist": r_sh + [0.02, -0.29, 0.28],
            "left_shoulder": l_sh, "left_elbow": l_sh + 0.29 * l_u,
            "left_wrist": l_sh + 0.29 * l_u + 0.26 * l_f,
        }
        return AlignedFrame(kp, np.eye(3), (0, 0, 0))

    down = np.array([0, -1.0, 0])
    rest = retarget_full_upper_body(frame(down, down), geo, cal)
    fk = _Fk(kin)
    motions = {
        "forward_reach": (np.array([0, 0, 1.0]), np.array([0, 0, 1.0])),
        "side_raise": (np.array([-1.0, 0, 0]), np.array([-1.0, 0, 0])),
        "curl": (down, np.array([0, 0, 1.0])),
    }
    for name, (lu, lf) in motions.items():
        moved = retarget_full_upper_body(frame(lu, lf), geo, cal)
        for j, v in moved.items():
            if not j.startswith("l_"):
                assert v == pytest.approx(rest[j], abs=1e-12), (name, j)
        mirrored = retarget_arm(
            AlignedFrame({"right_shoulder": np.zeros(3), "right_elbow": 0.29 * lu * [-1, 1, 1],
                          "right_wrist": 0.29 * lu * [-1, 1, 1] + 0.26 * lf * [-1, 1, 1]},
                         np.eye(3), (0, 0, 0)), "right", geo, cal)
        for j in ARM_JOINTS:
            sign = -1.0 if j == "shoulder_yaw" else 1.0
            d = math.remainder(moved[f"l_{j}"] - sign * mirrored[f"r_{j}"], 2 * math.pi)
            assert abs(d) < 1e-9, (name, j, moved[f"l_{j}"], mirrored[f"r_{j}"])
        fk.run({k: v for k, v in moved.items() if k.startswith("l_")})
        uu, ff = fk.dirs("l")
        assert _ang(uu, lu) < 1e-3 and _ang(ff, lf) < 1e-3, name
    assert moved["l_elbow"] == pytest.approx(math.pi / 2, abs=1e-9)  # curl: + = flex
    side = retarget_full_upper_body(frame(*motions["side_raise"]), geo, cal)
    assert side["l_shoulder_roll"] == pytest.approx(math.pi / 2, abs=1e-9)  # + = abduct


def test_hanging_and_tpose_singularities_are_deterministic() -> None:
    for kin in MODELS:
        geo = RobotGeometry(0.25, 0.25, (0, 0, 0), kinematics=kin)
        for u in (np.array([0, -1.0, 0]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0])):
            out = retarget_arm(_arm_frame("right", u, u), "right", geo, Calibration(0.55))
            again = retarget_arm(_arm_frame("right", u, u), "right", geo, Calibration(0.55))
            assert all(math.isfinite(v) for v in out.values())
            assert out == again  # stateless: straight-arm yaw = the YAW_REF_DIR reference
            assert out["r_elbow"] == pytest.approx(0.0, abs=1e-7)
    hang = retarget_arm(_arm_frame("right", np.array([0, -1.0, 0]), np.array([0, -1.0, 0])),
                        "right", RobotGeometry(0.25, 0.25, (0, 0, 0)), Calibration(0.55))
    assert all(abs(v) < 1e-7 for v in hang.values())  # zero pose == arms hanging


def test_numik_reachable_targets_and_hanging_stall() -> None:
    from core.config import load_config

    cfg = dict(load_config("config/ubp.yaml")["robot"])
    cfg["ik"] = {**cfg["ik"], "max_target_step_m": 0.0}
    rm = RobotModel(cfg)
    ik = rm.arms["right"].ik
    rng = np.random.default_rng(5)
    errs = []
    for _ in range(40):  # targets from FK of random in-limit joint configs
        q = [rng.uniform(-1.2, 1.2), rng.uniform(0.2, 1.4), rng.uniform(-1.0, 1.0),
             rng.uniform(0.3, 2.0)]
        rm.data.qpos[ik.qadr] = q
        mujoco.mj_forward(rm.model, rm.data)
        s, e, w = (ik.body_pos(rm.data, n) for n in ("shoulder", "elbow", "wrist"))
        el, wr = rm.frame_R.T @ (e - s), rm.frame_R.T @ (w - s)
        rm.data.qpos[ik.qadr] = 0.0
        for _ in range(4):
            rm.solve_arm("right", np.zeros(3), el, wr)
        s2, e2, w2 = (ik.body_pos(rm.data, n) for n in ("shoulder", "elbow", "wrist"))
        errs.append(max(_ang(e2 - s2, e - s), _ang(w2 - e2, w - e)))
    assert float(np.median(errs)) < 0.5 and max(errs) < 5.0, sorted(errs)[-5:]
    # Hanging-arm stall (q = 0, straight forward / backward target): resolves.
    for zsign in (1.0, -1.0):
        rm2 = RobotModel(cfg)
        el, wr = np.array([0, 0, zsign * 0.3]), np.array([0, 0, zsign * 0.57])
        for _ in range(3):
            rm2.solve_arm("right", np.zeros(3), el, wr)
        ik2 = rm2.arms["right"].ik
        s, e = ik2.body_pos(rm2.data, "shoulder"), ik2.body_pos(rm2.data, "elbow")
        assert _ang(e - s, rm2.frame_R @ el) < 1.0, zsign


# ------------------------------------------------------------- calibration
def test_rest_offsets_only_elbow_wrist_pitch_and_well_conditioned() -> None:
    rng = np.random.default_rng(4)

    def rest_frame(noise_el: float) -> AlignedFrame:
        kp = {}
        for side, sx in (("right", 1), ("left", -1)):
            sh = np.array([0.18 * sx, 0, 0.0])
            kp[f"{side}_shoulder"] = sh
            kp[f"{side}_elbow"] = sh + [0, -0.28, 0.02] + rng.normal(0, 0.01, 3)
            kp[f"{side}_wrist"] = sh + [0, -0.55, 0.08] + rng.normal(0, noise_el, 3)
        return AlignedFrame(kp, np.eye(3), (0, 0, 0))

    c = CalibrationCollector(30)
    for _ in range(30):
        c.push(rest_frame(0.01))
    cal = c.finalise(robot=RobotGeometry(0.25, 0.25, (0, 0, 0)))
    assert set(cal.rest_offsets) == {"r_elbow", "l_elbow"}
    assert all(0.0 < v < 0.5 for v in cal.rest_offsets.values())
    # wildly noisy wrist -> elbow offset ill-conditioned -> dropped
    c2 = CalibrationCollector(30)
    for _ in range(30):
        c2.push(rest_frame(0.15))
    assert c2.finalise(robot=RobotGeometry(0.25, 0.25, (0, 0, 0))).rest_offsets == {}


# -------------------------------------------------------------- misc fixes
def test_wrap_pi_half_open_interval() -> None:
    assert _wrap_pi(math.pi) == math.pi
    assert _wrap_pi(-math.pi) == math.pi
    assert _wrap_pi(3 * math.pi) == pytest.approx(math.pi)
    assert _wrap_pi(-0.5) == -0.5
    assert math.isnan(_wrap_pi(float("nan")))


def test_zero_or_conf0_shoulder_raises_alignment_error() -> None:
    f = _camera_operator(*CURL)
    f.keypoints["right_shoulder"] = np.zeros(3)
    with pytest.raises(AlignmentError):
        align_to_torso(f, gravity_up=UP_CAM)
    f = _camera_operator(*CURL)
    f.confidence["right_shoulder"] = 0.0
    with pytest.raises(AlignmentError):
        align_to_torso(f, gravity_up=UP_CAM)


def test_head_pitch_follows_forward_lean_with_model_sign() -> None:
    # operator leans forward 20 deg (head toward the camera)
    lean = _rot(np.array([1.0, 0, 0]), math.radians(20))
    base = _camera_operator(*CURL)
    hip = np.array([0, 0.5, Z0])
    kp = {k: hip + lean @ (v - hip) for k, v in base.keypoints.items()}
    a = align_to_torso(SkeletonFrame(0.0, kp, base.confidence), gravity_up=UP_CAM)
    ubp = retarget_full_upper_body(a, RobotGeometry(0.25, 0.25, (0, 0, 0)), Calibration(0.55))
    sim = retarget_full_upper_body(
        a, RobotGeometry(0.25, 0.25, (0, 0, 0), kinematics="upperbody_sim"), Calibration(0.55))
    assert ubp["head_pitch"] == pytest.approx(math.radians(20), abs=1e-3)
    assert sim["head_pitch"] == pytest.approx(-math.radians(20), abs=1e-3)
    # ubp head_pitch axis: + must tilt the face (forward = +z_T) downward
    fk = _Fk("ubp")
    fk.run({"head_pitch": ubp["head_pitch"]})
    r = fk.d.xmat[fk._b("head_link")].reshape(3, 3)
    face = fk.M.T @ (r @ (fk.M @ np.array([0, 0, 1.0])))
    assert face[1] < -0.3


def test_hamer_crop_normalisation_is_single() -> None:
    from tracker.hamer_hand_backend import HamerHandBackend

    mean_rgb = np.round(255.0 * np.array([0.485, 0.456, 0.406])).astype(np.uint8)
    crop = np.broadcast_to(mean_rgb, (8, 8, 3)).copy()
    out = HamerHandBackend._normalize_crop(crop)
    assert out.shape == (3, 8, 8) and out.dtype == np.float32
    assert float(np.abs(out).max()) < 0.01
    grey = HamerHandBackend._normalize_crop(np.full((4, 4, 3), 128, np.uint8))
    assert -0.5 < float(grey.mean()) < 0.5  # double normalisation gave ~ -2.0


def test_mode_n_skips_conf0_arm() -> None:
    from dataclasses import replace

    from core.config import load_config
    from core.safety import SafetyLayer
    from core.teleop_step import TeleopStep, build_safety_config
    from publisher.mock_publisher import MockPublisher

    cfg = load_config(Path("config/ubp.yaml"))
    safety = SafetyLayer(
        publisher=MockPublisher(),
        config=replace(build_safety_config(cfg, 1 / 30, False, "mock"), watchdog_thread=False),
        clock=lambda: 0.0,
    )
    step = TeleopStep(cfg, safety, mode="numik", publisher_kind="mock")
    f = _camera_operator(*CURL)
    f.confidence["left_elbow"] = 0.0  # rejected but with stale nonzero coordinates
    res = step.on_frame(f, now=0.0, gravity_up=UP_CAM)
    assert res.stage == "cmd"
    assert any(j.startswith("r_") for j in res.raw_targets)
    assert not any(j.startswith("l_") for j in res.raw_targets)


def test_joint_limit_policy_ik_matches_filter_soft_limits() -> None:
    from core.config import apply_joint_limit_policy, load_config

    cfg = load_config("config/ubp.yaml")
    jl = cfg["robot"]["joint_limits"]
    factor = float(cfg["filter"]["joint_limits_factor"])
    for joint, (lo, hi) in cfg["filter"]["mechanical_limits"].items():
        assert jl[joint][0] >= lo * factor - 1e-12 and jl[joint][1] <= hi * factor + 1e-12, joint
    assert jl["r_elbow"] == [0.0, 2.79 * 0.9]  # was IK 0..2.79 vs filter 0..2.511
    assert jl["r_shoulder_yaw"] == [-1.57, 1.57]  # IK-only tightening kept
    rm = RobotModel(dict(cfg["robot"]))
    hi = dict(zip(rm.arms["right"].ik.joint_names, rm.arms["right"].ik.hi))
    assert hi["r_elbow_joint"] == pytest.approx(2.511)
    with pytest.raises(ValueError):
        apply_joint_limit_policy({"robot": {"joint_limits": {"r_elbow": [2.6, 2.7]}},
                                  "filter": {"joint_limits_factor": 0.9,
                                             "mechanical_limits": {"r_elbow": [0.0, 2.79]}}})


def test_numik_status_converged_and_stationary() -> None:
    from core.config import load_config

    cfg = dict(load_config("config/ubp.yaml")["robot"])
    cfg["ik"] = {**cfg["ik"], "max_target_step_m": 0.0, "max_iters": 200}
    rm = RobotModel(cfg)
    ik = rm.arms["right"].ik
    # reachable: hanging arm, forearm forward -> converged within pos_tol
    rm.solve_arm("right", np.zeros(3), np.array([0, -0.3, 0]), np.array([0, -0.3, 0.27]))
    assert ik.last_status == "converged"
    # out of reach: forearm folded back past the elbow limit (2.511 rad)
    folded = _rot(np.array([-1.0, 0, 0]), 3.0) @ np.array([0, -1.0, 0])
    rm.solve_arm("right", np.zeros(3), np.array([0, -0.3, 0]), np.array([0, -0.3, 0]) + 0.27 * folded)
    assert ik.last_status == "stationary"
    q = dict(zip(ik.joint_names, rm.data.qpos[ik.qadr]))
    assert q["r_elbow_joint"] == pytest.approx(2.511, abs=1e-6)  # closest reachable


def test_mode_n_refuses_publisher_driving_another_robot() -> None:
    """config/ubp.yaml: IK model upperbody_sim, publishers drive ubp. Mode N
    joint values must not be sent to a different robot (ValueError at startup)."""
    import copy
    from dataclasses import replace

    from core.config import load_config
    from core.safety import SafetyLayer
    from core.teleop_step import (
        TeleopStep,
        build_safety_config,
        check_numik_publisher,
        publisher_model_name,
    )
    from publisher.mock_publisher import MockPublisher

    cfg = load_config(Path("config/ubp.yaml"))
    assert publisher_model_name(cfg, "mock") is None
    assert {publisher_model_name(cfg, k) for k in ("pybullet", "mujoco", "dynamixel")} == {"ubp"}
    check_numik_publisher(cfg, "mock")
    for kind in ("pybullet", "mujoco", "dynamixel", "udp"):
        with pytest.raises(ValueError):
            check_numik_publisher(cfg, kind)
        safety = SafetyLayer(publisher=MockPublisher(),
                             config=replace(build_safety_config(cfg, 1 / 30, False, kind),
                                            watchdog_thread=False),
                             clock=lambda: 0.0)
        with pytest.raises(ValueError):
            TeleopStep(cfg, safety, mode="numik", publisher_kind=kind)
    sim = copy.deepcopy(cfg)
    sim["publisher"]["mujoco"]["model_path"] = "./models/upperbody_sim.xml"
    check_numik_publisher(sim, "mujoco")  # IK model == publisher model


def test_hardware_publishers_pinned_to_ubp_in_both_modes() -> None:
    import copy

    from core.config import load_config
    from core.teleop_step import check_publisher_model

    cfg = load_config(Path("config/ubp.yaml"))
    for kind in ("dynamixel", "udp", "pybullet", "mujoco"):
        check_publisher_model(cfg, kind, "analytic")  # kinematics ubp == publisher robot
    sim = copy.deepcopy(cfg)
    sim["retarget"]["robot"]["kinematics"] = "upperbody_sim"
    for kind in ("dynamixel", "udp", "pybullet", "mujoco"):
        with pytest.raises(ValueError):
            check_publisher_model(sim, kind, "analytic")
    check_publisher_model(sim, "mock", "analytic")
    # Mode N IK model must be ubp for hardware, whatever the kinematics key says
    with pytest.raises(ValueError):
        check_publisher_model(cfg, "dynamixel", "numik")


# ------------------------------------------------- hw-safety review (F1/F2/F4)
def _noisy_sequence_errors(kin: str, u: np.ndarray, f: np.ndarray, sigma: float,
                           n: int = 300) -> np.ndarray:
    """Keypoints with sigma (m) noise -> retarget (prev = last filtered command,
    as TeleopStep) -> the REAL FilterAndLimiter (config/ubp.yaml) -> model FK;
    returns per-frame (upper, forearm) direction errors (deg) after 30 frames."""
    from core.config import load_config
    from core.teleop_step import build_filter

    cfg = load_config("config/ubp.yaml")
    flt = build_filter(cfg)
    fk = _Fk(kin)
    geo = RobotGeometry(0.25, 0.25, (0, 0, 0), kinematics=kin)
    rng = np.random.default_rng(11)
    sh = np.array([0.18, 0.0, 0.0])
    el, wr = sh + 0.28 * u, sh + 0.28 * u + 0.26 * f
    cmd: dict[str, float] | None = None
    errs = []
    for i in range(n):
        kp = {"right_shoulder": sh + rng.normal(0, sigma, 3),
              "right_elbow": el + rng.normal(0, sigma, 3),
              "right_wrist": wr + rng.normal(0, sigma, 3)}
        out = retarget_arm(AlignedFrame(kp, np.eye(3), (0, 0, 0)), "right", geo,
                           Calibration(0.55), prev=cmd)
        cmd = flt(out, i / 30.0, i / 30.0).positions
        fk.run(cmd)
        uu, ff = fk.dirs("r")
        errs.append((_ang(uu, u), _ang(ff, f)))
    return np.array(errs[30:])


_DOWN, _FWD, _OUT, _UP = (np.array([0, -1.0, 0]), np.array([0, 0, 1.0]),
                          np.array([1.0, 0, 0]), np.array([0, 1.0, 0]))


@pytest.mark.parametrize("kin,u,f,label", [
    ("ubp", _OUT, _UP, "T-pose goal-post"),
    ("ubp", _OUT, _FWD, "T-pose forearm forward"),
    ("ubp", _OUT, _OUT, "T-pose straight"),
    ("upperbody_sim", _DOWN, _FWD, "hanging, forearm forward"),
    ("upperbody_sim", _DOWN, np.array([0, -0.5, 0.866]), "hanging, elbow bent 60"),
    ("ubp", _DOWN, _DOWN, "hanging straight"),
    ("ubp", _FWD, _FWD, "forward reach straight"),
])
@pytest.mark.parametrize("sigma", [0.003, 0.005])
def test_noisy_near_singular_poses_track_through_real_filter(kin, u, f, label, sigma) -> None:
    e = _noisy_sequence_errors(kin, u, f, sigma)
    assert np.percentile(e[:, 1], 99) <= 10.0 and e[:, 1].max() <= 20.0, (label, e[:, 1].max())
    assert np.percentile(e[:, 0], 99) <= 10.0 and e[:, 0].max() <= 20.0, (label, e[:, 0].max())


def test_ubp_lateral_arm_crossing_horizontal_keeps_configuration() -> None:
    """F1: raising a lateral arm through the T-pose (forearm forward) must not
    flip pitch to ±180° / yaw to ±162° (the forearm went 176° off)."""
    from core.config import load_config
    from core.teleop_step import build_filter

    flt = build_filter(load_config("config/ubp.yaml"))
    fk = _Fk("ubp")
    geo = RobotGeometry(0.25, 0.25, (0, 0, 0))
    cmd = None
    worst = 0.0
    for i in range(120):
        el = math.radians(-5 + 10 * min(1.0, i / 60))
        u = np.array([math.cos(el), math.sin(el), 0.0])
        out = retarget_arm(_arm_frame("right", u, _FWD), "right", geo, Calibration(0.55), prev=cmd)
        cmd = flt(out, i / 30.0, i / 30.0).positions
        fk.run(cmd)
        worst = max(worst, _ang(fk.dirs("r")[1], _FWD))
    assert worst < 5.0 and abs(cmd["r_shoulder_pitch"]) < 0.2


def test_straight_arm_yaw_holds_previous_and_is_continuous() -> None:
    """F2/M1: inside the straight-arm cone shoulder yaw is held at the
    straight-arm reference (elbow axis along u x YAW_REF_DIR), whatever the
    previous yaw and whichever way noise bends the arm (no ±π jump), and is
    continuous on leaving the cone."""
    geo = RobotGeometry(0.25, 0.25, (0, 0, 0))
    prev = {"r_shoulder_pitch": -math.pi / 2, "r_shoulder_roll": 0.0, "r_shoulder_yaw": 0.3}
    for deg in (0.3, 1.0, 2.0, 2.8):  # forearm bent slightly DOWN (opposite the yaw-0 plane)
        t = math.radians(deg)
        f = np.array([0, -math.sin(t), math.cos(t)])
        out = retarget_arm(_arm_frame("right", _FWD, f), "right", geo, Calibration(0.55), prev=prev)
        ref = retarget_arm(_arm_frame("right", _FWD, _FWD), "right", geo, Calibration(0.55),
                           prev=prev)["r_shoulder_yaw"]
        assert out["r_shoulder_yaw"] == pytest.approx(ref, abs=1e-9), deg
    ys = []
    for deg in np.linspace(2.9, 8.0, 40):
        t = math.radians(deg)
        f = np.array([0, -math.sin(t), math.cos(t)])
        ys.append(retarget_arm(_arm_frame("right", _FWD, f), "right", geo, Calibration(0.55),
                               prev=prev)["r_shoulder_yaw"])
    assert np.max(np.abs(np.diff(ys))) < 0.3


@pytest.mark.parametrize("kin", list(MODELS))
def test_wrist_yaw_sign_table_and_no_reachable_wrap(kin: str) -> None:
    """F4 / A9 asymmetry: palm forward = 0; pronating through palm medial to
    palm back moves both wrists monotonically, mirrored (l = -r), and palm back
    on either side of exactly-back stays on ONE side of the cut (no ±π flip)."""
    geo = RobotGeometry(0.25, 0.25, (0, 0, 0), kinematics=kin)

    def yaws(palm_r, palm_l):
        kp = {}
        for side, sx, palm in (("right", 1, palm_r), ("left", -1, palm_l)):
            sh = np.array([0.18 * sx, 0, 0])
            el = sh + [0, -.28, 0]
            wr = el + [0, -.26, 0]
            kp.update({f"{side}_shoulder": sh, f"{side}_elbow": el, f"{side}_wrist": wr,
                       f"{side}_hand_middle_mcp": wr + [0, -.08, 0],
                       f"{side}_hand_index_mcp": wr + [0, -.08, 0] + 0.02 * np.array(palm),
                       f"{side}_hand_pinky_mcp": wr + [0, -.08, 0] - 0.02 * np.array(palm)})
        o = retarget_full_upper_body(AlignedFrame(kp, np.eye(3), (0, 0, 0)), geo, Calibration(0.55))
        return o["r_wrist_yaw"], o["l_wrist_yaw"]

    seq = [([1, 0, 0], [-1, 0, 0]), ([1, 0, 1], [-1, 0, 1]), ([0, 0, 1], [0, 0, 1]),
           ([-1, 0, 1], [1, 0, 1]), ([-1, 0, 0.02], [1, 0, 0.02]), ([-1, 0, -0.02], [1, 0, -0.02])]
    r, l = zip(*(yaws(pr, pl) for pr, pl in seq))
    assert r[0] == pytest.approx(0.0, abs=1e-9) and l[0] == pytest.approx(0.0, abs=1e-9)
    dr = np.diff(r)
    assert np.all(dr * dr[0] > 0), r  # monotonic from forward to past back: no wrap
    np.testing.assert_allclose(l, [-x for x in r], atol=1e-9)
    assert abs(r[2]) == pytest.approx(math.pi / 2, abs=1e-6)


def test_wrist_joints_held_not_zeroed_on_hand_dropout() -> None:
    """Item 1 / F4: hand missing -> wrist joints omitted from the targets and
    held by the filter at their last value (they were slewed to 0 and back)."""
    from dataclasses import replace

    from core.config import load_config
    from core.safety import SafetyLayer
    from core.teleop_step import TeleopStep, build_safety_config
    from publisher.mock_publisher import MockPublisher

    cfg = load_config(Path("config/default.yaml"))
    safety = SafetyLayer(publisher=MockPublisher(),
                         config=replace(build_safety_config(cfg, 1 / 30, False, "mock"),
                                        watchdog_thread=False),
                         clock=lambda: 0.0)
    step = TeleopStep(cfg, safety, publisher_kind="mock")
    step.calibration = Calibration(0.55)
    base = _camera_operator(*CURL)

    def with_hand(f: SkeletonFrame) -> SkeletonFrame:
        kp, conf = dict(f.keypoints), dict(f.confidence)
        w = kp["right_wrist"]
        kp.update({"right_hand_middle_mcp": w + [0.0, 0.0, -0.08],
                   "right_hand_index_mcp": w + [0.02, 0.0, -0.07],
                   "right_hand_pinky_mcp": w + [-0.02, 0.0, -0.07]})
        conf.update({k: 1.0 for k in kp if "hand" in k})
        return SkeletonFrame(f.timestamp, kp, conf)

    held = None
    for i in range(20):
        has_hand = i < 10
        fr = with_hand(base) if has_hand else base
        res = step.on_frame(SkeletonFrame(i / 30, fr.keypoints, fr.confidence), now=i / 30,
                            gravity_up=UP_CAM)
        assert res.stage == "cmd"
        if has_hand:
            held = res.filtered.positions["r_wrist_yaw"]
            assert "r_wrist_yaw" in res.raw_targets
        else:
            assert "r_wrist_yaw" not in res.raw_targets and "r_wrist_pitch" not in res.raw_targets
            assert res.filtered.positions["r_wrist_yaw"] == held  # held, not 0
    assert held is not None and abs(held) > 0.1


def test_filter_and_safety_limit_an_arm_as_a_unit() -> None:
    """F1: a large arm step is scaled as a whole (every joint the same fraction,
    each within its own cap) instead of clamping joints independently."""
    from core.filter import FilterAndLimiter, JointLimiterConfig, JointLimits, OneEuroParams
    from core.safety import SafetyConfig, SafetyLayer
    from core.types import JointCommand
    from publisher.mock_publisher import MockPublisher

    lim = {j: JointLimits(-2.8, 2.8, 3.0) for j in
           ("r_shoulder_pitch", "r_shoulder_roll", "r_shoulder_yaw", "r_elbow", "r_wrist_yaw")}
    flt = FilterAndLimiter(OneEuroParams(1e6, 0.0, 1.0),  # ~no smoothing
                           JointLimiterConfig(limits=lim, velocity_violation_factor=1e9))
    a = {"r_shoulder_pitch": 0.0, "r_shoulder_roll": 0.0, "r_shoulder_yaw": 0.0, "r_elbow": 0.5,
         "r_wrist_yaw": 0.0}
    flt(a, 0.0, 0.0)
    b = {"r_shoulder_pitch": 1.0, "r_shoulder_roll": 0.2, "r_shoulder_yaw": -0.5, "r_elbow": 0.5,
         "r_wrist_yaw": 1.0}
    out = flt(b, 0.1, 0.1).positions  # cap 0.3 rad per joint
    arm = ("r_shoulder_pitch", "r_shoulder_roll", "r_shoulder_yaw")
    np.testing.assert_allclose([(out[j] - a[j]) / (b[j] - a[j]) for j in arm], [0.3] * 3, atol=1e-4)
    assert out["r_wrist_yaw"] == pytest.approx(0.3, abs=1e-6)  # not in an arm group

    now = [0.0]
    sl = SafetyLayer(publisher=MockPublisher(), config=SafetyConfig(
        deadman_key="space", estop_key="esc", confidence_threshold=0.0, loss_grace_period_s=1.0,
        ramp_to_safe_s=1.0, watchdog_factor=4, cycle_dt_s=0.1, safe_pose={},
        allow_without_deadman=True, max_output_velocity_rad_s=3.0, watchdog_thread=False),
        clock=lambda: now[0])
    sl.update(JointCommand(0.0, dict(a), 0.0))
    now[0] = 0.1
    sl.update(JointCommand(0.1, dict(b), 0.1))
    sent = sl._last_sent.positions  # noqa: SLF001
    np.testing.assert_allclose([(sent[j] - a[j]) / (b[j] - a[j]) for j in arm], [0.3] * 3, atol=1e-6)
    for j in b:
        assert abs(sent[j] - a[j]) <= 0.3 + 1e-9


def test_filter_unwrap_never_leaves_the_soft_range() -> None:
    """A9 r_wrist_yaw 'stuck at limit': a raw angle that wraps at ±π used to be
    unwrapped past the soft limit and clamped there while the raw value sat
    well inside the range."""
    from core.filter import FilterAndLimiter, JointLimiterConfig, JointLimits, OneEuroParams

    flt = FilterAndLimiter(OneEuroParams(1e6, 0.0, 1.0),
                           JointLimiterConfig(limits={"j": JointLimits(-3.12, 3.12, 100.0)},
                                              velocity_violation_factor=1e9))
    flt({"j": -3.0}, 0.0, 0.0)
    out = flt({"j": 3.1}, 0.1, 0.1).positions["j"]  # wraps; unwrapped -3.18 is out of range
    assert out == pytest.approx(3.1, abs=1e-3)  # in-range representative, not pinned at -3.12


def test_coordinated_limiter_is_continuous_at_a_joint_limit() -> None:
    """E2E parity bug (hands_wave@ubp): an elbow target of +2.8e-17 vs -8.3e-17
    at its 0 limit must not decide whether the whole arm moves (it froze the
    arm in one case: l_shoulder_yaw diverged by 0.116 rad)."""
    from core.filter import FilterAndLimiter, JointLimiterConfig, JointLimits, OneEuroParams

    def run(elbow_raw: float) -> dict[str, float]:
        lim = {"l_shoulder_pitch": JointLimits(-2.8, 2.8, 3.0), "l_shoulder_roll": JointLimits(-2.8, 2.8, 3.0),
               "l_shoulder_yaw": JointLimits(-2.8, 2.8, 3.0), "l_elbow": JointLimits(0.0, 2.5, 3.0)}
        flt = FilterAndLimiter(OneEuroParams(3.0, 0.07, 1.0),
                               JointLimiterConfig(limits=lim, velocity_violation_factor=50.0))
        flt({"l_shoulder_pitch": 0.1, "l_shoulder_roll": 0.1, "l_shoulder_yaw": 0.0, "l_elbow": 0.0}, 0.0, 0.0)
        out = {}
        for i in range(1, 6):
            out = flt({"l_shoulder_pitch": 0.14, "l_shoulder_roll": 0.1, "l_shoulder_yaw": 2.2,
                       "l_elbow": elbow_raw}, i / 30, i / 30).positions
        return out

    a, b = run(2.7755575615628914e-17), run(-8.326672684688674e-17)
    for j in a:
        assert a[j] == pytest.approx(b[j], abs=1e-9), j
    assert a["l_shoulder_yaw"] > 0.4  # the arm moved (not frozen by the elbow at its limit)
