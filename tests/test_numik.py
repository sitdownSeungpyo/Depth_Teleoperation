"""Closed-loop test of numerical IK (core.numik + core.robot_model).

The win over the Yi-2012 analytic IK: numerical IK matches BOTH the upper-arm
(shoulder→elbow) and forearm (elbow→wrist) directions, so BENT arms track
accurately too (analytic had ~25-48 deg bent-arm error). Operator link lengths
differ from the robot's here, exercising the auto length-scaling.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

pytest.importorskip("mujoco")

from core.robot_model import RobotModel

R_OP2ROB = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
UPPER_OP, LOWER_OP = 0.30, 0.28  # operator arm (differs from robot model lengths)


def _cfg() -> dict:
    arm = lambda p: {  # noqa: E731
        "joints": [f"{p}_shoulder_pitch_joint", f"{p}_shoulder_roll_joint",
                   f"{p}_shoulder_yaw_joint", f"{p}_elbow_joint"],
        "shoulder_body": f"{p}_shoulder_pitch_link",
        "elbow_body": f"{p}_elbow_link",
        "wrist_body": f"{p}_hand_link",
    }
    return {
        "model_path": "models/upperbody_sim.xml",
        "operator_to_robot_R": R_OP2ROB,
        "ik": {"damping": 0.04, "max_iters": 60, "pos_tol": 1e-4, "step_clip": 0.5},
        "arms": {"right": arm("r"), "left": arm("l")},
    }


def _rot(v, axis, ang):
    axis = np.asarray(axis, float); axis = axis / np.linalg.norm(axis)
    c, s = math.cos(ang), math.sin(ang)
    return v * c + np.cross(axis, v) * s + axis * np.dot(axis, v) * (1 - c)


def _ang(a, b):
    return math.degrees(math.acos(np.clip(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1)))


@pytest.mark.parametrize("side", ["right", "left"])
@pytest.mark.parametrize("bend", [0.0, 0.6, 1.2, 1.8])
def test_ik_matches_upper_and_forearm_directions(side: str, bend: float) -> None:
    rm = RobotModel(_cfg())
    R = np.array(R_OP2ROB, float)
    arm = rm.arms[side]
    worst_u, worst_f = 0.0, 0.0
    for th in [0.3, 0.8, 1.3, 1.7]:
        for ph in [-1.0, 0.0, 1.0]:
            u = np.array([math.sin(th) * math.cos(ph), -math.cos(th), math.sin(th) * math.sin(ph)])
            perp = np.cross(u, [0, -1.0, 0])
            if np.linalg.norm(perp) < 1e-6:
                perp = np.array([1.0, 0, 0])
            f = _rot(u, perp, bend)
            sh_op = np.zeros(3)
            el_op = sh_op + UPPER_OP * u
            wr_op = el_op + LOWER_OP * f
            rm.data.qpos[:] = 0  # solve from neutral (worst case, no warm start)
            sol = rm.solve_arm(side, sh_op, el_op, wr_op)
            assert sol is not None
            # robot directions in world vs operator directions mapped to world
            sh_r = arm.ik.body_pos(rm.data, "shoulder")
            el_r = arm.ik.body_pos(rm.data, "elbow")
            wr_r = arm.ik.body_pos(rm.data, "wrist")
            worst_u = max(worst_u, _ang(el_r - sh_r, R @ u))
            worst_f = max(worst_f, _ang(wr_r - el_r, R @ f))
    assert worst_u < 3.0, f"{side} bend={bend}: upper-arm dir err {worst_u:.2f} deg"
    assert worst_f < 3.0, f"{side} bend={bend}: forearm dir err {worst_f:.2f} deg"


def test_link_lengths_measured_from_model() -> None:
    rm = RobotModel(_cfg())
    for side, (u, l) in rm.link_lengths().items():
        assert 0.1 < u < 0.5 and 0.1 < l < 0.5, f"{side} lengths ({u},{l}) implausible"


def test_config_joint_limits_override_model_and_are_enforced() -> None:
    """robot.joint_limits must override the model's jnt_range and clamp every
    solved angle, even for poses that 'want' to exceed them."""
    cfg = _cfg()
    cfg["joint_limits"] = {
        "r_shoulder_yaw": [-0.2, 0.2],   # much tighter than model ±3.14
        "r_elbow": [0.0, 1.0],           # tighter than model [0, 3.05]
    }
    rm = RobotModel(cfg)
    ik = rm.arms["right"].ik
    # Limits actually loaded into the solver.
    lo = dict(zip(ik.joint_names, ik.lo))
    hi = dict(zip(ik.joint_names, ik.hi))
    assert (lo["r_shoulder_yaw_joint"], hi["r_shoulder_yaw_joint"]) == (-0.2, 0.2)
    assert (lo["r_elbow_joint"], hi["r_elbow_joint"]) == (0.0, 1.0)
    # Sweep poses; no solved angle may leave its configured band.
    for th in [0.4, 0.9, 1.4]:
        for ph in [-1.2, 0.0, 1.2]:
            for bend in [0.0, 1.0, 2.0]:
                u = np.array([math.sin(th) * math.cos(ph), -math.cos(th),
                              math.sin(th) * math.sin(ph)])
                perp = np.cross(u, [0, -1.0, 0])
                if np.linalg.norm(perp) < 1e-6:
                    perp = np.array([1.0, 0, 0])
                f = _rot(u, perp, bend)
                rm.data.qpos[:] = 0
                sol = rm.solve_arm("right", np.zeros(3), UPPER_OP * u,
                                   UPPER_OP * u + LOWER_OP * f)
                assert sol is not None
                assert -0.2 - 1e-6 <= sol["r_shoulder_yaw_joint"] <= 0.2 + 1e-6
                assert 0.0 - 1e-6 <= sol["r_elbow_joint"] <= 1.0 + 1e-6


def test_target_jump_limiter_clamps_endpoint_step() -> None:
    """An abnormal endpoint jump is clamped to max_target_step_m of the last
    target; a genuine move slews; the limiter is off by default."""
    cfg = _cfg()
    cfg["ik"] = {**cfg["ik"], "max_target_step_m": 0.05}
    rm = RobotModel(cfg)
    a = np.array([0.1, 0.0, 1.0])
    seeded = rm._limit_step("k", a.copy())  # first call seeds, no clamp
    np.testing.assert_allclose(seeded, a, atol=1e-12)
    jumped = a + np.array([0.20, 0.0, 0.0])  # 0.20 m teleport
    out = rm._limit_step("k", jumped.copy())
    assert float(np.linalg.norm(out - a)) <= 0.05 + 1e-9          # clamped
    np.testing.assert_allclose(out, a + np.array([0.05, 0.0, 0.0]), atol=1e-9)
    # next frame continues to slew toward the (still far) target, 0.05 m/step
    out2 = rm._limit_step("k", jumped.copy())
    assert float(np.linalg.norm(out2 - out)) <= 0.05 + 1e-9

    rm_off = RobotModel(_cfg())  # default max_target_step_m = 0 -> disabled
    np.testing.assert_allclose(rm_off._limit_step("k", jumped.copy()), jumped, atol=1e-12)


def test_target_jump_limiter_keeps_link_lengths_and_step_bound() -> None:
    """Fast motion through solve_arm: every elbow/wrist target moves at most
    max_target_step_m per frame AND stays at the robot's link lengths
    (|et - shoulder| = upper, |wt - et| = lower), so the clamped pair is
    reachable. The old chord clamp left |wt - et| < lower (infeasible pair:
    the solve stalled 1-16 mm off on nsl_anthem fast frames)."""
    step = 0.08
    cfg = _cfg()
    cfg["ik"] = {**cfg["ik"], "max_target_step_m": step}
    rm = RobotModel(cfg)
    rng = np.random.default_rng(7)

    def rand_dir() -> np.ndarray:
        v = rng.normal(size=3)
        return v / np.linalg.norm(v)

    for side in ("right", "left"):
        arm = rm.arms[side]
        seen: list[tuple[np.ndarray, np.ndarray]] = []
        orig = arm.ik.solve

        def rec(data, et, wt, _o=orig):  # noqa: ANN001, ANN202
            seen.append((et.copy(), wt.copy()))
            return _o(data, et, wt)

        arm.ik.solve = rec
        u, f = rand_dir(), rand_dir()
        for k in range(200):
            if k % 3 == 0:  # jump: both targets clamped
                u, f = rand_dir(), rand_dir()
            else:  # small drift of the last direction
                u = u + 0.05 * rand_dir(); u /= np.linalg.norm(u)
                f = f + 0.05 * rand_dir(); f /= np.linalg.norm(f)
            assert rm.solve_arm(side, np.zeros(3), UPPER_OP * u, UPPER_OP * u + LOWER_OP * f) is not None
        assert len(seen) == 200
        sh = arm.ik.body_pos(rm.data, "shoulder")
        for k, (et, wt) in enumerate(seen):
            assert abs(float(np.linalg.norm(et - sh)) - arm.upper_len) < 1e-9
            assert abs(float(np.linalg.norm(wt - et)) - arm.lower_len) < 1e-9
            if k:
                assert float(np.linalg.norm(et - seen[k - 1][0])) <= step + 1e-9
                assert float(np.linalg.norm(wt - seen[k - 1][1])) <= step + 1e-9


def test_sphere_limiter_unclamped_and_fallback() -> None:
    """Within the step the raw target is returned unchanged; a last target off
    the sphere by more than a step falls back to the chord clamp (bound kept)."""
    cfg = _cfg()
    cfg["ik"] = {**cfg["ik"], "max_target_step_m": 0.05}
    rm = RobotModel(cfg)
    c, r = np.zeros(3), 0.25
    d0 = np.array([1.0, 0.0, 0.0])
    np.testing.assert_allclose(rm._limit_step_on_sphere("k", c, r, d0), c + r * d0, atol=1e-12)
    d1 = _rot(d0, [0, 0, 1], 0.1)  # chord 0.025 < 0.05: unclamped
    np.testing.assert_allclose(rm._limit_step_on_sphere("k", c, r, d1), c + r * d1, atol=1e-12)
    d2 = _rot(d0, [0, 0, 1], 1.5)  # far: turned to exactly one step, on the sphere
    out = rm._limit_step_on_sphere("k", c, r, d2)
    assert abs(float(np.linalg.norm(out - c)) - r) < 1e-12
    assert abs(float(np.linalg.norm(out - (c + r * d1))) - 0.05) < 1e-12
    assert abs(out[2]) < 1e-12 and out[1] > (c + r * d1)[1]  # turned toward d2 in the xy plane
    # Sphere moved 0.2 m away from the last target: no point of it within a
    # step -> chord clamp of the raw target, still <= 0.05 from the last one.
    last = out.copy()
    c2 = c + np.array([-0.2, 0.0, 0.0])
    out2 = rm._limit_step_on_sphere("k", c2, r, d0)
    assert float(np.linalg.norm(out2 - last)) <= 0.05 + 1e-12
    raw = c2 + r * d0
    np.testing.assert_allclose(out2, last + (raw - last) * (0.05 / np.linalg.norm(raw - last)), atol=1e-12)


def test_config_in_repo_loads_joint_limits() -> None:
    """The shipped config (split files, merged via include) feeds robot.joint_limits
    from joint_limit.yaml into the robot section, and RobotModel picks it up."""
    from core.config import load_config

    cfg = load_config("config/ubp.yaml")
    rm = RobotModel(dict(cfg["robot"]))
    ik = rm.arms["right"].ik
    hi = dict(zip(ik.joint_names, ik.hi))
    lo = dict(zip(ik.joint_names, ik.lo))
    # shoulder_yaw tightened to ±1.57 in the shipped config (vs model ±3.14).
    assert hi["r_shoulder_yaw_joint"] == pytest.approx(1.57)
    assert lo["r_shoulder_yaw_joint"] == pytest.approx(-1.57)
