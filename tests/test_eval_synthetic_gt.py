"""Criteria B1-B3 (tools/eval_video/CRITERIA.md): synthetic ground truth through
the real lift / adapter / TeleopStep code. Deterministic, offline (no weights).

B1/B2/B3-sign are ``xfail`` only on a tree WITHOUT the core math fix
(``core.retarget.KINEMATICS`` missing, i.e. the pre-fix aligner/Eq.1-3 code);
with the fix they are ordinary, strict tests. The harness self-check must PASS:
numik recovers the GT in ONE of the two forward conventions (+z = the
documented GT; -z = what the pre-fix aligner/model pair implies) -- it proves
the generator / FK / comparison are right, independent of that defect.
"""

from __future__ import annotations

import logging
import math

import numpy as np
import pytest

pytest.importorskip("mujoco")

from tools.eval_video import synth_gt as G  # noqa: E402

N_CONFIGS = 8

try:  # the math fix (kinematics tables, torso +z forward) is in this tree
    from core.retarget import KINEMATICS as _KIN  # noqa: F401

    PRE_FIX = False
except ImportError:
    PRE_FIX = True

AXIS_DEFECT = (
    "known defect (math audit): core/aligner.py torso +z is the operator's back while "
    "models/upperbody_sim.xml flexes elbows toward +z -> forward/backward mirrored"
)
ANALYTIC_DEFECT = "known defect (math audit): core/retarget.py Eq.1-3 wrong for bent arms"
NUMIK_TOL = (
    "numik wrist error is bounded by robot.ik.pos_tol = 2 mm (6-vector stop criterion) and, "
    "on pixel2d, by integer-pixel rounding in RTMPoseBodyBackend.lift; B1 asks <= 1 mm"
)


def _evaluate(forward_sign: float) -> dict:
    core_log = logging.getLogger("core")
    old_level, old_sign = core_log.level, G.CAM["forward_sign"]
    core_log.setLevel(logging.ERROR)  # restored: other tests assert on core.* warnings
    G.CAM["forward_sign"] = forward_sign
    try:
        return G.evaluate(G.load_eval_config(), n=N_CONFIGS, seed=7)
    finally:
        G.CAM["forward_sign"] = old_sign
        core_log.setLevel(old_level)


@pytest.fixture(scope="module")
def gt() -> dict:
    return _evaluate(1.0)


@pytest.fixture(scope="module")
def selfcheck(gt: dict) -> dict:
    """The convention in which numik fits best (GT +z unless the axis defect
    is still present, then -z)."""
    def err(res: dict) -> float:
        return _case(res, "numik", "world3d", False)["wrist_err_m"]["max"]

    return gt if err(gt) < 0.01 else _evaluate(-1.0)


def _case(res: dict, mode: str, path: str, noise: bool, mirror: bool = False) -> dict:
    return next(c for c in res["cases"] if c["mode"] == mode and c["path"] == path
                and c["noise"] == noise and c["mirror"] == mirror)


def test_generator_is_deterministic_and_valid() -> None:
    cfg = G.load_eval_config()
    sc = G.Scene(cfg["robot"])
    a, b = G.random_configs(sc, 5, 3), G.random_configs(sc, 5, 3)
    assert a == b
    for q in a:
        kp = sc.human(q)
        cam = G.to_camera(kp, G.CAM["distance"])
        assert all(np.all(np.isfinite(v)) for v in cam.values())
        px = G.project(cam)
        # person faces the camera: their right shoulder is on the image left
        assert px["right_shoulder"][0] < px["left_shoulder"][0]
        assert all(0 <= u < G.CAM["w"] and 0 <= v < G.CAM["h"] for u, v in px.values())


def test_mirror_rule_is_a_reflection() -> None:
    sc = G.Scene(G.load_eval_config()["robot"])
    rule = G.mirror_rule(sc)
    q = G.random_configs(sc, 1, 11)[0]
    mq = {rule[j][0]: rule[j][1] * v for j, v in q.items()}
    a, b = sc.fk(q), sc.fk(mq)
    for name, p in a.items():
        mirrored = G.mirror_names({name: p * np.array([-1.0, 1.0, 1.0])})
        (mname, mp_), = mirrored.items()
        assert np.allclose(b[mname], mp_, atol=1e-9), name


def test_all_cases_produce_commands(gt: dict) -> None:
    for c in gt["cases"]:
        assert c["non_cmd"] == 0, c
        assert c["nan_results"] == 0, c


def test_selfcheck_numik_matches_ground_truth(selfcheck: dict) -> None:
    """Harness self-check: in the current code's own axis convention, numik
    recovers the GT pose through both input kinds, incl. the selfie mirror."""
    for path, mirror in (("world3d", False), ("pixel2d", False), ("pixel2d", True)):
        c = _case(selfcheck, "numik", path, False, mirror)
        assert c["wrist_err_m"]["max"] < 0.005, c
        assert c["joint_err_deg"]["p95"] < 2.0, c
    for path in ("world3d", "pixel2d"):
        assert _case(selfcheck, "numik", path, True)["joint_err_deg"]["p95"] <= G.B_THRESH["B2_joint_p95_deg"]
    numik_b3 = next(b for b in selfcheck["b3"] if b["mode"] == "numik")
    assert numik_b3["pass"], [r for r in numik_b3["rows"] if not r["ok"]]


def test_b3_left_right_isolation(gt: dict) -> None:
    """Moving one arm never moves the other arm's joints (both modes)."""
    for b in gt["b3"]:
        for r in b["rows"]:
            assert r.get("isolated", False), (b["mode"], r)


@pytest.mark.xfail(PRE_FIX, strict=False, reason=AXIS_DEFECT + "; " + ANALYTIC_DEFECT)
def test_b3_signs(gt: dict) -> None:
    assert gt["gate"]["B3"]["status"] == "PASS", gt["gate"]["B3"]


@pytest.mark.xfail(PRE_FIX, strict=False, reason=AXIS_DEFECT + "; " + ANALYTIC_DEFECT)
def test_b1_analytic(gt: dict) -> None:
    assert gt["gate"]["B1_analytic"]["status"] == "PASS", gt["gate"]["B1_analytic"]


@pytest.mark.xfail(PRE_FIX, strict=False, reason=AXIS_DEFECT + "; " + NUMIK_TOL)
def test_b1_numik(gt: dict) -> None:
    assert gt["gate"]["B1_numik"]["status"] == "PASS", gt["gate"]["B1_numik"]


@pytest.mark.xfail(PRE_FIX, strict=False, reason=AXIS_DEFECT + "; " + ANALYTIC_DEFECT)
def test_b2(gt: dict) -> None:
    assert gt["gate"]["B2"]["status"] == "PASS", gt["gate"]["B2"]


def test_joint_error_is_wrapped() -> None:
    assert G._joint_err_deg({"a": math.pi - 0.01}, {"a": -math.pi + 0.01}) == pytest.approx(
        [math.degrees(0.02)], abs=1e-9)


@pytest.mark.parametrize("kin", ["ubp", "upperbody_sim"])
def test_fk_model_matches_kinematics_table(kin: str) -> None:
    """Mode A is evaluated on the model named by retarget.robot.kinematics; every
    pitch/roll/yaw/elbow joint is mapped by name and its axis equals the table's."""
    from tools.eval_video.run_eval import FkEvaluator, analytic_kinematics, fk_model_cfg

    if kin not in analytic_kinematics():
        pytest.skip(f"no {kin!r} table in core.retarget in this tree")
    fk = FkEvaluator(fk_model_cfg(kin), kinematics=kin)
    assert sorted(fk.joints("right")) == ["r_elbow", "r_shoulder_pitch", "r_shoulder_roll", "r_shoulder_yaw"]
    assert sorted(fk.joints("left")) == ["l_elbow", "l_shoulder_pitch", "l_shoulder_roll", "l_shoulder_yaw"]


def test_fk_model_check_rejects_wrong_frame() -> None:
    from tools.eval_video.run_eval import FkEvaluator, analytic_kinematics, fk_model_cfg

    if "ubp" not in analytic_kinematics():
        pytest.skip("no kinematics table in this tree")
    wrong = fk_model_cfg("ubp")
    wrong["operator_to_robot_R"] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]  # upperbody_sim's frame
    with pytest.raises(AssertionError):
        FkEvaluator(wrong, kinematics="ubp")
    with pytest.raises(AssertionError):
        FkEvaluator(fk_model_cfg("upperbody_sim"), kinematics="ubp")
