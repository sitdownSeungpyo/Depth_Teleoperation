"""tools/eval_video/metrics.py on synthetic skeletons (offline: no video, no model)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from tools.eval_video import metrics as M

ARM = {
    "left_shoulder": np.array([-0.18, 0.45, 0.0]),
    "right_shoulder": np.array([0.18, 0.45, 0.0]),
    "left_elbow": np.array([-0.25, 0.20, -0.05]),
    "right_elbow": np.array([0.25, 0.20, -0.05]),
    "left_wrist": np.array([-0.20, 0.00, -0.20]),
    "right_wrist": np.array([0.20, 0.00, -0.20]),
}


def _rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _seq(n: int, scale_noise: float = 0.0, seed: int = 0) -> list[tuple[dict, dict]]:
    """Rigid skeleton turning about +y (lengths constant), optional per-frame
    per-segment length noise on the wrists."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        r = _rot_y(0.02 * i)
        kp = {k: r @ v for k, v in ARM.items()}
        if scale_noise:
            for s in ("left", "right"):
                el = kp[f"{s}_elbow"]
                kp[f"{s}_wrist"] = el + (kp[f"{s}_wrist"] - el) * (1 + rng.normal(0, scale_noise))
        out.append((kp, {k: 0.9 for k in kp}))
    return out


def test_stats_and_angle() -> None:
    s = M.stats([1.0, 2.0, float("nan"), 3.0])
    assert s["n"] == 3 and s["mean"] == pytest.approx(2.0) and s["max"] == 3.0
    assert M.stats([])["p95"] is None
    assert M.angle_deg(np.array([1.0, 0, 0]), np.array([0, 1.0, 0])) == pytest.approx(90.0)
    assert math.isnan(M.angle_deg(np.zeros(3), np.array([1.0, 0, 0])))


def test_detection_rate_and_upper_body() -> None:
    scores = [{"left_wrist": 0.9, "right_wrist": 0.05}, None, {"left_wrist": 0.2, "right_wrist": 0.7}]
    r = M.detection_rates(scores, ["left_wrist", "right_wrist"], 0.1)
    assert r == {"left_wrist": pytest.approx(2 / 3), "right_wrist": pytest.approx(1 / 3)}
    kp, conf = _seq(1)[0]
    assert M.upper_body_present(kp, conf)
    gated = dict(kp, left_elbow=np.zeros(3))  # visibility-gated joint is [0,0,0]
    assert not M.upper_body_present(gated, conf)
    assert not M.upper_body_present(dict(kp, right_wrist=np.array([np.nan, 0, 0])), conf)
    assert not M.upper_body_present(kp, dict(conf, right_wrist=0.0))
    assert not M.upper_body_present(None, None)


def test_bone_length_cv() -> None:
    rigid = M.bone_length_stats(_seq(50))
    for seg, s in rigid.items():
        assert s["n"] == 50 and s["cv"] == pytest.approx(0.0, abs=1e-9), seg
    assert rigid["shoulder_width"]["mean"] == pytest.approx(0.36)
    noisy = M.bone_length_stats(_seq(400, scale_noise=0.1, seed=1))
    assert noisy["forearm_left"]["cv"] == pytest.approx(0.1, abs=0.02)
    assert noisy["upper_arm_left"]["cv"] == pytest.approx(0.0, abs=1e-9)
    # frames with a gated endpoint are skipped, None frames too
    kp, conf = _seq(1)[0]
    s = M.bone_length_stats([None, (kp, dict(conf, left_wrist=0.0))])
    assert s["forearm_left"]["n"] == 0 and s["forearm_right"]["n"] == 1


def _kp2d(i: int, swap: bool = False) -> dict[str, list[float]]:
    """Facing camera: person's right on image left; arms sweep slowly."""
    x = 2.0 * i
    d = {
        "right_shoulder": [400.0, 300.0], "left_shoulder": [600.0, 300.0],
        "right_elbow": [380.0 + x, 420.0], "left_elbow": [620.0 - x, 420.0],
        "right_wrist": [420.0 + x, 520.0], "left_wrist": [580.0 - x, 520.0],
    }
    if swap:
        d = {(("left" if k.startswith("right") else "right") + k[k.index("_"):]): v for k, v in d.items()}
    return d


def test_lr_swaps() -> None:
    clean = [_kp2d(i) for i in range(30)]
    assert M.lr_swaps(clean) == []
    flipped = [_kp2d(i, swap=(i == 10)) for i in range(30)]
    ev = M.lr_swaps(flipped)
    frames = sorted({e["frame"] for e in ev})
    assert frames == [10, 11]  # flip in, flip back
    assert {e["kind"] for e in ev} == {"shoulder_flip", "arm_swap"}
    # a missing frame breaks the chain: no comparison across a gap
    gap = [_kp2d(i, swap=(i >= 11)) if i != 10 else None for i in range(30)]
    assert M.lr_swaps(gap) == []


def test_lr_swaps_crossed_arms_not_a_swap() -> None:
    # wrists cross the midline slowly (sign language "X"): labels stay, no event
    seq = []
    for i in range(40):
        d = _kp2d(0)
        d["right_wrist"] = [420.0 + 6.0 * i, 400.0]
        d["left_wrist"] = [580.0 - 6.0 * i, 410.0]
        seq.append(d)
    assert M.lr_swaps(seq) == []


def test_joint_deltas_velocity_saturation() -> None:
    seq = [{"a": 0.0, "b": 1.0}, {"a": 0.1, "b": 1.0}, None, {"a": 0.5, "b": 2.0}, {"a": 0.45}]
    d = M.joint_deltas(seq)
    assert d["a"] == pytest.approx([0.1, 0.05]) and d["b"] == pytest.approx([0.0])
    sent = [(0.0, {"a": 0.0}), (0.1, {"a": 0.2}), (0.1, {"a": 5.0}), (0.3, {"a": 4.0})]
    assert M.max_velocity(sent)["a"] == pytest.approx(5.0)  # dt=0 pair skipped
    sat = M.saturation([{"a": 1.0}, {"a": 0.5}, {"a": -1.0}, None], {"a": (-1.0, 1.0)})
    assert sat["a"] == pytest.approx(2 / 3)
    assert M.at_limit({"a": 0.9995}, {"a": (-1.0, 1.0)}, ["a"])
    assert not M.at_limit({"a": 0.5}, {"a": (-1.0, 1.0)}, ["a", "missing"])


def _good() -> dict:
    return {
        "a1_rate": 0.99, "a2_rate": {"analytic_ubp": 0.99, "numik": 0.97}, "a3_rate": 0.9, "a4_swaps": 0,
        "a5_cv": {"upper_arm": 0.05, "forearm": 0.08, "shoulder_width": 0.02},
        "a6": {"analytic_ubp": {"p50": 1.0, "p95": 4.0}, "analytic_upperbody_sim": {"p50": 1.5, "p95": 4.5}},
        "a7": {"residual_p95_m": 0.004, "convergence": 0.995},
        "a8": {"numik": {"dq_p95": 0.03, "max_velocity": 3.0}},
        "a8b": {"analytic_ubp": {"groups": {"arm": 1.1, "wrist": 1.15}, "max_velocity": 3.0},
                "numik": {"groups": {"arm": 1.2}, "max_velocity": 2.0}},
        "a9": {"numik": 0.02}, "a10": {"p95_rad_per_frame": 0.2, "fps": 30.0},
        "a11": {"analytic_ubp": {"ratio_p95": 1.1, "forearm_err_max_deg": 8.0},
                "numik": {"ratio_p95": 1.3, "forearm_err_max_deg": 12.0}},
        "shoulder_frac": 0.30,
    }


def test_gate_statuses() -> None:
    g = M.evaluate_gate(_good())
    assert {k: v["status"] for k, v in g.items()} == {
        "A1": M.PASS, "A2": M.PASS, "A3": M.PASS, "A4": M.PASS, "A5": M.PASS, "A6": M.PASS,
        "A7": M.PASS, "A8": M.INFO, "A8b": M.PASS, "A9": M.PASS, "A10": M.PASS, "A11": M.PASS,
    }
    assert g["A8"]["verdict"] == M.PASS
    assert not M.gate_failed(g)

    bad = dict(_good(), a2_rate={"analytic_ubp": 0.99, "numik": 0.90}, a4_swaps=2,
               a8b={"numik": {"groups": {"arm": 1.0}, "max_velocity": 3.2}})
    g = M.evaluate_gate(bad, blocked={"A4": "model flips labels", "A1": "unused"})
    assert g["A2"]["status"] == M.FAIL and g["A8b"]["status"] == M.FAIL
    assert g["A4"]["status"] == M.BLOCKED and g["A4"]["blocked_reason"] == "model flips labels"
    assert g["A1"]["status"] == M.PASS  # BLOCKED never hides a PASS
    assert M.gate_failed(g)

    only_blocked = M.evaluate_gate(dict(_good(), a4_swaps=1), blocked={"A4": "x"})
    assert not M.gate_failed(only_blocked)
    empty = M.evaluate_gate({})
    assert all(v["status"] == M.NA for v in empty.values())
    # thresholds are the fixed CRITERIA.md values
    assert M.CRITERIA["A5"]["max"] == {"upper_arm": 0.10, "forearm": 0.10, "shoulder_width": 0.05}
    assert M.CRITERIA["A8"]["max_dq_p95"] == 0.05 and M.CRITERIA["A8"]["max_velocity"] == 3.0
    assert M.CRITERIA["A8b"]["max_ratio"] == 1.2 and M.CRITERIA["A8b"]["max_velocity"] == 3.0
    assert M.DOMAIN_MIN_SHOULDER_FRAC == 0.12


def test_decisions_2026_11_29() -> None:
    # A5: FAIL -> BLOCKED (standing decision), PASS stays PASS
    g = M.evaluate_gate(dict(_good(), a5_cv={"upper_arm": 0.05, "forearm": 0.28, "shoulder_width": 0.03}))
    assert g["A5"]["status"] == M.BLOCKED and "2026-11-29" in g["A5"]["blocked_reason"]
    assert not M.gate_failed(g)
    # A8 (content) is INFO even when it would fail; A8b is the gated one
    g = M.evaluate_gate(dict(_good(), a8={"numik": {"dq_p95": 0.2, "max_velocity": 3.0}}))
    assert g["A8"]["status"] == M.INFO and g["A8"]["verdict"] == M.FAIL and not M.gate_failed(g)
    g = M.evaluate_gate(dict(_good(), a8b={"numik": {"groups": {"arm": 1.21}, "max_velocity": 1.0}}))
    assert g["A8b"]["status"] == M.FAIL
    # per group: a good arm ratio does not hide a bad wrist ratio
    g = M.evaluate_gate(dict(_good(), a8b={"analytic_ubp": {"groups": {"arm": 0.9, "wrist": 2.5},
                                                            "max_velocity": 1.0}}))
    assert g["A8b"]["status"] == M.FAIL
    g = M.evaluate_gate(dict(_good(), a8b={"numik": {"groups": {"arm": None}, "max_velocity": 1.0}}))
    assert g["A8b"]["status"] == M.FAIL  # no ratio is not a pass
    g = M.evaluate_gate(dict(_good(), a8b={"numik": {"groups": {}, "max_velocity": 1.0}}))
    assert g["A8b"]["status"] == M.FAIL  # no group at all is not a pass
    # A6: every kinematics must pass; legacy flat form still accepted
    g = M.evaluate_gate(dict(_good(), a6={"analytic_ubp": {"p50": 1.0, "p95": 4.0},
                                          "analytic_upperbody_sim": {"p50": 3.0, "p95": 4.0}}))
    assert g["A6"]["status"] == M.FAIL
    assert M.evaluate_gate(dict(_good(), a6={"p50": 1.0, "p95": 4.0}))["A6"]["status"] == M.PASS
    # operating domain: everything OUT_OF_DOMAIN, in-domain verdict kept, never a gate failure
    g = M.evaluate_gate(dict(_good(), shoulder_frac=0.088, a3_rate=0.27))
    assert {v["status"] for v in g.values()} == {M.OUT_OF_DOMAIN}
    assert g["A3"]["verdict"] == M.FAIL and g["A1"]["verdict"] == M.PASS and g["A8"]["verdict"] == M.PASS
    assert not M.gate_failed(g)
    g = M.evaluate_gate(dict(_good(), shoulder_frac=0.12))
    assert g["A1"]["status"] == M.PASS  # boundary is inside the domain


def test_shoulder_frac() -> None:
    kp = [{"left_shoulder": [600.0, 0.0], "right_shoulder": [400.0, 0.0]},
          None,
          {"left_shoulder": [700.0, 0.0], "right_shoulder": [400.0, 0.0]},
          {"left_shoulder": [500.0, 0.0], "right_shoulder": [400.0, 0.0]}]
    assert M.shoulder_frac(kp, [1000, 1000, 1000, 1000]) == pytest.approx(0.2)
    assert M.shoulder_frac([None], [1000]) is None


def _hand(rot: np.ndarray, side: str = "right") -> dict[str, np.ndarray]:
    w = np.array([0.3, 0.1, 0.2])
    return {
        f"{side}_hand_wrist": w,
        f"{side}_hand_index_mcp": w + rot @ np.array([0.02, 0.08, 0.0]),
        f"{side}_hand_pinky_mcp": w + rot @ np.array([-0.03, 0.07, 0.0]),
    }


def test_hand_frame_and_rotation_angle() -> None:
    r0 = M.hand_frame(_hand(np.eye(3)), "right")
    assert r0 is not None and np.allclose(r0.T @ r0, np.eye(3))
    assert np.isclose(np.linalg.det(r0), 1.0)
    for ang in (0.0, 0.05, 0.4, 2.0):
        r1 = M.hand_frame(_hand(_rot_y(ang)), "right")
        assert M.rotation_angle(r0, r1) == pytest.approx(ang, abs=1e-9)
    # translation of the whole hand is not rotation
    moved = {k: v + 0.1 for k, v in _hand(np.eye(3)).items()}
    assert M.rotation_angle(r0, M.hand_frame(moved, "right")) == pytest.approx(0.0, abs=1e-9)
    # missing / degenerate / non-finite -> None
    h = _hand(np.eye(3))
    assert M.hand_frame(h, "left") is None
    assert M.hand_frame({k: v for k, v in h.items() if "pinky" not in k}, "right") is None
    assert M.hand_frame(dict(h, right_hand_pinky_mcp=h["right_hand_index_mcp"]), "right") is None
    assert M.hand_frame(dict(h, right_hand_wrist=np.array([np.nan, 0, 0])), "right") is None


def test_joint_groups_and_group_ratio() -> None:
    assert M.joint_group("r_shoulder_pitch") == "arm" and M.joint_group("l_elbow") == "arm"
    assert M.joint_group("l_wrist_yaw") == "wrist" and M.joint_group("r_wrist_pitch") == "wrist"
    assert M.joint_group("head_pitch") is None and M.joint_group("torso_yaw") is None
    g = M.group_ratio({"r_wrist_yaw": [0.1] * 20, "r_wrist_pitch": [0.05] * 20}, [0.08] * 20)
    assert g["cmd_dq_p95_max_joint"] == pytest.approx(0.1) and g["ratio"] == pytest.approx(1.25)
    assert M.group_ratio({}, [0.1])["ratio"] is None
    assert M.group_ratio({"a": [0.1]}, [])["ratio"] is None
    assert M.group_ratio({"a": [0.1]}, [0.0, 0.0])["ratio"] is None


def test_a10_and_invalid_wrist_group() -> None:
    assert M.CRITERIA["A10"]["max_rad_per_frame_30fps"] == 0.35
    # A10 scales with the frame rate: 0.40 rad/frame at 25 fps = 0.333 at 30 fps -> PASS
    assert M.evaluate_gate(dict(_good(), a10={"p95_rad_per_frame": 0.40, "fps": 25.0}))["A10"]["status"] == M.PASS
    g = M.evaluate_gate(dict(_good(), a10={"p95_rad_per_frame": 0.88, "fps": 30.0}))
    assert g["A10"]["status"] == M.FAIL
    # while A10 fails, the wrist group of A8b is INVALID -> A8b FAIL even with a "good" ratio
    assert g["A8b"]["status"] == M.FAIL
    assert g["A8b"]["value"]["analytic_ubp"]["groups"] == {"arm": 1.1, "wrist": "INVALID"}
    # a mode without a wrist group is unaffected
    g = M.evaluate_gate(dict(_good(), a10={"p95_rad_per_frame": 0.88, "fps": 30.0},
                             a8b={"numik": {"groups": {"arm": 1.0}, "max_velocity": 2.0}}))
    assert g["A8b"]["status"] == M.PASS
    # no hand data at all (A10 N/A): the wrist group cannot be trusted either
    g = M.evaluate_gate(dict(_good(), a10={"p95_rad_per_frame": None, "fps": 30.0}))
    assert g["A10"]["status"] == M.NA and g["A8b"]["status"] == M.FAIL


def test_a5_standing_block_only_for_world_landmarks() -> None:
    bad = {"upper_arm": 0.05, "forearm": 0.28, "shoulder_width": 0.03}
    assert M.evaluate_gate(dict(_good(), a5_cv=bad))["A5"]["status"] == M.BLOCKED
    assert M.evaluate_gate(dict(_good(), a5_cv=bad, a5_source="world3d_hip"))["A5"]["status"] == M.BLOCKED
    # RTMPose 2D + measured depth (production path): the depth lift is ours -> gated
    assert M.evaluate_gate(dict(_good(), a5_cv=bad, a5_source="pixel2d"))["A5"]["status"] == M.FAIL


def test_group_ratio_per_side_decision_14() -> None:
    # busy left arm vs its own fast segments, quiet right arm: pooling would dilute the driver
    dq = {"l_shoulder_pitch": [0.10] * 20, "l_elbow": [0.05] * 20, "r_shoulder_pitch": [0.01] * 20}
    drv = {"left": [0.10] * 20, "right": [0.01] * 20}
    g = M.group_ratio_per_side(dq, drv)
    assert g["per_side"]["left"]["ratio"] == pytest.approx(1.0)
    assert g["per_side"]["right"]["ratio"] == pytest.approx(1.0)
    assert g["ratio"] == pytest.approx(1.0)
    assert M.group_ratio(dq, drv["left"] + drv["right"])["ratio"] == pytest.approx(1.0)  # p95 of the pool = 0.1
    pooled = M.group_ratio(dq, drv["left"][:2] + drv["right"] * 3)  # quiet arm dominates the pool
    assert pooled["ratio"] > 1.2
    assert set(g["per_joint_p95"]) == set(dq)
    # the worse side decides
    g = M.group_ratio_per_side(dict(dq, r_elbow=[0.02] * 20), drv)
    assert g["ratio"] == pytest.approx(2.0) and g["per_side"]["right"]["ratio"] == pytest.approx(2.0)
    # a side without data is excluded; no side at all -> None (FAIL in the gate)
    g = M.group_ratio_per_side({"l_elbow": [0.05] * 20}, {"left": [0.1] * 20, "right": [0.2] * 20})
    assert g["per_side"]["right"]["ratio"] is None and g["ratio"] == pytest.approx(0.5)
    g = M.group_ratio_per_side({"l_elbow": [0.05] * 20, "r_elbow": [0.05] * 20}, {"left": [0.1] * 20})
    assert g["per_side"]["right"]["ratio"] is None and g["ratio"] == pytest.approx(0.5)
    assert M.group_ratio_per_side({}, {"left": [0.1]})["ratio"] is None
    # a still arm (driver p95 0) whose joints move is inf, not excluded
    g = M.group_ratio_per_side({"l_elbow": [0.05] * 20, "r_elbow": [0.01] * 20},
                               {"left": [0.1] * 20, "right": [0.0] * 20})
    assert g["ratio"] == math.inf
    assert M.group_ratio_per_side({"r_elbow": [0.0] * 20}, {"right": [0.0] * 20})["ratio"] == 0.0


def test_a8b_gate_uses_the_per_side_arm_ratio() -> None:
    a8b = {"numik": {"groups": {"arm": 1.1}, "max_velocity": 2.0,
                     "arm_per_side": {"left": 1.1, "right": 0.9}, "info_arm_pooled": 1.6}}
    assert M.evaluate_gate(dict(_good(), a8b=a8b))["A8b"]["status"] == M.PASS  # pooled is INFO only
    a8b["numik"]["groups"]["arm"] = math.inf
    assert M.evaluate_gate(dict(_good(), a8b=a8b))["A8b"]["status"] == M.FAIL
