"""tools/eval_video/dynamics.py (B4) and the A11 helpers: machinery checks on
synthetic data. The B4 verdict itself is the gate (`dynamics.py --gate`); here a
full run gates B4a + B4c; B4b is xfail(strict) per CRITERIA.md decision 12."""

from __future__ import annotations

import math

import numpy as np
import pytest

from tools.eval_video import metrics as M

pytest.importorskip("mujoco")

from tools.eval_video import dynamics as D  # noqa: E402
from tools.eval_video import run_eval as R  # noqa: E402


def test_dir_noise_is_perpendicular_with_the_requested_spread() -> None:
    rng = np.random.default_rng(0)
    v = np.array([0.0, -1.0, 0.0])
    angs = [M.angle_deg(v, D.dir_noise(v, 1.0, rng)) for _ in range(4000)]
    # |N(0, 1 deg)|: mean sqrt(2/pi) = 0.798 deg
    assert np.mean(angs) == pytest.approx(math.sqrt(2 / math.pi), rel=0.05)
    for _ in range(20):
        assert np.linalg.norm(D.dir_noise(v, 1.0, rng)) == pytest.approx(1.0)
    assert np.array_equal(D.dir_noise(v, 0.0, rng), v)


def test_skeleton_geometry_and_hand() -> None:
    u = np.array([0.0, -1.0, 0.0])
    f = np.array([0.0, 0.0, 1.0])
    sk = D.skeleton({"right": (u, f), "left": (u, u)}, (0.25, 0.24),
                    hand_right=(np.array([1.0, 0, 0]), f))
    assert np.allclose(sk["right_elbow"] - sk["right_shoulder"], 0.25 * u)
    assert np.allclose(sk["right_wrist"] - sk["right_elbow"], 0.24 * f)
    assert np.allclose(sk["right_hand_middle_mcp"] - sk["right_wrist"], 0.08 * f)
    across = sk["right_hand_index_mcp"] - sk["right_hand_pinky_mcp"]
    assert np.allclose(across / np.linalg.norm(across), [1.0, 0, 0])
    assert "left_hand_wrist" not in sk


def test_trajectories_cover_the_specified_motions() -> None:
    tr = D.trajectories()
    assert set(tr) == {"lateral_straight", "lateral_forearm_up", "lateral_forearm_fwd",
                       "forward_reach", "elbow_bend", "hanging"}
    lat = tr["lateral_straight"]
    elev = [math.degrees(math.asin(u[1])) for u, _ in lat[D.LEAD_IN:]]
    assert elev[0] == pytest.approx(-5.0) and max(elev) == pytest.approx(5.0)
    assert len(lat) == D.LEAD_IN + 60 + 30
    fr = tr["forward_reach"]
    assert np.allclose(fr[D.LEAD_IN][0], D.DOWN) and np.allclose(fr[-1][0], D.FWD, atol=1e-12)
    u, f = tr["elbow_bend"][-1]
    assert math.degrees(math.acos(np.clip(np.dot(u, f), -1, 1))) == pytest.approx(100.0)
    assert f[1] > 0 and f[2] > 0  # forearm up-forward, the anatomical flex direction
    assert tr["lateral_forearm_up"][D.LEAD_IN][1] is D.UP


def test_sent_at_frames_takes_the_last_send_at_or_before_the_frame() -> None:
    frames = [{"t": 0.0}, {"t": 1 / 30}, {"t": 2 / 30}, {"t": 3 / 30}]
    sent = [(0.0, {"a": 1.0}), (0.02, {"a": 2.0}), (2 / 30, {"a": 3.0}), (2 / 30, {"a": 4.0})]
    got = R._sent_at_frames(frames, sent)
    assert [g.get("a") for g in got] == [1.0, 2.0, 4.0, 4.0]
    assert R._sent_at_frames([{"t": 0.0}], []) == [{}]


def test_fk_points_round_trip() -> None:
    fk = R.FkEvaluator(R.fk_model_cfg("upperbody_sim"))
    q = {j: 0.0 for j in fk.joints("right")}
    sh, el, wr = fk.points("right", q)
    rest = fk.rm.frame_R.T @ (wr - sh)
    assert M.angle_deg(rest, np.array([0.0, -1.0, 0.0])) < 1e-3  # zero pose hangs down (MJCF euler 1.5708)
    lu, lf = fk.arm_lengths("right")
    assert np.linalg.norm(el - sh) == pytest.approx(lu) and np.linalg.norm(wr - el) == pytest.approx(lf)
    assert fk.points("right", {}) is None


def test_a11_gate() -> None:
    assert M.CRITERIA["A11"]["max_ratio_p95"] == 1.5 and M.CRITERIA["A11"]["max_forearm_err_deg"] == 30.0
    ok = {"analytic_ubp": {"ratio_p95": 1.2, "forearm_err_max_deg": 12.0},
          "numik": {"ratio_p95": 1.5, "forearm_err_max_deg": 30.0}}
    assert M.evaluate_gate({"a11": ok})["A11"]["status"] == M.PASS
    bad_ratio = dict(ok, numik={"ratio_p95": 1.6, "forearm_err_max_deg": 3.0})
    assert M.evaluate_gate({"a11": bad_ratio})["A11"]["status"] == M.FAIL
    bad_err = dict(ok, analytic_ubp={"ratio_p95": 1.0, "forearm_err_max_deg": 31.0})
    assert M.evaluate_gate({"a11": bad_err})["A11"]["status"] == M.FAIL
    assert M.evaluate_gate({"a11": {"numik": {"ratio_p95": None, "forearm_err_max_deg": 1.0}}})["A11"]["status"] == M.FAIL
    assert M.evaluate_gate({})["A11"]["status"] == M.NA


def test_b4_runs_through_the_real_pipeline() -> None:
    """One lane, the cheapest scenario of each part: finite, structured output."""
    cfg = D.G.load_eval_config()
    label, mode, cfg_l, robot_cfg, _ = next(x for x in D.G.lanes(cfg) if x[0] == "numik")
    fk = R.FkEvaluator(robot_cfg)
    lengths = fk.arm_lengths("right")
    seq = [D.skeleton({"right": (D.FWD, D.FWD), "left": (D.DOWN, D.DOWN)}, lengths)] * (D.LEAD_IN + 10)
    sent = D.run_sequence(cfg_l, mode, seq)
    assert len(sent) == len(seq) and sent[-1]
    sh, el, wr = fk.points("right", sent[-1])
    # held still at forward reach: the commanded forearm points forward
    assert M.angle_deg(wr - el, fk.rm.frame_R @ D.FWD) < 2.0
    c = D.b4c(cfg_l, mode, fk)
    assert c == {"applicable": False, "pass": None}  # numik commands no wrist joints


@pytest.fixture(scope="module")
def b4_result() -> dict:
    return D.evaluate_b4(D.G.load_eval_config())


# CRITERIA.md decision 12: with the 1.5/0.03 keypoint smoother (L1 lag 167 ms)
# and the 30 rad/s^2 arm acceleration limit, forward_reach on the upperbody_sim
# pole departure (analytic 5.62 deg) and numik (5.79 deg) exceed the 5 deg B4a
# limit; every other B4a scenario, incl. all analytic_ubp (hardware model), is strict.
B4A_ACCEPTED = {("analytic_upperbody_sim", "forward_reach"), ("numik", "forward_reach")}


def test_b4_gate_passes_b4a_except_decision_12(b4_result: dict) -> None:
    bad = {(lane, n) for lane, names in b4_result["gate"]["B4a"]["value"].items() for n in names}
    assert not (bad - B4A_ACCEPTED), b4_result["gate"]["B4a"]


def test_b4_gate_passes_b4c(b4_result: dict) -> None:
    assert b4_result["gate"]["B4c"]["status"] == M.PASS, b4_result["gate"]["B4c"]


@pytest.mark.xfail(strict=True, reason="CRITERIA.md decision 12: B4a forward_reach accepted for "
                                       "analytic_upperbody_sim (5.62 deg) and numik (5.79 deg), "
                                       "L1 lag 167 ms with the 1.5/0.03 smoother + 30 rad/s^2 accel; "
                                       "flips when a per-keypoint-group smoother passes it")
@pytest.mark.parametrize("lane", ["analytic_upperbody_sim", "numik"])
def test_b4a_forward_reach_decision_12(b4_result: dict, lane: str) -> None:
    assert "forward_reach" not in b4_result["gate"]["B4a"]["value"][lane], b4_result["gate"]["B4a"]


@pytest.mark.xfail(strict=True, reason="CRITERIA.md decision 12: B4b (still-pose 1 deg noise, wrist p99 "
                                       "0.055-0.077 m/s) accepted with the 1.5/0.03 keypoint smoother; "
                                       "flips when a per-keypoint-group smoother passes it")
def test_b4b_still_pose_noise_passes(b4_result: dict) -> None:
    g = b4_result["gate"]["B4b"]
    assert g["status"] == M.PASS, g


# ------------------------------------------------------------ decision 8 helpers
def _dirs(angles_deg: list[float]) -> list[np.ndarray]:
    return [np.array([math.cos(math.radians(a)), math.sin(math.radians(a)), 0.0]) for a in angles_deg]


def test_lag_tolerant_errors_and_best_delay() -> None:
    op = _dirs([2.0 * k for k in range(40)])          # 60 deg/s at 30 fps
    rob = [None] * 4 + op[:-4]                        # robot = operator delayed 4 frames
    lag_err = M.lag_tolerant_errors(rob, op, 5)
    assert lag_err[:4] == [None] * 4
    assert max(e for e in lag_err if e is not None) == pytest.approx(0.0, abs=1e-9)
    assert M.lag_tolerant_errors(rob, op, 2)[10] == pytest.approx(4.0, abs=1e-6)  # 2 frames short
    assert M.best_delay(rob, op, 10) == 4
    flipped = list(rob)
    flipped[20] = -flipped[20]                         # a 180 deg flip is never "lag"
    assert M.lag_tolerant_errors(flipped, op, 5)[20] == pytest.approx(180.0 - 0.0, abs=12.0)
    assert M.best_delay(_dirs([0.0] * 10), _dirs([0.5] * 10), 5) is None  # no operator motion


def test_speed_check_lag_and_catch_up() -> None:
    dt = 1 / 30
    op = [np.array([0.01 * k, 0.0, 0.0]) for k in range(20)]           # 0.3 m/s
    # stalls 6 frames, then catches up at 0.6 m/s until it is back on the operator's path
    rob = [np.zeros(3)] * 6 + [np.array([min(0.02 * (k - 6), 0.01 * k), 0.0, 0.0]) for k in range(6, 20)]
    bound = [2.0] * 20
    sp = M.speed_check(rob, op, bound, dt, 5, 1.5, 0.05)
    # 0.6 m/s > 1.5 x 0.3 + 0.05 = 0.5 m/s, but toward the operator and under the slew bound: allowed
    assert max(sp["excess"]) <= 0.0 and max(sp["excess0"]) > 0.0
    # moving AWAY from the operator at the same speed counts
    away = [np.zeros(3)] * 6 + [np.array([-0.02 * k, 0.0, 0.0]) for k in range(14)]
    assert max(M.speed_check(away, op, bound, dt, 5, 1.5, 0.05)["excess"]) > 0.0
    # faster than the slew-limited joints could move: counts even toward the operator
    assert max(M.speed_check(rob, op, [0.3] * 20, dt, 5, 1.5, 0.05)["excess"]) > 0.0
    # ratio form (A11) and its zero-lag INFO version
    assert max(sp["ratio"]) <= 1.5 + 1e-9 and max(sp["ratio0"]) > 1.5


def test_wrist_speed_bound_is_positive_and_scales() -> None:
    fk = R.FkEvaluator(R.fk_model_cfg("upperbody_sim"))
    q = {j: 0.3 for j in fk.joints("right")}
    b3 = fk.wrist_speed_bound("right", q, 3.0)
    assert b3 > 0 and fk.wrist_speed_bound("right", q, 6.0) == pytest.approx(2 * b3)
    assert fk.wrist_speed_bound("right", {}, 3.0) is None


def test_a11_blocked_frames_are_listed_not_hidden() -> None:
    """Decision 9: excluded side-frames leave the gated statistics but are listed;
    another bad frame still counts."""
    from types import SimpleNamespace

    fk = R.FkEvaluator(R.fk_model_cfg("upperbody_sim"))
    q0 = {j: 0.0 for s in ("right", "left") for j in fk.joints(s)}  # both arms hanging
    hang = {f"{s}_{n}": np.array([x, y, 0.0]) for s, x in (("right", 0.18), ("left", -0.18))
            for n, y in (("shoulder", 0.0), ("elbow", -0.25), ("wrist", -0.49))}
    frames, res = [], []
    for k in range(40):
        kp = dict(hang)
        if 10 <= k <= 25 or k >= 30:  # operator's left forearm sideways, robot stays hanging
            kp["left_wrist"] = kp["left_elbow"] + np.array([-0.24, 0.0, 0.0])
        frames.append({"k": k, "t": k / 30})
        res.append(SimpleNamespace(stage="cmd", aligned=SimpleNamespace(keypoints=kp)))
    sent = [(k / 30, q0) for k in range(40)]
    view = set(range(40))
    base = R._a11(frames, res, sent, fk, view, 3.0)
    # lag tolerance 250 ms = 8 frames: frames 18-25 and 38-39 exceed 30 deg
    assert base["frames_forearm_err_gt_30deg"] == 10 and base["blocked"] is None
    blk = {"side": "left", "frames": list(range(18, 26)), "reason": "test"}
    out = R._a11(frames, res, sent, fk, view, 3.0, blk)
    assert [x["frame"] for x in out["blocked"]["frames"]] == list(range(18, 26))
    assert all(x["deg"] > 30 for x in out["blocked"]["frames"])
    assert out["frames_forearm_err_gt_30deg"] == 2  # frames 38-39 still count
    assert out["forearm_err_deg"]["max"] > 30
    # the wrong side is not excluded
    other = R._a11(frames, res, sent, fk, view, 3.0, dict(blk, side="right"))
    assert other["frames_forearm_err_gt_30deg"] == 10
