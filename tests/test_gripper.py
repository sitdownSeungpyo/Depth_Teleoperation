"""WP4(a) gripper channel (core/gripper.py): ratio, hysteresis, gating, rate limit, config
validation, tracker tip forwarding, publisher refusal, and backstop non-interference (R4-2).
Synthetic keypoints only; thresholds are the proposed (not validated) profile values."""

from __future__ import annotations

import copy
import logging
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from core.config import load_config
from core.gripper import GripperChannel, gripper_config, hand_ratio
from core.types import JointCommand, SkeletonFrame

ROOT = Path(__file__).resolve().parents[1]
REF = 0.09  # |hand_wrist - hand_middle_mcp| of the synthetic hand, m
DT = 1.0 / 30.0


@pytest.fixture(autouse=True)
def _quiet(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.ERROR)


def _gcfg_dict(**over: Any) -> dict[str, Any]:
    cfg = copy.deepcopy(load_config(ROOT / "config" / "talos_gripper.yaml"))
    cfg["gripper"].update(over)
    return cfg


def _hand(kp: dict, conf: dict, side: str, r: float, c: float = 0.9,
          origin: tuple[float, float, float] = (0.2, 0.9, 0.3), scale: float = 1.0) -> None:
    w = np.asarray(origin, dtype=np.float64)
    kp[f"{side}_hand_wrist"] = w
    kp[f"{side}_hand_middle_mcp"] = w + scale * np.array([0.0, -REF, 0.0])
    thumb = w + scale * np.array([0.02, -0.10, 0.01])
    kp[f"{side}_hand_thumb_tip"] = thumb
    kp[f"{side}_hand_index_tip"] = thumb + scale * np.array([r * REF, 0.0, 0.0])
    conf[f"{side}_hand_wrist"] = c
    conf[f"{side}_hand_middle_mcp"] = c


def _frame(t: float, right: float | None = None, left: float | None = None,
           conf_r: float = 0.9, conf_l: float = 0.9) -> SkeletonFrame:
    kp: dict[str, np.ndarray] = {}
    conf: dict[str, float] = {}
    if right is not None:
        _hand(kp, conf, "right", right, conf_r)
    if left is not None:
        _hand(kp, conf, "left", left, conf_l, origin=(-0.2, 0.9, 0.3))
    return SkeletonFrame(timestamp=t, keypoints=kp, confidence=conf)


@pytest.fixture()
def gcfg():  # noqa: ANN201
    g = gripper_config(load_config(ROOT / "config" / "talos_gripper.yaml"))
    assert g is not None
    return g


def _transitions(gs: list[float]) -> int:
    return sum(1 for a, b in zip(gs[:-1], gs[1:], strict=True) if a != b)


# ------------------------------------------------------------------ config / default off

def test_every_existing_profile_has_the_gripper_off() -> None:
    profiles = [p for p in sorted((ROOT / "config").glob("*.yaml"))
                if p.name not in ("talos_gripper.yaml", "robots.yaml")]
    loaded = 0
    for p in profiles:
        cfg = load_config(p)
        if "filter" not in cfg:  # a fragment (tracker.yaml, ...), not a profile
            continue
        assert gripper_config(cfg) is None, p.name
        loaded += 1
    assert loaded >= 6
    assert gripper_config(load_config(ROOT / "config" / "ubp.yaml")) is None
    assert "gripper" not in load_config(ROOT / "config" / "ubp.yaml")


def test_profile_values_are_the_proposed_ones(gcfg) -> None:  # noqa: ANN001
    assert (gcfg.mode, gcfg.r_closed, gcfg.r_open) == ("binary", 0.35, 0.55)
    assert gcfg.lost_hold_s == pytest.approx(0.1) and gcfg.max_velocity_rad_s == 1.0
    assert [(j.joint, j.side) for j in gcfg.joints] == [("r_gripper", "right"), ("l_gripper", "left")]
    # q_open 0.03 rad inside the model's 0 bound (no factor margin at a 0 bound; F6).
    assert all((j.q_open, j.q_closed) == (-0.03, -0.85) for j in gcfg.joints)


@pytest.mark.parametrize("edit, msg", [
    (lambda c: c["gripper"].update(enabled="false"), "must be true or false"),
    (lambda c: c["gripper"].update(mode="toggle"), "gripper.mode"),
    (lambda c: c["gripper"].update(r_closed=0.6), "r_closed < r_open"),
    (lambda c: c["gripper"].update(r_open=float("nan")), "finite"),
    (lambda c: c["gripper"].update(min_confidence=1.5), "min_confidence"),
    (lambda c: c["gripper"].update(max_velocity_rad_s=3.0), "below the SafetyLayer output slew"),
    (lambda c: c["gripper"].update(lost_hold_ms=0), "lost_hold_ms"),
    (lambda c: c["gripper"].update(initial="half"), "gripper.initial"),
    (lambda c: c["gripper"]["joints"].update(x={"q_open": 0, "q_closed": 1}), "unknown side"),
    (lambda c: c["filter"]["mechanical_limits"].pop("r_gripper"), "no entry for r_gripper"),
    (lambda c: c["gripper"]["joints"]["l"].update(q_closed=-0.95), "outside l_gripper's soft range"),
    (lambda c: c["gripper"]["joints"]["r"].update(q_closed=c["gripper"]["joints"]["r"]["q_open"]),
     "q_open == q_closed"),
    (lambda c: c["safety"]["safe_pose"].update(r_gripper=0.0), "safe_pose lists r_gripper"),
])
def test_invalid_gripper_config_refuses_to_start(edit, msg: str) -> None:  # noqa: ANN001
    cfg = _gcfg_dict()
    edit(cfg)
    with pytest.raises(ValueError, match=msg):
        gripper_config(cfg)


def test_enabled_gripper_refused_with_non_sim_publishers() -> None:
    from core.teleop_step import SIM_PUBLISHERS, check_gripper_publisher

    cfg = _gcfg_dict()
    for kind in ("dynamixel", "udp", "drlabs", "anything_new"):
        with pytest.raises(ValueError, match="simulation-only"):
            check_gripper_publisher(cfg, kind)
    for kind in SIM_PUBLISHERS:
        check_gripper_publisher(cfg, kind)
    off = _gcfg_dict(enabled=False)
    check_gripper_publisher(off, "dynamixel")  # off: nothing to refuse


def test_main_refuses_before_any_device_opens(monkeypatch: pytest.MonkeyPatch) -> None:
    """app/main.py run(): refused right after the config loads — before the tracker, the
    publisher (serial port) or the safety layer are built."""
    import app.main as m

    def boom(*a: Any, **k: Any) -> Any:
        raise AssertionError("device / publisher built before the gripper refusal")

    monkeypatch.setattr(m, "_build_publisher", boom)
    monkeypatch.setattr(m, "_build_tracker", boom)
    with pytest.raises(ValueError, match="simulation-only"):
        m.run(ROOT / "config" / "talos_gripper.yaml", "realsense", "dynamixel", require_deadman=True)


# ------------------------------------------------------------------ ratio and gating

def test_ratio_is_scale_and_translation_invariant() -> None:
    for scale, origin in ((1.0, (0.2, 0.9, 0.3)), (0.6, (1.0, -2.0, 3.0)), (1.7, (0, 0, 0.5))):
        kp: dict = {}
        conf: dict = {}
        _hand(kp, conf, "right", 0.42, origin=origin, scale=scale)
        r = hand_ratio(SkeletonFrame(0.0, kp, conf), "right", 0.5)
        assert r == pytest.approx(0.42, abs=1e-12)


@pytest.mark.parametrize("breaker", [
    lambda kp, cf: kp.pop("right_hand_thumb_tip"),
    lambda kp, cf: kp.pop("right_hand_index_tip"),
    lambda kp, cf: kp.pop("right_hand_middle_mcp"),
    lambda kp, cf: cf.pop("right_hand_wrist"),
    lambda kp, cf: cf.update(right_hand_wrist=0.3),
    lambda kp, cf: cf.update(right_hand_wrist=float("nan")),
    lambda kp, cf: kp.update(right_hand_index_tip=np.array([np.nan, 0.0, 0.0])),
    lambda kp, cf: kp.update(right_hand_middle_mcp=kp["right_hand_wrist"].copy()),
])
def test_unusable_hand_gives_no_ratio(breaker) -> None:  # noqa: ANN001
    f = _frame(0.0, right=0.2)
    breaker(f.keypoints, f.confidence)
    assert hand_ratio(f, "right", 0.5) is None


# ------------------------------------------------------------------ hysteresis

def test_binary_hysteresis_holds_between_thresholds(gcfg) -> None:  # noqa: ANN001
    ch = GripperChannel(gcfg, DT)
    seq = [0.7, 0.5, 0.4, 0.36, 0.34, 0.4, 0.5, 0.54, 0.56, 0.45, 0.30]
    want = [0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 1]
    got = []
    for i, r in enumerate(seq):
        ch.observe(_frame(i * DT, right=r), i * DT)
        got.append(ch.status(i * DT)["r_gripper"]["g"])
    assert got == want


def test_jitter_around_thresholds_one_switch_per_crossing(gcfg) -> None:  # noqa: ANN001
    """Spec WP4 §7: noise sigma 0.03 (proposed) on a slow open -> closed -> open sweep:
    exactly one switch per crossing."""
    rng = np.random.default_rng(4)
    clean = np.concatenate([np.linspace(0.75, 0.15, 90), np.linspace(0.15, 0.75, 90)])
    for trial in range(20):
        ch = GripperChannel(gcfg, DT)
        gs = []
        for i, r in enumerate(clean + rng.normal(0.0, 0.03, clean.size)):
            ch.observe(_frame(i * DT, right=float(r)), i * DT)
            gs.append(ch.status(i * DT)["r_gripper"]["g"])
        assert _transitions(gs) == 2, trial
        assert gs[-1] == 0.0 and max(gs) == 1.0


@pytest.mark.parametrize("r0, g0", [(0.75, 0.0), (0.15, 1.0)])
def test_still_hand_does_not_chatter(gcfg, r0: float, g0: float) -> None:  # noqa: ANN001
    """A4-1 on synthetic data: a still open / closed hand for 5 s (sigma 0.03) never switches."""
    rng = np.random.default_rng(9)
    ch = GripperChannel(gcfg, DT)
    gs = []
    for i in range(150):
        ch.observe(_frame(i * DT, right=r0 + float(rng.normal(0.0, 0.03))), i * DT)
        gs.append(ch.status(i * DT)["r_gripper"]["g"])
    assert set(gs) == {g0}


def test_switch_latency_is_one_frame_in_binary_mode(gcfg) -> None:  # noqa: ANN001
    """R4-3 (proposed <= 100 ms): g switches on the first frame past the threshold (the
    joint then moves at max_velocity_rad_s)."""
    ch = GripperChannel(gcfg, DT)
    ch.observe(_frame(0.0, right=0.7), 0.0)
    ch.observe(_frame(DT, right=0.2), DT)
    assert ch.status(DT)["r_gripper"]["g"] == 1.0


def test_proportional_mode(gcfg) -> None:  # noqa: ANN001
    ch = GripperChannel(replace(gcfg, mode="proportional"), DT)
    for r, g in ((0.9, 0.0), (0.55, 0.0), (0.45, 0.5), (0.35, 1.0), (0.1, 1.0)):
        ch.observe(_frame(0.0, right=r), 0.0)
        assert ch.status(0.0)["r_gripper"]["g"] == pytest.approx(g)


# ------------------------------------------------------------------ hand not seen / low confidence

def test_missing_hand_and_low_confidence_hold_the_last_state(gcfg) -> None:  # noqa: ANN001
    ch = GripperChannel(gcfg, DT)
    t = 0.0
    ch.observe(_frame(t, right=0.2), t)  # closed
    for k in range(1, 40):  # 1.3 s: hand gone, then a confident-looking "open" at low conf
        t = k * DT
        f = _frame(t) if k < 20 else _frame(t, right=0.9, conf_r=0.2)
        ch.observe(f, t)
        st = ch.status(t)["r_gripper"]
        assert st["g"] == 1.0 and st["r"] is None
    assert ch.status(t)["r_gripper"]["lost"] is True
    ch.observe(_frame(t + DT, right=0.9), t + DT)  # seen again, open
    st = ch.status(t + DT)["r_gripper"]
    assert st["g"] == 0.0 and st["lost"] is False


def test_lost_flag_after_lost_hold_ms(gcfg) -> None:  # noqa: ANN001
    ch = GripperChannel(gcfg, DT)
    assert ch.status(0.0)["r_gripper"]["lost"] is True  # never seen
    ch.observe(_frame(0.0, right=0.7), 0.0)
    assert ch.status(0.099)["r_gripper"]["lost"] is False
    assert ch.status(0.101)["r_gripper"]["lost"] is True


def test_hand_loss_never_snaps_the_joint(gcfg) -> None:  # noqa: ANN001
    ch = GripperChannel(gcfg, DT)
    ch.reseed({"r_gripper": -0.4, "l_gripper": 0.0})
    ch.observe(_frame(0.0, right=0.45), 0.0)  # in band: g stays initial (open)
    q = [ch.targets(i * DT)["r_gripper"] for i in range(3)]
    for i in range(3, 60):
        ch.observe(_frame(i * DT), i * DT)  # hand gone
        q.append(ch.targets(i * DT)["r_gripper"])
    steps = np.abs(np.diff([-0.4, *q]))
    assert steps.max() <= gcfg.max_velocity_rad_s * DT + 1e-12
    assert q[-1] == gcfg.joints[0].q_open  # reached the held state's q_open, at the rate limit


# ------------------------------------------------------------------ left / right

def test_sides_are_independent_and_follow_the_operator_hands(gcfg) -> None:  # noqa: ANN001
    ch = GripperChannel(gcfg, DT)
    ch.observe(_frame(0.0, right=0.2, left=0.8), 0.0)
    st = ch.status(0.0)
    assert (st["r_gripper"]["g"], st["l_gripper"]["g"]) == (1.0, 0.0)
    ch.observe(_frame(DT, right=0.8, left=0.2), DT)  # swapped hands -> swapped grippers
    st = ch.status(DT)
    assert (st["r_gripper"]["g"], st["l_gripper"]["g"]) == (0.0, 1.0)
    ch.observe(_frame(2 * DT, left=0.8), 2 * DT)  # right hand gone: r holds, l opens
    st = ch.status(2 * DT)
    assert (st["r_gripper"]["g"], st["l_gripper"]["g"]) == (0.0, 0.0)


def test_one_sided_config_commands_only_that_side(gcfg) -> None:  # noqa: ANN001
    ch = GripperChannel(replace(gcfg, joints=gcfg.joints[:1]), DT)
    ch.observe(_frame(0.0, right=0.2, left=0.2), 0.0)
    assert set(ch.targets(0.0)) == {"r_gripper"}


# ------------------------------------------------------------------ rate limit

def test_rate_limit_and_gap_cap(gcfg) -> None:  # noqa: ANN001
    ch = GripperChannel(gcfg, DT)
    ch.observe(_frame(0.0, right=0.2), 0.0)
    q0 = ch.targets(0.0)["r_gripper"]
    q_open = gcfg.joints[0].q_open
    assert q0 == pytest.approx(q_open - gcfg.max_velocity_rad_s * DT)  # from q_open (initial)
    q1 = ch.targets(1.0)["r_gripper"]  # 1 s gap: still one cycle's step at most
    assert q1 - q0 == pytest.approx(-gcfg.max_velocity_rad_s * DT)
    qs = [ch.targets(1.0 + k * DT)["r_gripper"] for k in range(1, 40)]
    assert min(qs) == pytest.approx(-0.85) and all(q >= -0.85 for q in qs)


def test_reseed_restarts_from_the_given_pose(gcfg) -> None:  # noqa: ANN001
    ch = GripperChannel(gcfg, DT)
    ch.observe(_frame(0.0, right=0.2), 0.0)
    ch.reseed({"r_gripper": -0.5, "l_gripper": float("nan"), "r_elbow": 1.0})
    out = ch.targets(DT)
    assert out["r_gripper"] == pytest.approx(-0.5 - gcfg.max_velocity_rad_s * DT)
    assert out["l_gripper"] == gcfg.joints[1].q_open  # nan ignored: initial open, held


def test_hold_freezes_at_the_given_value_and_resumes_rate_limited(gcfg) -> None:  # noqa: ANN001
    """F1: hold() returns the sent value (not moved toward q(g)); without one, the last
    target; targets() afterwards moves on from it at the rate limit."""
    ch = GripperChannel(gcfg, DT)
    ch.observe(_frame(0.0, right=0.2), 0.0)  # closed wanted
    assert ch.hold({"r_gripper": -0.4}, 0.0)["r_gripper"] == -0.4
    ch.observe(_frame(DT, right=0.9), DT)  # operator opens while frozen
    assert ch.hold({}, DT)["r_gripper"] == -0.4  # no sent value: last target, unchanged
    assert ch.hold({}, DT)["l_gripper"] == gcfg.joints[1].q_open  # never output: initial
    assert ch.targets(2 * DT)["r_gripper"] == pytest.approx(-0.4 + gcfg.max_velocity_rad_s * DT)


def test_state_changes_and_lost_transitions_are_logged_at_a_low_rate(
    gcfg, caplog: pytest.LogCaptureFixture  # noqa: ANN001
) -> None:
    caplog.set_level(logging.INFO, logger="core.gripper")
    ch = GripperChannel(gcfg, DT)
    rs = [0.2, 0.8] * 30  # 60 toggles in 2 s
    for i, r in enumerate(rs):
        ch.observe(_frame(i * DT, right=r, left=0.8), i * DT)
    for i in range(60, 75):  # right hand gone for 0.5 s
        ch.observe(_frame(i * DT, left=0.8), i * DT)
    lines = [r.getMessage() for r in caplog.records if "r_gripper" in r.getMessage()]
    assert 1 <= len(lines) <= 4  # at most one per joint per STATE_LOG_INTERVAL_S (1 s)
    assert any("more change(s)" in m for m in lines)
    assert any("hand lost" in m for m in lines)


# ------------------------------------------------------------------ tracker tips

class _Det:
    def __init__(self, side: str) -> None:
        self.side, self.confidence = side, 0.8
        self.landmarks = {i: np.array([0.001 * i, -0.002 * i, 0.0005 * i]) for i in range(21)}


class _Hands:
    def __init__(self) -> None:
        self.dets = [_Det("right"), _Det("left")]

    def detect(self, rgb: Any, ts: int, wrist_xy: Any) -> list[Any]:
        return self.dets


@pytest.mark.parametrize("forward", [False, True])
def test_tracker_forwards_tips_only_when_enabled_and_without_confidence(forward: bool) -> None:
    from tracker.frame_tracker import PoseFrameTracker

    def run(fwd: bool) -> tuple[dict, dict]:
        trk = PoseFrameTracker(body_backend=None, hand_backend=_Hands())  # type: ignore[arg-type]
        trk.forward_gripper_landmarks = fwd
        kp = {"right_wrist": np.array([0.2, 0.9, 0.3]), "left_wrist": np.array([-0.2, 0.9, 0.3])}
        conf = {"right_wrist": 0.9, "left_wrist": 0.9}
        trk._inject_hand_keypoints(np.zeros((4, 4, 3), np.uint8), 0, {"right": (0.5, 0.5)}, kp, conf)  # noqa: SLF001
        return kp, conf

    base_kp, base_conf = run(False)
    kp, conf = run(forward)
    assert conf == base_conf  # never a confidence entry for the tips
    tips = {f"{s}_{t}" for s in ("right", "left") for t in ("hand_thumb_tip", "hand_index_tip")}
    if forward:
        assert set(kp) == set(base_kp) | tips
        np.testing.assert_allclose(kp["right_hand_index_tip"], base_kp["right_wrist"] + _Det("r").landmarks[8])
        f0 = SkeletonFrame(0.0, base_kp, base_conf)
        f1 = SkeletonFrame(0.0, kp, conf)
        assert f1.mean_confidence() == f0.mean_confidence()
    else:
        assert set(kp) == set(base_kp) and not tips & set(kp)


def test_warns_once_when_the_hand_source_has_no_tips(caplog: pytest.LogCaptureFixture) -> None:
    from tracker.hand_backend import HandBackend, MediaPipeHandBackend, warn_if_no_gripper_landmarks

    class _NoTips(HandBackend):  # e.g. HaMeR: landmarks 0 / 5 / 9 / 17 only
        def start(self) -> None: ...
        def stop(self) -> None: ...
        def detect(self, rgb_image, timestamp_ms, body_wrist_image_xy):  # noqa: ANN001, ANN201
            return []

    caplog.set_level(logging.WARNING, logger="tracker.hand_backend")
    assert MediaPipeHandBackend.PROVIDES_GRIPPER_LANDMARKS is True
    assert warn_if_no_gripper_landmarks(MediaPipeHandBackend.__new__(MediaPipeHandBackend), "t") is False
    assert warn_if_no_gripper_landmarks(_NoTips(), "t") is True
    assert warn_if_no_gripper_landmarks(None, "mock tracker") is True
    msgs = [r.getMessage() for r in caplog.records]
    assert len(msgs) == 2 and all("hold its initial state" in m for m in msgs)


def test_tip_suffixes_match_the_core_names() -> None:
    from core import gripper as g
    from tracker.hand_backend import HAND_GRIPPER_LANDMARK_TO_SUFFIX, HAND_LANDMARK_TO_SUFFIX

    assert HAND_GRIPPER_LANDMARK_TO_SUFFIX == {4: g.THUMB_TIP, 8: g.INDEX_TIP}
    assert not set(HAND_GRIPPER_LANDMARK_TO_SUFFIX) & set(HAND_LANDMARK_TO_SUFFIX)
    assert HAND_LANDMARK_TO_SUFFIX[0] == g.HAND_WRIST and HAND_LANDMARK_TO_SUFFIX[9] == g.HAND_MIDDLE_MCP


# ------------------------------------------------------------------ R4-2 backstop

def test_gripper_only_change_never_trips_the_self_collision_backstop() -> None:
    """R4-2: on G1 (a collision model and backstop), commands that change only r_gripper /
    l_gripper are tracked: no group held, the gripper value is sent, the arms do not move."""
    from core.safety import SafetyLayer
    from core.teleop_step import build_safety_config

    class _Pub:
        def __init__(self) -> None:
            self.sent: list[dict[str, float]] = []

        def set_target(self, c: JointCommand) -> None:
            self.sent.append(dict(c.positions))

    cfg = load_config(ROOT / "config" / "g1.yaml")
    cfg["filter"]["mechanical_limits"].update(r_gripper=[-1.0, 0.0], l_gripper=[-1.0, 0.0])
    sc = replace(build_safety_config(cfg, 1 / 60, False, "mock", mode="numik"), watchdog_thread=False)
    assert sc.self_collision is not None
    clock = [0.0]
    pub = _Pub()
    safety = SafetyLayer(pub, sc, clock=lambda: clock[0])
    arms = {j: float(v) for j, v in cfg["safety"]["safe_pose"].items()}
    for k in range(60):
        clock[0] = k * DT
        g = -0.9 * (0.5 - 0.5 * math.cos(math.pi * k / 30))  # close, then open again
        assert safety.update(JointCommand(clock[0], {**arms, "r_gripper": g, "l_gripper": g}),
                             mean_confidence=1.0) is True, k
        assert safety.collision_held() == ()
    assert min(s["r_gripper"] for s in pub.sent) < -0.8
    for s in pub.sent:
        assert {j: s[j] for j in arms} == arms
