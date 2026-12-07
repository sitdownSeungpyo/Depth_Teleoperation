"""Source loss must not command a filter state that was never reseeded.

hw-safety review (C++ counterparts: cpp/tests/test_control_pipeline.cpp
SourceLossResync*): on_source_timeout used to call update(last filtered, conf
0) with no withhold, whatever the resync state, and _last_filtered follows the
operator also on withheld frames and while the deadman is released. During the
source-loss grace the safety layer passes that command through, so:

Route 1: hardware, nothing sent yet; the HOLD-clearing press lands on a
    withheld frame (no pose feedback); the tracker drops; a feedback read
    succeeds in the gap -> the robot slewed from its feedback pose toward the
    stale operator pose until hold_after_loss_s latched the HOLD.
Route 2: the filter tracks the operator while the deadman is released; the
    tracker drops; the operator presses in the gap -> the timeout tracked the
    stale pose without a reseed.

On a source timeout a command is now sent only if it continues what was being
commanded (the last frame was tracked from a reseeded filter and sent);
otherwise the timeout keeps liveness / E-stop / HOLD bookkeeping on the real
deadman and leaves the resync armed."""

from __future__ import annotations

import logging
import math
from collections.abc import Iterator
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

import core.teleop_step as teleop_step_mod
from core.config import load_config
from core.retarget import SingularConfigurationError
from core.safety import FEEDBACK_RETRY_S
from core.teleop_step import TeleopStep
from core.types import JointCommand
from tests.test_hw_safety_rr22 import CYCLE, ROOT, _caps, _frames, _hw_step, _robot_pose


class _Rig:
    """Hardware TeleopStep (require_reference, real SafetyLayer, injected clock)
    driven frame by frame and timeout by timeout."""

    def __init__(self) -> None:
        self.pose_a, self.caps = _robot_pose(), _caps()
        (self.step, self.safety, self.pub, self.hk, self.clock,
         self.reseeds) = _hw_step(self.pose_a)
        self.frames = _frames()
        self.safety.start()
        self.step.start(0.0)

    def frame(self, i: int, held: bool, feedback: bool, reacquire: bool = False) -> Any:
        t = i * CYCLE
        self.clock[0] = t
        self.hk.held["space"] = held
        self.pub.feedback_on = feedback
        f = replace(self.frames[i], timestamp=t, operator_reacquired=reacquire)
        return self.step.on_frame(f, now=t, gravity_up=None)

    def timeouts(self, t_last: float, until: float, held: Any, feedback: bool) -> list[float]:
        """on_source_timeout every CYCLE from the first timeout after t_last
        through ``until``; held(t) sets the deadman. Returns the call times."""
        out: list[float] = []
        k = 2
        while t_last + k * CYCLE <= until + 1e-9:
            t = t_last + k * CYCLE + 1e-6  # past the threshold (float ulp)
            self.clock[0] = t
            self.hk.held["space"] = held(t)
            self.pub.feedback_on = feedback
            assert self.step.on_source_timeout(t) is not None
            out.append(t)
            k += 1
        return out

    def assert_within_step(self, positions: dict[str, float], ref: dict[str, float]) -> None:
        for j, v in positions.items():
            assert abs(v - ref[j]) <= self.caps[j] + 1e-9, j


@pytest.fixture
def rig() -> Iterator[_Rig]:
    logging.disable(logging.ERROR)
    r = _Rig()
    try:
        yield r
    finally:
        r.safety.stop()
        logging.disable(logging.NOTSET)


def test_route1_hold_cleared_on_a_withheld_frame_then_source_loss_sends_nothing(rig: _Rig) -> None:
    # HOLD latched at frame 0 (first acquisition); released through calibration
    # and the first cmd frames (update() records the release); the press at frame
    # 35 clears the HOLD on a withheld frame (nothing sent, no pose feedback).
    res = [rig.frame(i, held=i >= 35, feedback=False, reacquire=i == 0) for i in range(36)]
    assert res[34].stage == "cmd" and res[35].stage == "cmd"
    assert rig.safety.hold_latched() is None
    assert rig.pub.sent == []
    far = max(abs(v - rig.pose_a[j]) for j, v in res[35].filtered.positions.items())
    assert far > 0.5  # the filter tracked the operator, away from the robot
    # the tracker drops for 1 s (deadman held); the bus answers again
    t_last = 35 * CYCLE
    ticks = rig.timeouts(t_last, t_last + 1.0, held=lambda _t: True, feedback=True)
    assert ticks and ticks[-1] - t_last > FEEDBACK_RETRY_S + rig.step.hold_after_loss_s
    # before: slewed from the feedback pose toward the stale operator pose
    assert rig.pub.sent == []
    assert rig.step._resync  # the next real frame reseeds
    assert not rig.safety.debug_state()["estopped"]  # liveness kept


def test_route2_press_during_the_gap_does_not_track_the_stale_pose(rig: _Rig) -> None:
    # seeded from the feedback at frame 0, deadman held from the start: frames
    # 29-31 tracked and sent; released at 32-59 (the filter keeps tracking the
    # operator while the robot holds)
    for i in range(60):
        rig.frame(i, held=i < 32, feedback=True)
    assert rig.pub.sent
    n_sent = len(rig.pub.sent)
    held_pose = rig.pub.sent[-1][1]
    stale = rig.step._last_filtered.positions
    assert max(abs(v - held_pose[j]) for j, v in stale.items()) > 0.3
    # the tracker drops for 0.3 s (< hold_after_loss_s, no HOLD); the operator
    # presses at once
    t_last = 59 * CYCLE
    rig.timeouts(t_last, t_last + 0.3, held=lambda _t: True, feedback=True)
    # before: slewed from the held pose toward the stale filtered pose
    assert [p for _t, p in rig.pub.sent[n_sent:] if p != held_pose] == []
    # the next real frame reseeds from the sent pose and commands one step from it
    res = rig.frame(69, held=True, feedback=True)
    assert rig.reseeds[-1] == (69 * CYCLE, held_pose)
    assert res.stage == "cmd"
    rig.assert_within_step(res.filtered.positions, held_pose)
    rig.assert_within_step(rig.pub.sent[-1][1], held_pose)


def test_hold_clearing_press_on_a_withheld_frame_waits_for_the_feedback(rig: _Rig) -> None:
    """Reviewer test (a): the press that clears the HOLD is itself withheld
    (nothing sent yet, no pose feedback): the HOLD clears, nothing is sent until
    a feedback read succeeds, and the first command is one step from the robot
    pose."""
    res = [rig.frame(i, held=i >= 35, feedback=i >= 40, reacquire=i == 0) for i in range(80)]
    assert res[35].stage == "cmd"
    assert rig.safety.hold_latched() is None
    assert rig.pub.sent
    t_first = rig.pub.sent[0][0]
    k = round(t_first / CYCLE)
    assert k >= 40  # nothing sent before the feedback is back
    assert [x for x in rig.reseeds if x[0] > 35 * CYCLE - 1e-9] == [(t_first, rig.pose_a)]
    assert res[k].stage == "cmd"
    rig.assert_within_step(res[k].filtered.positions, rig.pose_a)
    rig.assert_within_step(rig.pub.sent[0][1], rig.pose_a)


def test_source_timeout_while_withheld_sends_nothing(rig: _Rig) -> None:
    """Reviewer test (b): deadman held from the start, no pose feedback, so the
    cmd frames are withheld; the tracker drops and the bus answers in the gap:
    nothing is sent, and the next real frame seeds from the robot pose."""
    res = [rig.frame(i, held=True, feedback=False) for i in range(40)]
    assert res[39].stage == "cmd"
    assert rig.pub.sent == []
    t_last = 39 * CYCLE
    rig.timeouts(t_last, t_last + 0.4, held=lambda _t: True, feedback=True)  # < hold_after_loss_s
    assert rig.pub.sent == []  # before: slewed from the feedback pose toward the stale pose
    res_k = rig.frame(52, held=True, feedback=True)
    assert rig.reseeds[-1] == (52 * CYCLE, rig.pose_a)
    assert res_k.stage == "cmd"
    assert rig.pub.sent and rig.pub.sent[0][0] == 52 * CYCLE
    rig.assert_within_step(res_k.filtered.positions, rig.pose_a)
    rig.assert_within_step(rig.pub.sent[0][1], rig.pose_a)


# ---- hw-safety review F1: _loss_commanding stale across a non-commanding frame
# A tracked, sent cmd frame sets _loss_commanding. The frames after it that send
# no tracked command (calib, retarget_err, align_err, nan_hold, no_body; Mode N
# no_arms) used to leave it set, also across a deadman release -> press seen
# (or not even seen) on those frames, so the next source timeout re-commanded
# the pre-release "last tracked target" once. An interruption (E-stopped,
# released, HOLD blocking) seen on any of those frames, and an operator
# re-acquisition, now clear it (fail closed): the timeout only keeps liveness /
# HOLD / E-stop bookkeeping (withhold) and the next commanding frame resyncs.
def _record_updates(safety: Any) -> list[tuple[dict[str, float], bool]]:
    """Wrap safety.update: records (positions, withhold) of every call."""
    calls: list[tuple[dict[str, float], bool]] = []
    orig = safety.update

    def update(command: JointCommand, mean_confidence: float = 1.0,
               deadman: bool | None = None, withhold: bool = False) -> bool:
        calls.append((dict(command.positions), withhold))
        return orig(command, mean_confidence=mean_confidence, deadman=deadman, withhold=withhold)

    safety.update = update
    return calls


def _tracked_then(rig: _Rig, n: int = 40) -> dict[str, float]:
    """Frames [0, n) with the deadman held and feedback: seeded at frame 0, the
    cmd frames tracked and sent. Returns the last tracked target."""
    res = [rig.frame(i, held=True, feedback=True) for i in range(n)]
    assert res[-1].stage == "cmd" and rig.pub.sent
    assert rig.step._loss_commanding  # tracked from a reseeded filter and sent
    return dict(rig.step._last_filtered.positions)


def test_f1_release_and_press_on_retarget_err_frames_then_loss_does_not_track_stale_target(
        rig: _Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    stale = _tracked_then(rig)

    def _singular(*_a: Any, **_k: Any) -> dict[str, float]:
        raise SingularConfigurationError("test: degenerate")

    monkeypatch.setattr(teleop_step_mod, "retarget_full_upper_body", _singular)
    # released at frames 40-44, pressed again at 45-49; every frame retarget_err
    # (the press resyncs from the sent pose, then the frame returns early)
    res = [rig.frame(i, held=i >= 45, feedback=True) for i in range(40, 50)]
    assert [r.stage for r in res] == ["retarget_err"] * 10
    calls = _record_updates(rig.safety)
    rig.timeouts(49 * CYCLE, 49 * CYCLE + 0.3, held=lambda _t: True, feedback=True)
    assert calls
    # before: update(stale pre-release target) without withhold -> tracked
    assert [(p == stale, w) for p, w in calls if not w] == []
    assert rig.step._resync  # the next real frame reseeds


def test_f1_release_and_press_on_align_err_frames_then_loss_does_not_track_stale_target(
        rig: _Rig) -> None:
    stale = _tracked_then(rig)
    # align_err returns before the interruption check: the release at frame 40
    # and the press at 41 are never seen by the pipeline
    for i, held in ((40, False), (41, True)):
        rig.clock[0] = t = i * CYCLE
        rig.hk.held["space"] = held
        f = rig.frames[i]
        bad = replace(f, timestamp=t, keypoints={k: v for k, v in f.keypoints.items() if k != "head"})
        assert rig.step.on_frame(bad, now=t, gravity_up=None).stage == "align_err"
    calls = _record_updates(rig.safety)
    rig.timeouts(39 * CYCLE, 39 * CYCLE + 0.3, held=lambda _t: True, feedback=True)
    assert calls
    assert [(p == stale, w) for p, w in calls if not w] == []  # before: tracked the stale target
    assert rig.step._resync


class _WithholdSpy:
    """Safety double with the deadman held throughout: records (kind, withhold)."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, bool]] = []
        self.holds: list[str] = []
        self.held = True

    def note_alive(self) -> None:
        self.calls.append(("note_alive", False))

    def update(self, command: JointCommand, mean_confidence: float = 1.0,
               deadman: bool | None = None, withhold: bool = False) -> None:
        self.calls.append(("update", withhold))

    def trigger_estop(self, reason: str = "manual") -> None:
        self.calls.append(("trigger_estop", False))

    def debug_state(self) -> dict[str, Any]:
        return {"estopped": False, "ramping": False, "loss_started_at": None, "armed": True}

    def sent_pose(self) -> dict[str, float]:
        return {}

    def deadman_held(self) -> bool:
        return self.held

    def hold_latched(self) -> str | None:
        return None

    def hold_pending(self, deadman: bool | None = None) -> bool:
        return False

    def initial_reference_pose(self) -> dict[str, float]:
        return {}

    def latch_hold(self, reason: str) -> None:
        self.holds.append(reason)


def _no_head(f: Any) -> Any:
    return replace(f, keypoints={k: v for k, v in f.keypoints.items() if k != "head"})


def _nan_wrist(f: Any) -> Any:
    kp = dict(f.keypoints)
    kp["right_wrist"] = np.array([math.nan, 0.0, 0.0])
    return replace(f, keypoints=kp)


@pytest.mark.parametrize("path", ["calib", "retarget_err", "align_err", "nan_hold", "no_body"])
def test_f1_every_non_commanding_frame_path_clears_loss_commanding(
        path: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each Mode A early return after a tracked cmd frame, with the deadman
    released on that frame and held again for the timeout: the timeout does
    not re-command the last tracked target (withheld update). (With the
    deadman held throughout the flag stays: a sustained unusable stream keeps
    its D8 grace -> ramp, tests/test_teleop_step_numik.py occlusion tests.)"""
    logging.disable(logging.ERROR)
    try:
        spy = _WithholdSpy()
        step = TeleopStep(load_config(ROOT / "config" / "default.yaml"), spy,  # type: ignore[arg-type]
                          cycle_dt=CYCLE, publisher_kind="mock")
        step.start(0.0)
        frames = _frames()
        for i in range(30):
            r = step.on_frame(replace(frames[i], timestamp=i * CYCLE), now=i * CYCLE, gravity_up=None)
        assert r.stage == "cmd" and step._loss_commanding
        t = 30 * CYCLE
        f = replace(frames[30], timestamp=t)
        if path == "calib":
            f = replace(f, operator_reacquired=True)  # recalibrates
        elif path == "retarget_err":
            def _singular(*_a: Any, **_k: Any) -> dict[str, float]:
                raise SingularConfigurationError("test: degenerate")
            monkeypatch.setattr(teleop_step_mod, "retarget_full_upper_body", _singular)
        elif path == "align_err":
            f = _no_head(f)
        elif path == "nan_hold":
            f = _nan_wrist(f)
        spy.held = False  # released on this frame only
        res = step.on_frame(None if path == "no_body" else f, now=t, gravity_up=None)
        assert res.stage == path
        spy.held = True  # pressed again before the timeout
        spy.calls.clear()
        assert step.on_source_timeout(t + 2.0 * CYCLE + 1e-3) is not None
        assert spy.calls == [("update", True)]  # before: ("update", False), the stale target
    finally:
        logging.disable(logging.NOTSET)
