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
from collections.abc import Iterator
from dataclasses import replace
from typing import Any

import pytest

from core.safety import FEEDBACK_RETRY_S
from tests.test_hw_safety_rr22 import CYCLE, _caps, _frames, _hw_step, _robot_pose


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
