"""hw-safety re-review #6 (HEAD 91e84d2) regressions. Items: (1) a reset key
pressed BEFORE an E-stop latch (an ESC tap or a stall / publisher fault the
watchdog thread latched while the main loop waited) cannot clear it, and a
short reset tap during the wait is not lost (scratchpad rr6 probe_reset_order);
(2) one deadman sample per frame for the pipeline's resync decision and
update(); (3) an ESC held across several samples does not re-latch after a
reset; (4) the lockstep replay latches on a scripted estop press itself."""

from __future__ import annotations

import logging
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cpp" / "tools" / "e2e"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import replay_io  # noqa: E402
import test_hw_safety_rr5 as T  # noqa: E402
import app.main as app_main  # noqa: E402
from core.config import load_config  # noqa: E402
from core.safety import SafetyConfig, SafetyLayer  # noqa: E402
from core.teleop_step import TeleopStep, build_safety_config  # noqa: E402
from core.types import JointCommand  # noqa: E402
from tracker.mock_tracker import MockTracker  # noqa: E402

CYCLE = T.CYCLE


@pytest.fixture(autouse=True)
def _quiet() -> Any:
    logging.disable(logging.WARNING)
    yield
    logging.disable(logging.NOTSET)


class _FaultPub(T._Pub):
    faulted = False


def _running(pub: T._Pub | None = None) -> tuple[T._FakePynput, SafetyLayer, Any, list[float]]:
    hk = T._FakePynput(["space", "esc", "r"])
    hk._on_press("space")
    t = [0.0]
    pub = pub if pub is not None else T._Pub()
    cfg = SafetyConfig(cycle_dt_s=CYCLE, safe_pose={"a": 0.0}, watchdog_thread=False,
                       max_output_acceleration_rad_s2=30.0)
    s = SafetyLayer(pub, cfg, hk, clock=lambda: t[0])
    s.start()
    s.update(JointCommand(0.0, {"a": 0.0}, 0.0), 1.0)
    return hk, s, pub, t


# ------------------------------------------------------------------- item 1
def test_item1_probe_reset_pressed_before_esc_tap_keeps_the_latch() -> None:
    hk, s, _pub, t = _running()
    was = app_main._poll_reset_key(s, hk, "r", False)
    hk._on_release("space")
    hk._on_press("r")  # R pressed first ...
    hk._on_press("esc")
    hk._on_release("esc")  # ... then ESC tapped, while the main loop waits
    t[0] = 0.01
    s.watchdog_tick()  # the watchdog thread latches the ESC edge
    assert s.estopped
    was = app_main._poll_reset_key(s, hk, "r", was)
    assert s.estopped  # before: cleared by the older R press
    # R still held: no new edge
    t[0] = 0.02
    was = app_main._poll_reset_key(s, hk, "r", was)
    assert s.estopped
    # a fresh press after the latch is the operator's answer
    hk._on_release("r")
    t[0] = 0.03
    hk._on_press("r")
    app_main._poll_reset_key(s, hk, "r", was)
    assert not s.estopped


@pytest.mark.parametrize("latch", ["stall", "publisher fault"])
def test_item1_reset_held_through_a_watchdog_latch_is_refused(latch: str) -> None:
    hk, s, pub, t = _running(_FaultPub())
    was = app_main._poll_reset_key(s, hk, "r", False)
    hk._on_release("space")
    t[0] = CYCLE
    hk._on_press("r")  # pressed (and held) while the main loop is blocked
    if latch == "stall":
        t[0] = 5 * CYCLE  # > watchdog_factor cycles without update()
    else:
        t[0] = 2 * CYCLE
        pub.faulted = True
    s.watchdog_tick()
    assert s.estopped
    for k in range(3):  # main loop resumes; R held through the latch
        t[0] = (6 + k) * CYCLE
        was = app_main._poll_reset_key(s, hk, "r", was)
        assert s.estopped  # before: the first poll saw an edge and reset
    pub.faulted = False
    hk._on_release("r")
    hk._on_press("r")
    app_main._poll_reset_key(s, hk, "r", was)
    assert not s.estopped


def test_item1_short_reset_tap_during_the_wait_is_not_lost() -> None:
    hk, s, _pub, t = _running()
    s.trigger_estop("estop hotkey")
    hk._on_release("space")
    was = app_main._poll_reset_key(s, hk, "r", False)
    t[0] = CYCLE
    hk._on_press("r")
    hk._on_release("r")  # tap between two polls (no poll saw the level)
    t[0] = 2 * CYCLE
    app_main._poll_reset_key(s, hk, "r", was)
    assert not s.estopped  # before: the level-sampled poll missed it


def test_item1_reset_edge_is_consumed_when_not_estopped() -> None:
    hk, s, _pub, t = _running()
    hk._on_release("space")
    hk._on_press("r")
    hk._on_release("r")
    app_main._poll_reset_key(s, hk, "r", False)  # not latched: edge dropped
    t[0] = CYCLE
    s.trigger_estop("estop hotkey")
    app_main._poll_reset_key(s, hk, "r", False)
    assert s.estopped


def test_item1_press_edges_are_stamped_on_the_layer_clock() -> None:
    hk = T._FakePynput(["space", "r"])
    _s, _pub, t = T._layer(hk)
    t[0] = 5.0
    hk._on_press("r")
    hk._on_press("r")  # OS key repeat: not a new edge, no new stamp
    t[0] = 6.0
    assert hk.take_press_time("R") == 5.0
    assert hk.take_press_time("r") is None
    hk._on_release("r")
    hk._on_press("r")
    assert hk.consume_press("r") and hk.take_press_time("r") is None


def test_item1_reset_estop_pressed_at_semantics() -> None:
    hk, s, _pub, t = _running()
    t[0] = 1.0
    s.trigger_estop("a")
    t[0] = 2.0
    s.trigger_estop("b")  # already latched: the latch time stays 1.0
    hk._on_release("space")
    assert not s.reset_estop_pressed_at(0.5)
    assert s.estopped
    assert s.reset_estop_pressed_at(1.0)  # not before the latch
    assert not s.estopped
    assert s.reset_estop_pressed_at(-1.0)  # not latched: nothing to clear


# ------------------------------------------------------------------- item 2
class _FlipHK:
    """Deadman level; ``flip`` arms a press that lands right AFTER the next
    deadman read (between the pipeline's read and update()'s)."""

    def __init__(self) -> None:
        self.held = {"space": True, "esc": False}
        self.flip = False

    def is_pressed(self, k: str) -> bool:
        v = self.held.get(k, False)
        if k == "space" and self.flip:
            self.flip = False
            self.held["space"] = True
        return v

    def start(self) -> None: ...
    def stop(self) -> None: ...


def test_item2_update_honours_the_pipeline_deadman_sample() -> None:
    hk = T._LevelHK()
    s, pub, t = T._layer(hk)
    s.update(JointCommand(0.0, {"a": 0.0}, 0.0), 1.0)
    t[0] = CYCLE
    s.update(JointCommand(t[0], {"a": 1.0}, t[0]), 1.0, deadman=False)  # sample: released
    assert pub.sent[-1]["a"] == 0.0
    hk.held["space"] = False
    t[0] = 2 * CYCLE
    s.update(JointCommand(t[0], {"a": 1.0}, t[0]), 1.0, deadman=True)  # own read: released
    assert pub.sent[-1]["a"] == 0.0
    # HOLD: release seen, then a press only update() saw does not clear it
    s.latch_hold("source lost")
    s.update(JointCommand(t[0], {"a": 1.0}, t[0]), 1.0)  # released: release seen
    hk.held["space"] = True
    assert s.hold_pending(False) and not s.hold_pending(True) and not s.hold_pending()
    t[0] = 3 * CYCLE
    s.update(JointCommand(t[0], {"a": 1.0}, t[0]), 1.0, deadman=False)
    assert s.hold_latched() is not None and pub.sent[-1]["a"] == 0.0
    t[0] = 4 * CYCLE
    s.update(JointCommand(t[0], {"a": 1.0}, t[0]), 1.0, deadman=True)
    assert s.hold_latched() is None and pub.sent[-1]["a"] > 0.0


def _rig(
    fixture: str, velocity_violation_factor: float | None = None
) -> tuple[TeleopStep, SafetyLayer, _FlipHK, list[float], list[Any], list[float]]:
    cfg = load_config(ROOT / "config" / "default.yaml")
    if velocity_violation_factor is not None:
        cfg["filter"]["velocity_violation_factor"] = velocity_violation_factor
    tracker = MockTracker(ROOT / "tests" / "fixtures" / fixture, loop=False)
    tracker._load()
    clock = [0.0]
    hk = _FlipHK()
    pub = T._Pub()
    safety = SafetyLayer(pub, replace(build_safety_config(cfg, 1 / 60, True, "mock"), watchdog_thread=False),
                         hotkey=hk, clock=lambda: clock[0])
    step = TeleopStep(cfg, safety, cycle_dt=CYCLE, publisher_kind="mock")
    reseeds: list[float] = []
    orig = step._filt.reseed

    def spy(positions: dict[str, float], timestamp: float) -> None:
        reseeds.append(clock[0])
        orig(positions, timestamp)

    step._filt.reseed = spy  # type: ignore[method-assign]
    safety.start()
    step.start(0.0)
    return step, safety, hk, clock, tracker._frames, reseeds


def test_item2_press_between_the_two_reads_does_not_command_unreseeded() -> None:
    # arm_circle: the operator keeps moving while the deadman is released, so
    # the filter's target drifts away from the held (sent) pose. Violation factor
    # 50 (= config/filter.yaml, ubp.yaml): with default.yaml's 5 the now-limited
    # r_shoulder_yaw target (1.17 rad from the sent pose after the release)
    # trips the 5x velocity-violation hold for frames 60..68 (re-review #8), so
    # nothing would move on frame 61.
    step, safety, hk, clock, frames, reseeds = _rig("arm_circle.jsonl", velocity_violation_factor=50.0)
    sent_after: list[dict[str, float]] = []
    ts: list[float] = []
    try:
        t = 0.0
        for i, f in enumerate(frames[:75]):
            clock[0] = t
            ts.append(t)
            if 50 <= i < 60:
                hk.held["space"] = False
            if i == 60:
                hk.flip = True  # pipeline reads released, update() would read pressed
            res = step.on_frame(replace(f, timestamp=t), now=t, gravity_up=None)
            if i >= 40:
                assert res.stage == "cmd", i
            sent_after.append(safety.sent_pose())
            t += CYCLE
    finally:
        safety.stop()
    assert sent_after[60] == sent_after[59]  # before: stepped toward the unreseeded target
    assert any(abs(sent_after[61][j] - sent_after[60][j]) > 1e-6 for j in sent_after[60])
    assert ts[61] in reseeds and ts[60] not in reseeds


def test_item2_hold_clearing_press_between_the_two_reads_waits_a_frame() -> None:
    step, safety, hk, clock, frames, reseeds = _rig("tpose.jsonl")
    ts: list[float] = []
    try:
        t = 0.0
        cleared_at = None
        for i, f in enumerate(frames[:70]):
            clock[0] = t
            ts.append(t)
            if i == 40:
                safety.latch_hold("source lost")
            if 45 <= i < 50:
                hk.held["space"] = False
            if i == 50:
                hk.flip = True
            step.on_frame(replace(f, timestamp=t), now=t, gravity_up=None)
            if cleared_at is None and i >= 40 and safety.hold_latched() is None:
                cleared_at = t
            t += CYCLE
    finally:
        safety.stop()
    # before: cleared by update() on the flip frame, reseeded one frame later
    assert cleared_at == ts[51]
    assert ts[51] in reseeds and ts[50] not in reseeds


# ------------------------------------------------------------------- item 3
def test_item3_esc_held_across_samples_then_released_does_not_relatch_after_reset() -> None:
    hk, s, pub, t = _running()
    hk._on_press("esc")
    for k in range(1, 5):  # held across several samples of every kind
        t[0] = k * CYCLE
        s.watchdog_tick()
        s.note_alive()
        s.update(JointCommand(t[0], {"a": 1.0}, t[0]), 1.0)
        assert s.estopped
    hk._on_release("esc")
    hk._on_release("space")
    assert s.reset_estop()
    hk._on_press("space")
    for k in range(5, 10):
        t[0] = k * CYCLE
        s.watchdog_tick()
        s.update(JointCommand(t[0], {"a": 1.0}, t[0]), 1.0)
    assert not s.estopped  # a lazily consumed edge would re-latch here
    assert pub.sent[-1]["a"] > 0.0


# ------------------------------------------------------------------- item 4
class _NullStep:
    def on_frame(self, item: Any, now: float) -> None: ...
    def on_source_timeout(self, now: float) -> None: ...


def _events(*evs: tuple[float, str, bool]) -> list[replay_io.ReplayItem]:
    return [replay_io.ReplayItem(kind="event", raw_t=t, t=t, key=k, pressed=p) for t, k, p in evs]


@pytest.mark.parametrize("deadman_held, estopped", [(True, True), (False, False)])
def test_item4_lockstep_latches_on_the_scripted_estop_press(deadman_held: bool, estopped: bool) -> None:
    clock = replay_io.VirtualClock()
    hk = replay_io.ScriptedHotkey()
    hk.apply("deadman", deadman_held)
    s = SafetyLayer(T._Pub(), SafetyConfig(cycle_dt_s=CYCLE, safe_pose={"a": 0.0}, watchdog_thread=False),
                    hotkey=hk, clock=clock.now)
    s.start()
    # estop tap answered by a reset press inside one cycle (no safety sample between)
    items = _events((0.010, "estop", True), (0.011, "estop", False), (0.012, "reset", True))
    trace: list[dict[str, Any]] = []
    replay_io.lockstep_schedule(items, clock=clock, safety=s, step=_NullStep(), hotkey=hk,
                                cycle_dt=CYCLE, trace=trace.append)
    # deadman held: the reset is refused and the press stays latched (before:
    # the reset edge dropped the unread edge and nothing ever latched);
    # released: the reset answers the latched press, as live AppRunner.
    assert [c["result"] for c in trace if c["call"] == "reset_estop"] == [not estopped]
    assert s.estopped is estopped
    s.watchdog_tick()
    assert s.estopped is estopped  # no stale edge re-latches later
