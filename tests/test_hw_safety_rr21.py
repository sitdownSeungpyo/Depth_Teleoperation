"""Review findings A-C (deadman level confirmation, first-press resync,
single-frame-drop resync):

A. PynputHotkey derived the deadman level only from listener events: a lost
   key-up (Win+L, UAC, RDP switch, a hook Windows removed, a dead listener)
   kept is_pressed('space') True. The level is now confirmed against the real
   key state (injected; GetAsyncKeyState on Windows) and a dead listener / a
   failing key-state read fails closed (deadman released, E-stop key pressed,
   E-stop latched with the fault as reason).
B. The first deadman press with nothing sent yet did not reseed the filter
   (sent_pose() empty), although the filter had tracked the operator while the
   deadman was released: the resync now reseeds from the pose feedback
   (initial_reference_pose), and the one-time start seed is retried while the
   feedback is still empty.
C. Every single dropped frame (gap = source_timeout_s = 2 cycles) restarted
   the filter from rest: on_source_timeout now resyncs only when the loss
   changed what was sent (ramp, HOLD, update() not tracked)."""

from __future__ import annotations

import copy
import logging
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

import app.main as app_main
import core.safety as safety_mod
from core.config import load_config
from core.safety import PynputHotkey, SafetyConfig, SafetyLayer
from core.teleop_step import TeleopStep, build_filter, build_safety_config
from core.types import JointCommand
from tracker.mock_tracker import MockTracker

ROOT = Path(__file__).resolve().parents[1]
CYCLE = 1.0 / 30.0


@pytest.fixture(autouse=True)
def _key_state_platform(fake_key_state_platform: None) -> None:
    """Every test here: a platform with a key-state source and no Remote
    Desktop session, whatever the OS (tests/conftest.py)."""


# ------------------------------------------------------------------ fakes
class _Keyboard:
    """The physical key state the backend polls (what GetAsyncKeyState reads)."""

    def __init__(self) -> None:
        self.down: set[str] = set()
        self.error: Exception | None = None
        self.reads = 0

    def __call__(self, key: str) -> bool:
        self.reads += 1
        if self.error is not None:
            raise self.error
        return key in self.down


class _Listener:
    """Stands in for pynput's Listener thread."""

    def __init__(self, on_press: Any, on_release: Any) -> None:
        self.on_press, self.on_release = on_press, on_release
        self.alive = False
        self.daemon = False

    def start(self) -> None:
        self.alive = True

    def stop(self) -> None:
        self.alive = False

    def is_alive(self) -> bool:
        return self.alive


class _Hotkey(PynputHotkey):
    """PynputHotkey with key names as key objects (no pynput), a fake keyboard
    and a fake listener."""

    def __init__(self, kb: _Keyboard, keys: tuple[str, ...] = ("space", "esc", "r")) -> None:
        self.listeners: list[_Listener] = []

        def factory(on_press: Any, on_release: Any) -> _Listener:
            self.listeners.append(_Listener(on_press, on_release))
            return self.listeners[-1]

        super().__init__(list(keys), deadman_key="space", estop_key="esc", key_state=kb,
                         listener_factory=factory)

    def _normalise(self, key: Any) -> str | None:
        return key

    # the physical key AND its event (a lost event = only the first line)
    def press(self, kb: _Keyboard, key: str) -> None:
        kb.down.add(key)
        self._on_press(key)

    def release(self, kb: _Keyboard, key: str) -> None:
        kb.down.discard(key)
        self._on_release(key)


class _Pub:
    def __init__(self, feedback: dict[str, float] | None = None) -> None:
        self.sent: list[dict[str, float]] = []
        self.feedback = feedback
        self.feedback_on = True

    def start(self) -> None: ...
    def stop(self) -> None: ...

    def set_target(self, c: JointCommand) -> None:
        self.sent.append(dict(c.positions))

    def current_joint_state(self) -> dict[str, float]:
        return dict(self.feedback) if self.feedback is not None and self.feedback_on else {}


class _LevelHK:
    def __init__(self) -> None:
        self.held = {"space": False, "esc": False}

    def is_pressed(self, k: str) -> bool:
        return self.held.get(k, False)

    def start(self) -> None: ...
    def stop(self) -> None: ...


def _layer(hk: Any) -> tuple[SafetyLayer, _Pub, list[float]]:
    t = [0.0]
    cfg = SafetyConfig(cycle_dt_s=CYCLE, safe_pose={"a": 0.0}, watchdog_thread=False,
                       max_output_acceleration_rad_s2=30.0)
    pub = _Pub()
    s = SafetyLayer(pub, cfg, hk, clock=lambda: t[0])
    s.start()
    return s, pub, t


# ======================================================== A: deadman level
def test_a_lost_key_up_reads_released() -> None:
    kb = _Keyboard()
    hk = _Hotkey(kb)
    hk.start()
    hk.press(kb, "space")
    assert hk.is_pressed("space")
    kb.down.discard("space")  # key-up lost (Win+L, UAC, removed hook): no release event
    assert not hk.is_pressed("space")  # before: True, the robot kept tracking
    hk.press(kb, "space")  # pressed again: held again (the stale event level is harmless)
    assert hk.is_pressed("space")


def test_a_lost_key_up_stops_tracking_in_safety_layer() -> None:
    kb = _Keyboard()
    hk = _Hotkey(kb)
    s, pub, t = _layer(hk)
    hk.press(kb, "space")
    s.update(JointCommand(0.0, {"a": 0.0}, 0.0), 1.0)
    kb.down.discard("space")  # released, key-up event lost
    for k in range(1, 10):
        t[0] = k * CYCLE
        s.update(JointCommand(t[0], {"a": 1.0}, t[0]), 1.0)
    assert pub.sent[-1]["a"] == 0.0  # held, not tracking toward 1.0


def test_a_hook_without_events_still_sees_estop_held() -> None:
    kb = _Keyboard()
    hk = _Hotkey(kb)
    s, _pub, t = _layer(hk)
    kb.down.add("esc")  # the hook no longer delivers events; the key is held
    t[0] = CYCLE
    s.watchdog_tick()
    assert s.estopped and s.status()["estop_reason"] == "estop hotkey"


def test_a_dead_listener_fails_closed_and_latches_estop() -> None:
    kb = _Keyboard()
    hk = _Hotkey(kb)
    s, pub, t = _layer(hk)
    hk.press(kb, "space")
    s.update(JointCommand(0.0, {"a": 0.0}, 0.0), 1.0)
    assert not s.estopped
    hk.listeners[-1].alive = False  # listener thread died
    assert hk.health_fault() == "hotkey error: listener stopped"
    assert not hk.is_pressed("space")  # deadman released although the key is down
    assert hk.is_pressed("esc")  # E-stop key reads pressed
    t[0] = CYCLE
    s.watchdog_tick()
    assert s.estopped and s.status()["estop_reason"] == "hotkey error: listener stopped"
    hk.release(kb, "space")
    assert not s.reset_estop()  # permanent: no reset clears it


def test_a_key_state_error_is_a_permanent_fault() -> None:
    kb = _Keyboard()
    hk = _Hotkey(kb)
    s, pub, t = _layer(hk)
    hk.press(kb, "space")
    kb.error = OSError("user32 gone")
    t[0] = CYCLE
    s.update(JointCommand(t[0], {"a": 1.0}, t[0]), 1.0)
    assert s.estopped
    assert s.status()["estop_reason"] == "hotkey error: key state: user32 gone"
    kb.error = None
    assert hk.health_fault() == "hotkey error: key state: user32 gone"
    assert not hk.is_pressed("space") and hk.is_pressed("esc")
    assert pub.sent == []


def test_a_listener_missing_pynput_is_a_fault(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "pynput", None)
    monkeypatch.setitem(sys.modules, "pynput.keyboard", None)
    kb = _Keyboard()
    hk = PynputHotkey(["space", "esc"], deadman_key="space", estop_key="esc", key_state=kb)
    hk.start()
    assert hk.health_fault() == "hotkey error: pynput unavailable"
    assert not hk.is_pressed("space") and hk.is_pressed("esc")


def test_a_before_start_and_after_stop_nothing_reads_held() -> None:
    kb = _Keyboard()
    hk = _Hotkey(kb)
    kb.down.add("space")
    assert not hk.is_pressed("space")  # no event seen
    hk.start()
    hk.press(kb, "space")
    assert hk.is_pressed("space")
    hk.stop()
    assert hk.health_fault() is None  # a stopped listener is not a fault
    assert not hk.is_pressed("space")
    assert not hk.is_pressed("x")  # not a wanted key: never polled as held


def test_a_no_key_state_source(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    monkeypatch.setattr(safety_mod, "key_state_supported", lambda: False)
    with pytest.raises(ValueError, match="real key state"):
        PynputHotkey(["space", "esc"])  # require_key_state defaults to True
    with caplog.at_level(logging.WARNING):
        hk = PynputHotkey(["space", "esc"], require_key_state=False)  # sim only
    assert "event level only" in caplog.text
    assert hk._key_state is None


def test_a_check_deadman_policy_refuses_hardware_without_key_state(
        monkeypatch: pytest.MonkeyPatch) -> None:
    app_main.check_deadman_policy("dynamixel", True)  # this platform (Windows): fine
    monkeypatch.setattr(app_main, "key_state_supported", lambda: False)
    with pytest.raises(app_main.DeadmanRequiredError, match="key state"):
        app_main.check_deadman_policy("dynamixel", True)
    app_main.check_deadman_policy("mock", True)  # sim: event level allowed


def test_a_build_safety_wires_roles_and_requires_key_state(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = load_config(ROOT / "config" / "default.yaml")
    made: list[dict[str, Any]] = []

    class _Spy(PynputHotkey):
        def __init__(self, keys: list[str], **kw: Any) -> None:
            made.append({"keys": keys, **kw})
            super().__init__(keys, key_state=_Keyboard(), **{k: v for k, v in kw.items()
                                                             if k != "key_state"})

    monkeypatch.setattr(app_main, "PynputHotkey", _Spy)
    app_main._build_safety(cfg, _Pub(), 1 / 30, with_hotkey=True, publisher_kind="mock")
    scfg = build_safety_config(cfg, 1 / 30, True, "mock")
    assert made[-1]["deadman_key"] == scfg.deadman_key and made[-1]["estop_key"] == scfg.estop_key
    assert made[-1]["require_key_state"] is False  # mock: sim
    hw = load_config(ROOT / "config" / "ubp.yaml")
    app_main._build_safety(hw, _Pub(), 1 / 30, with_hotkey=True, publisher_kind="dynamixel")
    assert made[-1]["require_key_state"] is True  # hardware


def test_a_virtual_key_table_matches_cpp() -> None:
    # cpp/src/win32_hotkey.cpp hotkey_vk_from_name (winuser.h values)
    hotkey_vk_from_name = safety_mod.hotkey_vk_from_name
    assert hotkey_vk_from_name("space") == 0x20
    assert hotkey_vk_from_name("ESC") == 0x1B
    assert hotkey_vk_from_name("r") == 0x52
    assert hotkey_vk_from_name("7") == 0x37
    assert hotkey_vk_from_name("f12") == 0x7B
    assert hotkey_vk_from_name("shift_r") == 0xA1
    assert hotkey_vk_from_name("page_down") == 0x22
    for bad in ("f0", "f13", "f01", "", "spacebar", "/"):
        with pytest.raises(ValueError):
            hotkey_vk_from_name(bad)


# ============================================== B: first press, nothing sent
def _frames() -> list[Any]:
    tr = MockTracker(ROOT / "tests" / "fixtures" / "tpose.jsonl", loop=False)
    tr._load()
    return tr._frames


def _hw_step(cfg: dict[str, Any], pose_a: dict[str, float]) -> tuple[
        TeleopStep, SafetyLayer, _Pub, _LevelHK, list[float], list[tuple[float, dict[str, float]]]]:
    clock = [0.0]
    hk = _LevelHK()
    pub = _Pub(pose_a)
    scfg = replace(build_safety_config(cfg, 1 / 60, True, "mock"), watchdog_thread=False,
                   require_reference=True)
    safety = SafetyLayer(pub, scfg, hotkey=hk, clock=lambda: clock[0])
    step = TeleopStep(cfg, safety, cycle_dt=CYCLE, publisher_kind="mock")
    reseeds: list[tuple[float, dict[str, float]]] = []
    orig = step._filt.reseed

    def spy(positions: dict[str, float], timestamp: float) -> None:
        reseeds.append((clock[0], dict(positions)))
        orig(positions, timestamp)

    step._filt.reseed = spy  # type: ignore[method-assign]
    return step, safety, pub, hk, clock, reseeds


def test_b_first_press_with_nothing_sent_reseeds_from_feedback() -> None:
    cfg = load_config(ROOT / "config" / "default.yaml")
    limits = build_filter(cfg).limiter.limits
    pose_a = {j: 0.0 for j in limits}  # where the robot is (all in range)
    step, safety, _pub, hk, clock, reseeds = _hw_step(cfg, pose_a)
    safety.start()
    step.start(0.0)
    logging.disable(logging.WARNING)
    try:
        t = 0.0
        before = res = None
        for i, f in enumerate(_frames()[:70]):
            clock[0] = t
            hk.held["space"] = i >= 60  # released through calibration, first press at 60
            res = step.on_frame(replace(f, timestamp=t), now=t, gravity_up=None)
            if i == 59:
                before = res
            if i == 60:
                break
            t += CYCLE
    finally:
        logging.disable(logging.NOTSET)
        safety.stop()
    assert before is not None and before.stage == "cmd"
    # the filter tracked the operator (pose B) far from the robot while released
    assert max(abs(v - pose_a[j]) for j, v in before.filtered.positions.items()) > 0.5
    assert res is not None and res.stage == "cmd"
    # before: no reseed at the press (sent_pose() empty) -> filter output at B
    assert (t, pose_a) in reseeds
    for j, v in res.filtered.positions.items():
        assert abs(v - pose_a[j]) <= limits[j].max_velocity * CYCLE + 1e-9, j


def test_b_start_seed_retried_while_feedback_is_empty() -> None:
    cfg = load_config(ROOT / "config" / "default.yaml")
    pose_a = {j: 0.0 for j in build_filter(cfg).limiter.limits}
    step, safety, pub, hk, clock, reseeds = _hw_step(cfg, pose_a)
    pub.feedback_on = False  # no feedback yet (bus still coming up)
    logging.disable(logging.ERROR)
    try:
        safety.start()
        step.start(0.0)
        t = 0.0
        seed_t = None
        for i, f in enumerate(_frames()[:25]):
            clock[0] = t
            if i == 5:
                pub.feedback_on = True
            # the failed read at t = 0 is retried FEEDBACK_RETRY_S later (R2,
            # tests/test_hw_safety_rr22.py), not on every frame
            if seed_t is None and pub.feedback_on and t >= safety_mod.FEEDBACK_RETRY_S:
                seed_t = t
            step.on_frame(replace(f, timestamp=t), now=t, gravity_up=None)
            t += CYCLE
    finally:
        logging.disable(logging.NOTSET)
        safety.stop()
    # before: _seeded was set on the first frame with empty feedback, never retried
    assert seed_t is not None
    assert reseeds == [(seed_t, pose_a)]


def test_b_sim_without_feedback_unchanged() -> None:
    """require_reference False (sim): initial_reference_pose() is {} -> the
    first press still restarts canonically (no reseed), as before."""
    cfg = load_config(ROOT / "config" / "default.yaml")
    step, safety, _pub, hk, clock, reseeds = _hw_step(cfg, {})
    safety._cfg = replace(safety._cfg, require_reference=False)
    safety.start()
    step.start(0.0)
    logging.disable(logging.WARNING)
    try:
        t = 0.0
        for i, f in enumerate(_frames()[:62]):
            clock[0] = t
            hk.held["space"] = i >= 60
            step.on_frame(replace(f, timestamp=t), now=t, gravity_up=None)
            t += CYCLE
    finally:
        logging.disable(logging.NOTSET)
        safety.stop()
    assert reseeds == []


# ================================================= C: one dropped frame
def _sim_step(cfg: dict[str, Any]) -> tuple[TeleopStep, SafetyLayer, list[float], list[float]]:
    clock = [0.0]
    pub = _Pub()
    safety = SafetyLayer(pub, replace(build_safety_config(cfg, 1 / 60, False, "mock"),
                                      watchdog_thread=False), clock=lambda: clock[0])
    step = TeleopStep(cfg, safety, cycle_dt=CYCLE, publisher_kind="mock")
    reseeds: list[float] = []
    orig = step._filt.reseed

    def spy(positions: dict[str, float], timestamp: float) -> None:
        reseeds.append(clock[0])
        orig(positions, timestamp)

    step._filt.reseed = spy  # type: ignore[method-assign]
    return step, safety, clock, reseeds


def _run_then_gap(cfg: dict[str, Any], gap_s: float) -> tuple[TeleopStep, SafetyLayer, list[float], float]:
    """40 frames (calibration + cmd), then no frame for ``gap_s`` with
    on_source_timeout on every cycle wake-up, then the next frame at the end
    of the gap. Returns (step, safety, reseed times, frame time after the gap)."""
    frames = _frames()
    step, safety, clock, reseeds = _sim_step(cfg)
    safety.start()
    step.start(0.0)
    logging.disable(logging.WARNING)
    try:
        t = 0.0
        for f in frames[:40]:
            clock[0] = t
            step.on_source_timeout(t)
            assert step.on_frame(replace(f, timestamp=t), now=t, gravity_up=None).stage in ("calib", "cmd")
            last = t
            t += CYCLE
        assert step._last_filtered is not None
        end = last + gap_s
        fired = False
        w = last + CYCLE
        while w < end:
            clock[0] = w
            fired |= step.on_source_timeout(w) is not None
            w += CYCLE
        clock[0] = end
        fired |= step.on_source_timeout(end) is not None
        assert fired  # the D8 rule saw the gap
        assert step.on_frame(replace(frames[41], timestamp=end), now=end,
                             gravity_up=None).stage == "cmd"
    finally:
        logging.disable(logging.NOTSET)
        safety.stop()
    return step, safety, reseeds, end


def test_c_single_dropped_frame_does_not_restart_the_filter() -> None:
    cfg = load_config(ROOT / "config" / "default.yaml")
    # one dropped frame: the next one comes 2 cycles after the last (+ jitter)
    _step, safety, reseeds, end = _run_then_gap(cfg, 2.0 * CYCLE + 1e-4)
    assert reseeds == []  # before: [end] — One-Euro reset, velocity 0, visible hitch
    assert not safety.estopped


def test_c_loss_that_started_a_ramp_still_resyncs() -> None:
    cfg = copy.deepcopy(load_config(ROOT / "config" / "default.yaml"))
    cfg["safety"]["hold_after_loss_s"] = 2.5  # isolate the ramp (no HOLD rule)
    step, safety, reseeds, end = _run_then_gap(cfg, 0.8)  # timeout + grace 0.5 s passed
    assert reseeds == [end]


def test_c_loss_reaching_hold_after_loss_still_resyncs() -> None:
    cfg = load_config(ROOT / "config" / "default.yaml")
    hold = float(cfg["safety"]["hold_after_loss_s"])
    _step, safety, reseeds, end = _run_then_gap(cfg, hold + 0.01)  # before the ramp starts
    assert not safety.debug_state()["ramping"]
    assert reseeds == [end]


class _SpySafety:
    def __init__(self, tracked: Any, ramping: bool = False) -> None:
        self.tracked, self.ramping = tracked, ramping
        self.updates = 0

    def note_alive(self) -> None: ...

    def update(self, command: JointCommand, mean_confidence: float = 1.0,
               deadman: bool | None = None) -> Any:
        self.updates += 1
        return self.tracked

    def trigger_estop(self, reason: str = "manual") -> None: ...

    def debug_state(self) -> dict[str, Any]:
        return {"estopped": False, "ramping": self.ramping, "loss_started_at": None, "armed": True}

    def sent_pose(self) -> dict[str, float]:
        return {}

    def deadman_held(self) -> bool:
        return True

    def hold_latched(self) -> str | None:
        return None

    def hold_pending(self, deadman: bool | None = None) -> bool:
        return False

    def initial_reference_pose(self) -> dict[str, float]:
        return {}

    def latch_hold(self, reason: str) -> None: ...


@pytest.mark.parametrize("tracked, ramping, resync", [
    (True, False, False), (None, False, False),  # sent = last filtered: no resync
    (False, False, True),  # update() held (deadman / backstop): resync
    (True, True, True),  # the conf-0 update is ramping: resync
])
def test_c_timeout_resyncs_only_when_the_send_changed(tracked: Any, ramping: bool, resync: bool) -> None:
    cfg = load_config(ROOT / "config" / "default.yaml")
    spy = _SpySafety(tracked, ramping)
    step = TeleopStep(cfg, spy, cycle_dt=CYCLE, publisher_kind="mock")  # type: ignore[arg-type]
    step._last_filtered = JointCommand(timestamp=1.0, positions={"r_elbow": 0.4}, source_frame_ts=1.0)
    step._last_usable_t = 1.0
    step._loss_commanding = True  # as after a tracked, sent cmd frame
    assert step.on_source_timeout(1.0 + 2.0 * CYCLE + 1e-6) is not None
    assert spy.updates == 1
    assert step._resync is resync
