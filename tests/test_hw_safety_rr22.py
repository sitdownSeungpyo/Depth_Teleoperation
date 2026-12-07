"""Review findings R1-R5 on the first-press resync / deadman key-state fixes
(C++ counterparts: cpp/tests/test_control_pipeline.cpp ReviewR1*, test_safety.cpp
ReviewR2*):

R1. A deadman press with nothing sent and no pose feedback at that frame (one
    failed bus read) consumed the resync: the filter kept the operator-tracked
    pose and, once feedback returned, the safety layer slewed from the robot
    pose toward it at full slew speed. On hardware the resync now stays armed
    and nothing is commanded until a feedback read succeeds (also at startup
    with the deadman held, where no resync runs).
R2. The start-seed / resync retry read the bus on every aligned frame with no
    backoff, under the SafetyLayer lock: initial_reference_pose() now shares the
    slew stage's FEEDBACK_RETRY_S backoff timer.
R3. Python had no Remote Desktop refusal (C++ "hotkey error: remote session"):
    refused at construction and re-checked on every read for non-sim runs.
R4. Key handling parity: distinct deadman / E-stop / reset keys (C++ rule);
    names whose pynput events cannot agree with the key state refused for
    hardware; sim falls back to the event level for a name outside the
    virtual-key table instead of aborting.
R5. A lost key-up left the key in the event level: the next real press gave
    no press edge (two presses for an E-stop reset, an ESC tap lost)."""

from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

import app.main as app_main
import core.safety as safety_mod
from core.config import load_config
from core.safety import FEEDBACK_RETRY_S, PynputHotkey, SafetyConfig, SafetyLayer
from core.teleop_step import TeleopStep, build_filter, build_safety_config
from core.types import JointCommand
from tracker.mock_tracker import MockTracker

ROOT = Path(__file__).resolve().parents[1]
CYCLE = 1.0 / 30.0


# ------------------------------------------------------------------ fakes
class _Keyboard:
    """The physical key state (what GetAsyncKeyState reads); never the real one."""

    def __init__(self) -> None:
        self.down: set[str] = set()
        self.during_read: Any = None  # called inside a read (an event racing it)

    def __call__(self, key: str) -> bool:
        is_down = key in self.down
        if self.during_read is not None:
            hook, self.during_read = self.during_read, None
            hook(key)
        return is_down


class _Listener:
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


class _Remote:
    def __init__(self) -> None:
        self.remote = False
        self.calls = 0

    def __call__(self) -> bool:
        self.calls += 1
        return self.remote


def _hotkey(kb: _Keyboard, remote: Any = lambda: False, **kw: Any) -> PynputHotkey:
    """PynputHotkey with key names as key objects, a fake keyboard, listener and
    session (hardware rules: require_key_state)."""

    class _HK(PynputHotkey):
        def _normalise(self, key: Any) -> str | None:
            return key

    args: dict[str, Any] = {"deadman_key": "space", "estop_key": "esc", "reset_key": "r",
                            "key_state": kb, "remote_session": remote,
                            "listener_factory": lambda on_press, on_release: _Listener(
                                on_press, on_release)}
    args.update(kw)
    hk = _HK(["space", "esc", "r"], **args)
    hk.start()
    return hk


def _press(hk: PynputHotkey, kb: _Keyboard, key: str) -> None:
    kb.down.add(key)
    hk._on_press(key)


def _release(hk: PynputHotkey, kb: _Keyboard, key: str) -> None:
    kb.down.discard(key)
    hk._on_release(key)


class _Pub:
    """Publisher with pose feedback that can fail (bus hiccup); records reads."""

    def __init__(self, feedback: dict[str, float], clock: list[float]) -> None:
        self.sent: list[tuple[float, dict[str, float]]] = []
        self.feedback = feedback
        self.feedback_on = True
        self.clock = clock
        self.reads: list[float] = []

    def start(self) -> None: ...
    def stop(self) -> None: ...

    def set_target(self, c: JointCommand) -> None:
        self.sent.append((self.clock[0], dict(c.positions)))

    def current_joint_state(self) -> dict[str, float]:
        self.reads.append(self.clock[0])
        return dict(self.feedback) if self.feedback_on else {}


class _LevelHK:
    def __init__(self) -> None:
        self.held = {"space": False, "esc": False}

    def is_pressed(self, k: str) -> bool:
        return self.held.get(k, False)

    def start(self) -> None: ...
    def stop(self) -> None: ...


def _frames() -> list[Any]:
    tr = MockTracker(ROOT / "tests" / "fixtures" / "tpose.jsonl", loop=False)
    tr._load()
    return tr._frames


def _hw_step(pose_a: dict[str, float]) -> tuple[
        TeleopStep, SafetyLayer, _Pub, _LevelHK, list[float], list[tuple[float, dict[str, float]]]]:
    cfg = load_config(ROOT / "config" / "default.yaml")
    clock = [0.0]
    hk = _LevelHK()
    pub = _Pub(pose_a, clock)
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


def _robot_pose() -> dict[str, float]:
    cfg = load_config(ROOT / "config" / "default.yaml")
    return {j: 0.0 for j in build_filter(cfg).limiter.limits}


def _caps() -> dict[str, float]:
    cfg = load_config(ROOT / "config" / "default.yaml")
    return {j: lim.max_velocity * CYCLE for j, lim in build_filter(cfg).limiter.limits.items()}


def _run(step: TeleopStep, safety: SafetyLayer, pub: _Pub, hk: _LevelHK, clock: list[float],
         n: int, held: Any, feedback: Any) -> list[tuple[float, Any]]:
    """n tpose frames at CYCLE; held(i) / feedback(i, t) set the deadman and the
    bus per frame. Returns [(t, StepResult)]."""
    out: list[tuple[float, Any]] = []
    safety.start()
    step.start(0.0)
    logging.disable(logging.ERROR)
    try:
        t = 0.0
        for i, f in enumerate(_frames()[:n]):
            clock[0] = t
            hk.held["space"] = held(i)
            pub.feedback_on = feedback(i, t)
            out.append((t, step.on_frame(replace(f, timestamp=t), now=t, gravity_up=None)))
            t += CYCLE
    finally:
        logging.disable(logging.NOTSET)
        safety.stop()
    return out


# ============================================== R1: nothing to reseed from
def test_r1_press_with_empty_feedback_keeps_the_resync_armed() -> None:
    pose_a, caps = _robot_pose(), _caps()
    step, safety, pub, hk, clock, reseeds = _hw_step(pose_a)
    # released through calibration (filter tracks the operator), first press at
    # frame 60 with one failed bus read; feedback back from frame 62
    res = _run(step, safety, pub, hk, clock, 100, held=lambda i: i >= 60,
               feedback=lambda i, t: not 60 <= i < 62)
    t_press = res[60][0]
    # the next read is due FEEDBACK_RETRY_S after the failed one (R2)
    k = next(i for i, (t, _r) in enumerate(res) if i > 60 and t >= t_press + FEEDBACK_RETRY_S)
    t_k, r_k = res[k]
    far = max(abs(v - pose_a[j]) for j, v in res[59][1].filtered.positions.items())
    assert far > 0.5  # the filter tracked the operator, away from the robot
    # before: no reseed after the start seed (resync consumed at the press)
    assert [x for x in reseeds if x[0] >= t_press] == [(t_k, pose_a)]
    assert [s for s in pub.sent if s[0] < t_k] == []  # nothing commanded before it
    assert r_k.stage == "cmd"
    for j, v in r_k.filtered.positions.items():
        assert abs(v - pose_a[j]) <= caps[j] + 1e-9, j
    t_first, first = pub.sent[0]
    assert t_first == t_k
    for j, v in first.items():
        assert abs(v - pose_a[j]) <= caps[j] + 1e-9, j


def test_r1_deadman_held_from_start_without_feedback_waits_for_the_seed() -> None:
    pose_a, caps = _robot_pose(), _caps()
    step, safety, pub, hk, clock, reseeds = _hw_step(pose_a)
    # deadman held from the start (no resync runs); no feedback until frame 40
    res = _run(step, safety, pub, hk, clock, 80, held=lambda _i: True,
               feedback=lambda i, t: i >= 40)
    assert res[35][1].stage == "cmd"
    assert all(s[0] >= res[40][0] for s in pub.sent)  # nothing before the feedback
    assert len(reseeds) == 1  # before: [] (the seed stopped at the first filtered command)
    t_seed, pose = reseeds[0]
    assert pose == pose_a and t_seed >= res[40][0]
    assert pub.sent and pub.sent[0][0] == t_seed  # first command on the seed frame
    for j, v in pub.sent[0][1].items():
        assert abs(v - pose_a[j]) <= caps[j] + 1e-9, j


def test_r1_sim_without_reference_still_restarts_canonically() -> None:
    """require_reference False (sim): unchanged — the press clears the resync
    and commands at once (no feedback to wait for)."""
    step, safety, pub, hk, clock, reseeds = _hw_step({})
    safety._cfg = replace(safety._cfg, require_reference=False)
    _run(step, safety, pub, hk, clock, 62, held=lambda i: i >= 60, feedback=lambda i, t: False)
    assert reseeds == []
    assert step._resync is False
    assert [s[0] for s in pub.sent]  # commanded on the press frames


# ================================================= R2: rate-limited reads
def test_r2_initial_reference_pose_reads_at_most_once_per_retry_interval() -> None:
    clock = [0.0]
    pub = _Pub({"a": 0.25}, clock)
    pub.feedback_on = False
    s = SafetyLayer(pub, SafetyConfig(cycle_dt_s=1 / 60, watchdog_thread=False,
                                      require_reference=True),
                    hotkey=_LevelHK(), clock=lambda: clock[0])
    logging.disable(logging.ERROR)
    try:
        s.start()
        start_reads = len(pub.reads)
        for i in range(120):  # 2 s at 60 Hz
            clock[0] = i / 60.0
            assert s.initial_reference_pose() == {}
        reads = pub.reads[start_reads:]
        assert len(reads) == 4  # t = 0, 0.5, 1.0, 1.5 (before: 120)
        assert all(b - a >= FEEDBACK_RETRY_S - 1e-12 for a, b in zip(reads, reads[1:]))
        pub.feedback_on = True
        clock[0] = 2.0  # due (last failed read at 1.5)
        assert s.initial_reference_pose() == {"a": 0.25}
        clock[0] = 2.0 + 1 / 60  # success: no backoff
        assert s.initial_reference_pose() == {"a": 0.25}
    finally:
        logging.disable(logging.NOTSET)


def test_r2_pipeline_seed_and_resync_retries_share_one_backoff() -> None:
    pose_a = _robot_pose()
    step, safety, pub, hk, clock, reseeds = _hw_step(pose_a)
    # no feedback for 3 s: start-seed retries (released) then resync retries (pressed)
    res = _run(step, safety, pub, hk, clock, 90, held=lambda i: i >= 60,
               feedback=lambda i, t: False)
    reads = pub.reads[1:]  # [0]: SafetyLayer.start()
    t_end = res[-1][0]
    assert len(reads) <= 1 + int(t_end / FEEDBACK_RETRY_S)  # before: >= 1 per aligned frame
    assert all(b - a >= FEEDBACK_RETRY_S - 1e-12 for a, b in zip(reads, reads[1:]))
    assert pub.sent == [] and reseeds == []


# ===================================================== R3: remote session
def test_r3_remote_session_refused_at_construction(monkeypatch: pytest.MonkeyPatch) -> None:
    kb = _Keyboard()
    with pytest.raises(ValueError, match="Remote Desktop"):
        _hotkey(kb, remote=lambda: True)
    # the default for a non-sim run is the platform check
    monkeypatch.setattr(safety_mod, "platform_remote_session", lambda: True, raising=False)
    with pytest.raises(ValueError, match="Remote Desktop"):
        PynputHotkey(["space", "esc", "r"], deadman_key="space", estop_key="esc", key_state=kb)


def test_r3_session_turning_remote_is_a_permanent_fault() -> None:
    kb, remote = _Keyboard(), _Remote()
    hk = _hotkey(kb, remote=remote)
    t = [0.0]
    pub = _Pub({}, t)
    s = SafetyLayer(pub, SafetyConfig(cycle_dt_s=CYCLE, safe_pose={"a": 0.0},
                                      watchdog_thread=False), hk, clock=lambda: t[0])
    s.start()
    _press(hk, kb, "space")
    assert s.deadman_held()
    remote.remote = True  # RDP connected; a stalled link leaves "space" down
    assert not hk.is_pressed("space")  # before: True
    assert hk.is_pressed("esc")
    assert hk.health_fault() == "hotkey error: remote session"
    t[0] = CYCLE
    s.watchdog_tick()
    assert s.estopped and s.status()["estop_reason"] == "hotkey error: remote session"
    remote.remote = False
    _release(hk, kb, "space")
    assert not s.reset_estop()  # permanent (restart the app)
    s.stop()


def test_r3_sim_has_no_remote_session_check(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom() -> bool:
        raise AssertionError("sim must not check the session")

    monkeypatch.setattr(safety_mod, "platform_remote_session", boom, raising=False)
    kb = _Keyboard()
    hk = PynputHotkey(["space", "esc", "r"], deadman_key="space", estop_key="esc",
                      key_state=kb, require_key_state=False)
    assert not hk.is_pressed("space")


def test_r3_check_deadman_policy_refuses_hardware_in_a_remote_session(
        fake_key_state_platform: None, monkeypatch: pytest.MonkeyPatch) -> None:
    app_main.check_deadman_policy("dynamixel", True)
    monkeypatch.setattr(app_main, "platform_remote_session", lambda: True, raising=False)
    with pytest.raises(app_main.DeadmanRequiredError, match="Remote Desktop"):
        app_main.check_deadman_policy("dynamixel", True)
    app_main.check_deadman_policy("mock", True)  # sim: no session check


# ========================================================== R4: key parity
@pytest.mark.parametrize("deadman, estop, reset", [
    ("space", "space", "r"), ("space", "esc", "SPACE"), ("space", "esc", "esc"),
    ("ctrl", "ctrl_l", "r"), ("space", "shift_r", "shift"), ("alt_l", "esc", "alt"),
])
def test_r4a_roles_must_be_different_keys(deadman: str, estop: str, reset: str) -> None:
    kb = _Keyboard()
    with pytest.raises(ValueError, match="must be different keys"):
        PynputHotkey([deadman, estop, reset], deadman_key=deadman, estop_key=estop,
                     reset_key=reset, key_state=kb, require_key_state=False)


def test_r4a_sides_of_one_modifier_are_different_keys() -> None:
    kb = _Keyboard()
    PynputHotkey(["shift_l", "shift_r", "r"], deadman_key="shift_l", estop_key="shift_r",
                 reset_key="r", key_state=kb, require_key_state=False)  # sim: allowed


def test_r4a_app_build_safety_passes_the_reset_key(
        fake_key_state_platform: None) -> None:
    cfg = load_config(ROOT / "config" / "default.yaml")
    cfg["safety"]["reset_key"] = cfg["safety"]["deadman"]["key"]
    with pytest.raises(ValueError, match="deadman and reset keys must be different"):
        app_main._build_safety(cfg, _Pub({}, [0.0]), 1 / 60, with_hotkey=True,
                               publisher_kind="mock")


@pytest.mark.parametrize("name", sorted(safety_mod._HW_REFUSED_KEYS)
                         if hasattr(safety_mod, "_HW_REFUSED_KEYS") else
                         ["shift", "shift_l", "shift_r", "ctrl", "ctrl_l", "ctrl_r",
                          "alt", "alt_l", "alt_r"])
def test_r4b_hardware_refuses_names_events_and_key_state_cannot_agree(name: str) -> None:
    kb = _Keyboard()
    with pytest.raises(ValueError, match="non-sim"):
        PynputHotkey([name, "esc", "r"], deadman_key=name, estop_key="esc", reset_key="r",
                     key_state=kb, remote_session=lambda: False)
    # sim (event level, no key-state agreement needed): allowed as before
    PynputHotkey([name, "esc", "r"], deadman_key=name, estop_key="esc", reset_key="r",
                 key_state=kb, require_key_state=False)


def test_r4b_hardware_refuses_a_name_outside_the_key_table_with_injected_state() -> None:
    kb = _Keyboard()
    with pytest.raises(ValueError, match="unknown hotkey name"):
        PynputHotkey(["caps_lock", "esc", "r"], deadman_key="caps_lock", estop_key="esc",
                     reset_key="r", key_state=kb, remote_session=lambda: False)


def test_r4c_sim_falls_back_to_the_event_level_for_an_unknown_name(
        fake_key_state_platform: None, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        hk = PynputHotkey(["caps_lock", "esc", "r"], deadman_key="caps_lock", estop_key="esc",
                          reset_key="r", require_key_state=False)  # before: ValueError
    assert hk._key_state is None
    assert "event level only" in caplog.text
    with pytest.raises(ValueError, match="unknown hotkey name"):  # hardware stays strict
        PynputHotkey(["caps_lock", "esc", "r"], deadman_key="caps_lock", estop_key="esc",
                     reset_key="r")


def test_r4c_sim_with_known_names_still_uses_the_key_state(fake_key_state_platform: None) -> None:
    hk = PynputHotkey(["space", "esc", "r"], deadman_key="space", estop_key="esc",
                      reset_key="r", require_key_state=False)
    assert hk._key_state is not None


# ======================================================= R5: lost key-up
def test_r5_esc_tap_after_a_lost_key_up_is_an_edge() -> None:
    kb = _Keyboard()
    hk = _hotkey(kb)
    _press(hk, kb, "esc")
    assert hk.consume_press("esc")
    kb.down.discard("esc")  # key-up lost
    assert not hk.is_pressed("esc")  # the safety layer samples it (reconciles)
    _press(hk, kb, "esc")  # a short tap ...
    _release(hk, kb, "esc")
    assert hk.consume_press("esc")  # ... is an edge (before: False, the tap was lost)


def test_r5_reset_after_a_lost_key_up_needs_one_press() -> None:
    kb = _Keyboard()
    hk = _hotkey(kb)
    t = [0.0]
    pub = _Pub({}, t)
    s = SafetyLayer(pub, SafetyConfig(cycle_dt_s=CYCLE, safe_pose={"a": 0.0},
                                      watchdog_thread=False), hk, clock=lambda: t[0])
    s.start()
    _press(hk, kb, "r")
    was = app_main._poll_reset_key(s, hk, "r", False)  # not E-stopped: edge consumed
    kb.down.discard("r")  # key-up lost
    t[0] = 1.0
    was = app_main._poll_reset_key(s, hk, "r", was)  # the loop keeps polling
    t[0] = 1.5
    s.trigger_estop("test")
    t[0] = 1.6
    was = app_main._poll_reset_key(s, hk, "r", was)
    t[0] = 2.0
    _press(hk, kb, "r")  # ONE press
    t[0] = 2.0 + CYCLE / 2
    app_main._poll_reset_key(s, hk, "r", was)
    assert not s.estopped  # before: still latched (no edge; a second press needed)
    s.stop()


def test_r5_reconcile_keeps_a_press_that_raced_the_key_state_read() -> None:
    kb = _Keyboard()
    hk = _hotkey(kb)
    _press(hk, kb, "space")
    kb.down.discard("space")  # key-up lost
    # the key-state read sees "up", then the operator presses again: its event
    # lands after the read, before the reconcile
    kb.during_read = lambda _k: _press(hk, kb, "space")
    assert not hk.is_pressed("space")  # this read: up
    assert hk.is_pressed("space")  # the new press is held (not dropped by the reconcile)


# ================================================ R6: platform independence
def test_r6_non_sim_publisher_refused_without_a_key_state_source(
        fake_key_state_platform: None, monkeypatch: pytest.MonkeyPatch) -> None:
    """Explicit, on every OS: no key-state source -> a non-sim publisher is
    refused (policy check and hotkey construction); sim runs on the event level."""
    cfg = load_config(ROOT / "config" / "ubp.yaml")
    app_main.check_deadman_policy("dynamixel", True)
    app_main._build_safety(cfg, _Pub({}, [0.0]), 1 / 60, with_hotkey=True,
                           publisher_kind="dynamixel")
    monkeypatch.setattr(safety_mod, "platform_key_state", lambda _keys: None)
    monkeypatch.setattr(app_main, "key_state_supported", lambda: False)
    with pytest.raises(app_main.DeadmanRequiredError, match="key state"):
        app_main.check_deadman_policy("dynamixel", True)
    with pytest.raises(ValueError, match="real key state"):
        app_main._build_safety(cfg, _Pub({}, [0.0]), 1 / 60, with_hotkey=True,
                               publisher_kind="dynamixel")
    _s, hk, _r = app_main._build_safety(load_config(ROOT / "config" / "default.yaml"),
                                        _Pub({}, [0.0]), 1 / 60, with_hotkey=True,
                                        publisher_kind="mock")
    assert hk is not None and hk._key_state is None


# ============ R7: a withheld frame must not fake a deadman release (HOLD)
# On hardware with nothing to (re)seed from (no pose feedback yet / in its retry
# backoff) the pipeline withholds the frame. It used to pass deadman=False into
# update() for that, which recorded a release: an operator HOLD then cleared on
# the next frame without the operator ever letting go (C++ counterparts:
# cpp/tests/test_control_pipeline.cpp ReviewR7*).
def _run_hold(step: TeleopStep, safety: SafetyLayer, pub: _Pub, hk: _LevelHK,
              clock: list[float], n: int, held: Any, feedback: Any,
              reacquire: bool = True) -> list[tuple[float, Any, str | None]]:
    """As _run, frame 0 optionally the first acquisition (HOLD "operator
    re-acquired"). Returns [(t, StepResult, hold_latched() after the frame)]."""
    out: list[tuple[float, Any, str | None]] = []
    safety.start()
    step.start(0.0)
    logging.disable(logging.ERROR)
    try:
        t = 0.0
        for i, f in enumerate(_frames()[:n]):
            clock[0] = t
            hk.held["space"] = held(i)
            pub.feedback_on = feedback(i, t)
            fr = replace(f, timestamp=t, operator_reacquired=reacquire and i == 0)
            res = step.on_frame(fr, now=t, gravity_up=None)
            out.append((t, res, safety.hold_latched()))
            t += CYCLE
    finally:
        logging.disable(logging.NOTSET)
        safety.stop()
    return out


def _assert_first_send_at(res: list[tuple[float, Any, str | None]], pub: _Pub, k: int,
                          pose_a: dict[str, float], caps: dict[str, float]) -> None:
    """Nothing sent before frame k; frame k commands from the robot pose within
    the per-frame step bound."""
    t_k, r_k, hold_k = res[k]
    assert [s for s in pub.sent if s[0] < t_k] == []
    assert hold_k is None
    assert r_k.stage == "cmd"
    for j, v in r_k.filtered.positions.items():
        assert abs(v - pose_a[j]) <= caps[j] + 1e-9, j
    assert pub.sent and pub.sent[0][0] == t_k
    for j, v in pub.sent[0][1].items():
        assert abs(v - pose_a[j]) <= caps[j] + 1e-9, j


def test_r7_deadman_held_throughout_without_feedback_keeps_the_hold() -> None:
    pose_a, caps = _robot_pose(), _caps()
    step, safety, pub, hk, clock, _reseeds = _hw_step(pose_a)
    # held from app start (stuck / weighted key), HOLD latched at frame 0, no
    # pose feedback until the read due at t = 1.5 s (frame ~46); a real release at
    # frames 80-81 and a press from frame 82
    res = _run_hold(step, safety, pub, hk, clock, 100, held=lambda i: not 80 <= i < 82,
                    feedback=lambda i, t: i >= 40)
    assert any(r.stage == "cmd" for _t, r, _h in res[30:45])  # withheld frames ran update()
    # before: HOLD cleared and commands sent from the seed frame (~46) on
    assert [i for i, (_t, _r, h) in enumerate(res[:82]) if h != "operator re-acquired"] == []
    _assert_first_send_at(res, pub, 82, pose_a, caps)
    assert not safety.debug_state()["estopped"]  # liveness kept: no watchdog / E-stop


def test_r7_real_release_while_withheld_still_counts() -> None:
    pose_a, caps = _robot_pose(), _caps()
    step, safety, pub, hk, clock, _reseeds = _hw_step(pose_a)
    # released at frames 33-59 (inside the no-feedback window: frames 30 to ~45 are
    # withheld cmd frames), pressed at frame 60 after the feedback is back
    res = _run_hold(step, safety, pub, hk, clock, 80, held=lambda i: not 33 <= i < 60,
                    feedback=lambda i, t: i >= 40)
    assert [i for i, (_t, _r, h) in enumerate(res[:60]) if h != "operator re-acquired"] == []
    _assert_first_send_at(res, pub, 60, pose_a, caps)  # the interlock clears the HOLD


def test_r7_hold_latched_on_a_withheld_resync_frame_needs_a_real_release() -> None:
    """The other withheld site (_resync_after_interruption: nothing sent, no
    feedback at the press), with a HOLD latched by the self-collision avoidance
    stage on that frame (it runs after the resync read hold_pending() and
    before update(); its stall escalation latches there). Before:
    update(deadman=False) recorded a release and the held press cleared the
    HOLD once the feedback was back."""
    pose_a, caps = _robot_pose(), _caps()
    step, safety, pub, hk, clock, _reseeds = _hw_step(pose_a)
    orig = step._avoid_self_collision
    latched: list[float] = []

    def avoid(targets: dict[str, float], now: float) -> dict[str, float]:
        if now >= 60 * CYCLE - 1e-9 and not latched:
            safety.latch_hold("test: latched mid-frame")
            latched.append(now)
        return orig(targets, now)

    step._avoid_self_collision = avoid  # type: ignore[method-assign]
    # seeded at frame 0; released through calibration; feedback lost from frame
    # 55 to 89; pressed at 60 and held to frame 109; released 110-111; press 112
    res = _run_hold(step, safety, pub, hk, clock, 120,
                    held=lambda i: i >= 60 and not 110 <= i < 112,
                    feedback=lambda i, t: not 55 <= i < 90, reacquire=False)
    assert latched == [res[60][0]]
    # before: HOLD cleared and commands sent once a feedback read succeeded (~92)
    assert [i for i, (_t, _r, h) in enumerate(res[60:112], 60)
            if h != "test: latched mid-frame"] == []
    _assert_first_send_at(res, pub, 112, pose_a, caps)
