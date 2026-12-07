"""hw-safety re-review #5 (HEAD 452b76c) regressions, from the reviewer's
probes (scratchpad rr5: esc_probe, hold_press). Items: (1) an ESC tap during
update()-free frames (note_alive / watchdog_tick only) latches the E-stop;
(2) the HOLD-clearing deadman press resyncs on THAT frame; (3) the HOLD branch
never sends an empty command when nothing was ever sent."""

from __future__ import annotations

import logging
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cpp" / "tools" / "e2e"))

import replay_io  # noqa: E402
from core.config import load_config  # noqa: E402
from core.safety import PynputHotkey, SafetyConfig, SafetyLayer  # noqa: E402
from core.teleop_step import TeleopStep, build_safety_config  # noqa: E402
from core.types import JointCommand  # noqa: E402
from tracker.mock_tracker import MockTracker  # noqa: E402

CYCLE = 1.0 / 30.0


class _LevelHK:
    """Level-only backend (no consume_press), like the test fakes."""

    def __init__(self) -> None:
        self.held = {"space": True, "esc": False}

    def is_pressed(self, k: str) -> bool:
        return self.held.get(k, False)

    def start(self) -> None: ...
    def stop(self) -> None: ...


class _FakePynput(PynputHotkey):
    """PynputHotkey without pynput: key objects are the key names; the key
    state is the event level (a keyboard whose events are never lost; never
    the real keyboard)."""

    def __init__(self, keys: list[str]) -> None:
        super().__init__(keys, key_state=lambda k: k in self._held, remote_session=lambda: False)

    def _normalise(self, key: Any) -> str | None:
        return key

    def start(self) -> None:  # no listener; keep the edge reset
        with self._lock:
            self._pressed.clear()


class _Pub:
    def __init__(self) -> None:
        self.sent: list[dict[str, float]] = []

    def start(self) -> None: ...
    def stop(self) -> None: ...

    def set_target(self, c: JointCommand) -> None:
        self.sent.append(dict(c.positions))


def _layer(hk: Any, **kw: Any) -> tuple[SafetyLayer, _Pub, list[float]]:
    t = [0.0]
    cfg = SafetyConfig(confidence_threshold=0.5, loss_grace_period_s=0.5, ramp_to_safe_s=1.5,
                       cycle_dt_s=CYCLE, safe_pose={"a": 0.0}, watchdog_thread=False,
                       max_output_acceleration_rad_s2=30.0, **kw)
    pub = _Pub()
    s = SafetyLayer(pub, cfg, hk, clock=lambda: t[0])
    s.start()
    return s, pub, t


# ------------------------------------------------------- item 1 (esc_probe.py)
# note_alive: a 0.3 s tap while the loop calibrates (no update()). watchdog_tick
# alone: a 2-cycle tap, shorter than the stall threshold (3 cycles), so the
# latch comes from the key, not from the stall check.
@pytest.mark.parametrize("sampler, n", [("note_alive", 9), ("watchdog_tick", 2)])
def test_item1_esc_held_only_during_update_free_frames_latches(sampler: str, n: int) -> None:
    hk = _LevelHK()
    s, pub, t = _layer(hk)
    for k in range(5):
        t[0] = k * CYCLE
        s.update(JointCommand(t[0], {"a": 0.0}, t[0]), 1.0)
    hk.held["esc"] = True
    for k in range(5, 5 + n):
        t[0] = k * CYCLE
        if sampler == "note_alive":
            s.note_alive()
        else:
            s.watchdog_tick()
    hk.held["esc"] = False
    assert s.estopped  # before: False
    for k in range(5 + n, 30):
        t[0] = k * CYCLE
        s.update(JointCommand(t[0], {"a": 1.0}, t[0]), 1.0)
    assert s.estopped
    assert pub.sent[-1]["a"] == 0.0  # before: moved to 1.0


def test_item1_pynput_tap_between_samples_is_latched_once() -> None:
    hk = _FakePynput(["space", "esc"])
    hk._on_press("space")
    s, pub, t = _layer(hk)
    s.update(JointCommand(0.0, {"a": 0.0}, 0.0), 1.0)
    # ESC pressed and released between two samples (no sample saw the level)
    hk._on_press("esc")
    hk._on_release("esc")
    assert not hk.is_pressed("esc")
    t[0] = CYCLE
    s.note_alive()
    assert s.estopped
    # the edge was consumed: after a reset it does not latch again
    hk._on_release("space")
    assert s.reset_estop()
    hk._on_press("space")
    for k in range(2, 6):
        t[0] = k * CYCLE
        s.watchdog_tick()
        s.update(JointCommand(t[0], {"a": 0.1}, t[0]), 1.0)
    assert not s.estopped
    assert pub.sent[-1]["a"] > 0.0


def test_item1_pynput_edge_semantics() -> None:
    hk = _FakePynput(["space", "esc"])
    hk.start()
    hk._on_press("esc")
    hk._on_press("esc")  # OS key repeat: not a second edge
    assert hk.consume_press("ESC") and not hk.consume_press("esc")
    assert hk.is_pressed("esc")
    hk._on_release("esc")
    hk._on_press("x")  # not a wanted key
    assert not hk.consume_press("x")
    hk._on_press("esc")
    hk.start()  # a new run forgets edges from before it
    assert not hk.consume_press("esc")


def test_item1_replay_scripted_hotkey_tap_latches_and_reset_answers_it() -> None:
    hk = replay_io.ScriptedHotkey()
    hk.apply("deadman", True)
    s, pub, t = _layer(hk)
    s.update(JointCommand(0.0, {"a": 0.0}, 0.0), 1.0)
    hk.apply("estop", True)
    hk.apply("estop", False)  # tap between two safety samples
    t[0] = CYCLE
    s.watchdog_tick()
    assert s.estopped
    # a tap answered by a reset before any sample does not re-latch later
    hk.apply("deadman", False)
    hk.apply("estop", True)
    hk.apply("estop", False)
    hk.apply("reset", True)
    assert s.reset_estop()
    s.watchdog_tick()
    assert not s.estopped


# ------------------------------------------------------ item 2 (hold_press.py)
def test_item2_hold_clearing_press_resyncs_on_that_frame() -> None:
    cfg = load_config(ROOT / "config" / "default.yaml")
    frames = MockTracker(ROOT / "tests" / "fixtures" / "tpose.jsonl", loop=False)
    frames._load()
    clock = [0.0]
    hk = _LevelHK()
    pub = _Pub()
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
    logging.disable(logging.WARNING)
    try:
        t = 0.0
        press_t = None
        for i, f in enumerate(frames._frames[:70]):
            clock[0] = t
            if i == 40:
                safety.latch_hold("source lost")
            hk.held["space"] = not (45 <= i < 50)  # released 5 frames, pressed at 50
            if i == 50:
                press_t = t
                assert safety.hold_latched() is not None and not safety.hold_pending()
            res = step.on_frame(replace(f, timestamp=t), now=t, gravity_up=None)
            if i == 50:
                assert res.stage == "cmd"
                assert safety.hold_latched() is None  # cleared by this frame's update()
            t += CYCLE
    finally:
        logging.disable(logging.NOTSET)
        safety.stop()
    # before: the first reseed after the press was one frame late (press_t + CYCLE)
    assert press_t in reseeds
    assert not [r for r in reseeds if press_t < r]


# ------------------------------------------------------------------- item 3
def test_item3_hold_branch_sends_nothing_when_nothing_was_ever_sent() -> None:
    hk = _LevelHK()  # deadman held from start: the startup HOLD stays latched
    s, pub, t = _layer(hk)
    s.latch_hold("operator re-acquired")
    for k in range(60):  # 2 s of low-confidence frames, past the grace
        t[0] = k * CYCLE
        s.update(JointCommand(t[0], {"a": 1.0}, t[0]), 0.0)
    assert s.debug_state()["ramping"]
    assert pub.sent == []  # before: an empty JointCommand, recorded as sent
    assert s.sent_pose() == {}


# ------------------------------------------------- condition 4 (bench profile)
def test_cond4_bench_first_teleop_profile_loads_and_validates() -> None:
    import app.main as app_main
    from core.teleop_step import default_loop_dt, source_loss_limits

    base = load_config(ROOT / "config" / "ubp.yaml")
    bench = load_config(ROOT / "config" / "bench_first_teleop.yaml")
    # the defaults stay as they are (eval / golden depend on them)
    assert base["safety"]["max_output_velocity_rad_s"] == 3.0
    assert base["safety"]["ramp_to_safe_s"] == 1.5
    assert base["publisher"]["dynamixel"]["profile_velocity"] == 150
    s, p = bench["safety"], bench["publisher"]["dynamixel"]
    assert s["max_output_velocity_rad_s"] == 1.0
    assert s["ramp_to_safe_s"] > base["safety"]["ramp_to_safe_s"]
    # servo backstop proportional to the software limit, still just above it
    # (0.229 rpm/unit -> rad/s)
    assert p["profile_velocity"] < base["publisher"]["dynamixel"]["profile_velocity"]
    backstop = p["profile_velocity"] * 0.229 * 2.0 * 3.141592653589793 / 60.0
    assert 1.0 < backstop < 1.5
    # everything else is ubp.yaml
    assert {k: v for k, v in bench["safety"].items() if k not in ("max_output_velocity_rad_s", "ramp_to_safe_s")} \
        == {k: v for k, v in base["safety"].items() if k not in ("max_output_velocity_rad_s", "ramp_to_safe_s")}
    assert bench["filter"] == base["filter"]
    # the loaders / builders accept it for the hardware publisher
    loop_dt = default_loop_dt(bench)
    scfg = build_safety_config(bench, loop_dt, True, "dynamixel")
    assert scfg.max_output_velocity_rad_s == 1.0 and scfg.require_reference
    assert scfg.max_output_acceleration_rad_s2 == 30.0
    timeout, estop = source_loss_limits(bench, scfg.cycle_dt_s)
    # The D8 ramp must END before E-stop("source lost"): conf-0 updates start at
    # source_timeout_s, the ramp starts on the first update strictly past the
    # grace (up to one cycle later), then runs ramp_to_safe_s (re-review #6 item 5).
    ramp_end = timeout + s["loss_grace_period_s"] + scfg.cycle_dt_s + s["ramp_to_safe_s"]
    assert ramp_end < estop
    pub = app_main._build_publisher(bench, "dynamixel")  # constructs only (no port opened)
    assert pub._profile_velocity == p["profile_velocity"]
