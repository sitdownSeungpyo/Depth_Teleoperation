from __future__ import annotations

import logging
import math
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from core.safety import SafetyConfig, SafetyLayer
from core.types import JointCommand
from publisher.mock_publisher import MockPublisher

REPO_ROOT = Path(__file__).resolve().parent.parent


class FakeHotkey:
    def __init__(self) -> None:
        self._held: set[str] = set()
        self._lock = threading.Lock()

    def press(self, key: str) -> None:
        with self._lock:
            self._held.add(key.lower())

    def release(self, key: str) -> None:
        with self._lock:
            self._held.discard(key.lower())

    def is_pressed(self, key: str) -> bool:
        with self._lock:
            return key.lower() in self._held

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass


def _cmd(positions: dict[str, float], ts: float = 0.0) -> JointCommand:
    return JointCommand(timestamp=ts, positions=dict(positions), source_frame_ts=ts)


def _safe_pose() -> dict[str, float]:
    return {
        "r_shoulder_pitch": 1.4,
        "r_shoulder_roll": 0.1,
        "r_elbow": 0.2,
    }


def test_deadman_release_stops_commands() -> None:
    pub = MockPublisher(rate_hz=200)
    hot = FakeHotkey()
    cfg = SafetyConfig(safe_pose=_safe_pose(), cycle_dt_s=1 / 30.0, watchdog_thread=False)
    safety = SafetyLayer(publisher=pub, config=cfg, hotkey=hot)
    safety.start()
    try:
        hot.press("space")
        safety.update(_cmd({"r_elbow": 1.0}), mean_confidence=0.99)
        last_target_with_press: Any = pub._next  # noqa: SLF001
        hot.release("space")
        safety.update(_cmd({"r_elbow": 1.5}), mean_confidence=0.99)
        # After release, the new value must not have been forwarded.
        assert pub._next is last_target_with_press  # noqa: SLF001
    finally:
        safety.stop()


def test_estop_hotkey_holds_last_sent_not_zero() -> None:
    pub = MockPublisher(rate_hz=200)
    hot = FakeHotkey()
    cfg = SafetyConfig(safe_pose=_safe_pose(), cycle_dt_s=1 / 30.0, watchdog_thread=False)
    safety = SafetyLayer(publisher=pub, config=cfg, hotkey=hot)
    safety.start()
    try:
        hot.press("space")
        safety.update(_cmd({"r_elbow": 1.0}), mean_confidence=0.99)
        hot.press("esc")
        safety.update(_cmd({"r_elbow": 0.3}), mean_confidence=0.99)
        forwarded: Any = pub._next  # noqa: SLF001
        assert forwarded is not None
        assert forwarded.positions["r_elbow"] == 1.0  # held, never zeroed
        assert safety.estopped
    finally:
        safety.stop()


def test_confidence_drop_ramps_to_safe_pose() -> None:
    pub = MockPublisher(rate_hz=200)
    hot = FakeHotkey()
    hot.press("space")

    t = [0.0]

    def fake_clock() -> float:
        return t[0]

    cfg = SafetyConfig(
        safe_pose=_safe_pose(),
        cycle_dt_s=1 / 30.0,
        loss_grace_period_s=0.5,
        ramp_to_safe_s=1.0,
        watchdog_thread=False,
    )
    safety = SafetyLayer(publisher=pub, config=cfg, hotkey=hot, clock=fake_clock)
    safety.start()
    try:
        # High confidence first → command passes through.
        safety.update(_cmd({"r_elbow": 1.0, "r_shoulder_pitch": 0.0, "r_shoulder_roll": 0.0}),
                      mean_confidence=0.99)

        # Drop confidence; advance time past grace + full ramp.
        for step in range(50):
            t[0] += 0.05
            safety.update(
                _cmd({"r_elbow": 1.0, "r_shoulder_pitch": 0.0, "r_shoulder_roll": 0.0}),
                mean_confidence=0.0,
            )
        latest: Any = pub._next  # noqa: SLF001
        assert abs(latest.positions["r_elbow"] - 0.2) < 1e-3
        assert abs(latest.positions["r_shoulder_pitch"] - 1.4) < 1e-3
    finally:
        safety.stop()


def test_watchdog_triggers_estop_on_stall() -> None:
    pub = MockPublisher(rate_hz=200)
    hot = FakeHotkey()
    hot.press("space")
    t = [0.0]

    def clock() -> float:
        return t[0]

    cfg = SafetyConfig(safe_pose=_safe_pose(), cycle_dt_s=0.01, watchdog_factor=3,
                       watchdog_thread=False)
    safety = SafetyLayer(publisher=pub, config=cfg, hotkey=hot, clock=clock)
    safety.start()
    try:
        safety.update(_cmd({"r_elbow": 0.0}), mean_confidence=0.99)
        t[0] += 0.5  # well past 3 * 0.01 = 0.03 s
        safety.watchdog_tick()
        assert safety.estopped
    finally:
        safety.stop()


# --------------------------------------------------------------------------- A–F


class RecordingPublisher:
    """Records every set_target; optional pose feedback / fault / on_estop."""

    def __init__(self, pose: dict[str, float] | None = None) -> None:
        self.sent: list[dict[str, float]] = []
        self.estop_calls = 0
        self.faulted = False
        self._pose = pose

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def set_target(self, command: JointCommand) -> None:
        self.sent.append(dict(command.positions))

    def current(self) -> JointCommand | None:
        return None

    def on_estop(self) -> None:
        self.estop_calls += 1

    def current_joint_state(self) -> dict[str, float]:
        return dict(self._pose) if self._pose is not None else {}


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


def _layer(pub: Any, hot: Any, clock: Clock, **kw: Any) -> SafetyLayer:
    cfg = SafetyConfig(safe_pose=_safe_pose(), watchdog_thread=False, **kw)
    return SafetyLayer(publisher=pub, config=cfg, hotkey=hot, clock=clock)


def test_estop_holds_last_sent_and_calls_on_estop_once() -> None:
    pub, hot, clk = RecordingPublisher(), FakeHotkey(), Clock()
    s = _layer(pub, hot, clk, max_output_velocity_rad_s=0.0)
    hot.press("space")
    s.update(_cmd({"j": 0.7}))
    s.trigger_estop("test")
    s.trigger_estop("again")
    assert pub.estop_calls == 1
    for _ in range(3):
        clk.t += 0.03
        s.update(_cmd({"j": 2.0}))
    assert pub.sent == [{"j": 0.7}] * 4  # first send, then 3 holds — never zero


def test_estop_before_anything_sent_sends_nothing() -> None:
    pub, hot, clk = RecordingPublisher(), FakeHotkey(), Clock()
    s = _layer(pub, hot, clk)
    hot.press("space")
    hot.press("esc")
    s.update(_cmd({"j": 0.7}))
    assert s.estopped
    assert pub.sent == []
    assert pub.estop_calls == 1


def test_reset_refused_while_deadman_held_then_slews_from_hold() -> None:
    pub, hot, clk = RecordingPublisher(), FakeHotkey(), Clock()
    s = _layer(pub, hot, clk, cycle_dt_s=0.1, max_output_velocity_rad_s=1.0)
    hot.press("space")
    s.update(_cmd({"j": 0.0}))
    s.trigger_estop()
    assert s.reset_estop() is False
    assert s.estopped
    hot.release("space")
    assert s.reset_estop() is True
    assert not s.estopped
    hot.press("space")
    clk.t += 0.1
    s.update(_cmd({"j": 1.0}))
    assert abs(pub.sent[-1]["j"] - 0.1) < 1e-12  # 1 rad/s * 0.1 s, no jump
    # A new latch calls on_estop again.
    s.trigger_estop()
    assert pub.estop_calls == 2


def test_no_hotkey_fail_closed_sends_nothing(caplog: Any) -> None:
    pub, clk = RecordingPublisher(), Clock()
    s = _layer(pub, None, clk)
    with caplog.at_level(logging.WARNING):
        s.start()
    assert any("commands will not flow" in r.message for r in caplog.records)
    for _ in range(5):
        clk.t += 0.03
        s.update(_cmd({"j": 0.5}))
    assert pub.sent == []
    s.stop()


def test_no_hotkey_allowed_flag_flows() -> None:
    pub, clk = RecordingPublisher(), Clock()
    s = _layer(pub, None, clk, allow_without_deadman=True)
    s.start()
    s.update(_cmd({"j": 0.5}))
    assert pub.sent == [{"j": 0.5}]
    s.stop()


def test_watchdog_thread_fires_on_stall() -> None:
    pub, hot = RecordingPublisher(), FakeHotkey()
    hot.press("space")
    cfg = SafetyConfig(cycle_dt_s=0.01, watchdog_factor=3)  # real clock + thread
    s = SafetyLayer(publisher=pub, config=cfg, hotkey=hot)
    s.start()
    try:
        s.update(_cmd({"j": 0.1}))
        t0 = time.perf_counter()
        while not s.estopped and time.perf_counter() - t0 < 1.0:
            time.sleep(0.005)
        elapsed = time.perf_counter() - t0
        assert s.estopped
        assert elapsed < 0.5, elapsed  # budget 0.03 s + one period; generous slack
        assert pub.estop_calls == 1
    finally:
        s.stop()


def test_watchdog_thread_quiet_while_loop_alive() -> None:
    pub, hot = RecordingPublisher(), FakeHotkey()
    hot.press("space")
    cfg = SafetyConfig(cycle_dt_s=0.05, watchdog_factor=4)
    s = SafetyLayer(publisher=pub, config=cfg, hotkey=hot)
    s.start()
    try:
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 0.4:
            s.update(_cmd({"j": 0.1}))
            time.sleep(0.01)
        assert not s.estopped
    finally:
        s.stop()


def test_watchdog_not_armed_before_first_liveness() -> None:
    pub, hot, clk = RecordingPublisher(), FakeHotkey(), Clock()
    s = _layer(pub, hot, clk, cycle_dt_s=0.01)
    s.start()
    clk.t += 5.0
    s.watchdog_tick()
    assert not s.estopped  # nothing commanded yet; slow start-up is not a stall
    s.note_alive()
    clk.t += 5.0
    s.watchdog_tick()
    assert s.estopped


def test_nonfinite_command_does_not_refresh_liveness() -> None:
    pub, hot, clk = RecordingPublisher(), FakeHotkey(), Clock()
    s = _layer(pub, hot, clk, cycle_dt_s=0.01, watchdog_factor=3)
    hot.press("space")
    s.update(_cmd({"j": 0.0}))
    for _ in range(10):
        clk.t += 0.01
        s.update(_cmd({"j": math.nan}))
    s.watchdog_tick()
    assert s.estopped


def test_watchdog_estops_on_publisher_fault() -> None:
    pub, hot, clk = RecordingPublisher(), FakeHotkey(), Clock()
    s = _layer(pub, hot, clk)
    pub.faulted = True
    s.watchdog_tick()
    assert s.estopped
    assert pub.estop_calls == 1


def test_base_publisher_reports_fault_and_watchdog_thread_estops() -> None:
    class Broken(MockPublisher):
        def _emit(self, command: JointCommand) -> None:
            raise RuntimeError("bus gone")

    pub = Broken(rate_hz=200)
    hot = FakeHotkey()
    hot.press("space")
    s = SafetyLayer(publisher=pub, config=SafetyConfig(cycle_dt_s=0.01), hotkey=hot)
    s.start()
    try:
        s.update(_cmd({"j": 0.1}))
        t0 = time.perf_counter()
        while not s.estopped and time.perf_counter() - t0 < 1.0:
            s.note_alive()  # loop alive: only the fault can trigger
            time.sleep(0.005)
        assert pub.faulted
        assert s.estopped
    finally:
        s.stop()


def test_slew_after_ramp_recovery() -> None:
    pub, hot, clk = RecordingPublisher(), FakeHotkey(), Clock()
    s = _layer(pub, hot, clk, cycle_dt_s=0.05, loss_grace_period_s=0.1,
               ramp_to_safe_s=0.2, max_output_velocity_rad_s=1.0)
    hot.press("space")
    s.update(_cmd({"r_elbow": 0.2}), mean_confidence=1.0)
    for _ in range(20):  # loss -> ramp to safe pose (r_elbow 0.2, already there)
        clk.t += 0.05
        s.update(_cmd({"r_elbow": 1.5}), mean_confidence=0.0)
    assert abs(pub.sent[-1]["r_elbow"] - 0.2) < 1e-9
    clk.t += 0.05
    s.update(_cmd({"r_elbow": 1.5}), mean_confidence=1.0)  # recovery wants a 1.3 jump
    assert abs(pub.sent[-1]["r_elbow"] - 0.25) < 1e-9


def test_slew_after_deadman_repress() -> None:
    pub, hot, clk = RecordingPublisher(), FakeHotkey(), Clock()
    s = _layer(pub, hot, clk, cycle_dt_s=0.05, max_output_velocity_rad_s=2.0)
    hot.press("space")
    s.update(_cmd({"j": 0.0}))
    hot.release("space")
    for _ in range(10):
        clk.t += 0.05
        s.update(_cmd({"j": 3.0}))
    assert pub.sent[-1] == {"j": 0.0}
    hot.press("space")
    clk.t += 0.05
    s.update(_cmd({"j": 3.0}))
    assert abs(pub.sent[-1]["j"] - 0.1) < 1e-12  # 2 rad/s * 0.05 s


def test_slew_dt_capped_after_gap() -> None:
    pub, hot, clk = RecordingPublisher(), FakeHotkey(), Clock()
    s = _layer(pub, hot, clk, cycle_dt_s=0.1, watchdog_factor=3, max_output_velocity_rad_s=1.0)
    hot.press("space")
    s.update(_cmd({"j": 0.0}))
    clk.t += 10.0
    s.update(_cmd({"j": 5.0}))
    assert abs(pub.sent[-1]["j"] - 0.3) < 1e-12  # dt capped at 0.1 * 3


def test_first_command_slews_from_reported_pose() -> None:
    pub, hot, clk = RecordingPublisher(pose={"j": 1.0}), FakeHotkey(), Clock()
    s = _layer(pub, hot, clk, cycle_dt_s=0.1, max_output_velocity_rad_s=1.0)
    hot.press("space")
    s.update(_cmd({"j": -1.0}))
    assert abs(pub.sent[-1]["j"] - 0.9) < 1e-12


def test_first_command_passthrough_warns_without_pose(caplog: Any) -> None:
    pub, hot, clk = RecordingPublisher(), FakeHotkey(), Clock()
    s = _layer(pub, hot, clk)
    hot.press("space")
    with caplog.at_level(logging.WARNING):
        s.update(_cmd({"j": -1.0}))
    assert pub.sent == [{"j": -1.0}]
    assert any("passing it without slew limiting" in r.message for r in caplog.records)


def test_nan_confidence_treated_as_loss() -> None:
    pub, hot, clk = RecordingPublisher(), FakeHotkey(), Clock()
    s = _layer(pub, hot, clk, loss_grace_period_s=0.1, ramp_to_safe_s=0.5,
               max_output_velocity_rad_s=0.0)
    hot.press("space")
    for _ in range(40):
        clk.t += 0.05
        s.update(_cmd({"r_elbow": 1.0}), mean_confidence=float("nan"))
    assert abs(pub.sent[-1]["r_elbow"] - 0.2) < 1e-9


def test_nonfinite_command_held_and_rate_limited_log(caplog: Any) -> None:
    pub, hot, clk = RecordingPublisher(), FakeHotkey(), Clock()
    s = _layer(pub, hot, clk, max_output_velocity_rad_s=0.0)
    hot.press("space")
    s.update(_cmd({"j": 0.4, "k": 0.0}))
    with caplog.at_level(logging.WARNING):
        for v in (math.nan, math.inf, -math.inf):
            clk.t += 0.03
            s.update(_cmd({"j": v, "k": 1.0}))
    assert pub.sent == [{"j": 0.4, "k": 0.0}] * 4
    msgs = [r for r in caplog.records if "non-finite joint command" in r.message]
    assert len(msgs) == 1


# --------------------------------------------------------------- review round 2


def test_30fps_with_dropped_frames_no_estop() -> None:
    """Real clock + watchdog thread at the app's settings (33 ms x 4): 30 fps
    updates with an occasional dropped frame (66 ms gap) must not E-stop."""
    pub, hot = RecordingPublisher(), FakeHotkey()
    hot.press("space")
    s = SafetyLayer(publisher=pub, config=SafetyConfig(cycle_dt_s=1 / 30.0, watchdog_factor=4),
                    hotkey=hot)
    s.start()
    try:
        for i in range(30):
            s.update(_cmd({"j": 0.1}))
            time.sleep(2 / 30.0 if i % 7 == 6 else 1 / 30.0)  # every 7th frame dropped
        assert not s.estopped
    finally:
        s.stop()


def test_app_watchdog_budget_uses_camera_frame_period(fake_key_state_platform: None) -> None:
    from app.main import _build_safety, _load_config

    cfg = _load_config(REPO_ROOT / "config" / "default.yaml")
    safety, hotkey, reset_key = _build_safety(cfg, RecordingPublisher(), 1 / 60.0, False, "mock")
    c = safety._cfg  # noqa: SLF001
    assert c.cycle_dt_s == pytest.approx(1 / 30.0)  # camera fps 30, not loop 60 Hz
    assert 0.1 <= c.cycle_dt_s * c.watchdog_factor <= 0.15
    assert c.max_output_velocity_rad_s == 3.0
    assert c.allow_without_deadman and not c.require_reference
    assert hotkey is None and reset_key == "r"
    dxl, _, _ = _build_safety(cfg, RecordingPublisher(), 1 / 60.0, True, publisher_kind="dynamixel")
    assert dxl._cfg.require_reference and not dxl._cfg.allow_without_deadman  # noqa: SLF001
    # Fail-closed whitelist: only simulators skip require_reference.
    for kind, expected in (("udp", True), ("some_future_robot", True),
                           ("mock", False), ("mujoco", False), ("pybullet", False)):
        sl, _, _ = _build_safety(cfg, RecordingPublisher(), 1 / 60.0, False, publisher_kind=kind)
        assert sl._cfg.require_reference is expected, kind  # noqa: SLF001


def test_app_reset_key_edge_triggers_reset_and_respects_deadman() -> None:
    from app.main import _poll_reset_key

    pub, hot, clk = RecordingPublisher(), FakeHotkey(), Clock()
    s = _layer(pub, hot, clk)
    s.trigger_estop()
    hot.press("space")
    hot.press("r")
    prev = _poll_reset_key(s, hot, "r", False)
    assert prev and s.estopped  # refused: deadman held
    hot.release("space")
    prev = _poll_reset_key(s, hot, "r", prev)
    assert s.estopped  # still held down: no new edge
    hot.release("r")
    prev = _poll_reset_key(s, hot, "r", prev)
    hot.press("r")
    _poll_reset_key(s, hot, "r", prev)
    assert not s.estopped


def test_missing_joint_held_and_slewed_on_reappearance() -> None:
    pub, hot, clk = RecordingPublisher(), FakeHotkey(), Clock()
    s = _layer(pub, hot, clk, cycle_dt_s=0.05, max_output_velocity_rad_s=1.0)
    hot.press("space")
    s.update(_cmd({"a": 0.0, "b": 0.0}))
    clk.t += 0.05
    s.update(_cmd({"a": 0.05}))  # b's IK failed this frame
    assert pub.sent[-1] == {"a": 0.05, "b": 0.0}  # b held at its last value
    clk.t += 0.05
    s.update(_cmd({"a": 0.05, "b": 2.0}))  # b reappears far away
    assert abs(pub.sent[-1]["b"] - 0.05) < 1e-12  # slewed, not a jump


def test_require_reference_omits_joint_without_reference(caplog: Any) -> None:
    pub, hot, clk = RecordingPublisher(pose={"a": 0.5}), FakeHotkey(), Clock()
    s = _layer(pub, hot, clk, cycle_dt_s=0.1, max_output_velocity_rad_s=1.0,
               require_reference=True)
    hot.press("space")
    with caplog.at_level(logging.WARNING):
        s.update(_cmd({"a": 0.0, "b": 1.0}))
        clk.t += 0.1
        s.update(_cmd({"a": 0.0, "b": 1.0}))
    assert [list(p) for p in pub.sent] == [["a"], ["a"]]  # b never sent
    assert pub.sent[0]["a"] == pytest.approx(0.4) and pub.sent[1]["a"] == pytest.approx(0.3)
    errs = [r for r in caplog.records if r.levelno == logging.ERROR and "require_reference" in r.message]
    assert len(errs) == 1


def test_require_reference_without_feedback_sends_nothing() -> None:
    pub, hot, clk = RecordingPublisher(), FakeHotkey(), Clock()
    s = _layer(pub, hot, clk, require_reference=True)
    hot.press("space")
    s.update(_cmd({"a": 1.0}))
    assert pub.sent == []


def test_nonfinite_feedback_is_no_reference() -> None:
    pub, hot, clk = RecordingPublisher(pose={"a": math.nan, "b": 0.0}), FakeHotkey(), Clock()
    s = _layer(pub, hot, clk, cycle_dt_s=0.1, max_output_velocity_rad_s=1.0,
               require_reference=True)
    hot.press("space")
    s.update(_cmd({"a": 1.0, "b": 1.0}))
    assert pub.sent == [{"b": 0.1}]


def test_start_refuses_second_watchdog_when_old_one_alive() -> None:
    pub, hot = RecordingPublisher(), FakeHotkey()
    s = SafetyLayer(publisher=pub, config=SafetyConfig(cycle_dt_s=0.01), hotkey=hot)
    stuck = threading.Event()
    zombie = threading.Thread(target=stuck.wait, daemon=True)
    zombie.start()
    s._wd_thread = zombie  # noqa: SLF001 - simulate a watchdog that failed to join
    try:
        with pytest.raises(RuntimeError):
            s.start()
    finally:
        stuck.set()
        zombie.join()



class CountingFeedbackPublisher(RecordingPublisher):
    def __init__(self, pose: dict[str, float] | None = None) -> None:
        super().__init__(pose)
        self.feedback_calls = 0

    def current_joint_state(self) -> dict[str, float]:
        self.feedback_calls += 1
        return super().current_joint_state()


def test_feedback_read_backoff_while_reference_missing(caplog: Any) -> None:
    pub, hot, clk = CountingFeedbackPublisher(), FakeHotkey(), Clock()
    s = _layer(pub, hot, clk, require_reference=True)
    hot.press("space")
    with caplog.at_level(logging.WARNING):
        for _ in range(30):  # 1.5 s at 50 ms
            clk.t += 0.05
            s.update(_cmd({"a": 1.0}))
    assert pub.sent == []  # still fail-closed
    assert pub.feedback_calls == 3  # t=0.05, 0.55, 1.05 (+0.5 s backoff each)
    msgs = [r for r in caplog.records if "pose feedback unavailable for a" in r.message]
    assert len(msgs) == 1  # rate-limited (5 s)


def test_feedback_backoff_cleared_once_feedback_covers_joint() -> None:
    pub, hot, clk = CountingFeedbackPublisher(), FakeHotkey(), Clock()
    s = _layer(pub, hot, clk, require_reference=True, cycle_dt_s=0.1,
               max_output_velocity_rad_s=1.0)
    hot.press("space")
    clk.t += 0.05
    s.update(_cmd({"a": 1.0}))
    pub._pose = {"a": 0.0}  # servo comes back
    clk.t += 0.05
    s.update(_cmd({"a": 1.0}))  # still inside backoff: no read, nothing sent
    assert pub.sent == [] and pub.feedback_calls == 1
    clk.t += 0.5
    s.update(_cmd({"a": 1.0}))
    assert pub.feedback_calls == 2
    assert pub.sent == [{"a": 0.1}]


def test_start_logs_when_require_reference_without_feedback(caplog: Any) -> None:
    pub, hot, clk = RecordingPublisher(), FakeHotkey(), Clock()
    s = _layer(pub, hot, clk, require_reference=True)
    with caplog.at_level(logging.ERROR):
        s.start()
    s.stop()
    assert any("nothing will move" in r.message for r in caplog.records)
