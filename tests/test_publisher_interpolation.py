"""InterpolatingPublisherBase ramp semantics (deterministic: injected clock, no
worker thread unless stated). The worker ramps from what it last emitted to
the newest target over one setpoint period, starting when the target ARRIVES
(set_target, publisher clock). Mirrored by cpp/tests/test_publisher.cpp
(Publisher.Ramp*)."""

from __future__ import annotations

import math

import pytest

from core.safety import SafetyConfig, SafetyLayer
from core.types import JointCommand
from publisher.base import STALE_INPUT_THRESHOLD_S
from publisher.mock_publisher import MockPublisher


class _Clock:
    def __init__(self, t: float) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


class _Deadman:
    """Hotkey backend with the deadman (space) held for the whole test."""

    def is_pressed(self, key: str) -> bool:
        return key == "space"

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass


def _pub(clk: _Clock) -> MockPublisher:
    pub = MockPublisher()
    pub._clock = clk  # noqa: SLF001 (test seam: arrival + worker clock)
    return pub


def _cmd(pos: float, ts: float) -> JointCommand:
    return JointCommand(timestamp=ts, positions={"j": pos}, source_frame_ts=ts)


def _at(pub: MockPublisher, now: float) -> float:
    c = pub._interpolate(now)  # noqa: SLF001
    assert c is not None
    assert c.timestamp == now or math.isnan(now)
    return c.positions["j"]


def _send(pub: MockPublisher, clk: _Clock, cmd: JointCommand, arrival: float) -> None:
    clk.t = arrival
    pub.set_target(cmd)


def test_review_example_interpolates_instead_of_stepping() -> None:
    # Review example: prev.timestamp 10.000, nxt.timestamp 10.033 (0.1 rad step
    # = 3 rad/s), worker tick at 10.036. The old formula gave u = 1.09 -> the
    # full step at once (30 Hz staircase).
    clk = _Clock(0.0)
    pub = _pub(clk)
    _send(pub, clk, _cmd(0.0, 10.000), arrival=10.001)
    assert _at(pub, 10.010) == 0.0  # first target: nothing emitted yet -> exact
    _send(pub, clk, _cmd(0.1, 10.033), arrival=10.034)
    span = 10.033 - 10.000
    v = _at(pub, 10.036)
    assert v == pytest.approx(0.1 * (10.036 - 10.034) / span, abs=1e-12)  # ~0.00606
    assert 0.0 < v < 0.01
    assert _at(pub, 10.050) == pytest.approx(0.1 * (10.050 - 10.034) / span, abs=1e-12)
    assert _at(pub, 10.034 + span) == 0.1  # reaches the target within one span ...
    assert _at(pub, 10.150) == 0.1  # ... and stays (not stale yet: age 0.117 s)


def test_retarget_mid_ramp_starts_from_last_emitted_no_jump() -> None:
    clk = _Clock(0.0)
    pub = _pub(clk)
    _send(pub, clk, _cmd(0.0, 10.000), arrival=10.001)
    _at(pub, 10.010)
    _send(pub, clk, _cmd(0.1, 10.033), arrival=10.034)
    last = _at(pub, 10.050)  # mid-ramp: 0.1 * 16/33
    assert last == pytest.approx(0.1 * 0.016 / 0.033, abs=1e-12)
    # Early frame reversing direction: span 10.052 - 10.033 = 0.019.
    _send(pub, clk, _cmd(-0.05, 10.052), arrival=10.053)
    assert _at(pub, 10.053) == pytest.approx(last, abs=1e-15)  # no jump on arrival
    mid = _at(pub, 10.053 + 0.0095)  # u = 0.5 from the last EMITTED value
    assert mid == pytest.approx(last + 0.5 * (-0.05 - last), abs=1e-12)
    assert -0.05 < mid < last  # between last emitted and target: no overshoot
    assert _at(pub, 10.053 + 0.019) == -0.05
    assert _at(pub, 10.100) == -0.05


def test_output_bounded_between_last_emitted_and_target_every_tick() -> None:
    clk = _Clock(0.0)
    pub = _pub(clk)
    _send(pub, clk, _cmd(0.0, 1.0), arrival=1.0)
    prev = _at(pub, 1.0)
    targets = [(0.3, 1.033, 1.036), (0.1, 1.066, 1.071), (0.5, 1.10, 1.101), (0.5, 1.133, 1.140)]
    t = 1.0
    for pos, ts, arr in targets:
        while t + 0.01 < arr:
            t += 0.01
            prev = _at(pub, t)
        _send(pub, clk, _cmd(pos, ts), arrival=arr)
        lo, hi = min(prev, pos), max(prev, pos)
        for _ in range(4):
            t += 0.01
            v = _at(pub, t)
            assert lo - 1e-12 <= v <= hi + 1e-12, (t, v, prev, pos)
            prev = v


def test_safety_hold_and_estop_snap_to_last_sent_without_delay() -> None:
    # SafetyLayer's hold (deadman release, E-stop) re-sends the SAME last-sent
    # command: the output must be exactly the safety layer's sent pose on the
    # first tick after it, never smoothed toward it and never past it.
    clk = _Clock(0.0)
    pub = _pub(clk)
    hot = _Deadman()
    sclk = _Clock(0.0)
    s = SafetyLayer(publisher=pub, hotkey=hot, clock=sclk,
                    config=SafetyConfig(safe_pose={"j": 0.0}, watchdog_thread=False,
                                        max_output_velocity_rad_s=0.0))
    clk.t = 10.001
    s.update(_cmd(0.0, 10.000))
    assert _at(pub, 10.010) == 0.0
    clk.t, sclk.t = 10.034, 0.033
    s.update(_cmd(0.1, 10.033))
    v = _at(pub, 10.050)
    assert 0.0 < v < 0.1  # tracking: ramping
    s.trigger_estop("test")
    assert v <= _at(pub, 10.051) <= 0.1  # latched: never beyond the last sent pose
    clk.t, sclk.t = 10.052, 0.066
    s.update(_cmd(0.5, 10.066))  # E-stopped -> hold re-sends the last sent command
    assert s.estopped
    assert _at(pub, 10.052) == s.sent_pose()["j"] == 0.1  # immediately, exactly
    assert _at(pub, 10.060) == 0.1


def test_resend_of_current_target_snaps() -> None:
    clk = _Clock(0.0)
    pub = _pub(clk)
    a, b = _cmd(0.0, 5.0), _cmd(1.0, 5.033)
    _send(pub, clk, a, arrival=5.001)
    _at(pub, 5.002)
    _send(pub, clk, b, arrival=5.034)
    assert 0.0 < _at(pub, 5.040) < 1.0
    _send(pub, clk, b, arrival=5.041)  # same command again (hold): span 0
    assert _at(pub, 5.041) == 1.0


@pytest.mark.parametrize(
    ("ts_b", "why"),
    [
        (5.0, "span == 0 (same timestamp, new positions)"),
        (4.9, "span < 0 (timestamp went backwards)"),
        (float("nan"), "non-finite timestamp"),
        (5.0 + STALE_INPUT_THRESHOLD_S + 0.05, "span > stale threshold (gap / resume)"),
    ],
)
def test_degenerate_span_snaps_to_target(ts_b: float, why: str) -> None:
    clk = _Clock(0.0)
    pub = _pub(clk)
    _send(pub, clk, _cmd(0.0, 5.0), arrival=5.001)
    _at(pub, 5.002)
    arr = 5.3 if math.isfinite(ts_b) and ts_b > 5.1 else 5.01
    _send(pub, clk, _cmd(1.0, ts_b), arrival=arr)
    assert _at(pub, arr + 0.001) == 1.0, why


def test_first_target_snaps_and_none_before_any() -> None:
    clk = _Clock(0.0)
    pub = _pub(clk)
    assert pub._interpolate(1.0) is None  # noqa: SLF001
    _send(pub, clk, _cmd(0.7, 1.0), arrival=1.01)
    assert _at(pub, 1.01) == 0.7


def test_clock_backwards_and_nan_now_hold_last_emitted() -> None:
    clk = _Clock(0.0)
    pub = _pub(clk)
    _send(pub, clk, _cmd(0.0, 5.0), arrival=5.001)
    _at(pub, 5.002)
    _send(pub, clk, _cmd(1.0, 5.033), arrival=5.034)
    v = _at(pub, 5.0505)  # u = 0.5
    assert v == pytest.approx(0.5, abs=1e-9)
    assert _at(pub, 5.0) == pytest.approx(v, abs=1e-12)  # before arrival: hold, no NaN
    c = pub._interpolate(float("nan"))  # noqa: SLF001
    assert c is not None and all(math.isfinite(x) for x in c.positions.values())
    assert c.positions["j"] == pytest.approx(v, abs=1e-12)


def test_late_target_is_held_exactly_not_ramped() -> None:
    # A target already older than the stale threshold when the worker sees it
    # is held as-is (pre-existing stale semantics), never extrapolated.
    clk = _Clock(0.0)
    pub = _pub(clk)
    _send(pub, clk, _cmd(0.0, 5.0), arrival=5.001)
    _at(pub, 5.002)
    _send(pub, clk, _cmd(1.0, 5.033), arrival=5.30)
    assert _at(pub, 5.301) == 1.0


def test_joint_set_changes_carry_and_drop() -> None:
    clk = _Clock(0.0)
    pub = _pub(clk)
    _send(pub, clk, JointCommand(timestamp=1.0, positions={"a": 0.0, "b": 1.0},
                                 source_frame_ts=0.9), arrival=1.0)
    pub._interpolate(1.0)  # noqa: SLF001
    _send(pub, clk, JointCommand(timestamp=1.1, positions={"a": 1.0, "c": 0.5},
                                 source_frame_ts=1.05), arrival=1.1)
    c = pub._interpolate(1.15)  # noqa: SLF001
    assert c is not None
    assert set(c.positions) == {"a", "c"}  # b (only in the old target) dropped
    assert c.positions["a"] == pytest.approx(0.5, abs=1e-12)
    assert c.positions["c"] == 0.5  # only in the new target: carried unchanged
    assert c.source_frame_ts == 1.05


def test_restart_does_not_resume_a_stale_ramp() -> None:
    # stop() -> start(): the robot may have moved meanwhile; the first tick
    # after start() emits the current target exactly (as before the fix), not
    # a value blended from what the previous session last emitted.
    clk = _Clock(0.0)
    pub = _pub(clk)
    _send(pub, clk, _cmd(0.0, 5.0), arrival=5.001)
    _at(pub, 5.002)
    _send(pub, clk, _cmd(1.0, 5.033), arrival=5.034)
    assert 0.0 < _at(pub, 5.040) < 1.0
    clk.t = 5.041
    pub.start()
    pub.stop()
    assert _at(pub, 5.041) == 1.0
