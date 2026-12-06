"""Follow-up minors from hardware-safety reviews #9 / #10 and the self-collision
reviews (Python side; the self-collision max_iters cap is in
tests/test_self_collision_gate.py, the filter NaN change in
tests/test_hw_safety_rr9.py).

- default_limits_from_mechanical (golden / tests helper) used ``lo * factor``
  alone: a range that excludes 0 got a soft bound outside the mechanical one.
  Now intersected with the mechanical range, like build_filter.
- build_safety_config / app.main._build_safety defaulted publisher_kind to
  "mock": a caller that forgot it got the sim rules. Now required.
- SafetyLayer's "position clamp engaged" error was logged once per joint for
  the layer's lifetime. Now once per clamp episode (re-armed when the joint's
  target is back in range), at most once per joint per CLAMP_LOG_INTERVAL_S
  (a target chattering across a limit must not log every other cycle).
C++ twins: cpp/tests ``Followup*`` (test_filter / test_safety) and
AppRunner.RejectsMissingPublisherKind."""

from __future__ import annotations

import inspect
import logging
from pathlib import Path

import pytest

from core.config import load_config
from core.filter import default_limits_from_mechanical
from core.safety import CLAMP_LOG_INTERVAL_S, SafetyConfig, SafetyLayer
from core.teleop_step import build_safety_config
from core.types import JointCommand

ROOT = Path(__file__).resolve().parents[1]
CYCLE = 1.0 / 30.0


def test_default_limits_from_mechanical_stays_inside_the_mechanical_range() -> None:
    cfg = default_limits_from_mechanical(
        {"elbow": (0.05, 2.0), "neg": (-2.0, -0.5), "mid": (-1.0, 1.0)}, 0.9, 3.0
    )
    lim = {j: (v.soft_min, v.soft_max) for j, v in cfg.limits.items()}
    assert lim["elbow"] == (0.05, pytest.approx(1.8))  # before: 0.045 < 0.05
    assert lim["neg"] == (pytest.approx(-1.8), -0.5)  # before: -0.45 > -0.5
    assert lim["mid"] == (pytest.approx(-0.9), pytest.approx(0.9))  # unchanged


def test_build_safety_config_requires_the_publisher_kind() -> None:
    cfg = load_config(ROOT / "config" / "default.yaml")
    with pytest.raises(TypeError):
        build_safety_config(cfg, CYCLE, False)  # type: ignore[call-arg]
    assert inspect.signature(build_safety_config).parameters["publisher_kind"].default is \
        inspect.Parameter.empty
    from app.main import _build_safety

    assert inspect.signature(_build_safety).parameters["publisher_kind"].default is \
        inspect.Parameter.empty


class _Pub:
    def __init__(self) -> None:
        self.sent: list[dict[str, float]] = []

    def start(self) -> None: ...
    def stop(self) -> None: ...

    def set_target(self, c: JointCommand) -> None:
        self.sent.append(dict(c.positions))


def _clamp_msgs(targets: list[float], dt: float, caplog: pytest.LogCaptureFixture) -> list[str]:
    t = [0.0]
    s = SafetyLayer(_Pub(), SafetyConfig(
        cycle_dt_s=CYCLE, watchdog_thread=False, allow_without_deadman=True,
        safe_pose={"a": 0.0}, max_output_velocity_rad_s=3.0,
        position_limits={"a": (-1.0, 1.0)},
    ), clock=lambda: t[0])
    s.start()
    with caplog.at_level(logging.ERROR):
        for i, a in enumerate(targets):
            t[0] = i * dt
            s.update(JointCommand(t[0], {"a": a}, t[0]))
    return [r.getMessage() for r in caplog.records if "position clamp engaged on a" in r.getMessage()]


def test_position_clamp_is_logged_once_per_episode(caplog: pytest.LogCaptureFixture) -> None:
    assert CLAMP_LOG_INTERVAL_S == 1.0
    targets = [5.0] * 5 + [0.5] * 40 + [5.0] * 5 + [-5.0] * 3
    msgs = _clamp_msgs(targets, CYCLE, caplog)
    # Two episodes: 5.0 (x5); back in range for 40 cycles (the next episode
    # starts at 1.5 s, past CLAMP_LOG_INTERVAL_S); 5.0 (x5) then straight to
    # -5.0 (still clamped: same episode).
    assert len(msgs) == 2, msgs
    assert not any("more clamp episode" in m for m in msgs), msgs


def test_position_clamp_log_is_rate_limited(caplog: pytest.LogCaptureFixture) -> None:
    # A target chattering across the limit (a new episode every 2 cycles) is
    # logged at most once per CLAMP_LOG_INTERVAL_S; the suppressed episodes
    # are counted in the next report. dt = 1/16 s (exact): episodes start at
    # 0, 0.125, ... 3.875 s; logged at 0, 1, 2, 3 s, 7 suppressed in between.
    msgs = _clamp_msgs([5.0, 0.5] * 32, 0.0625, caplog)
    assert len(msgs) == 4, msgs
    assert "more clamp episode" not in msgs[0]
    for m in msgs[1:]:
        assert m.endswith("; 7 more clamp episode(s) since the last report"), m


def test_layer_keeps_a_private_copy_of_position_limits() -> None:
    # The caller's dict is mutated after construction (a joint added, an existing
    # range widened): the layer must neither crash on the new joint nor clamp to
    # the widened range.
    limits = {"a": (-1.0, 1.0)}
    pub = _Pub()
    t = [0.0]
    s = SafetyLayer(pub, SafetyConfig(
        cycle_dt_s=CYCLE, watchdog_thread=False, allow_without_deadman=True,
        safe_pose={"a": 0.0}, max_output_velocity_rad_s=1000.0,
        position_limits=limits,
    ), clock=lambda: t[0])
    s.start()
    limits["b"] = (-2.0, 2.0)
    limits["a"] = (-10.0, 10.0)
    for i in range(5):
        t[0] = i * CYCLE
        s.update(JointCommand(t[0], {"a": 5.0, "b": 5.0}, t[0]))
    assert pub.sent
    for sent in pub.sent:
        assert sent["a"] <= 1.0
    assert pub.sent[-1]["a"] == pytest.approx(1.0)
