"""hw-safety re-review #8, minor / defence-in-depth findings (HEAD 79220c3).

F1: a joint with no ``filter.mechanical_limits`` entry passed FilterAndLimiter
unclamped; Mode A outputs torso_yaw, which config/ubp.yaml does not limit, and
the publishers sent it. Now the filter never outputs a joint without limits
(dropped, warned once per joint).
F2: the startup guard and core/config.py accepted non-finite limits
([-.inf, .inf], .nan) and lo == hi. Now every pair must be finite, lo < hi.
F3: a velocity-violation hold (default.yaml factor 5: > 1 rad from the held
value at 30 fps) can last as long as the target stays away, e.g. after a
reseed; it warned on every frame. Now once at the start and once at the end
(with the duration); the hold rule itself is unchanged.
F4: RobotModel accepted a zero link length (ZeroDivisionError in the sphere
limiter). Now refused at init.
F6: SafetyLayer had no position bound and safe_pose was not checked. Now every
sent target is clamped to the mechanical limits before the slew stage (no
jump), a joint without a limit is not sent, and a safe_pose outside the limits
is refused at startup.
C++ twins: cpp/tests ``Rr9*`` (test_filter / test_log / test_safety /
test_control_pipeline / test_numik)."""

from __future__ import annotations

import json
import logging
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from core.config import apply_joint_limit_policy, load_config
from core.filter import FilterAndLimiter, JointLimiterConfig, JointLimits, OneEuroParams
from core.safety import SafetyConfig, SafetyLayer
from core.teleop_step import TeleopStep, build_filter, build_safety_config
from core.types import JointCommand
from tracker.mock_tracker import _frame_from_dict

ROOT = Path(__file__).resolve().parents[1]
CYCLE = 1.0 / 30.0


class _Pub:
    def __init__(self, feedback: dict[str, float] | None = None) -> None:
        self.sent: list[dict[str, float]] = []
        if feedback is not None:
            self.current_joint_state = lambda: dict(feedback)  # type: ignore[assignment]

    def start(self) -> None: ...
    def stop(self) -> None: ...

    def set_target(self, c: JointCommand) -> None:
        self.sent.append(dict(c.positions))


def _frames(name: str) -> list[Any]:
    lines = (ROOT / "tests" / "fixtures" / name).read_text(encoding="utf-8").splitlines()
    return [_frame_from_dict(json.loads(ln)) for ln in lines if ln.strip()]


def _messages(caplog: pytest.LogCaptureFixture, needle: str) -> list[str]:
    return [r.getMessage() for r in caplog.records if needle in r.getMessage()]


# --------------------------------------------------------------------- F1
def test_f1_filter_drops_a_joint_without_limits_and_warns_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fl = FilterAndLimiter(OneEuroParams(1e6, 0.0, 1.0),
                          JointLimiterConfig(limits={"a": JointLimits(-1.0, 1.0, 10.0)}))
    with caplog.at_level(logging.WARNING):
        for i in range(5):
            cmd = fl({"a": 0.1 * i, "torso_yaw": 3.0}, i * CYCLE, i * CYCLE)
            assert set(cmd.positions) == {"a"}, i  # before: torso_yaw 3.0 unclamped
        # a non-finite value of the unlimited joint (never output) no longer
        # holds the others (review #9 MINOR): a steps on, velocity-limited
        moved = fl({"a": 0.9, "torso_yaw": math.nan}, 5 * CYCLE, 5 * CYCLE)
        # a NaN on a limited joint still holds the whole command
        held = fl({"a": math.nan, "torso_yaw": 0.0}, 6 * CYCLE, 6 * CYCLE)
    assert moved.positions == {"a": pytest.approx(0.4 + 10.0 * CYCLE, abs=1e-5)}
    assert held.positions == moved.positions
    assert len(_messages(caplog, "torso_yaw has no filter limits")) == 1


def test_f1_reseed_ignores_a_joint_without_limits() -> None:
    fl = FilterAndLimiter(OneEuroParams(1e6, 0.0, 1.0),
                          JointLimiterConfig(limits={"a": JointLimits(-1.0, 1.0, 10.0)}))
    fl.reseed({"a": 0.2, "torso_yaw": 1.0}, 0.0)  # e.g. pose feedback with an extra joint
    assert set(fl({"a": 0.2}, CYCLE, CYCLE).positions) == {"a"}  # before: torso_yaw held


def test_f1_mode_a_ubp_never_commands_torso_yaw() -> None:
    cfg = load_config(ROOT / "config" / "ubp.yaml")
    assert "torso_yaw" not in cfg["filter"]["mechanical_limits"]
    pub = _Pub()
    t = [0.0]
    safety = SafetyLayer(pub, replace(build_safety_config(cfg, CYCLE, False, "mock"), watchdog_thread=False),
                         clock=lambda: t[0])
    safety.start()
    step = TeleopStep(cfg, safety, cycle_dt=CYCLE, publisher_kind="mock")
    n_cmd = 0
    for i, f in enumerate(_frames("arm_circle.jsonl")[:90]):
        t[0] = i * CYCLE
        res = step.on_frame(replace(f, timestamp=t[0]), now=t[0], gravity_up=None)
        if res.stage == "cmd":
            n_cmd += 1
            assert "torso_yaw" in res.raw_targets  # Mode A computes it ...
            assert "torso_yaw" not in res.filtered.positions, i  # ... but never commands it
    assert n_cmd > 30 and pub.sent
    assert all("torso_yaw" not in s for s in pub.sent)
    assert "r_shoulder_yaw" in pub.sent[-1]


# --------------------------------------------------------------------- F2
@pytest.mark.parametrize("pair", [
    [-math.inf, math.inf], [math.nan, 1.0], [0.0, math.nan], [0.5, 0.5], [1.0, -1.0],
])
def test_f2_startup_guard_refuses_non_finite_or_empty_limits(pair: list[float]) -> None:
    cfg = load_config(ROOT / "config" / "ubp.yaml")
    cfg["filter"]["mechanical_limits"]["r_elbow"] = pair
    with pytest.raises(ValueError, match="r_elbow"):
        build_filter(cfg)
    with pytest.raises(ValueError, match="r_elbow"):
        build_safety_config(cfg, CYCLE, False, "mock")
    pub = _Pub()
    safety = SafetyLayer(pub, SafetyConfig(watchdog_thread=False, allow_without_deadman=True))
    with pytest.raises(ValueError, match="r_elbow"):
        TeleopStep(cfg, safety, cycle_dt=CYCLE, publisher_kind="mock")


@pytest.mark.parametrize("factor", [math.nan, math.inf, 0.0, -0.9])
def test_f2_startup_guard_refuses_a_bad_limits_factor(factor: float) -> None:
    cfg = load_config(ROOT / "config" / "default.yaml")
    cfg["filter"]["joint_limits_factor"] = factor
    with pytest.raises(ValueError, match="joint_limits_factor"):
        build_filter(cfg)


@pytest.mark.parametrize("where", ["filter.mechanical_limits", "robot.joint_limits"])
def test_f2_config_parse_refuses_non_finite_limits(where: str) -> None:
    cfg = load_config(ROOT / "config" / "ubp.yaml")
    sec, key = where.split(".")
    cfg[sec][key]["l_elbow"] = [0.0, math.inf] if sec == "robot" else [math.nan, 2.0]
    with pytest.raises(ValueError, match="l_elbow"):
        apply_joint_limit_policy(cfg)


# --------------------------------------------------------------------- F3
def test_f3_violation_hold_logs_start_and_end_once(caplog: pytest.LogCaptureFixture) -> None:
    fl = FilterAndLimiter(OneEuroParams(1e6, 0.0, 1.0),
                          JointLimiterConfig(limits={"j": JointLimits(-10.0, 10.0, 1.0)},
                                             velocity_violation_factor=5.0))
    fl({"j": 0.0}, 0.0, 0.0)
    with caplog.at_level(logging.WARNING):
        t = 0.0
        for _ in range(10):  # sustained: 5 rad per 0.1 s >> 5 x 1 rad/s
            t += 0.1
            assert fl({"j": 5.0}, t, t).positions["j"] == 0.0  # hold rule unchanged
        assert len(_messages(caplog, "velocity violation on j")) == 1  # before: 10
        t += 0.1
        fl({"j": 0.2}, t, t)  # back within the check -> episode ends
        t += 0.1
        fl({"j": 5.0}, t, t)  # a new episode
    msgs = _messages(caplog, "velocity violation on j")
    assert msgs == [
        "velocity violation on j, holding that joint",
        "velocity violation on j ended after 1.00 s (10 samples held)",
        "velocity violation on j, holding that joint",
    ]


def test_f3_default_yaml_hold_after_reseed_lasts_while_target_stays_far(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # default.yaml: factor 5 x max_velocity 6 rad/s x one 30 fps frame = 1.0 rad.
    cfg = load_config(ROOT / "config" / "default.yaml")
    fl = build_filter(cfg)
    fl.reseed({"neck_yaw": 0.0}, -CYCLE)  # e.g. a deadman press: reseed to the sent pose
    with caplog.at_level(logging.WARNING):
        for i in range(300):  # 10 s with the operator 1.2 rad away
            assert fl({"neck_yaw": 1.2}, i * CYCLE, i * CYCLE).positions["neck_yaw"] == 0.0, i
        out = fl({"neck_yaw": 0.9}, 300 * CYCLE, 300 * CYCLE)  # within 1 rad: tracks again
    assert out.positions["neck_yaw"] > 0.0
    assert len(_messages(caplog, "velocity violation on neck_yaw, holding")) == 1
    assert _messages(caplog, "velocity violation on neck_yaw ended after") == [
        "velocity violation on neck_yaw ended after 10.00 s (300 samples held)"
    ]


# --------------------------------------------------------------------- F4
def test_f4_robot_model_refuses_a_zero_length_link() -> None:
    pytest.importorskip("mujoco")
    from core.robot_model import RobotModel

    robot = dict(load_config(ROOT / "config" / "ubp.yaml")["robot"])
    RobotModel(robot)  # the shipped model is fine
    arms = {k: dict(v) for k, v in robot["arms"].items()}
    side = sorted(arms)[0]
    arms[side]["elbow_body"] = arms[side]["shoulder_body"]  # upper arm length 0
    with pytest.raises(ValueError, match="upper arm length"):
        RobotModel({**robot, "arms": arms})
    arms[side] = dict(robot["arms"][side], wrist_body=robot["arms"][side]["elbow_body"])
    with pytest.raises(ValueError, match="forearm length"):
        RobotModel({**robot, "arms": arms})


# --------------------------------------------------------------------- F6
def _layer(feedback: dict[str, float] | None = None, **kw: Any) -> tuple[SafetyLayer, _Pub, list[float]]:
    t = [0.0]
    base: dict[str, Any] = dict(
        cycle_dt_s=CYCLE, watchdog_thread=False, allow_without_deadman=True,
        safe_pose={"a": 0.0, "b": 0.5}, max_output_velocity_rad_s=3.0,
        position_limits={"a": (-1.0, 1.0), "b": (0.0, 2.0)},
    )
    base.update(kw)
    pub = _Pub(feedback)
    s = SafetyLayer(pub, SafetyConfig(**base), clock=lambda: t[0])
    s.start()
    return s, pub, t


def test_f6_sent_targets_are_clamped_without_a_jump(caplog: pytest.LogCaptureFixture) -> None:
    s, pub, t = _layer()
    s.update(JointCommand(0.0, {"a": 0.0, "b": 0.0}, 0.0))
    with caplog.at_level(logging.ERROR):
        prev = pub.sent[-1]
        for i in range(1, 40):
            t[0] = i * CYCLE
            s.update(JointCommand(t[0], {"a": 5.0, "b": -3.0}, t[0]))
            cur = pub.sent[-1]
            for j in ("a", "b"):
                assert abs(cur[j] - prev[j]) <= 3.0 * CYCLE + 1e-12, (i, j)  # slew-limited
            prev = cur
    assert pub.sent[-1] == {"a": 1.0, "b": 0.0}  # before: a -> 5.0, b -> -3.0
    assert len(_messages(caplog, "position clamp engaged on a")) == 1
    assert len(_messages(caplog, "position clamp engaged on b")) == 1


def test_f6_reference_outside_the_range_slews_back_in() -> None:
    # Pose feedback outside the hard range (only possible before a joint's
    # first send): the output moves in at the slew rate, never jumps.
    s, pub, t = _layer(feedback={"a": 1.5}, require_reference=True)
    s.update(JointCommand(0.0, {"a": 1.5}, 0.0))
    assert pub.sent[-1]["a"] == pytest.approx(1.5 - 3.0 * CYCLE)
    for i in range(1, 10):
        t[0] = i * CYCLE
        s.update(JointCommand(t[0], {"a": 1.5}, t[0]))
    assert pub.sent[-1]["a"] == 1.0


def test_f6_d8_ramp_stays_within_limits_and_joint_without_limit_is_not_sent(
    caplog: pytest.LogCaptureFixture,
) -> None:
    s, pub, t = _layer()
    with caplog.at_level(logging.ERROR):
        s.update(JointCommand(0.0, {"a": 0.9, "b": 1.9, "x": 0.3}, 0.0))
        for i in range(1, 90):  # confidence 0: grace 0.5 s, then the ramp to safe_pose
            t[0] = i * CYCLE
            s.update(JointCommand(t[0], {"a": 0.9, "b": 1.9, "x": 0.3}, t[0]), mean_confidence=0.0)
            assert -1.0 <= pub.sent[-1]["a"] <= 1.0 and 0.0 <= pub.sent[-1]["b"] <= 2.0
    assert s.debug_state()["ramping"]
    assert pub.sent[-1] == {"a": pytest.approx(0.0), "b": pytest.approx(0.5)}
    assert all("x" not in p for p in pub.sent)
    assert len(_messages(caplog, "no position limit for x")) == 1


@pytest.mark.parametrize("bad", [2.5, -0.1, math.nan])
def test_f6_safe_pose_outside_the_limits_refuses_to_start(bad: float) -> None:
    with pytest.raises(ValueError, match="safe_pose.b"):
        _layer(safe_pose={"a": 0.0, "b": bad})
    cfg = load_config(ROOT / "config" / "ubp.yaml")
    cfg["safety"]["safe_pose"]["r_elbow"] = 3.0  # mechanical r_elbow: [0, 2.79]
    with pytest.raises(ValueError, match="safe_pose.r_elbow"):
        SafetyLayer(_Pub(), build_safety_config(cfg, CYCLE, False, "mock"))


@pytest.mark.parametrize("bad", [(-math.inf, math.inf), (math.nan, 1.0), (0.5, 0.5)])
def test_f6_invalid_position_limit_refuses_to_start(bad: tuple[float, float]) -> None:
    with pytest.raises(ValueError, match="position limit of a"):
        _layer(position_limits={"a": bad, "b": (0.0, 2.0)})


def test_f6_build_safety_config_bounds_by_the_mechanical_limits() -> None:
    for name in ("ubp.yaml", "default.yaml", "bench_first_teleop.yaml", "loose_visibility.yaml"):
        cfg = load_config(ROOT / "config" / name)
        sc = build_safety_config(cfg, CYCLE, False, "mock")
        mech = cfg["filter"]["mechanical_limits"]
        assert sc.position_limits == {j: (float(v[0]), float(v[1])) for j, v in mech.items()}, name
        SafetyLayer(_Pub(), sc)  # every shipped safe_pose is inside the limits
