"""hw-safety re-review #4 (3ab379a..ee51336) regressions, from the reviewer's
probes (scratchpad rr4/probe: press_branch, d8hold) plus F7/F8/F11/F12."""

from __future__ import annotations

import logging
import math

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_hw_safety_rr3 as T  # noqa: E402
from core.filter import FilterAndLimiter, JointLimiterConfig, JointLimits, OneEuroParams  # noqa: E402
from core.safety import SafetyConfig, SafetyLayer
from core.teleop_step import build_safety_config, default_loop_dt
from core.types import JointCommand

D = T.D


def _overtop_seq(abd: float = 130.0) -> list:
    seq = [(D.DOWN, D.DOWN) if k < 40 else T._withflex(D.DOWN) for k in range(D.LEAD_IN)]
    a = D._rot(D.FWD, math.radians(abd)) @ D.DOWN
    seq += [T._withflex(D._rot(D.FWD, math.radians(abd * 0.5 * (1 - math.cos(math.pi * k / 89)))) @ D.DOWN)
            for k in range(90)]
    seq += [T._withflex(T._slerp(a, D.FWD, 0.5 * (1 - math.cos(math.pi * k / 59)))) for k in range(60)]
    seq += [T._withflex(D.FWD) for _ in range(60)]
    return [(u / np.linalg.norm(u), f / np.linalg.norm(f)) for u, f in seq]


# --------------------------------------------------------- F1 (press_branch.py)
@pytest.mark.parametrize("abd, rel_off", [(130.0, 30), (150.0, 30), (130.0, 10)])
def test_f1_deadman_press_keeps_the_shoulder_branch(abd: float, rel_off: int) -> None:
    logging.disable(logging.WARNING)
    try:
        cfg = T._cfg()
        seq = _overtop_seq(abd)
        frames = T._frames(cfg, seq)
        hk = T._HK()
        clk, pub, saf, step = T._rig(cfg, hk)
        n0 = D.LEAD_IN
        release, press = n0 + 90 + rel_off, n0 + 90 + rel_off + 5
        qs: dict[int, list[float]] = {}
        for i, f in enumerate(frames):
            clk.t = f["t"]
            hk.held["space"] = not (release <= i < press)
            step.on_source_timeout(clk.t)
            step.on_frame(f["skeleton"], now=clk.t, gravity_up=None)
            p = saf.sent_pose()
            if all(j in p for j in T.ARM):
                qs[i] = [p[j] for j in T.ARM]
        saf.stop()
    finally:
        logging.disable(logging.NOTSET)

    def hand_dev(i: int) -> float:
        u, fo = T._fk(qs[i])
        uo, foo = seq[i]
        return float(np.linalg.norm(0.25 * (u + fo) - 0.25 * (uo + foo)))

    worst = max(hand_dev(i) for i in range(press, len(frames)) if i in qs)
    # before: 0.53-0.66 m hand deviation, 158-198 deg of joint travel at the press
    assert worst < 0.3, worst
    # the press resumes on the robot's own branch: roll stays on the over-the-top side
    assert math.degrees(qs[press + 2][1]) > 90.0
    for i in range(press, len(frames)):
        if i in qs and i - 1 in qs:
            assert max(abs(a - b) for a, b in zip(qs[i], qs[i - 1])) <= 3.0 / 30.0 + 1e-6


# ------------------------------------------------------------- F6 (d8hold.py)
def test_f6_hold_does_not_block_the_d8_ramp() -> None:
    logging.disable(logging.WARNING)
    try:
        cfg = T._cfg()
        clk, pub, saf, step = T._rig(cfg, T._HK())
        frames = T._frames(cfg, T._reach_seq())
        for f in frames[: D.LEAD_IN + 40]:
            clk.t = f["t"]
            step.on_source_timeout(clk.t)
            step.on_frame(f["skeleton"], now=clk.t, gravity_up=None)
        pose0 = saf.sent_pose()
        t0 = clk.t
        ramp_seen, k = False, 0
        while clk.t - t0 < 2.9:
            k += 1
            clk.t = t0 + k / 30.0
            step.on_source_timeout(clk.t)
            ramp_seen |= saf.debug_state()["ramping"]
        end = saf.sent_pose()
        hold = saf.hold_latched()
        saf.stop()
    finally:
        logging.disable(logging.NOTSET)
    assert hold == "source lost"  # HOLD latched ...
    assert ramp_seen  # ... and the D8 ramp still ran (before: held at the loss pose)
    safe = cfg["safety"]["safe_pose"]
    assert max(abs(end[j] - safe[j]) for j in safe if j in end) < 0.02
    assert max(abs(end[j] - pose0[j]) for j in pose0) > 0.5


# --------------------------------------------------------------------- F12
def _saf(acc: float | None = 30.0) -> tuple[SafetyLayer, list, list]:
    clk = [0.0]
    sent: list[dict] = []

    class Pub:
        def start(self) -> None: ...
        def stop(self) -> None: ...
        def set_target(self, c: JointCommand) -> None:
            sent.append(dict(c.positions))
        def current(self) -> None:
            return None

    cfg = SafetyConfig(deadman_key="space", estop_key="esc", confidence_threshold=0.5,
                       loss_grace_period_s=0.5, ramp_to_safe_s=1.5, cycle_dt_s=1 / 30,
                       safe_pose={"r_shoulder_pitch": 0.0, "r_wrist_yaw": 0.0},
                       allow_without_deadman=True, watchdog_thread=False,
                       max_output_acceleration_rad_s2=acc)
    return SafetyLayer(Pub(), cfg, None, clock=lambda: clk[0]), clk, sent


def test_f12_d8_ramp_starts_from_the_sent_pose_and_speeds_up_limited() -> None:
    saf, clk, sent = _saf()
    saf.start()
    # robot moving fast toward +1.0 (sent pose lags the command)
    for k in range(20):
        clk[0] = k / 30
        saf.update(JointCommand(clk[0], {"r_shoulder_pitch": 1.0, "r_wrist_yaw": 0.0}, clk[0]), 1.0)
    pitch_sent = sent[-1]["r_shoulder_pitch"]
    # tracking lost: the command keeps saying 3.0 (last filtered), confidence 0
    vs, prev = [], pitch_sent
    at_ramp = None
    after_ramp: list[float] = []
    for k in range(20, 80):
        clk[0] = k / 30
        saf.update(JointCommand(clk[0], {"r_shoulder_pitch": 3.0, "r_wrist_yaw": 0.0}, clk[0]), 0.0)
        cur = sent[-1]["r_shoulder_pitch"]
        vs.append((cur - prev) * 30)
        if saf.debug_state()["ramping"]:
            if at_ramp is None:
                at_ramp = prev  # sent pose when the ramp started
            after_ramp.append(cur)
        prev = cur
    saf.stop()
    # the ramp starts from where the robot was SENT (before: from the last
    # filtered command 3.0 the robot had not reached -> it kept moving away
    # from safe_pose after the ramp began)
    assert at_ramp is not None and at_ramp < 3.0 - 0.05
    assert max(after_ramp) <= at_ramp + 1e-9
    # the ramp toward safe_pose 0.0 reverses the motion: from the sent pose,
    # speeding up at <= a dt per cycle (no velocity step)
    assert max(abs(b) - abs(a) for a, b in zip(vs, vs[1:])) <= 30.0 / 30 + 1e-6
    assert sent[-1]["r_shoulder_pitch"] < pitch_sent  # went toward safe_pose


# ---------------------------------------------------------------------- F8
def test_f8_wrist_and_head_speed_up_is_limited() -> None:
    lim = {j: JointLimits(-3.0, 3.0, 8.0) for j in ("r_wrist_yaw", "head_pitch", "neck_yaw")}
    f = FilterAndLimiter(OneEuroParams(30.0, 0.0, 1.0),
                         JointLimiterConfig(limits=lim, velocity_violation_factor=50.0,
                                            max_acceleration=30.0))
    f({j: 0.0 for j in lim}, 0.0, 0.0)
    out = f({j: 1.0 for j in lim}, 1 / 30, 1 / 30).positions
    for j in lim:  # from rest: <= a dt^2 (was 8 rad/s x dt = 0.27 rad)
        assert out[j] <= 30.0 / 900 + 1e-9, j
    saf, clk, sent = _saf()
    saf.start()
    saf.update(JointCommand(0.0, {"r_shoulder_pitch": 0.0, "r_wrist_yaw": 0.0}, 0.0), 1.0)
    clk[0] = 1 / 30
    saf.update(JointCommand(clk[0], {"r_shoulder_pitch": 0.0, "r_wrist_yaw": 1.0}, clk[0]), 1.0)
    saf.stop()
    assert sent[-1]["r_wrist_yaw"] == pytest.approx(30.0 / 900, abs=1e-9)  # was 3 rad/s x dt


# ---------------------------------------------------------------------- F7
def test_f7_acceleration_limit_required_for_non_sim_publishers() -> None:
    cfg = T._cfg()
    assert cfg["filter"]["max_acceleration_rad_s2"] == 30.0
    cfg["filter"]["max_acceleration_rad_s2"] = None
    with pytest.raises(ValueError, match="max_acceleration_rad_s2 is required"):
        build_safety_config(cfg, default_loop_dt(cfg), True, "dynamixel")
    assert build_safety_config(cfg, default_loop_dt(cfg), False, "mock").max_output_acceleration_rad_s2 is None
    from core.config import load_config

    for name in ("default", "loose_visibility"):
        assert load_config(f"config/{name}.yaml")["filter"]["max_acceleration_rad_s2"] == 30.0


# --------------------------------------------------------------------- F11
def test_f11_reacquisition_recalibrates_before_any_command() -> None:
    logging.disable(logging.WARNING)
    try:
        cfg = T._cfg()
        frames = T._frames(cfg, T._reach_seq())
        clk, pub, saf, step = T._rig(cfg, None)
        stages = []
        for i, f in enumerate(frames):
            clk.t = f["t"]
            sk = f["skeleton"]
            sk.operator_reacquired = i == D.LEAD_IN + 20
            r = step.on_frame(sk, now=clk.t, gravity_up=None)
            stages.append(r.stage)
        saf.stop()
    finally:
        logging.disable(logging.NOTSET)
    k = D.LEAD_IN + 20
    assert stages[k - 1] == "cmd"
    n = step.target_calib_frames
    assert all(s == "calib" for s in stages[k:k + n - 1])  # no command until recalibrated
    assert stages[k + n] == "cmd" and step.calibration is not None
