"""SafetyLayer self-collision backstop (core/self_collision.gate_check, core/safety.py):
hw-safety review findings on the per-arm-minimum gate.

MAJOR: per-pair comparison against the last sent pose (scenarios A / B), blame on
every changed group that moves a worse pair, deep-regime monotonicity (ubp
r_shoulder_roll sweep). MINOR-1..6: model / robot / source refusal, hardware
tolerance cap and avoidance requirement, sub-step path check, pose feedback for
joints never sent, the --dxl-jog-scripted robot check, ramp-blocked E-stop and
hold-log rate limiting.
"""

from __future__ import annotations

import copy
import json
import logging
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import core.self_collision as SC
from core.config import load_config
from core.safety import SafetyConfig, SafetyLayer
from core.self_collision import (
    GATE_MAX_SUBSTEPS,
    CollisionModel,
    SelfCollisionGateConfig,
    check_model_source,
    gate_check,
)
from core.teleop_step import build_avoidance, build_safety_config
from core.types import JointCommand

ROOT = Path(__file__).resolve().parents[1]
CYCLE = 1.0 / 30.0
TOL = 0.005
UBP = ROOT / "models" / "collision" / "ubp.json"


def _ubp() -> CollisionModel:
    return CollisionModel.load(UBP)


# ---------------------------------------------------------------- synthetic model
# Torso capsule on the z axis (z in [-0.5, 0.2], r 0.1); per arm a shoulder
# (pitch about y, roll about x, yaw about z) at y = -/+0.3 and an elbow (about
# y), upper arm / forearm 0.3 m along -z (r 0.04), hand 0.05 m (r 0.03).
def _synthetic() -> dict[str, Any]:
    bodies: list[dict[str, Any]] = [{"name": "base", "parent": None, "pos": [0, 0, 0],
                                     "quat": [1, 0, 0, 0], "joint": None}]
    caps: list[dict[str, Any]] = [{"body": "base", "group": "torso", "a": [0, 0, -0.5],
                                   "b": [0, 0, 0.2], "radius": 0.1}]
    arms = {}
    for side, p, y in (("right", "r", -0.3), ("left", "l", 0.3)):
        chain = [(f"{p}_sp", f"{p}_shoulder_pitch", [0, 1, 0], [0, y, 0]),
                 (f"{p}_sr", f"{p}_shoulder_roll", [1, 0, 0], [0, 0, 0]),
                 (f"{p}_sy", f"{p}_shoulder_yaw", [0, 0, 1], [0, 0, 0]),
                 (f"{p}_el", f"{p}_elbow", [0, 1, 0], [0, 0, -0.3])]
        parent = "base"
        for body, joint, axis, pos in chain:
            bodies.append({"name": body, "parent": parent, "pos": pos, "quat": [1, 0, 0, 0],
                           "joint": {"name": joint, "axis": axis, "pos": [0, 0, 0], "qpos0": 0.0}})
            parent = body
        bodies.append({"name": f"{p}_wr", "parent": f"{p}_el", "pos": [0, 0, -0.3],
                       "quat": [1, 0, 0, 0], "joint": None})
        caps += [{"body": f"{p}_sy", "group": f"{p}_upper", "a": [0, 0, 0], "b": [0, 0, -0.3], "radius": 0.04},
                 {"body": f"{p}_el", "group": f"{p}_forearm", "a": [0, 0, 0], "b": [0, 0, -0.3], "radius": 0.04},
                 {"body": f"{p}_wr", "group": f"{p}_hand", "a": [0, 0, 0], "b": [0, 0, -0.05], "radius": 0.03}]
        arms[side] = {"joints": [c[1] for c in chain], "elbow_body": f"{p}_el", "wrist_body": f"{p}_wr"}
    return {"format": "itu-self-collision/1", "robot": "synthetic", "arms": arms,
            "bodies": bodies, "capsules": caps}


@pytest.fixture()
def synth_path(tmp_path: Path) -> Path:
    p = tmp_path / "synthetic.json"
    p.write_text(json.dumps(_synthetic()), encoding="utf-8")
    return p


class _Pub:
    def __init__(self, feedback: dict[str, float] | None = None) -> None:
        self.sent: list[dict[str, float]] = []
        self.feedback = feedback

    def start(self) -> None: ...
    def stop(self) -> None: ...

    def set_target(self, c: JointCommand) -> None:
        self.sent.append(dict(c.positions))

    def current_joint_state(self) -> dict[str, float]:
        return dict(self.feedback or {})


def _layer(path: Path, robot: str = "synthetic", pub: _Pub | None = None, check_first_pose: bool = True,
           **kw: Any) -> tuple[SafetyLayer, _Pub, list[float]]:
    t = [0.0]
    pub = _Pub() if pub is None else pub
    cfg = SafetyConfig(**{"watchdog_thread": False, "allow_without_deadman": True, "cycle_dt_s": CYCLE,
                          "max_output_velocity_rad_s": None,
                          "self_collision": SelfCollisionGateConfig(robot=robot, model_path=str(path),
                                                                    tolerance_m=TOL,
                                                                    check_first_pose=check_first_pose),
                          "safe_pose": {}, **kw})
    return SafetyLayer(pub, cfg, None, clock=lambda: t[0]), pub, t


def _send(s: SafetyLayer, t: list[float], pose: dict[str, float], conf: float = 1.0) -> bool:
    t[0] += CYCLE
    return s.update(JointCommand(t[0], dict(pose), t[0]), mean_confidence=conf)


def _pairs(m: CollisionModel, pose: dict[str, float]) -> np.ndarray:
    return m.pair_clearance(m.fk(pose))[0]


def _old_rule_worse(m: CollisionModel, prev: dict[str, float], cand: dict[str, float], g: str) -> bool:
    """The replaced per-group-minimum rule (for the scenarios' preconditions)."""
    c0, c1 = m.group_clearance(prev)[g], m.group_clearance({**prev, **cand})[g]
    return not c1 >= -TOL and not c1 >= c0


# ---------------------------------------------------------------- MAJOR: per pair
def test_scenario_a_same_arm_trades_one_pair_for_a_new_one_on_ubp() -> None:
    """A right-arm step lifts its deepest pair (r_upper-torso -15.0 -> -12.7 mm)
    but drives other pairs from clear to -10.6 mm (a forearm-torso pair among
    them): the per-arm minimum improved (old rule passed), a pair got newly
    colliding -> right held."""
    m = _ubp()
    prev = {"r_shoulder_pitch": -0.17, "r_shoulder_roll": -0.23, "r_shoulder_yaw": 1.15, "r_elbow": 0.96}
    cand = {"r_shoulder_pitch": -0.09, "r_shoulder_roll": -0.24, "r_shoulder_yaw": 1.06, "r_elbow": 0.84}
    c0, c1 = _pairs(m, prev), _pairs(m, cand)
    k = int(np.argmin(c0))
    assert -0.016 < c0[k] < -0.014 and -0.013 < c1[k] < -0.012  # deepest pair improves
    newly = np.flatnonzero((c1 < -0.01) & (c0 >= -TOL))
    assert len(newly) and any(m.pair_label[i] == "r_forearm-torso" for i in newly)
    assert not _old_rule_worse(m, prev, cand, "right")
    res = gate_check(m, prev, cand, TOL)
    assert res.held == ("right",) and res.pose == prev
    s, pub, t = _layer(UBP, robot="ubp", check_first_pose=False)  # starts inside on purpose
    _send(s, t, prev)
    assert not _send(s, t, cand)
    assert all(pub.sent[-1][j] == v for j, v in prev.items()) and s.collision_held() == ("right",)


def test_scenario_b_moving_arm_into_a_stationary_arm_is_blamed_on_the_mover_on_ubp() -> None:
    """The left arm, with a torso pair already at -19.4 mm, drives into the
    stationary right arm (an arm-vs-arm pair from clear to -8.4 mm). Old rule:
    the left minimum improved (-19.4 -> -10.0 mm) and the right arm, worse,
    was "held" without having moved -> the left move passed. Per pair: the
    arm-vs-arm pair is newly colliding; of the groups moving its capsules only
    the left changed -> left held, right keeps moving freely."""
    m = _ubp()
    right = {"r_shoulder_pitch": -1.45, "r_shoulder_roll": -0.35, "r_shoulder_yaw": 1.4, "r_elbow": 0.36}
    prev = {**right, "l_shoulder_pitch": -1.44, "l_shoulder_roll": -0.78, "l_shoulder_yaw": 1.14,
            "l_elbow": 1.65}
    cand = {**prev, "l_shoulder_pitch": -1.34, "l_shoulder_roll": -0.68, "l_shoulder_yaw": 1.31,
            "l_elbow": 1.58}
    lab = m.pair_label
    arm = np.array(["-l_" in x for x in lab])
    left_body = np.array([x.startswith("l_") and "-l_" not in x for x in lab])
    c0, c1 = _pairs(m, prev), _pairs(m, cand)
    assert -0.020 < c0[left_body].min() < -0.019 and c0[arm].min() >= -TOL
    assert -0.009 < c1[arm].min() < -0.008
    assert not _old_rule_worse(m, prev, cand, "left") and _old_rule_worse(m, prev, cand, "right")
    res = gate_check(m, prev, cand, TOL)
    assert res.held == ("left",) and res.pose == prev
    assert "-l_" in res.worst["left"][0]
    # through SafetyLayer; the right wrist moves meanwhile (it moves no capsule
    # of the worse pair): only the left is held
    s, pub, t = _layer(UBP, robot="ubp", check_first_pose=False)  # starts inside on purpose
    _send(s, t, {**prev, "r_wrist_pitch": 0.0})
    assert not _send(s, t, {**cand, "r_wrist_pitch": 0.2})
    assert s.collision_held() == ("left",)
    assert pub.sent[-1]["r_wrist_pitch"] == 0.2
    assert all(pub.sent[-1][j] == prev[j] for j in prev if j.startswith("l_"))


def test_fixed_point_holds_every_group_a_worse_pair_needs(synth_path: Path) -> None:
    """Both arms swing into each other in front of the torso: the arm-vs-arm
    pair is worse and both arms moved -> both held in one gate call, and the
    result has no pair worse than the last sent pose."""
    m = CollisionModel.load(synth_path)
    prev: dict[str, float] = {}
    cand = {"r_shoulder_pitch": -1.5, "l_shoulder_pitch": -1.5, "r_shoulder_roll": 0.9,
            "l_shoulder_roll": -0.9}
    res = gate_check(m, prev, cand, TOL)
    assert set(res.held) == {"right", "left"} and res.pose == {}
    again = gate_check(m, prev, res.pose, TOL)
    assert again.held == ()


# ---------------------------------------------------------------- MAJOR: deep regime
def _deep_sweep_configs() -> list[dict[str, float]]:
    return [{}, {"r_elbow": 1.2}, {"r_shoulder_pitch": -0.4, "r_elbow": 0.5}]


def test_reviewed_saturation_exists_on_ubp() -> None:
    """The review's data: the per-label minimum clearance saturates near
    -(r_hand + r_torso) and wanders as r_shoulder_roll goes deeper."""
    m = _ubp()
    hand = [m.labelled_clearance({"r_shoulder_roll": r})["r_hand-torso"] for r in (-0.20, -0.25, -0.30)]
    assert hand[0] < -0.06 and hand[1] > hand[0] + 0.01 and hand[2] < hand[1] - 0.01


@pytest.mark.parametrize("extra", _deep_sweep_configs())
def test_monotone_deeper_roll_is_blocked_on_ubp(extra: dict[str, float]) -> None:
    """From every penetrating start (below -tolerance) of an inward
    r_shoulder_roll sweep to the joint limit (-1.57), every command further
    along the sweep is held: the per-pair rule (deeper, or in the deep regime
    longer overlap / axis crossing; sub-poses on large steps) never reads a
    deeper pose as an improvement — also where the minimum clearance wanders."""
    m = _ubp()
    rolls = np.round(np.arange(0.0, -1.5701, -0.05), 2)
    poses = [{**extra, "r_shoulder_roll": float(r)} for r in rolls]
    starts = [i for i, p in enumerate(poses) if min(m.group_clearance(p).values()) < -TOL]
    assert len(starts) >= 5
    for a in starts:
        for b in range(a + 1, len(poses)):
            res = gate_check(m, poses[a], poses[b], TOL)
            assert res.held == ("right",), (extra, rolls[a], rolls[b])
            assert res.pose["r_shoulder_roll"] == poses[a]["r_shoulder_roll"]


def test_monotone_deeper_roll_is_held_by_the_safety_layer_on_ubp() -> None:
    """Step by step through SafetyLayer (first command not gated: nothing sent
    before, no feedback): the sent pose never moves deeper."""
    s, pub, t = _layer(UBP, robot="ubp", check_first_pose=False)  # starts inside on purpose
    _send(s, t, {"r_shoulder_roll": -0.20})
    for r in np.arange(-0.21, -1.0, -0.01):
        assert not _send(s, t, {"r_shoulder_roll": float(r)})
        assert pub.sent[-1]["r_shoulder_roll"] == -0.20 and s.collision_held() == ("right",)


def test_shallow_contact_can_always_back_out_on_ubp() -> None:
    """From a shallow penetration, reversing the step that led in is never
    held. Once the gate runs, a sent pose can only get below -tolerance where
    the start reference already was (newly below is held). A start reference
    below -tolerance refuses to arm (C1a, below) when one is checked: pose
    feedback, or without feedback the first pose that would be sent
    (check_first_pose, set by build_safety_config). Only then does tracking
    meet just the shallow regime, where backing out works; a gate built
    without either (check_first_pose=False, no feedback — the unit tests here
    that start deep) can start deep, where many back-out steps are held too."""
    m = _ubp()
    for extra in _deep_sweep_configs():
        rolls = np.round(np.arange(0.0, -1.5701, -0.01), 2)
        poses = [{**extra, "r_shoulder_roll": float(r)} for r in rolls]
        for a in range(1, len(poses)):
            if -0.02 <= min(m.group_clearance(poses[a]).values()) < -TOL:
                assert gate_check(m, poses[a], poses[a - 1], TOL).held == (), (extra, rolls[a])


# ---------------------------------------------------------------- MINOR-3: sub-steps
def _horizontal(roll: float) -> dict[str, float]:
    # shoulder pitch -pi/2: the arm points forward (+x); roll then swings it
    # in the horizontal plane through the torso axis (roll ~ +-pi/2).
    return {"r_shoulder_pitch": -math.pi / 2, "r_shoulder_roll": roll}


def test_a_step_through_the_body_is_caught_by_the_sub_poses(synth_path: Path) -> None:
    m = CollisionModel.load(synth_path)
    sign = 1.0 if m.group_clearance(_horizontal(math.pi / 2))["right"] < 0 else -1.0
    a, mid, b = _horizontal(0.0), _horizontal(sign * math.pi / 2), _horizontal(sign * math.pi)
    # both ends clear (an endpoint-only check passes), the middle deep inside
    assert m.group_clearance(a)["right"] > 0.1 and m.group_clearance(b)["right"] > 0.1
    assert m.group_clearance(mid)["right"] < -0.1
    res = gate_check(m, a, b, TOL)
    assert res.held == ("right",) and res.substeps == GATE_MAX_SUBSTEPS
    assert res.worst["right"][2] < -0.1  # the sub-pose penetration is the candidate's clearance
    # a small step needs no sub-poses
    small = gate_check(m, a, _horizontal(sign * 0.01), TOL)
    assert small.held == () and small.substeps == 1
    s, pub, t = _layer(synth_path)
    _send(s, t, a)
    assert not _send(s, t, b)
    assert pub.sent[-1]["r_shoulder_roll"] == 0.0 and s.collision_held() == ("right",)


# ---------------------------------------------------------------- MINOR-4: feedback
def test_never_sent_joints_take_the_pose_feedback(synth_path: Path) -> None:
    """Only r_shoulder_roll is commanded. The publisher reports the arm pitched
    forward and its roll (neither sent yet): the gate's last sent pose is the
    feedback, so the first command rolling deeper into the torso is held.
    Without feedback the first command is its own reference (passes)."""
    m = CollisionModel.load(synth_path)
    sign = 1.0 if m.group_clearance(_horizontal(math.pi / 2))["right"] < 0 else -1.0
    near = next(float(r) for r in np.arange(0.0, 1.6, 0.005)
                if m.group_clearance(_horizontal(sign * r))["right"] < -0.002)
    start, deeper = sign * near, sign * (near + 0.05)
    # the start reference is within tolerance (arms: C1a), the command is not
    assert -TOL < m.group_clearance(_horizontal(start))["right"] < 0.0
    assert m.group_clearance(_horizontal(deeper))["right"] < -TOL
    fb = {"r_shoulder_pitch": -math.pi / 2, "r_shoulder_roll": start}
    s, pub, t = _layer(synth_path, pub=_Pub(fb))
    s.start()  # reads the feedback (start reference, within tolerance: arms)
    _send(s, t, {"r_shoulder_roll": deeper})
    s.stop()
    assert s.status()["arm_refused"] is None and not s.estopped
    assert s.collision_held() == ("right",)
    assert all("r_shoulder_roll" not in p for p in pub.sent)  # never sent, held: not sent
    s2, pub2, t2 = _layer(synth_path, check_first_pose=False)  # no feedback, no first-pose check: passes
    _send(s2, t2, {"r_shoulder_roll": deeper})
    assert pub2.sent[-1]["r_shoulder_roll"] == deeper and s2.collision_held() == ()


# ---------------------------------------------------------------- MINOR-1 / -2
def test_model_of_another_robot_is_refused(tmp_path: Path) -> None:
    sim = ROOT / "models" / "collision" / "upperbody_sim.json"
    with pytest.raises(ValueError, match="is for robot 'upperbody_sim'"):
        _layer(sim, robot="ubp")
    cfg = load_config(ROOT / "config" / "ubp.yaml")
    bad = copy.deepcopy(cfg)
    bad["self_collision"]["models"]["ubp"] = "models/collision/upperbody_sim.json"
    sc = build_safety_config(bad, CYCLE, True, "dynamixel")
    with pytest.raises(ValueError, match="is for robot 'upperbody_sim'"):
        SafetyLayer(_Pub(), sc)
    with pytest.raises(ValueError, match="collision model of robot 'upperbody_sim'"):
        build_avoidance(bad, "ubp")


def test_stale_model_source_is_refused_on_hardware(tmp_path: Path) -> None:
    check_model_source(_ubp())  # the shipped model matches models/ubp.xml
    data = json.loads(UBP.read_text(encoding="utf-8"))
    data["source"]["sha256_lf"] = "0" * 64
    p = tmp_path / "ubp.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="another revision"):
        check_model_source(CollisionModel.load(p))
    cfg = load_config(ROOT / "config" / "ubp.yaml")
    hw = build_safety_config(cfg, CYCLE, True, "dynamixel")
    assert hw.self_collision is not None and hw.self_collision.verify_source
    SafetyLayer(_Pub(), hw)  # shipped model: starts
    with pytest.raises(ValueError, match="another revision"):
        SafetyLayer(_Pub(), replace(hw, self_collision=replace(hw.self_collision, model_path=str(p))))
    mock = build_safety_config(cfg, CYCLE, False, "mock", mode="analytic")
    assert mock.self_collision is not None and not mock.self_collision.verify_source
    SafetyLayer(_Pub(), replace(mock, watchdog_thread=False,
                                     self_collision=replace(mock.self_collision, model_path=str(p))))


@pytest.mark.parametrize("kind", ["dynamixel", "udp"])
def test_hardware_caps_the_tolerance_and_requires_avoidance(kind: str) -> None:
    cfg = load_config(ROOT / "config" / "ubp.yaml")
    ok = copy.deepcopy(cfg)
    ok["self_collision"]["gate"]["tolerance_m"] = 0.02
    assert build_safety_config(ok, CYCLE, True, kind).self_collision.tolerance_m == 0.02
    wide = copy.deepcopy(cfg)
    wide["self_collision"]["gate"]["tolerance_m"] = 0.021
    # F3: the message names the key, the value, the allowed range and the kind.
    with pytest.raises(
        ValueError,
        match=rf"self_collision\.gate\.tolerance_m 0\.021 is outside the allowed range "
        rf"<= 0\.02 m for publisher '{kind}' \(not a sim\)",
    ):
        build_safety_config(wide, CYCLE, True, kind)
    assert build_safety_config(wide, CYCLE, False, "mock", mode="analytic").self_collision.tolerance_m == 0.021
    off = copy.deepcopy(cfg)
    off["self_collision"]["avoidance"]["enabled"] = False
    with pytest.raises(ValueError, match="avoidance.enabled must be true"):
        build_safety_config(off, CYCLE, True, kind)
    del off["self_collision"]["avoidance"]
    with pytest.raises(ValueError, match="avoidance.enabled must be true"):
        build_safety_config(off, CYCLE, True, kind)
    assert build_safety_config(off, CYCLE, False, "mock", mode="analytic").self_collision is not None


@pytest.mark.parametrize("kind", ["dynamixel", "udp"])
def test_hardware_caps_avoidance_max_iters(kind: str) -> None:
    # Hardware: max_iters in [1, SC.MAX_HW_AVOID_ITERS = 20] (bounded per-frame
    # cost; never 0, which would turn the avoidance off).
    cfg = load_config(ROOT / "config" / "ubp.yaml")
    assert SC.MAX_HW_AVOID_ITERS == 20
    cap = copy.deepcopy(cfg)
    cap["self_collision"]["avoidance"]["max_iters"] = 20
    assert build_safety_config(cap, CYCLE, True, kind).self_collision is not None
    many = copy.deepcopy(cfg)
    many["self_collision"]["avoidance"]["max_iters"] = 21
    with pytest.raises(
        ValueError,
        match=rf"self_collision\.avoidance\.max_iters 21 is outside the allowed range "
        rf"\[1, 20\] for publisher '{kind}' \(not a sim\)",
    ):
        build_safety_config(many, CYCLE, True, kind)
    # F2: max_iters < 1 would silently turn the avoidance off (fail-open): refused.
    one = copy.deepcopy(cfg)
    one["self_collision"]["avoidance"]["max_iters"] = 1
    assert build_safety_config(one, CYCLE, True, kind).self_collision is not None
    for bad in (0, -1):
        none = copy.deepcopy(cfg)
        none["self_collision"]["avoidance"]["max_iters"] = bad
        with pytest.raises(
            ValueError,
            match=rf"self_collision\.avoidance\.max_iters {bad} is outside the allowed range "
            rf"\[1, 20\] for publisher '{kind}' \(not a sim\)",
        ):
            build_safety_config(none, CYCLE, True, kind)
    # Sims: allowed (and the avoidance builds with it).
    assert build_safety_config(many, CYCLE, False, "mock", mode="analytic").self_collision is not None
    assert build_avoidance(many, "ubp")[1].max_iters == 21
    assert build_safety_config(none, CYCLE, False, "mock", mode="analytic").self_collision is not None
    missing = copy.deepcopy(cfg)
    del missing["self_collision"]["avoidance"]["max_iters"]
    with pytest.raises(KeyError):
        build_safety_config(missing, CYCLE, True, kind)


# ---------------------------------------------------------------- MINOR-5: jog path
def test_scripted_jog_refuses_a_mismatched_robot_before_the_publisher(
    monkeypatch: pytest.MonkeyPatch, fake_key_state_platform: None,
) -> None:
    import app.main as app_main

    cfg = load_config(ROOT / "config" / "ubp.yaml")
    other = copy.deepcopy(cfg)
    other["retarget"]["robot"]["kinematics"] = "upperbody_sim"

    class Reached(Exception):
        pass

    def no_publisher(*_a: Any, **_k: Any) -> Any:
        raise Reached

    monkeypatch.setattr(app_main, "_build_publisher", no_publisher)
    monkeypatch.setattr(app_main, "_load_config", lambda _p: other)
    with pytest.raises(ValueError, match="does not match the 'dynamixel' publisher's robot 'ubp'"):
        app_main.run(Path("ubp.yaml"), "mock", "dynamixel", require_deadman=True,
                     dxl_jog="r_elbow", dxl_jog_scripted=True)
    monkeypatch.setattr(app_main, "_load_config", lambda _p: cfg)
    with pytest.raises(Reached):  # matching robot: the check passes, the publisher is built
        app_main.run(Path("ubp.yaml"), "mock", "dynamixel", require_deadman=True,
                     dxl_jog="r_elbow", dxl_jog_scripted=True)


# ---------------------------------------------------------------- MINOR-6
def test_a_ramp_the_gate_keeps_blocking_latches_the_estop(
    synth_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    """safe_pose on the far side of the torso: the D8 ramp's straight joint
    path goes deeper, the gate holds it; after ramp_blocked_estop_s of no
    progress the E-stop latches (also when no source-loss timer runs: here
    frames keep arriving with low confidence)."""
    caplog.set_level(logging.WARNING)
    m = CollisionModel.load(synth_path)
    sign = 1.0 if m.group_clearance(_horizontal(math.pi / 2))["right"] < 0 else -1.0
    near = next(float(r) for r in np.arange(0.0, 1.6, 0.005)
                if m.group_clearance(_horizontal(sign * r))["right"] < -0.008)
    start = _horizontal(sign * near)
    safe = {**_horizontal(sign * math.pi), "l_shoulder_pitch": 0.0, "l_shoulder_roll": 0.0}
    s, pub, t = _layer(synth_path, check_first_pose=False, safe_pose=safe, loss_grace_period_s=0.0, ramp_to_safe_s=0.5,
                       ramp_blocked_estop_s=0.4)
    _send(s, t, start)
    c0 = m.group_clearance(pub.sent[-1])["right"]
    blocked_at = None
    for k in range(30):
        _send(s, t, start, conf=0.0)
        if s.collision_held() and blocked_at is None:
            blocked_at = t[0]
        if s.estopped:
            break
        assert all(m.group_clearance(p)["right"] >= c0 - 1e-12 for p in pub.sent)
    assert blocked_at is not None and s.estopped
    assert t[0] - blocked_at >= 0.4 - 1e-9 and t[0] - blocked_at < 0.4 + 2 * CYCLE
    assert any("D8 ramp blocked by the self-collision backstop (right)" in r.getMessage()
               for r in caplog.records)
    n = len(pub.sent)
    _send(s, t, start, conf=0.0)
    assert pub.sent[n:] == [pub.sent[n - 1]]  # E-stopped: the held pose, ungated


def test_a_ramp_out_of_contact_is_not_estopped(synth_path: Path) -> None:
    s, pub, t = _layer(synth_path, check_first_pose=False, safe_pose={"r_shoulder_roll": 0.0}, loss_grace_period_s=0.0,
                       ramp_to_safe_s=0.3, ramp_blocked_estop_s=0.1)
    _send(s, t, {"r_shoulder_roll": 0.36})
    for _ in range(40):
        _send(s, t, {"r_shoulder_roll": 0.36}, conf=0.0)
    assert not s.estopped and pub.sent[-1]["r_shoulder_roll"] == pytest.approx(0.0)


def test_ramp_blocked_estop_s_is_validated_and_follows_source_estop_s() -> None:
    with pytest.raises(ValueError, match="ramp_blocked_estop_s"):
        SafetyLayer(_Pub(), SafetyConfig(watchdog_thread=False, ramp_blocked_estop_s=0.0))
    cfg = load_config(ROOT / "config" / "ubp.yaml")
    cfg["safety"]["source_estop_s"] = 2.5
    assert build_safety_config(cfg, CYCLE, False, "mock").ramp_blocked_estop_s == 2.5


def test_flapping_holds_are_rate_limited_in_the_log(
    synth_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING)
    s, pub, t = _layer(synth_path, check_first_pose=False)  # starts inside on purpose
    _send(s, t, {"r_shoulder_roll": 0.33})
    for _ in range(30):  # 2 s: held, then a move out, then held again ...
        assert not _send(s, t, {"r_shoulder_roll": 0.45})
        assert _send(s, t, {"r_shoulder_roll": float(pub.sent[-1]["r_shoulder_roll"]) - 0.001})
    holds = [r.getMessage() for r in caplog.records if "holding right" in r.getMessage()]
    releases = [r.getMessage() for r in caplog.records if "right released" in r.getMessage()]
    assert 2 <= len(holds) <= 3 and len(releases) == len(holds)
    assert "more hold episode(s) since the last report" in holds[1]


# ---------------------------------------------------------------- round 2: C1
class _Hotkey:
    """Level backend: deadman held unless released."""

    def __init__(self) -> None:
        self.deadman = True

    def is_pressed(self, key: str) -> bool:
        return self.deadman and key == "space"

    def start(self) -> None: ...
    def stop(self) -> None: ...


@pytest.mark.parametrize("fb", [
    {"r_shoulder_roll": -0.20},  # reviewer's probe: -63 mm (r_hand-torso)
    {"r_shoulder_pitch": -0.4, "r_elbow": 0.5, "r_shoulder_roll": -0.5},  # -37 mm
])
def test_c1a_penetrating_start_reference_refuses_to_arm(
    fb: dict[str, float], caplog: pytest.LogCaptureFixture,
) -> None:
    """Pose feedback at start (servo zero offset / calibration error) inside
    the collision model: every small step out would be held forever (deep
    regime), so the layer refuses to arm — E-stop with the reason at start(),
    every reset refused, nothing sent, the reason in status()."""
    caplog.set_level(logging.WARNING)
    m = _ubp()
    assert min(m.labelled_clearance(fb).values()) < -0.03
    s, pub, t = _layer(UBP, robot="ubp", pub=_Pub(fb))
    s.start()
    try:
        assert s.estopped
        st = s.status()
        assert st["arm_refused"] and "refusing to arm" in st["arm_refused"]
        assert st["estop_reason"] == st["arm_refused"]
        assert any(r.levelname == "ERROR" and "start reference" in r.getMessage() for r in caplog.records)
        assert not s.reset_estop() and s.estopped
        _send(s, t, {"r_shoulder_roll": 0.0})
        assert pub.sent == []
    finally:
        s.stop()


def test_c1a_start_reference_read_later_still_refuses_before_any_send() -> None:
    """No feedback at start(); the slew stage's first read (inside update())
    sees the penetrating pose: that cycle sends nothing and the E-stop latches."""
    fb = {"r_shoulder_roll": -0.20}
    pub = _Pub(None)
    # slew on: a never-sent joint's slew reference is read from the feedback
    s, pub, t = _layer(UBP, robot="ubp", pub=pub, max_output_velocity_rad_s=3.0)
    s.start()
    try:
        assert not s.estopped
        pub.feedback = fb
        assert not _send(s, t, {"r_shoulder_roll": -0.19})
        assert pub.sent == [] and s.estopped and s.status()["arm_refused"]
    finally:
        s.stop()


def test_c1a_shallow_or_clear_start_reference_arms(caplog: pytest.LogCaptureFixture) -> None:
    m = _ubp()
    for fb in ({"r_shoulder_roll": 0.0}, {"r_shoulder_roll": -0.08}):
        assert min(m.labelled_clearance(fb).values()) >= -TOL
        s, pub, t = _layer(UBP, robot="ubp", pub=_Pub(fb))
        s.start()
        try:
            assert not s.estopped and s.status()["arm_refused"] is None
            assert _send(s, t, {"r_shoulder_roll": 0.0})
            assert pub.sent[-1]["r_shoulder_roll"] == 0.0
        finally:
            s.stop()


def test_c1b_a_persistent_tracked_hold_latches_the_operator_hold(
    synth_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    """The operator keeps pushing the right arm deeper: the backstop holds it
    on every tracked send; after ramp_blocked_estop_s the operator HOLD
    latches with the reason (visible in status()); a deadman release + press
    clears it, tracking resumes."""
    caplog.set_level(logging.WARNING)
    hk = _Hotkey()
    t = [0.0]
    pub = _Pub()
    cfg = SafetyConfig(watchdog_thread=False, cycle_dt_s=CYCLE, max_output_velocity_rad_s=None,
                       self_collision=SelfCollisionGateConfig(robot="synthetic", model_path=str(synth_path),
                                                              tolerance_m=TOL, check_first_pose=False),
                       ramp_blocked_estop_s=0.3)
    s = SafetyLayer(pub, cfg, hk, clock=lambda: t[0])
    _send(s, t, {"r_shoulder_roll": 0.33})
    latched_at = None
    for _ in range(20):
        _send(s, t, {"r_shoulder_roll": 0.38})
        assert pub.sent[-1]["r_shoulder_roll"] == 0.33
        if s.hold_latched() is not None:
            latched_at = t[0]
            break
    assert latched_at is not None and 0.3 - 1e-9 <= latched_at - 2 * CYCLE <= 0.3 + CYCLE
    reason = s.status()["hold_latched"]
    assert reason.startswith("self-collision backstop held right for")
    assert not s.estopped
    assert any("on the tracked path: operator HOLD" in r.getMessage() for r in caplog.records)
    n = len(pub.sent)
    _send(s, t, {"r_shoulder_roll": 0.20})  # HOLD: not tracked
    assert pub.sent[n:] == [pub.sent[n - 1]]
    hk.deadman = False
    _send(s, t, {"r_shoulder_roll": 0.20})
    hk.deadman = True
    assert _send(s, t, {"r_shoulder_roll": 0.20})  # release -> press clears it
    assert pub.sent[-1]["r_shoulder_roll"] == 0.20 and s.hold_latched() is None


def test_c1b_a_hold_that_releases_in_time_does_not_latch(synth_path: Path) -> None:
    hk = _Hotkey()
    t = [0.0]
    cfg = SafetyConfig(watchdog_thread=False, cycle_dt_s=CYCLE, max_output_velocity_rad_s=None,
                       self_collision=SelfCollisionGateConfig(robot="synthetic", model_path=str(synth_path),
                                                              tolerance_m=TOL, check_first_pose=False),
                       ramp_blocked_estop_s=0.3)
    s = SafetyLayer(_Pub(), cfg, hk, clock=lambda: t[0])
    _send(s, t, {"r_shoulder_roll": 0.33})
    for _ in range(4):
        for _ in range(6):  # 0.2 s held
            _send(s, t, {"r_shoulder_roll": 0.38})
        _send(s, t, {"r_shoulder_roll": 0.33})  # one tracked send without a hold
    assert s.hold_latched() is None


def test_c1c_status_line_shows_what_the_safety_layer_blocks(synth_path: Path) -> None:
    from app.main import _safety_status

    s, pub, t = _layer(synth_path, check_first_pose=False)  # starts inside on purpose
    _send(s, t, {"r_shoulder_roll": 0.33})
    assert _safety_status(s) == ""
    _send(s, t, {"r_shoulder_roll": 0.38})
    assert _safety_status(s) == " | self-collision held: right"
    s.trigger_estop("test reason")
    assert _safety_status(s) == " | E-STOP: test reason | self-collision held: right"
    st = s.status()
    assert st["estopped"] and st["estop_reason"] == "test reason" and st["collision_held"] == ("right",)


def test_c1c_status_line_with_hold_and_refusal() -> None:
    from app.main import _safety_status

    class _S:
        def __init__(self, st: dict[str, Any]) -> None:
            self.st = st

        def status(self) -> dict[str, Any]:
            return self.st

    assert _safety_status(_S({"estopped": True, "estop_reason": "x", "arm_refused": "bad start",
                              "hold_latched": None, "collision_held": ()})) == " | ARM REFUSED: bad start"
    assert _safety_status(_S({"estopped": False, "hold_latched": "source lost",
                              "collision_held": ("left", "right")})) == \
        " | HOLD: source lost | self-collision held: left,right"
    assert _safety_status(object()) == ""


# ---------------------------------------------------------------- round 3: first pose
def _mock_layer(first_check: bool = True) -> tuple[SafetyLayer, _Pub, list[float]]:
    """build_safety_config's mock / Mode A backstop (ubp), no pose feedback."""
    cfg = load_config(ROOT / "config" / "ubp.yaml")
    sc = build_safety_config(cfg, CYCLE, False, "mock", mode="analytic")
    assert sc.self_collision is not None and sc.self_collision.check_first_pose
    sc = replace(sc, watchdog_thread=False, max_output_velocity_rad_s=None,
                 self_collision=replace(sc.self_collision, check_first_pose=first_check))
    t = [0.0]
    pub = _Pub(None)
    return SafetyLayer(pub, sc, None, clock=lambda: t[0]), pub, t


def test_round3_no_feedback_first_pose_is_the_start_reference(caplog: pytest.LogCaptureFixture) -> None:
    """No feedback (mock): the first pose that would be sent penetrating the
    model refuses to arm like a penetrating feedback pose — nothing sent,
    E-stop with the reason, every reset refused."""
    caplog.set_level(logging.WARNING)
    s, pub, t = _mock_layer()
    s.start()
    try:
        assert not s.estopped  # nothing to check before the first pose
        assert not _send(s, t, {"r_shoulder_roll": -0.20})
        assert pub.sent == [] and s.estopped
        assert "refusing to arm" in s.status()["arm_refused"]
        assert any(r.levelname == "ERROR" and "start reference" in r.getMessage() for r in caplog.records)
        assert not s.reset_estop()
        _send(s, t, {"r_shoulder_roll": 0.0})
        assert pub.sent == []
    finally:
        s.stop()


def test_round3_clear_first_pose_arms_and_later_poses_are_not_start_checked() -> None:
    s, pub, t = _mock_layer()
    s.start()
    try:
        assert _send(s, t, {"r_shoulder_roll": 0.0})
        assert pub.sent[-1]["r_shoulder_roll"] == 0.0
        # later poses are gated against the sent pose, not start-checked
        assert not _send(s, t, {"r_shoulder_roll": -0.20})
        assert s.collision_held() == ("right",) and not s.estopped
        assert s.status()["arm_refused"] is None
    finally:
        s.stop()


def test_round3_first_pose_check_off_keeps_the_unit_test_behaviour() -> None:
    s, pub, t = _mock_layer(first_check=False)
    s.start()
    try:
        assert _send(s, t, {"r_shoulder_roll": -0.20})  # starts deep on purpose
        assert pub.sent[-1]["r_shoulder_roll"] == -0.20 and not s.estopped
    finally:
        s.stop()


# ---------------------------------------------------------------- speedup equivalence
def _reference_pairs_worse(c0: Any, v0: Any, l0: Any, c: Any, v: Any, ln: Any, r: Any,
                           tolerance_m: float) -> Any:
    """_pairs_worse before it was restricted to the pairs below -tolerance_m (verbatim)."""
    below = c < -tolerance_m
    newly = ~(c0 < -tolerance_m)
    deeper = c < c0 - SC._GATE_EPS_C
    deep = (c0 < -SC.DEEP_FRACTION * r) | (c < -SC.DEEP_FRACTION * r)
    longer = ln > l0 + SC._GATE_EPS_L
    n0, n1 = np.linalg.norm(v0, axis=1), np.linalg.norm(v, axis=1)
    crossed = (n0 > 1e-6) & (n1 > 1e-6) & (np.einsum("ij,ij->i", v0, v) < 0.0)
    return below & (newly | deeper | (deep & (longer | crossed)))


def _reference_gate_check(model: CollisionModel, prev: dict[str, float], cand: dict[str, float],
                          tolerance_m: float) -> Any:
    """gate_check before the narrowed exact phase (verbatim, every pair inside
    BROAD_PHASE_M solved exactly): the reference the faster one must equal."""
    every = np.arange(len(model.pair_i))
    q0 = {j: model.qpos0(j) for j in model.joints}
    cur = dict(cand)
    fp = model.fk(prev)
    c0, v0, l0 = model.pair_state(fp, every)
    A0, B0 = model.capsules_world(fp)
    held: list[str] = []
    worst: dict[str, tuple[str, float, float]] = {}
    n = 0
    for _ in range(len(SC.GROUPS) + 1):
        moved = [j for j in model.joints if float(cur.get(j, q0[j])) != float(prev.get(j, q0[j]))]
        moves = {g: np.any([model.joint_pairs[j] for j in moved if j in model.group_joints[g]], axis=0)
                 for g in model.group_pairs
                 if g not in held and any(j in moved for j in model.group_joints[g])}
        if not moves:
            break
        sel = np.flatnonzero(np.any(list(moves.values()), axis=0))
        fc = model.fk(cur)
        A1, B1 = model.capsules_world(fc)
        disp = float(max(np.max(np.linalg.norm(A1 - A0, axis=1)), np.max(np.linalg.norm(B1 - B0, axis=1))))
        n = min(GATE_MAX_SUBSTEPS, max(1, math.ceil(disp / model.gate_step_m)))
        worse = np.zeros(len(sel), dtype=bool)
        cmin = np.full(len(sel), math.inf)
        for u in range(1, n + 1):
            if u == n:
                f = fc
            else:
                a = u / n
                f = model.fk({**cur, **{j: float(prev.get(j, q0[j])) + a * (float(cur.get(j, q0[j]))
                                                                          - float(prev.get(j, q0[j])))
                                        for j in moved}})
            c, v, ln = model.pair_state(f, sel)
            worse |= _reference_pairs_worse(c0[sel], v0[sel], l0[sel], c, v, ln, model.pair_r[sel], tolerance_m)
            cmin = np.minimum(cmin, c)
        if not worse.any():
            break
        for g, mask in moves.items():
            hit = worse & mask[sel]
            if not hit.any():
                continue
            k = int(np.flatnonzero(hit)[np.argmin(cmin[hit])])
            worst[g] = (model.pair_label[int(sel[k])], float(c0[sel[k]]), float(cmin[k]))
            for j in model.group_joints[g]:
                if j in prev:
                    cur[j] = prev[j]
                else:
                    cur.pop(j, None)
            held.append(g)
    return SC.GateResult(tuple(held), cur, worst, n)


@pytest.mark.parametrize("robot", ["ubp", "g1_upperbody", "apollo_upperbody", "booster_t1_upperbody"])
def test_gate_check_equals_the_reference_on_random_steps(robot: str) -> None:
    """Randomised steps from clear, touching and penetrating poses, small and
    large, one or both arms (and the head on ubp): gate_check's result
    (held groups, pose, worst pairs and their clearances, sub-steps) is
    bitwise the reference's."""
    m = CollisionModel.load(ROOT / "models" / "collision" / f"{robot}.json")
    rng = np.random.default_rng(29)
    n_held = 0
    # booster_t1_upperbody: its arms rarely reach the body from these random steps (1 hold in
    # the first 25), so it gets more steps for the same hold count.
    for t in range({"ubp": 60, "booster_t1_upperbody": 150}.get(robot, 25)):
        prev = {j: float(rng.uniform(-1.4, 1.4)) for j in m.joints}
        scale = (0.02, 0.15, 0.6)[t % 3]
        moving = [j for j in m.joints if t % 4 == 0 or SC.joint_group(j) == ("right", "left")[t % 2]]
        cand = {**prev, **{j: prev[j] + float(rng.normal(0.0, scale)) for j in moving}}
        for tol in (TOL, 0.0):
            a, b = gate_check(m, prev, cand, tol), _reference_gate_check(m, prev, cand, tol)
            assert (a.held, a.pose, a.worst, a.substeps) == (b.held, b.pose, b.worst, b.substeps), (t, tol)
            n_held += bool(a.held)
    assert n_held >= 5  # the comparison covers holds, not only free motion


# Not booster_t1_upperbody: it has no same-arm pairs (only adjacent same-arm bodies are modelled).
@pytest.mark.parametrize("robot", ["ubp", "upperbody_sim", "g1_upperbody", "apollo_upperbody"])
def test_same_arm_pairs_leave_the_existing_pairs_bitwise_unchanged(robot: str) -> None:
    """The same-arm pairs (each arm's self_pairs) come after every other pair:
    without them the model is the previous one, pair for pair, and the gate
    state of those pairs is bitwise the same (both broad phases). The gate can
    only hold more with them; where it holds the same groups its whole result
    pose is the same, and so is the logged worst pair unless a (deeper)
    same-arm pair is now the worst."""
    data = json.loads((ROOT / "models" / "collision" / f"{robot}.json").read_text(encoding="utf-8"))
    stripped = copy.deepcopy(data)
    for arm in stripped["arms"].values():
        arm.pop("self_pairs", None)
    new, old = CollisionModel(data), CollisionModel(stripped)
    n0 = len(old.pair_i)
    assert new.n_cross_pairs == n0 < len(new.pair_i) and new.gate_step_m == old.gate_step_m
    assert np.array_equal(new.pair_i[:n0], old.pair_i) and np.array_equal(new.pair_j[:n0], old.pair_j)
    assert new.pair_label[:n0] == old.pair_label
    rng = np.random.default_rng(41)
    same = 0
    for t in range(12 if robot in ("g1_upperbody", "apollo_upperbody") else 40):
        prev = {j: float(rng.uniform(-1.4, 1.4)) for j in new.joints}
        if t % 2:
            prev[("r", "l")[t % 4 // 2] + "_elbow"] = 2.5  # folded: same-arm pairs in play
        f = new.fk(prev)
        for near_m in (SC.BROAD_PHASE_M, 0.0):
            a, b = new.pair_state(f, np.arange(len(new.pair_i)), near_m), old.pair_state(f, np.arange(n0), near_m)
            assert all(np.array_equal(x[:n0], y) for x, y in zip(a, b))
        cand = {**prev, **{j: prev[j] + float(rng.normal(0.0, 0.3)) for j in new.joints}}
        gn, go = gate_check(new, prev, cand, TOL), gate_check(old, prev, cand, TOL)
        assert set(go.held) <= set(gn.held)
        if gn.held == go.held:
            same += 1
            assert (gn.pose, gn.substeps) == (go.pose, go.substeps)
            for g, w in gn.worst.items():
                a, b = w[0].split("-")
                assert w == go.worst[g] or a[:2] == b[:2], (g, w, go.worst[g])  # else a same-arm pair
    assert same >= 5
