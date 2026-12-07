"""TeleopStep Mode N (mode="numik"): numerical IK -> nan_hold -> filter -> safety.

Pins the explicit IK warm-start coupling (seed = last FILTERED command, the
app/sim_teleop.py qpos write-back), nan_hold before the solver, IK failure
handling (degenerate -> arm skipped / retarget_err; non-convergence -> best
effort, finite) and the Mode N reference determinism.
"""

from __future__ import annotations

import copy
import json
import logging
import math
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("mujoco")

from core.config import load_config  # noqa: E402
from core.robot_model import RobotModel  # noqa: E402
from core.teleop_step import TeleopStep  # noqa: E402
from core.types import JointCommand, SkeletonFrame  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
E2E = REPO_ROOT / "cpp" / "tools" / "e2e"
if str(E2E) not in sys.path:
    sys.path.insert(0, str(E2E))

import replay_io  # noqa: E402
import run_reference  # noqa: E402

UBP = REPO_ROOT / "config" / "ubp.yaml"
DT = 1.0 / 30.0


@pytest.fixture(autouse=True)
def _quiet_logs(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.ERROR)


class SpySafety:
    def __init__(self) -> None:
        self.calls: list[tuple[Any, ...]] = []
        self.holds: list[str] = []

    def note_alive(self) -> None:
        self.calls.append(("note_alive",))

    def update(self, command: JointCommand, mean_confidence: float = 1.0,
               deadman: bool | None = None) -> None:
        self.calls.append(("update", dict(command.positions)))

    def trigger_estop(self, reason: str = "manual") -> None:
        self.calls.append(("trigger_estop", reason))

    def debug_state(self) -> dict[str, Any]:  # TeleopStep's interruption check
        return {"estopped": False, "ramping": False, "loss_started_at": None, "armed": True}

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

    def latch_hold(self, reason: str) -> None:
        self.holds.append(reason)  # recorded apart from the call sequence


def _canon(n: str) -> str:
    return n[:-6] if n.endswith("_joint") else n


class RecordingModel:
    """Real RobotModel; records the arm-joint qpos at every solve_arm entry."""

    def __init__(self, rm: RobotModel) -> None:
        self.rm = rm
        self.arms, self.model, self.data = rm.arms, rm.model, rm.data
        self.qpos_at_solve: list[dict[str, float]] = []

    def arm_qpos(self) -> dict[str, float]:
        return {
            _canon(n): float(self.data.qpos[a])
            for arm in self.arms.values()
            for n, a in zip(arm.ik.joint_names, arm.ik.qadr)
        }

    def solve_arm(self, side: str, sh: Any, el: Any, wr: Any) -> dict[str, float] | None:
        self.qpos_at_solve.append(self.arm_qpos())
        return self.rm.solve_arm(side, sh, el, wr)


class FakeModel:
    """Minimal robot model double: fixed per-call answers, qpos ignored."""

    def __init__(self, answer: Any) -> None:
        rm = RobotModel(dict(load_config(UBP)["robot"]))
        self.arms, self.model, self.data = rm.arms, rm.model, rm.data
        self._answer = answer
        self.calls = 0

    def solve_arm(self, side: str, sh: Any, el: Any, wr: Any) -> dict[str, float] | None:
        self.calls += 1
        return self._answer(side) if callable(self._answer) else self._answer


@pytest.fixture(scope="module")
def cfg() -> dict[str, Any]:
    return load_config(UBP)


@pytest.fixture(scope="module")
def frames() -> list[SkeletonFrame]:
    data = replay_io.load_replay(REPO_ROOT / "tests" / "fixtures" / "arm_circle.jsonl")
    return [it.frame for it in data.items if it.kind == "frame" and it.frame is not None]


def _gravity(cfg: dict[str, Any]) -> np.ndarray | None:
    g = cfg.get("tracker", {}).get("realsense", {}).get("gravity_up")
    return np.asarray(g, dtype=np.float64) if g else None


def _with_kp(f: SkeletonFrame, name: str, value: Any) -> SkeletonFrame:
    kp = {k: np.array(v, dtype=np.float64) for k, v in f.keypoints.items()}
    kp[name] = np.asarray(value, dtype=np.float64)
    return SkeletonFrame(timestamp=f.timestamp, keypoints=kp, confidence=dict(f.confidence))


def test_mode_validation_and_default_is_analytic(cfg: dict[str, Any]) -> None:
    assert TeleopStep(cfg, SpySafety(), publisher_kind="mock").mode == "analytic"  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        TeleopStep(cfg, SpySafety(), mode="nope", publisher_kind="mock")  # type: ignore[arg-type]
    c = copy.deepcopy(cfg)
    del c["robot"]
    with pytest.raises(KeyError):
        TeleopStep(c, SpySafety(), mode="numik", publisher_kind="mock")  # type: ignore[arg-type]


def test_warm_start_seed_is_last_filtered_command(
    cfg: dict[str, Any], frames: list[SkeletonFrame]
) -> None:
    rec = RecordingModel(RobotModel(dict(cfg["robot"])))
    qpos0 = {
        _canon(n): float(rec.model.qpos0[a])
        for arm in rec.arms.values()
        for n, a in zip(arm.ik.joint_names, arm.ik.qadr)
    }
    spy = SpySafety()
    step = TeleopStep(cfg, spy, cycle_dt=DT, mode="numik", robot_model=rec, publisher_kind="mock")  # type: ignore[arg-type]
    g = _gravity(cfg)
    last: dict[str, float] | None = None
    raw_ne_filtered = False
    for k, f in enumerate(frames[:40]):
        n_before = len(rec.qpos_at_solve)
        res = step.on_frame(f, now=k * DT, gravity_up=g)
        assert res.stage == "cmd" and res.filtered is not None and res.raw_targets is not None
        # first solve of this frame started from the seed (qpos0 before any cmd)
        seen = rec.qpos_at_solve[n_before]
        expect = qpos0 if last is None else {**qpos0, **last}
        for j, v in expect.items():
            if j.endswith("_elbow"):
                continue  # solve_arm re-seeds the elbow itself (flex angle), after this point
            assert seen[j] == v, (k, j)
        last = dict(res.filtered.positions)
        assert step.ik_seed == last
        raw_ne_filtered |= any(
            abs(res.raw_targets[j] - res.filtered.positions[j]) > 1e-6 for j in res.raw_targets
        )
        # 8 IK joints (4 per arm), no calibration stage, one update per cmd
        assert sorted(res.raw_targets) == sorted(qpos0)
    assert raw_ne_filtered, "filter never changed the IK output: coupling test is vacuous"
    assert [c[0] for c in spy.calls] == ["update"] * 40


def test_nan_keypoint_is_nan_hold_before_the_solver_and_recovers(
    cfg: dict[str, Any], frames: list[SkeletonFrame]
) -> None:
    rec = RecordingModel(RobotModel(dict(cfg["robot"])))
    spy = SpySafety()
    step = TeleopStep(cfg, spy, cycle_dt=DT, mode="numik", robot_model=rec, publisher_kind="mock")  # type: ignore[arg-type]
    g = _gravity(cfg)
    for k in range(5):
        assert step.on_frame(frames[k], now=k * DT, gravity_up=g).stage == "cmd"
    held = dict(step.ik_seed)
    usable_t = step._last_usable_t
    n_solves, n_calls = len(rec.qpos_at_solve), len(spy.calls)

    bad = _with_kp(frames[5], "right_wrist", [math.nan, 0.0, 1.0])
    res = step.on_frame(bad, now=5 * DT, gravity_up=g)
    assert res.stage == "nan_hold" and res.filtered is None and res.raw_targets is None
    assert len(rec.qpos_at_solve) == n_solves  # solver never called: MuJoCo sees no NaN
    assert spy.calls[n_calls:] == [("note_alive",)]
    assert step._last_usable_t == usable_t  # not a usable frame (D8 counts on)
    assert step.ik_seed == held

    res = step.on_frame(frames[6], now=6 * DT, gravity_up=g)
    assert res.stage == "cmd"
    seen = rec.qpos_at_solve[n_solves]
    assert all(seen[j] == v for j, v in held.items() if not j.endswith("_elbow"))
    assert all(math.isfinite(v) for v in res.filtered.positions.values())


def test_nonfinite_ik_output_is_nan_hold(cfg: dict[str, Any], frames: list[SkeletonFrame]) -> None:
    fake = FakeModel(lambda side: {f"{side[0]}_elbow_joint": math.nan})
    spy = SpySafety()
    step = TeleopStep(cfg, spy, cycle_dt=DT, mode="numik", robot_model=fake, publisher_kind="mock")  # type: ignore[arg-type]
    res = step.on_frame(frames[0], now=0.0, gravity_up=_gravity(cfg))
    assert res.stage == "nan_hold" and fake.calls == 2
    assert spy.calls == [("note_alive",)] and step._last_filtered is None


def test_degenerate_arms_are_skipped_then_no_arms(
    cfg: dict[str, Any], frames: list[SkeletonFrame]
) -> None:
    # One arm degenerate (None): the other still commands.
    fake = FakeModel(lambda side: None if side == "left" else {"r_elbow_joint": 0.5})
    spy = SpySafety()
    step = TeleopStep(cfg, spy, cycle_dt=DT, mode="numik", robot_model=fake, publisher_kind="mock")  # type: ignore[arg-type]
    res = step.on_frame(frames[0], now=0.0, gravity_up=_gravity(cfg))
    assert res.stage == "cmd" and set(res.raw_targets) == {"r_elbow"}
    # Both degenerate: no_arms, NOT usable (the D8 timer keeps counting).
    fake2 = FakeModel(None)
    spy2 = SpySafety()
    step2 = TeleopStep(cfg, spy2, cycle_dt=DT, mode="numik", robot_model=fake2, publisher_kind="mock")  # type: ignore[arg-type]
    step2.start(0.25)
    res = step2.on_frame(frames[0], now=0.5, gravity_up=_gravity(cfg))
    assert res.stage == "no_arms" and res.filtered is None
    assert spy2.calls == [("note_alive",)] and step2._last_usable_t == 0.25


def _occluded(f: SkeletonFrame) -> SkeletonFrame:
    """Torso visible, both arms gone (elbows + wrists absent)."""
    keep = {k: v for k, v in f.keypoints.items() if "elbow" not in k and "wrist" not in k}
    return SkeletonFrame(
        timestamp=f.timestamp, keypoints=keep,
        confidence={k: c for k, c in f.confidence.items() if k in keep},
    )


def _real_safety(cfg: dict[str, Any]) -> tuple[Any, Any, Any]:
    from core.safety import SafetyLayer
    from core.teleop_step import build_safety_config

    pub = replay_io.CapturePublisher(None)
    vclock = replay_io.VirtualClock(0.0)
    safety = SafetyLayer(
        publisher=pub,
        config=replace(build_safety_config(cfg, DT, False, "mock"), watchdog_thread=False),
        clock=vclock.now,
    )
    return safety, pub, vclock


def test_sustained_arm_occlusion_ramps_and_estops_via_d8(
    cfg: dict[str, Any], frames: list[SkeletonFrame]
) -> None:
    """F1: torso tracked but no arm for 3.5 s -> conf-0 from 66.7 ms, ramp, E-stop at 3 s."""
    safety, pub, vclock = _real_safety(cfg)
    step = TeleopStep(cfg, safety, cycle_dt=DT, mode="numik", publisher_kind="mock")
    g = _gravity(cfg)
    safety.start()
    step.start(0.0)
    try:
        n_cmd = 10
        for k in range(n_cmd):
            vclock.t = k * DT
            assert step.on_frame(frames[k], now=vclock.t, gravity_up=g).stage == "cmd"
            assert step.on_source_timeout(vclock.t) is None
        t_last = (n_cmd - 1) * DT
        first_lost = ramp_at = estop_at = None
        k = n_cmd
        while k * DT <= t_last + 3.5:
            t = vclock.t = k * DT
            res = step.on_frame(_occluded(frames[k % len(frames)]), now=t, gravity_up=g)
            assert res.stage == "no_arms"
            lost = step.on_source_timeout(t)
            if lost is not None and first_lost is None:
                first_lost = t
            st = safety.debug_state()
            if st["ramping"] and ramp_at is None:
                ramp_at = t
            if st["estopped"] and estop_at is None:
                estop_at = t
            k += 1
    finally:
        safety.stop()
    assert first_lost is not None and first_lost - t_last >= step.source_timeout_s
    assert first_lost - t_last <= step.source_timeout_s + DT + 1e-9  # tick granularity
    assert ramp_at is not None and ramp_at > first_lost
    assert estop_at is not None and estop_at - t_last >= step.source_estop_s
    assert estop_at - t_last <= step.source_estop_s + DT + 1e-9


def test_one_arm_then_loss_ramps_both_arms(cfg: dict[str, Any], frames: list[SkeletonFrame]) -> None:
    """F2: the D8 hold pose is the per-joint union, so an arm missing from the
    last cmd still ramps to safe_pose."""
    phase = {"both": True}

    def answer(side: str) -> dict[str, float] | None:
        if side == "left" and not phase["both"]:
            return None
        p = side[0]
        return {f"{p}_shoulder_pitch_joint": 0.4, f"{p}_elbow_joint": 0.8}

    fake = FakeModel(answer)
    safety, pub, vclock = _real_safety(cfg)
    step = TeleopStep(cfg, safety, cycle_dt=DT, mode="numik", robot_model=fake, publisher_kind="mock")  # type: ignore[arg-type]
    g = _gravity(cfg)
    safety.start()
    try:
        for k in range(15):
            phase["both"] = k < 10
            vclock.t = k * DT
            res = step.on_frame(frames[k], now=vclock.t, gravity_up=g)
            assert res.stage == "cmd"
        # last IK result: right only; the filter HOLDS the missing left arm at its
        # last value (it no longer drops it from the command)
        assert set(res.raw_targets) == {"r_shoulder_pitch", "r_elbow"}
        assert set(res.filtered.positions) == {"r_shoulder_pitch", "r_elbow",
                                               "l_shoulder_pitch", "l_elbow"}
        held = step._last_filtered.positions
        assert set(held) == {"r_shoulder_pitch", "r_elbow", "l_shoulder_pitch", "l_elbow"}
        t = 14 * DT
        while t < 14 * DT + 2.9:  # no frames: grace 0.5 s + ramp 1.5 s, before the 3 s E-stop
            t += DT
            vclock.t = t
            step.on_source_timeout(t)
    finally:
        safety.stop()
    safe = cfg["safety"]["safe_pose"]
    last = pub.sent[-1].positions
    for j in ("r_shoulder_pitch", "r_elbow", "l_shoulder_pitch", "l_elbow"):
        assert last[j] == pytest.approx(float(safe[j]), abs=1e-9), j


def test_mode_a_hold_pose_is_union_of_filtered(cfg: dict[str, Any]) -> None:
    """F2, Mode A: same bookkeeping (analytic retarget can drop a failed arm)."""
    spy = SpySafety()
    step = TeleopStep(cfg, spy, cycle_dt=DT, publisher_kind="mock")  # type: ignore[arg-type]
    step._remember_filtered(JointCommand(1.0, {"r_elbow": 0.1, "l_elbow": 0.2}, source_frame_ts=1.0))
    step._remember_filtered(JointCommand(1.1, {"r_elbow": 0.3}, source_frame_ts=1.1))
    step._last_usable_t = 1.1
    step._loss_commanding = True  # as after a tracked, sent cmd frame
    assert step.on_source_timeout(1.2).stage == "source_lost"
    assert spy.calls == [("update", {"r_elbow": 0.3, "l_elbow": 0.2})]


def test_ik_nonconvergence_is_best_effort_and_finite(
    cfg: dict[str, Any], frames: list[SkeletonFrame]
) -> None:
    c = copy.deepcopy(cfg)
    c["robot"]["ik"] = {**c["robot"]["ik"], "max_iters": 1, "pos_tol": 1e-12}
    step = TeleopStep(c, SpySafety(), cycle_dt=DT, mode="numik", publisher_kind="mock")  # type: ignore[arg-type]
    lim = step._rm.joint_limits
    for k, f in enumerate(frames[:10]):
        res = step.on_frame(f, now=k * DT, gravity_up=_gravity(c))
        assert res.stage == "cmd"
        for j, v in res.raw_targets.items():
            assert math.isfinite(v)
            lo, hi = lim[j]
            assert lo <= v <= hi


def test_run_reference_numik_is_deterministic_and_safety_gated() -> None:
    nan = E2E / "fixtures" / "nan_frame.jsonl"
    a = run_reference.render(run_reference.run_reference(UBP, nan, "mock", mode="numik"))
    b = run_reference.render(run_reference.run_reference(UBP, nan, "mock", mode="numik"))
    assert a == b
    recs = [json.loads(line) for line in a.decode().splitlines()]
    stages = {r["stage"] for r in recs}
    assert {"cmd", "nan_hold"} <= stages and "calib" not in stages
    assert recs[-1]["estopped"] is True  # persistent NaN source -> D8 E-stop
    # Mode A output for the same input is unchanged by the mode switch.
    assert run_reference.render(run_reference.run_reference(UBP, nan, "mock")) == run_reference.render(
        run_reference.run_reference(UBP, nan, "mock", mode="analytic")
    )


def test_safety_layer_receives_only_finite_commands(cfg: dict[str, Any]) -> None:
    from core.safety import SafetyLayer
    from core.teleop_step import build_safety_config

    pub = replay_io.CapturePublisher(None)
    vclock = replay_io.VirtualClock(0.0)
    safety = SafetyLayer(
        publisher=pub,
        config=replace(build_safety_config(cfg, DT, False, "mock"), watchdog_thread=False),
        clock=vclock.now,
    )
    step = TeleopStep(cfg, safety, cycle_dt=DT, mode="numik", publisher_kind="mock")
    data = replay_io.load_replay(E2E / "fixtures" / "nan_frame.jsonl")
    g = _gravity(cfg)
    for it in data.items:
        if it.kind != "frame":
            continue
        vclock.t = it.t
        step.on_frame(it.frame, now=it.t, gravity_up=g)
    assert pub.sent and all(all(math.isfinite(v) for v in c.positions.values()) for c in pub.sent)


def test_withheld_frames_do_not_fake_a_deadman_release(
    cfg: dict[str, Any], frames: list[SkeletonFrame]
) -> None:
    """Mode N (no calibration: withheld from frame 0) on hardware rules: HOLD
    latched by the first acquisition, deadman held throughout, no pose feedback
    until the read at t = 0.5 s. The withheld frames used to pass deadman=False
    into update(), recording a release, so the HOLD cleared at the seed frame
    without the operator letting go (test_hw_safety_rr22 test_r7_*; C++
    ControlPipeline.ReviewR7NumikWithheldFramesDoNotFakeARelease)."""
    from core.safety import SafetyLayer
    from core.teleop_step import build_filter, build_safety_config

    clock = [0.0]

    class Pub:
        def __init__(self) -> None:
            self.sent: list[tuple[float, dict[str, float]]] = []
            self.feedback_on = False

        def start(self) -> None: ...
        def stop(self) -> None: ...

        def set_target(self, c: JointCommand) -> None:
            self.sent.append((clock[0], dict(c.positions)))

        def current_joint_state(self) -> dict[str, float]:
            return dict(pose_a) if self.feedback_on else {}

    class Hotkey:
        held = True

        def is_pressed(self, k: str) -> bool:
            return k == "space" and self.held

        def start(self) -> None: ...
        def stop(self) -> None: ...

    limits = build_filter(cfg).limiter.limits
    pose_a = {j: 0.0 for j in limits}
    caps = {j: lim.max_velocity * DT for j, lim in limits.items()}
    pub, hk = Pub(), Hotkey()
    scfg = replace(build_safety_config(cfg, DT, True, "mock"), watchdog_thread=False,
                   require_reference=True, deadman_key="space")
    safety = SafetyLayer(pub, scfg, hotkey=hk, clock=lambda: clock[0])

    def answer(side: str) -> dict[str, float]:
        p = side[0]
        return {f"{p}_shoulder_pitch_joint": 0.4, f"{p}_elbow_joint": 0.8}

    step = TeleopStep(cfg, safety, cycle_dt=DT, mode="numik", robot_model=FakeModel(answer),  # type: ignore[arg-type]
                      publisher_kind="mock")
    g = _gravity(cfg)
    holds: list[str | None] = []
    stages: list[str] = []
    safety.start()
    step.start(0.0)
    try:
        for k in range(50):
            clock[0] = k * DT
            hk.held = not 40 <= k < 42  # a real release at frames 40-41, press at 42
            pub.feedback_on = k >= 10
            f = replace(frames[k], timestamp=clock[0], operator_reacquired=k == 0)
            stages.append(step.on_frame(f, now=clock[0], gravity_up=g).stage)
            holds.append(safety.hold_latched())
            if k < 42:
                assert pub.sent == [], k  # before: commands from the seed frame (15)
    finally:
        safety.stop()
    assert stages[:15] == ["cmd"] * 15  # withheld frames ran update()
    assert holds[:42] == ["operator re-acquired"] * 42  # before: cleared at frame 15
    assert holds[42] is None
    assert pub.sent and pub.sent[0][0] == 42 * DT
    for j, v in pub.sent[0][1].items():
        assert abs(v - pose_a[j]) <= caps[j] + 1e-9, j
    assert not safety.debug_state()["estopped"]
