"""TALOS + gripper simulation profile (config/talos_gripper.yaml,
models/talos/talos_upperbody_gripper.xml; EXTENSION_SPEC WP4(a)).

The model: same arms as talos_upperbody (kinematics identical), one driven gripper joint per
hand plus its equality-coupled joints; 0 = open. The profile: sim only (hardware publishers
refused), Mode N starts with mock / mujoco. TeleopStep integration with a capture (mock)
publisher: the pinch closes / opens r_gripper at the rate limit, a missing hand holds, and
every SafetyLayer state (deadman release, operator HOLD, E-stop, source-loss ramp) holds the
gripper at the last sent value. MuJoCo: commanded gripper joints move within their limits.
"""

from __future__ import annotations

import logging
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")

import mujoco  # noqa: E402

from core.config import load_config  # noqa: E402
from core.safety import SafetyLayer  # noqa: E402
from core.teleop_step import (  # noqa: E402
    TeleopStep,
    build_filter,
    build_safety_config,
    check_gripper_publisher,
    check_publisher_model,
)
from core.types import JointCommand, SkeletonFrame  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
E2E = ROOT / "cpp" / "tools" / "e2e"
if str(E2E) not in sys.path:
    sys.path.insert(0, str(E2E))

import replay_io  # noqa: E402

GRIP_XML = ROOT / "models" / "talos" / "talos_upperbody_gripper.xml"
BASE_XML = ROOT / "models" / "talos" / "talos_upperbody.xml"
DT = 1.0 / 30.0
Q_CLOSED = -0.85
Q_OPEN = -0.03
VMAX = 1.0


@pytest.fixture(autouse=True)
def _quiet(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.ERROR)


def _cfg() -> dict:
    cfg = load_config(ROOT / "config" / "talos_gripper.yaml")
    cfg["robot"]["model_path"] = str(ROOT / cfg["robot"]["model_path"])
    return cfg


# ------------------------------------------------------------------ model

def test_gripper_model_joints_and_limits() -> None:
    m = mujoco.MjModel.from_xml_path(str(GRIP_XML))
    names = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(m.njnt)}
    base = mujoco.MjModel.from_xml_path(str(BASE_XML))
    base_names = {mujoco.mj_id2name(base, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(base.njnt)}
    coupled = {f"gripper_{s}_{c}_joint" for s in ("left", "right")
               for c in ("motor_single", "inner_double", "inner_single")}
    assert names == base_names | {"r_gripper_joint", "l_gripper_joint"} | coupled
    assert m.neq == 6 and m.nu == base.nu + 2
    mech = _cfg()["filter"]["mechanical_limits"]
    for p in "rl":
        j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{p}_gripper_joint")
        np.testing.assert_allclose(m.jnt_range[j], mech[f"{p}_gripper"])
        a = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{p}_gripper_act")
        assert m.actuator_trnid[a, 0] == j


def test_arm_kinematics_identical_to_talos_upperbody() -> None:
    """Every body of the base model sits exactly where it does in the gripper variant, for
    random arm poses with the gripper joints at 0 (the arms are unchanged)."""
    g = mujoco.MjModel.from_xml_path(str(GRIP_XML))
    b = mujoco.MjModel.from_xml_path(str(BASE_XML))
    dg, db = mujoco.MjData(g), mujoco.MjData(b)
    rng = np.random.default_rng(5)
    for _ in range(50):
        dg.qpos[:] = 0.0
        db.qpos[:] = 0.0
        for j in range(b.njnt):
            name = mujoco.mj_id2name(b, mujoco.mjtObj.mjOBJ_JOINT, j)
            q = rng.uniform(*b.jnt_range[j])
            db.qpos[b.jnt_qposadr[j]] = q
            dg.qpos[g.jnt_qposadr[mujoco.mj_name2id(g, mujoco.mjtObj.mjOBJ_JOINT, name)]] = q
        mujoco.mj_forward(b, db)
        mujoco.mj_forward(g, dg)
        for i in range(b.nbody):
            name = mujoco.mj_id2name(b, mujoco.mjtObj.mjOBJ_BODY, i)
            k = mujoco.mj_name2id(g, mujoco.mjtObj.mjOBJ_BODY, name)
            np.testing.assert_allclose(dg.xpos[k], db.xpos[i], atol=1e-12)
            np.testing.assert_allclose(dg.xquat[k], db.xquat[i], atol=1e-12)


def _tip_gap(m, d, side: str) -> float:  # noqa: ANN001
    ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"gripper_{side}_fingertip_{i}_link")
           for i in (1, 2, 3)]
    p = [d.xpos[i] for i in ids]
    return float(np.linalg.norm(0.5 * (p[0] + p[1]) - p[2]))


def test_mujoco_publisher_moves_the_gripper_within_its_limits() -> None:
    """Headless MuJoCoPublisher (no viewer, no worker thread: _emit called directly):
    q_closed closes the fingers, q_open opens them, the joint stays inside its range, and the
    arm joints settle where they do in talos_upperbody under the same commands (the arm
    position actuators sag under gravity in both models; that is not compared to the target)."""
    from publisher.mujoco_publisher import MuJoCoPublisher

    pub = MuJoCoPublisher(GRIP_XML, rate_hz=100, gui=False)
    pub._load()  # noqa: SLF001
    base = MuJoCoPublisher(BASE_XML, rate_hz=100, gui=False)
    base._load()  # noqa: SLF001
    m, d = pub._model, pub._data  # noqa: SLF001
    safe = {k: float(v) for k, v in _cfg()["safety"]["safe_pose"].items()}
    jr = {p: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{p}_gripper_joint") for p in "rl"}
    lo, hi = m.jnt_range[jr["r"]]
    gaps = {}
    for label, q in (("open", Q_OPEN), ("closed", Q_CLOSED), ("open_again", Q_OPEN)):
        for _ in range(100):  # 1 s at 100 Hz
            pub._emit(JointCommand(0.0, {**safe, "r_gripper": q, "l_gripper": Q_OPEN}))  # noqa: SLF001
            base._emit(JointCommand(0.0, dict(safe)))  # noqa: SLF001
            for p in "rl":
                v = float(d.qpos[m.jnt_qposadr[jr[p]]])
                assert lo - 1e-3 <= v <= hi + 1e-3, (label, p, v)
        gaps[label] = (_tip_gap(m, d, "right"), _tip_gap(m, d, "left"))
        state, ref = pub.current_joint_state(), base.current_joint_state()
        assert abs(state["r_gripper"] - q) < 0.05, (label, state["r_gripper"])
        for j in safe:
            if j in ref:
                assert abs(state[j] - ref[j]) < 0.01, (label, j, state[j], ref[j])
    assert gaps["open"][0] > 0.09 and gaps["closed"][0] < 0.02 and gaps["open_again"][0] > 0.09
    assert all(g[1] > 0.09 for g in gaps.values())  # left commanded open throughout


# ------------------------------------------------------------------ profile

@pytest.mark.parametrize("kind", ["dynamixel", "udp", "pybullet"])
def test_hardware_and_other_publishers_refused(kind: str) -> None:
    cfg = _cfg()
    with pytest.raises(ValueError, match="does not match"):
        check_publisher_model(cfg, kind, "numik")
    if kind != "pybullet":
        with pytest.raises(ValueError, match="simulation-only"):
            check_gripper_publisher(cfg, kind)


@pytest.mark.parametrize("kind", ["mock", "mujoco"])
def test_profile_starts_numik_with_sim_publishers(kind: str) -> None:
    cfg = _cfg()
    build_filter(cfg)
    sc = replace(build_safety_config(cfg, 1 / 60, False, kind, mode="numik"), watchdog_thread=False)
    assert sc.self_collision is None
    assert {"r_gripper", "l_gripper"} <= set(sc.position_limits)
    assert not {"r_gripper", "l_gripper"} & set(sc.safe_pose)
    step = TeleopStep(cfg, SafetyLayer(replay_io.CapturePublisher(None), sc), cycle_dt=DT,
                      mode="numik", publisher_kind=kind)
    assert step._gripper is not None and step._gripper.joints == ("r_gripper", "l_gripper")  # noqa: SLF001


# ------------------------------------------------------------------ TeleopStep integration

def _frames() -> list[SkeletonFrame]:
    data = replay_io.load_replay(E2E / "fixtures" / "hands_wave.jsonl")
    return [it.frame for it in data.items if it.kind == "frame" and it.frame is not None]


def _pinch(f: SkeletonFrame, t: float, right_r: float, left_r: float) -> SkeletonFrame:
    """Copy of ``f`` at time ``t`` with thumb / index tips at ratio r (keypoints only)."""
    kp = dict(f.keypoints)
    for side, r in (("right", right_r), ("left", left_r)):
        w, mid = kp.get(f"{side}_hand_wrist"), kp.get(f"{side}_hand_middle_mcp")
        if w is None or mid is None:
            continue  # hand absent in the fixture (left hand, 5.0 - 6.0 s)
        ref = float(np.linalg.norm(mid - w))
        thumb = w + 0.6 * (mid - w) + np.array([0.0, 0.0, 0.02])
        kp[f"{side}_hand_thumb_tip"] = thumb
        kp[f"{side}_hand_index_tip"] = thumb + np.array([r * ref, 0.0, 0.0])
    return SkeletonFrame(timestamp=t, keypoints=kp, confidence=dict(f.confidence))


class _Rig:
    def __init__(self) -> None:
        cfg = _cfg()
        self.clock = replay_io.VirtualClock(0.0)
        self.pub = replay_io.CapturePublisher(None)
        sc = replace(build_safety_config(cfg, 1 / 60, True, "mock", mode="numik"), watchdog_thread=False)
        self.hot = replay_io.ScriptedHotkey(sc.deadman_key, sc.estop_key)
        self.safety = SafetyLayer(self.pub, sc, hotkey=self.hot, clock=self.clock.now)
        self.step = TeleopStep(cfg, self.safety, cycle_dt=DT, mode="numik", publisher_kind="mock")
        self.src = _frames()
        self.k = 0
        self.safety.start()
        self.step.start(0.0)
        self.deadman(True)

    def deadman(self, pressed: bool) -> None:
        self.hot.apply("deadman", pressed)  # replay event key -> the configured deadman key

    def frame(self, right_r: float, left_r: float = 0.8, body_conf: float | None = None) -> str:
        self.clock.t = self.k * DT
        f = _pinch(self.src[self.k % len(self.src)], self.clock.t, right_r, left_r)
        if body_conf is not None:  # body keypoints only; the hands stay confident
            f.confidence.update({k: body_conf for k in f.confidence if "_hand_" not in k})
        self.k += 1
        res = self.step.on_frame(f, self.clock.t, None)
        return res.stage

    def last(self, j: str) -> float:
        return float(self.pub.sent[-1].positions[j])

    def sent(self, j: str, since: int) -> list[float]:
        return [float(c.positions[j]) for c in self.pub.sent[since:]]


def test_pinch_closes_and_opens_the_gripper_at_the_rate_limit() -> None:
    rig = _Rig()
    try:
        stages = [rig.frame(0.8) for _ in range(10)]
        assert set(stages) == {"cmd"}
        assert rig.last("r_gripper") == Q_OPEN and rig.last("l_gripper") == Q_OPEN
        n0 = len(rig.pub.sent)
        for _ in range(60):  # 2 s pinch
            rig.frame(0.2)
        closing = rig.sent("r_gripper", n0)
        assert closing[-1] == pytest.approx(Q_CLOSED, abs=1e-3)
        assert np.max(np.abs(np.diff([Q_OPEN, *closing]))) <= VMAX * DT + 1e-9
        assert min(closing) >= Q_CLOSED - 1e-9  # never past q_closed
        # left hand open throughout (One-Euro blends the value with itself: ulps)
        assert max(abs(v - Q_OPEN) for v in rig.sent("l_gripper", n0)) < 1e-12
        n1 = len(rig.pub.sent)
        for _ in range(60):
            rig.frame(0.8)
        opening = rig.sent("r_gripper", n1)
        assert opening[-1] == pytest.approx(Q_OPEN, abs=1e-3) and max(opening) <= Q_OPEN + 1e-12
        assert np.max(np.abs(np.diff([closing[-1], *opening]))) <= VMAX * DT + 1e-9
    finally:
        rig.safety.stop()


def test_hand_not_seen_holds_the_gripper() -> None:
    """The fixture's left hand is absent 5.0 - 6.0 s: a pinch "seen" on no hand cannot move
    l_gripper; it holds the last state (closed here) through the gap."""
    rig = _Rig()
    try:
        absent = [i for i, f in enumerate(rig.src) if "left_hand_wrist" not in f.keypoints]
        assert len(absent) > 10
        while rig.k < absent[0]:  # left hand closed until the gap starts
            rig.frame(0.8, left_r=0.2)
        held = rig.last("l_gripper")
        assert held == pytest.approx(Q_CLOSED, abs=1e-9)
        in_gap: list[float] = []
        lost: list[bool] = []
        after: list[float] = []
        while rig.k < absent[-1] + 40:  # from now on an OPEN ratio wherever a left hand exists
            present = "left_hand_wrist" in rig.src[rig.k].keypoints
            rig.frame(0.8, left_r=0.8)
            (after if present else in_gap).append(rig.last("l_gripper"))
            if not present:
                st = rig.step.gripper_status(rig.clock.t)["l_gripper"]
                assert st["r"] is None
                lost.append(st["lost"])
        # Held while the hand is not seen (the One-Euro stage may still settle by ulps).
        assert max(abs(v - held) for v in in_gap) < 1e-9
        assert lost[0] is False and lost[-1] is True  # flagged after lost_hold_ms (100)
        assert after[-1] == pytest.approx(Q_OPEN, abs=1e-3)  # opens once the hand is back
        assert np.max(np.abs(np.diff([held, *after]))) <= VMAX * DT + 1e-9
    finally:
        rig.safety.stop()


@pytest.mark.parametrize("state", ["deadman_release", "operator_hold", "estop"])
def test_safety_states_hold_the_gripper(state: str) -> None:
    rig = _Rig()
    try:
        for _ in range(30):
            rig.frame(0.2)  # closing
        before = rig.last("r_gripper")
        assert -0.9 < before < -0.5
        if state == "deadman_release":
            rig.deadman(False)
        elif state == "operator_hold":
            rig.safety.latch_hold("test")
        else:
            rig.safety.trigger_estop("test")
        n0 = len(rig.pub.sent)
        for _ in range(30):
            rig.frame(0.8)  # operator opens the hand
        assert set(rig.sent("r_gripper", n0)) <= {before}
        if state == "estop":
            assert rig.safety.estopped
            return
        # Resume (deadman press; for the HOLD a release -> press edge): the gripper moves on
        # from the HELD value at the rate limit, not from where the operator's hand went.
        rig.deadman(False)
        rig.frame(0.8)
        rig.deadman(True)
        n1 = len(rig.pub.sent)
        for _ in range(40):
            rig.frame(0.8)
        resumed = rig.sent("r_gripper", n1)
        assert resumed[-1] == pytest.approx(Q_OPEN, abs=1e-3)
        assert np.max(np.abs(np.diff([before, *resumed]))) <= VMAX * DT + 1e-9
    finally:
        rig.safety.stop()


def test_low_confidence_ramp_moves_the_arms_but_freezes_the_gripper() -> None:
    """hw-safety review F1: frames keep arriving with low BODY confidence (mean below
    safety.confidence_threshold -> SafetyLayer grace, then ramp to safe_pose) while a
    confident hand keeps pinching open / closed. The arms ramp to safe_pose; the gripper
    stays at the value sent before the loss (within 1e-12) the whole time."""
    rig = _Rig()
    try:
        for _ in range(30):
            rig.frame(0.2)  # closing, normal tracking
        threshold = rig.safety._cfg.confidence_threshold  # noqa: SLF001
        before = {j: rig.last(j) for j in ("r_gripper", "l_gripper")}
        assert -0.9 < before["r_gripper"] < -0.5
        n0 = len(rig.pub.sent)
        ratios, ramped = [], False
        for k in range(90):  # 3 s: grace 0.5 s + ramp 1.5 s, pinch toggling every 0.33 s
            rig.frame(0.9 if (k // 10) % 2 else 0.1, left_r=0.1 if (k // 10) % 2 else 0.9,
                      body_conf=0.05)
            assert rig.step._last_filtered is not None  # noqa: SLF001
            ratios.append(rig.step.gripper_status(rig.clock.t)["r_gripper"]["r"])
            ramped = ramped or rig.safety.debug_state()["ramping"]
        assert ramped
        assert all(r is not None for r in ratios)  # the hand stayed usable throughout
        assert len({rig.step.gripper_status(0.0)[j]["g"] for j in before}) == 2  # g kept toggling
        sent = rig.pub.sent[n0:]
        assert len(sent) == 90  # frames kept commanding (stage cmd), the SafetyLayer ramped
        assert rig.step._gripper_conf == threshold  # noqa: SLF001
        for j, v in before.items():
            assert max(abs(float(c.positions[j]) - v) for c in sent) < 1e-12, j
        safe = rig.safety._cfg.safe_pose  # noqa: SLF001
        assert float(sent[-1].positions["r_elbow"]) == pytest.approx(safe["r_elbow"], abs=1e-6)
    finally:
        rig.safety.stop()


def test_source_loss_ramp_moves_the_arms_but_holds_the_gripper() -> None:
    rig = _Rig()
    try:
        for _ in range(40):
            rig.frame(0.2)
        before = rig.last("r_gripper")
        safe = rig.safety._cfg.safe_pose  # noqa: SLF001
        n0 = len(rig.pub.sent)
        t0 = rig.clock.t
        k = 0
        while not rig.safety.estopped and k < 200:  # no frames: D8 grace -> ramp -> E-stop
            k += 1
            rig.clock.t = t0 + k * DT
            rig.step.on_source_timeout(rig.clock.t)
        assert rig.safety.estopped and rig.safety.status()["estop_reason"] == "source lost"
        ramp = rig.pub.sent[n0:]
        assert ramp
        # Not in safe_pose: the ramp blends the sent value with itself (ulp-level rounding).
        assert max(abs(float(c.positions["r_gripper"]) - before) for c in ramp) < 1e-12
        assert max(abs(float(c.positions["l_gripper"]) - Q_OPEN) for c in ramp) < 1e-12
        assert rig.last("r_elbow") == pytest.approx(safe["r_elbow"], abs=1e-6)  # arms reached safe_pose
    finally:
        rig.safety.stop()
