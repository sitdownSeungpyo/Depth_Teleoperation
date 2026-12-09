"""WP1 hardware-safety review conditions (F1-F8 and the two reviewer tests).

F1  SafetyLayer-generated motion is flagged and never exported as a demonstration.
F2  measured_sim (MuJoCo) episodes export without manual flags (headless e2e).
F3  record keys must be real key names (else the key-state confirmation of every
    key, deadman / E-stop included, would be dropped in sim).
F5  observers are refused by non-simulator publisher classes.
F7  image bundles are bounded by bytes as well as by count.
(a) recording OFF: the real DynamixelPublisher on a fake bus writes the same bus
    sequence with the hooked set_target as with the pre-hook one (worker thread,
    E-stop, on_exit release); no serial port is opened.
(b) a real PynputHotkey with a fake listener and the record keys: an ESC tap
    during an episode latches the E-stop; record keys never consume safety keys.
"""

from __future__ import annotations

import dataclasses
import io
import json
import time
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import app.main as app_main
from core.config import load_config
from core.safety import SafetyConfig, SafetyLayer
from core.teleop_step import TeleopStep, build_safety_config
from core.types import JointCommand
from publisher.base import InterpolatingPublisherBase
from recorder.raw_store import Recorder
from recorder.session import (
    RecordingController,
    RecordingNotAllowedError,
    check_record_keys,
    parse_recorder_config,
    setup_recording,
)
from tests.test_camera_source import FakeBody, _write_video
from tests.test_recorder_noninterference import (
    FIXTURE,
    NoCamera,
    SpyPublisher,
    _pre_hook_set_target,
    drive,
)
from tools.dataset import export_lerobot as ex
from tracker.camera_source import FrameBundle
from tracker.mock_tracker import MockTracker

REPO = Path(__file__).resolve().parent.parent
PROFILE = REPO / "config" / "record_upperbody_sim.yaml"


def _wait(pred: Any, timeout: float = 5.0) -> None:
    deadline = time.perf_counter() + timeout
    while not pred():
        assert time.perf_counter() < deadline, "condition not reached"
        time.sleep(0.001)


def _plan(root: Path, **kw: Any) -> ex.Plan:
    base = {"labels": ("unlabelled",), "allow_commanded_state": True, "include_aborted": True,
            "include_too_short": True}
    return ex.plan_export([root], ex.Options(**{**base, **kw}))


def _steps(ep: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in (ep / "steps.jsonl").read_text("utf-8").splitlines() if x]


# ---------------------------------------------------------------------- F1
def _low_confidence_run(tmp: Path) -> RecordingController:
    """Mode A replay through TeleopStep + SafetyLayer + recorder (arm auto); from
    frame 100 on every keypoint confidence is 0.1 (< safety.confidence_threshold
    0.5): the stage stays cmd, the SafetyLayer ramps after the grace period."""
    cfg = load_config(PROFILE)
    m = MockTracker(FIXTURE, loop=False)
    m._load()
    frames = list(m._frames)
    for f in frames[100:]:
        f.confidence = {k: 0.1 for k in f.confidence}
    clock = [frames[0].timestamp]
    pub = SpyPublisher()
    scfg = build_safety_config(cfg, 1 / 60, with_hotkey=False, publisher_kind="mock")
    safety = SafetyLayer(pub, dataclasses.replace(scfg, watchdog_thread=False),
                         clock=lambda: clock[0])
    step = TeleopStep(cfg, safety, cycle_dt=1 / 30, publisher_kind="mock")
    rcfg = dataclasses.replace(parse_recorder_config(cfg), arm="auto")
    rec = setup_recording(cfg, rcfg, PROFILE, tracker_kind="mock", tracker=NoCamera(),
                          publisher_kind="mock", publisher=pub, safety=safety, step=step,
                          session_dir=tmp / "lowconf", clock=lambda: clock[0])
    rec.recorder.start()
    safety.start()
    step.start(clock[0])
    for f in frames:
        clock[0] = f.timestamp
        step.on_source_timeout(f.timestamp)
        res = step.on_frame(f, now=f.timestamp, gravity_up=None)
        rec.tick(f.timestamp, res, f)
        if res.stage == "cmd":
            safety.watchdog_tick()
    safety.stop()
    rec.close(clock[0])
    return rec


def test_low_confidence_ramp_aborts_the_episode_and_the_exporter_rejects_it(
        tmp_path: Path) -> None:
    rec = _low_confidence_run(tmp_path)
    reasons = [b.reason for b in rec.boundaries]
    assert "ramping" in reasons, reasons
    i = reasons.index("ramping")
    ep = tmp_path / "lowconf" / f"episode_{i:06d}"
    meta = json.loads((ep / "meta.json").read_text("utf-8"))
    assert (meta["outcome"], meta["end_reason"]) == ("aborted", "ramping")
    steps = _steps(ep)
    assert steps[-1]["stage"] == "cmd" and steps[-1]["flags"]["ramping"] is True
    assert any(s["flags"]["low_confidence"] for s in steps)  # the grace period before it
    assert meta["confidence_threshold"] == 0.5
    plan = _plan(tmp_path / "lowconf")
    rejected = {Path(p).name: r for p, r in plan.rejected}
    assert "ramping" in rejected[ep.name][0]
    allowed = _plan(tmp_path / "lowconf", allow_ramping=True)  # analysis override
    assert ep.name in {ep_.path.name for ep_, _ in allowed.selected}


def test_deadman_release_tail_is_flagged_and_trimmed(tmp_path: Path) -> None:
    out = drive("mode_a_upperbody_sim", "normal", tmp_path)
    rec = out["rec"]
    i = [b.reason for b in rec.boundaries].index("deadman_released")
    ep = rec.recorder.session_dir / f"episode_{i:06d}"
    steps = _steps(ep)
    last = steps[-1]
    assert last["flags"]["held"] and "deadman_released" in last["flags"]["held_reason"]
    actions = [json.loads(x) for x in (ep / "action.jsonl").read_text("utf-8").splitlines()]
    assert actions[-1]["resent"] is True  # the SafetyLayer re-sent its last pose
    assert not any(s["flags"]["held"] for s in steps[:-1])
    plan = _plan(rec.recorder.session_dir)
    sel = {e.path.name: a for e, a in plan.selected}
    arr = sel[ep.name]
    # Nothing from the release tick on (build_ticks' 1e-9 s float tolerance aside).
    assert arr.ticks[-1] <= steps[-2]["t"] + 1e-9 < steps[-1]["t"]
    assert any("trimmed 1 trailing held step(s) (deadman_released" in n for n in arr.notes)


class FakeSafety:
    """Read-only accessors as SafetyLayer (status / debug_state / deadman_held)."""

    def __init__(self) -> None:
        self.collision: tuple[str, ...] = ()

    def status(self) -> dict[str, Any]:
        return {"estopped": False, "estop_reason": None, "hold_latched": None,
                "collision_held": self.collision, "arm_refused": None}

    def debug_state(self) -> dict[str, Any]:
        return {"ramping": False}

    def deadman_held(self) -> bool:
        return True


class _Res:
    def __init__(self) -> None:
        self.stage, self.mean_confidence, self.raw_targets = "cmd", 0.9, {"a": 0.0}
        self.filtered = JointCommand(timestamp=0.0, positions={"a": 0.0, "b": 0.0})


def test_short_backstop_hold_is_flagged_and_handled_by_the_rule(tmp_path: Path) -> None:
    cfg = {"recorder": {"joint_order": ["a", "b"], "arm": "auto",
                        "keys": {"start": "n", "label_success": "y", "label_fail": "f",
                                 "discard": "x"}}}
    rcfg = parse_recorder_config(cfg)
    now = [0.0]
    rec = Recorder(tmp_path / "s", {"joint_order": ["a", "b"], "state_source": "measured_sim",
                                    "camera": {"has_color": False}}, clock=lambda: now[0])
    safety = FakeSafety()

    class State:
        source = "measured_sim"

        def __init__(self) -> None:
            self.t = 0.0

        def sample(self) -> tuple[float, dict[str, float]]:
            return self.t, {"a": 0.0, "b": 0.0}

    state = State()
    ctl = RecordingController(rec, rcfg, safety, type("S", (), {"calibration": None})(), state,
                              mode="numik", confidence_threshold=0.5)
    rec.start()
    for k in range(120):  # 4 s at 30 Hz; a 0.5 s backstop hold (< 1.0 s abort limit) inside
        t = k / 30
        state.t = now[0] = t
        rec.on_command(JointCommand(timestamp=t, positions={"a": t, "b": -t}))
        safety.collision = ("right",) if 30 <= k < 45 else ()
        ctl.tick(t, _Res(), None)
    ctl.close(4.0)
    assert [b.reason for b in ctl.boundaries] == ["shutdown"]  # not aborted: < limit
    steps = _steps(tmp_path / "s" / "episode_000000")
    held = [s["flags"]["held"] for s in steps]
    assert held[30:45] == [True] * 15 and not any(held[:30] + held[45:])
    assert steps[30]["flags"]["held_reason"] == "collision_backstop: right"
    meta = json.loads((tmp_path / "s" / "episode_000000" / "meta.json").read_text("utf-8"))
    assert meta["status"] == "complete"
    base = {"labels": ("unlabelled",)}
    plan = ex.plan_export([tmp_path / "s"], ex.Options(**base))
    assert plan.selected == [] and "held step(s) inside" in plan.rejected[0][1][0]
    plan = ex.plan_export([tmp_path / "s"], ex.Options(**base, allow_held=True))
    assert len(plan.selected) == 1


def test_exporter_rejects_raw_schema_1_steps(tmp_path: Path) -> None:
    steps = [{"t": 0.0, "mean_confidence": 1.0}]
    with pytest.raises(ex.EpisodeRejected, match="schema 1"):
        ex.safety_window(steps, 0.0, 1.0, ex.Options())


def test_held_head_is_trimmed() -> None:
    steps = [{"t": k / 10, "flags": {"held": k < 2, "held_reason": "hold: x" if k < 2 else None,
                                     "ramping": False}} for k in range(10)]
    lo, hi, notes = ex.safety_window(steps, 0.0, 0.9, ex.Options())
    assert (lo, hi) == (0.2, 0.9) and notes[0] == "trimmed 2 leading held step(s)"


# ---------------------------------------------------------------------- F2
def test_mujoco_headless_episode_exports_without_manual_flags(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cfg = tmp_path / "rec_mj.yaml"
    cfg.write_text(
        f"include:\n  - {PROFILE.as_posix()}\n"
        f"recorder:\n  arm: auto\n  root: {(tmp_path / 'rec').as_posix()}\n"
        "publisher:\n  mujoco:\n    gui: false\n", encoding="utf-8")
    video = _write_video(tmp_path / "clip.avi", 120, 30.0)
    monkeypatch.setattr(app_main, "_build_body_backend", lambda rs, pose: FakeBody())
    monkeypatch.setattr(app_main, "_build_hand_backend", lambda rs: None)
    summary = app_main.run(cfg, "video", "mujoco", duration_s=15.0, video=video, record=True)
    assert summary["rec_episodes"] >= 1 and summary["rec_dropped"] == 0.0
    (session,) = list((tmp_path / "rec").iterdir())
    ep = session / "episode_000000"
    meta = json.loads((ep / "meta.json").read_text("utf-8"))
    assert meta["state_source"] == "measured_sim" and "torso_yaw" not in meta["export_joints"]
    state = json.loads((ep / "state.jsonl").read_text("utf-8").splitlines()[0])
    assert state["absent"] == ["torso_yaw"] and state["source"] == "measured_sim"
    out = io.StringIO()
    with redirect_stdout(out):  # only the label filter widened: auto-arm leaves it unlabelled
        rc = ex.main([str(tmp_path / "rec"), "--dry-run", "--labels", "unlabelled"])
    plan = json.loads(out.getvalue())
    assert rc == 0, plan["rejected"]
    assert plan["features"]["observation.state"]["names"] == meta["export_joints"]
    assert plan["frames_total"] > 30


# ------------------------------------------------------------- R4-4 gripper
def test_gripper_joints_and_per_hand_g_are_recorded(tmp_path: Path) -> None:
    out = drive("mode_n_talos_gripper", "normal", tmp_path)
    ep = out["rec"].recorder.session_dir / "episode_000000"
    meta = json.loads((ep / "meta.json").read_text("utf-8"))
    assert {"r_gripper", "l_gripper"} <= set(meta["joint_order"])
    actions = [json.loads(x) for x in (ep / "action.jsonl").read_text("utf-8").splitlines()]
    assert {"r_gripper", "l_gripper"} <= set(actions[0]["positions"])
    steps = _steps(ep)
    g = steps[0]["gripper"]
    assert set(g) == {"r_gripper", "l_gripper"}
    assert set(g["r_gripper"]) == {"g", "r", "lost"} and 0.0 <= g["r_gripper"]["g"] <= 1.0


def test_gripper_sidecar_absent_when_the_gripper_is_off(tmp_path: Path) -> None:
    out = drive("mode_n_g1", "normal", tmp_path)
    steps = _steps(out["rec"].recorder.session_dir / "episode_000000")
    assert all(s["gripper"] is None for s in steps)


# ---------------------------------------------------------------------- F3
@pytest.mark.parametrize("key", ["f13", "nope", "ctrl+n", "é"])
def test_unknown_record_key_names_are_refused(key: str) -> None:
    cfg = load_config(PROFILE)
    cfg["recorder"]["keys"]["label_fail"] = key
    with pytest.raises(RecordingNotAllowedError, match="unknown hotkey name"):
        check_record_keys(parse_recorder_config(cfg), cfg["safety"], hotkeys=True)


def test_unknown_record_key_refused_before_anything_is_built(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cfg = tmp_path / "bad_keys.yaml"
    cfg.write_text(f"include:\n  - {PROFILE.as_posix()}\nrecorder:\n  keys:\n    start: f99\n",
                   encoding="utf-8")
    for name in ("_build_publisher", "_build_tracker", "_build_safety"):
        monkeypatch.setattr(app_main, name, lambda *a, _n=name, **k: pytest.fail(f"{_n} ran"))
    with pytest.raises(RecordingNotAllowedError, match="recorder.keys.start"):
        app_main.run(cfg, "mock", "mock", replay=FIXTURE, require_deadman=True, record=True)


# ---------------------------------------------------------------------- F5
def test_hardware_publishers_refuse_an_observer() -> None:
    from publisher.dynamixel_publisher import DynamixelPublisher
    from publisher.udp_publisher import UdpPublisherSkeleton
    from tests.test_dynamixel_publisher import _pub

    dxl = _pub(directions_validated=True)  # constructed only: no port is opened
    assert isinstance(dxl, DynamixelPublisher) and dxl._port_handler is None
    with pytest.raises(TypeError, match="simulator-only"):
        dxl.set_observer(lambda c: None)
    dxl.set_observer(None)  # clearing is always allowed
    udp = UdpPublisherSkeleton(host="127.0.0.1", port=9, rate_hz=100)
    with pytest.raises(TypeError, match="simulator-only"):
        udp.set_observer(lambda c: None)
    with pytest.raises(TypeError, match="simulator-only"):  # the base constructor path
        InterpolatingPublisherBase.__init__(dxl, rate_hz=50, observer=lambda c: None)
    cfg = load_config(PROFILE)
    rcfg = parse_recorder_config(cfg)
    for kind in ("mujoco", "mock"):  # the kind string claims a simulator: refused anyway
        with pytest.raises(RecordingNotAllowedError, match="DynamixelPublisher"):
            setup_recording(cfg, rcfg, PROFILE, tracker_kind="mock", tracker=NoCamera(),
                            publisher_kind=kind, publisher=dxl, safety=None, step=None)
    assert dxl._observer is None


# ---------------------------------------------------------------------- F7
def test_bundles_are_bounded_by_bytes(tmp_path: Path) -> None:
    color = np.zeros((48, 64, 3), np.uint8)  # 9216 bytes
    rec = Recorder(tmp_path / "s", {"joint_order": ["a"]}, queue_bytes=3 * color.nbytes)
    for k in range(5):
        rec.on_bundle(FrameBundle(frame_id=k, ts=float(k), color_bgr=color))
    assert rec.dropped["bundle"] == 2 and rec.dropped_by_bytes == 2
    assert rec.queued_bytes() == 3 * color.nbytes
    rec.start()  # the writer takes them out of the budget
    _wait(lambda: rec.queued_bytes() == 0)
    rec.on_bundle(FrameBundle(frame_id=9, ts=9.0, color_bgr=color))
    assert rec.dropped_by_bytes == 2
    assert rec.close(5.0)
    depth = np.zeros((48, 64), np.uint16)
    rec2 = Recorder(tmp_path / "t", {"joint_order": ["a"]},
                    queue_bytes=color.nbytes + depth.nbytes - 1)
    rec2.on_bundle(FrameBundle(frame_id=0, ts=0.0, color_bgr=color, depth_u16=depth))
    assert rec2.dropped_by_bytes == 1  # depth counts toward the budget


# --------------------------------------------- (a) DynamixelPublisher, fake bus
def _bus_sequence(monkeypatch: pytest.MonkeyPatch, pre_hook: bool, estop: bool) -> list[Any]:
    from tests.test_dynamixel_publisher import DXL_CENTER, _Bus, _bus_sdk, _pub

    with monkeypatch.context() as mp:
        bus = _Bus({1: DXL_CENTER, 2: DXL_CENTER})
        _bus_sdk(mp, bus)
        mp.setattr("publisher.dynamixel_publisher.time.monotonic", lambda: 100.0)
        if pre_hook:
            mp.setattr(InterpolatingPublisherBase, "set_target", _pre_hook_set_target)
        pub = _pub(directions_validated=True, on_exit="release")
        clock = [100.0]
        pub._clock = lambda: clock[0]
        safety = SafetyLayer(pub, SafetyConfig(watchdog_thread=False, allow_without_deadman=True),
                             clock=lambda: clock[0])
        safety.start()  # fake port open, torque enable, worker thread
        try:
            for k in range(15):
                for frac in (0.0, 0.5):
                    clock[0] = 100.0 + 0.02 * k + 0.01 * frac
                    if frac == 0.0:
                        safety.update(JointCommand(timestamp=clock[0],
                                                   positions={"a": 0.01 * k, "b": -0.02 * k},
                                                   source_frame_ts=clock[0]), 1.0)
                    _wait(lambda: (c := pub.current()) is not None and c.timestamp == clock[0])
            if estop:
                safety.trigger_estop("test")
                clock[0] += 0.01
                _wait(lambda: (c := pub.current()) is not None and c.timestamp == clock[0])
        finally:
            safety.stop()
        assert pub._observer is None and not pub.faulted
        out: list[Any] = []
        for e in bus.events:
            if not out or out[-1] != e:  # repeats of an unchanged goal (thread rate) collapse
                out.append(e)
        return out


@pytest.mark.parametrize("estop", [False, True])
def test_dynamixel_bus_writes_identical_with_the_hook_present_and_unset(
        monkeypatch: pytest.MonkeyPatch, estop: bool) -> None:
    hooked = _bus_sequence(monkeypatch, pre_hook=False, estop=estop)
    plain = _bus_sequence(monkeypatch, pre_hook=True, estop=estop)
    assert hooked == plain
    goals = [e for e in hooked if e[0] == "goal"]
    assert len(goals) > 15  # the interpolated motion reached the bus
    torque_off = [e for e in hooked if e[0] == "torque" and e[2] == 0]
    # on_exit=release turns torque off at stop, except after an E-stop (hold).
    assert (torque_off == []) is estop


# ---------------------------------------- (b) real PynputHotkey, fake listener
def test_esc_tap_during_an_episode_latches_estop_and_record_keys_stay_separate(
        tmp_path: Path, fake_key_state_platform: None) -> None:
    from tests.test_hw_safety_rr21 import _Hotkey, _Keyboard

    cfg = load_config(PROFILE)
    rcfg = parse_recorder_config(cfg)  # arm: key
    kb = _Keyboard()
    hk = _Hotkey(kb, keys=("space", "esc", "r", *rcfg.keys.values()))
    m = MockTracker(FIXTURE, loop=False)
    m._load()
    frames = list(m._frames)
    clock = [frames[0].timestamp]
    pub = SpyPublisher()
    scfg = build_safety_config(cfg, 1 / 60, with_hotkey=True, publisher_kind="mock")
    safety = SafetyLayer(pub, dataclasses.replace(scfg, watchdog_thread=False), hotkey=hk,
                         clock=lambda: clock[0])
    step = TeleopStep(cfg, safety, cycle_dt=1 / 30, publisher_kind="mock")
    consumed: list[str] = []

    class Spy:  # the recorder's view of the hotkey: which keys does it consume?
        def consume_press(self, key: str) -> bool:
            consumed.append(key)
            return hk.consume_press(key)

        def is_pressed(self, key: str) -> bool:
            return hk.is_pressed(key)

    rec = setup_recording(cfg, rcfg, PROFILE, tracker_kind="mock", tracker=NoCamera(),
                          publisher_kind="mock", publisher=pub, safety=safety, step=step,
                          hotkey=Spy(), session_dir=tmp_path / "hk",
                          clock=lambda: clock[0])
    rec.recorder.start()
    safety.start()
    step.start(clock[0])
    hk.press(kb, "space")  # deadman held throughout
    tapped = started_at = None
    for k, f in enumerate(frames):
        clock[0] = f.timestamp
        if k == 5:
            hk.press(kb, "n")  # arm (a tap between two samples)
            hk.release(kb, "n")
        if rec.machine.active and started_at is None:
            started_at = k
        if started_at is not None and k == started_at + 10:
            hk.press(kb, "esc")  # ESC tap between two samples
            hk.release(kb, "esc")
            tapped = k
        step.on_source_timeout(f.timestamp)
        res = step.on_frame(f, now=f.timestamp, gravity_up=None)
        rec.tick(f.timestamp, res, f)
        if tapped is not None:
            break
    safety.stop()
    rec.close(clock[0])
    assert started_at is not None and tapped is not None
    assert safety.estopped and safety.status()["estop_reason"] == "estop hotkey"
    assert [b.reason for b in rec.boundaries] == ["estop"]
    assert set(consumed) <= set(rcfg.keys.values())  # never a safety key
    assert {"space", "esc", "r"}.isdisjoint(consumed)
