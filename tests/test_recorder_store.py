"""WP1: raw episode store (round trip with / without depth, timestamps, drops,
shutdown bound, writer failure), the tracker bundle sinks, the MuJoCo state
cache, recorder config / policy checks."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

import app.main as app_main
from core.config import load_config
from core.types import JointCommand
from recorder.raw_store import Recorder
from recorder.session import (
    CommandedState,
    FeedbackSnapshotState,
    RecordingNotAllowedError,
    check_record_keys,
    check_record_policy,
    parse_recorder_config,
)
from tracker.camera_source import FrameBundle

REPO = Path(__file__).resolve().parent.parent
JOINTS = ["a", "b"]


class Clock:
    def __init__(self, t: float = 100.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


def _rec(tmp: Path, **kw: Any) -> Recorder:
    return Recorder(tmp / "s", {"joint_order": JOINTS, "camera": {"has_color": True}}, **kw)


def _bundle(k: int, ts: float, depth: bool) -> FrameBundle:
    color = np.zeros((24, 32, 3), np.uint8)
    color[..., 1] = 10 * k
    d = (np.arange(24 * 32, dtype=np.uint16).reshape(24, 32) * 37 + k) if depth else None
    return FrameBundle(frame_id=k, ts=ts, color_bgr=color, depth_u16=d,
                       intrinsics=(600.0, 601.0, 16.0, 12.0) if depth else None,
                       depth_scale=0.001 if depth else None)


def _cmd(t: float, a: float) -> JointCommand:
    return JointCommand(timestamp=t, positions={"a": a, "b": -a}, source_frame_ts=t - 0.01)


def _step(t: float, frame_ts: float | None, state: Any = None) -> dict[str, Any]:
    return {"t": t, "frame_ts": frame_ts, "stage": "cmd", "mean_confidence": 0.9,
            "raw_targets": {"a": 1.0}, "filtered": {"a": 0.5, "b": -0.5}, "state": state}


def _read(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x]


def _record_one(tmp: Path, depth: bool) -> tuple[Recorder, Path, list[FrameBundle]]:
    clock = Clock(9.0)
    rec = _rec(tmp, clock=clock, min_episode_s=0.05)
    rec.start()
    bundles = [_bundle(k, 10.0 + k / 30, depth) for k in range(3)]
    rec.on_command(_cmd(9.0, 0.1))  # before the episode: excluded
    rec.on_bundle(bundles[0])
    clock.t = 10.001
    rec.on_command(_cmd(10.0, 0.2))  # the start frame's own command (arrival >= t_start)
    rec.start_episode(0, {"t_start": 10.0})
    rec.put_step(_step(10.0, bundles[0].ts, {"t": 10.0005, "positions": {"a": 0.2, "b": -0.2},
                                             "source": "measured_sim"}))
    for k in (1, 2):
        rec.on_bundle(bundles[k])
        clock.t = bundles[k].ts + 0.001
        rec.on_command(_cmd(bundles[k].ts, 0.2 + k / 10))
        rec.put_step(_step(bundles[k].ts, bundles[k].ts))
    rec.put_step(_step(10.2, 10.19))  # its bundle never arrived (dropped upstream)
    rec.end_episode(0, {"t_end": 10.2, "outcome": "ended", "end_reason": "deadman_released",
                        "dropped_total": 0})
    assert rec.close(5.0)
    return rec, tmp / "s" / "episode_000000", bundles


@pytest.mark.parametrize("depth", [False, True])
def test_raw_store_round_trip(tmp_path: Path, depth: bool) -> None:
    rec, ep, bundles = _record_one(tmp_path, depth)
    meta = json.loads((ep / "meta.json").read_text(encoding="utf-8"))
    assert meta["status"] == "complete" and meta["label"] == "unlabelled"
    assert meta["counts"] == {"steps": 4, "actions": 3, "states": 1, "color_frames": 3,
                              "depth_frames": 3 if depth else 0, "steps_without_frame": 1}
    assert meta["duration_s"] == pytest.approx(0.2) and meta["too_short"] is False
    actions = _read(ep / "action.jsonl")
    assert [a["positions"]["a"] for a in actions] == [0.2, 0.30000000000000004, 0.4]
    assert actions[0]["t_arrival"] == 10.001 and actions[0]["source_frame_ts"] == 10.0 - 0.01
    steps = _read(ep / "steps.jsonl")
    assert [s["frame_id"] for s in steps] == [0, 1, 2, None]
    assert steps[0]["filtered"] == {"a": 0.5, "b": -0.5} and "state" not in steps[0]
    assert _read(ep / "state.jsonl") == [{"t": 10.0005, "positions": {"a": 0.2, "b": -0.2},
                                          "source": "measured_sim"}]
    frames = _read(ep / "frames.jsonl")
    assert [f["t"] for f in frames] == [b.ts for b in bundles]  # float64 exact
    assert all(f["clock"] == "host" and (f["width"], f["height"]) == (32, 24) for f in frames)
    for f, b in zip(frames, bundles, strict=True):
        img = cv2.imread(str(ep / f["color"]), cv2.IMREAD_COLOR)
        assert img.shape == b.color_bgr.shape
        assert np.abs(img.astype(int) - b.color_bgr.astype(int)).max() <= 3  # JPEG q95
        if depth:
            d = cv2.imread(str(ep / f["depth"]), cv2.IMREAD_UNCHANGED)
            assert d.dtype == np.uint16 and np.array_equal(d, b.depth_u16)  # lossless
            assert f["intrinsics"] == {"fx": 600.0, "fy": 601.0, "ppx": 16.0, "ppy": 12.0}
            assert f["depth_scale"] == 0.001
        else:
            assert f["depth"] is None and f["intrinsics"] is None and f["depth_scale"] is None
    assert (ep / "depth").is_dir() is depth  # no depth dir, no zero images, without depth
    session = json.loads((tmp_path / "s" / "session.json").read_text(encoding="utf-8"))
    assert session["closed"] is True and session["episodes"] == [0]
    assert rec.dropped_total() == 0


def test_label_after_end_and_before_finalize(tmp_path: Path) -> None:
    rec = _rec(tmp_path, min_episode_s=10.0)
    rec.start()
    for i in range(2):
        rec.start_episode(i, {"t_start": float(i)})
        if i == 1:
            rec.label_episode(1, "fail")  # arrives while open: applied at finalize
        rec.end_episode(i, {"t_end": i + 0.5, "outcome": "ended", "end_reason": "operator_stop"})
    rec.label_episode(0, "success")
    assert rec.close(5.0)
    metas = [json.loads((tmp_path / "s" / f"episode_{i:06d}" / "meta.json").read_text("utf-8"))
             for i in range(2)]
    assert [m["label"] for m in metas] == ["success", "fail"]
    assert all(m["too_short"] for m in metas)  # 0.5 s < min_episode_s


def test_full_queue_drops_newest_counts_and_never_blocks(tmp_path: Path) -> None:
    rec = _rec(tmp_path, queue_frames=2)  # writer not started: nothing is consumed
    t0 = time.perf_counter()
    for k in range(10):
        rec.on_command(_cmd(float(k), 0.0))
    rec.on_bundle(_bundle(0, 0.0, False))
    rec.put_step(_step(0.0, None))
    assert time.perf_counter() - t0 < 0.5
    assert rec.dropped == {"action": 8, "bundle": 1, "step": 1}
    rec.start_episode(0, {"t_start": 0.0})  # control items are never dropped
    rec.end_episode(0, {"t_end": 1.0})
    assert [i[0] for i in rec._q] == ["action", "action", "start", "end"]
    assert rec.last_action is not None and rec.last_action[1].timestamp == 9.0


def test_shutdown_flush_is_bounded_and_leaves_the_episode_incomplete(tmp_path: Path) -> None:
    rec = _rec(tmp_path, item_hook=lambda item: time.sleep(0.05))
    rec.start()
    rec.start_episode(0, {"t_start": 0.0})
    for k in range(200):
        rec.on_command(_cmd(float(k), 0.0))
    rec.end_episode(0, {"t_end": 1.0, "outcome": "ended", "end_reason": "x"})
    t0 = time.perf_counter()
    assert rec.close(0.3) is False
    assert time.perf_counter() - t0 < 0.3 + 0.2
    rec._thread.join(2.0)  # it aborts after its current item
    assert not rec._thread.is_alive()
    meta = json.loads((tmp_path / "s" / "episode_000000" / "meta.json").read_text("utf-8"))
    assert meta["status"] == "incomplete"


def test_writer_failure_stops_recording_only(tmp_path: Path) -> None:
    calls = []

    def hook(item: tuple[Any, ...]) -> None:
        calls.append(item[0])
        if item[0] == "step":
            raise OSError("no space left on device (injected)")

    rec = _rec(tmp_path, item_hook=hook)
    rec.start()
    rec.start_episode(0, {"t_start": 0.0})
    rec.put_step(_step(0.0, None))
    deadline = time.perf_counter() + 5.0
    while rec.failed is None and time.perf_counter() < deadline:
        time.sleep(0.01)
    assert isinstance(rec.failed, OSError)
    for k in range(5):  # producers carry on (discarded by the writer)
        rec.on_command(_cmd(float(k), 0.0))
    rec.end_episode(0, {"t_end": 1.0})
    assert rec.close(5.0)
    meta = json.loads((tmp_path / "s" / "episode_000000" / "meta.json").read_text("utf-8"))
    assert meta["status"] == "incomplete" and "injected" in meta["writer_error"]
    assert calls == ["start", "step"]  # nothing handled after the failure


def test_existing_session_dir_is_refused(tmp_path: Path) -> None:
    (tmp_path / "s").mkdir()
    with pytest.raises(FileExistsError):
        _rec(tmp_path).start()


# ---------------------------------------------------------------- state sources
def test_state_sources_are_tagged() -> None:
    rec = Recorder(Path("unused"), {"joint_order": JOINTS})
    cs = CommandedState(rec)
    assert cs.source == "commanded" and cs.sample() is None
    rec.on_command(_cmd(1.0, 0.3))
    t, pos = cs.sample()
    assert pos == {"a": 0.3, "b": -0.3}
    fb = FeedbackSnapshotState(lambda: (2.0, {"a": 0.1}))
    assert fb.source == "measured" and fb.sample() == (2.0, {"a": 0.1})


def test_mujoco_state_cache_only_when_enabled() -> None:
    from publisher.mujoco_publisher import MuJoCoPublisher

    pub = MuJoCoPublisher(REPO / "models" / "upperbody_sim.xml", gui=False)
    pub._load()
    cmd = JointCommand(timestamp=5.0, positions={"r_elbow": 0.4})
    pub._emit(cmd)
    assert pub.cached_joint_state() is None  # off by default
    pub.enable_state_cache()
    pub._clock = lambda: 7.5  # stamped when the stepped qpos is copied (F8)
    pub._emit(JointCommand(timestamp=6.0, positions={"r_elbow": 0.4}))
    t, pos = pub.cached_joint_state()
    assert t == 7.5 and pos == pub.current_joint_state()
    assert "torso_yaw" not in pos  # upperbody_sim has no torso joint (F2)


def test_mujoco_state_cache_error_never_reaches_emit() -> None:
    from publisher.mujoco_publisher import MuJoCoPublisher

    pub = MuJoCoPublisher(REPO / "models" / "upperbody_sim.xml", gui=False)
    pub._load()
    pub.enable_state_cache()

    def boom() -> dict[str, float]:
        raise RuntimeError("injected qpos read failure")

    pub._read_qpos_locked = boom  # type: ignore[method-assign]
    pub._emit(JointCommand(timestamp=1.0, positions={"r_elbow": 0.4}))  # does not raise
    pub._emit(JointCommand(timestamp=2.0, positions={"r_elbow": 0.4}))
    assert pub.state_cache_errors == 1 and pub.cached_joint_state() is None
    assert not pub._state_cache_on and not pub.faulted
    assert pub._data.ctrl[pub._actuator_idx["r_elbow"]] == 0.4  # the command was applied


# ------------------------------------------------------------------ bundle sinks
def test_camera_tracker_hands_the_bundle_with_its_frame() -> None:
    from tests.test_camera_source import FakeBody, FakeCapture, _webcam
    from tracker.camera_tracker import CameraTracker

    for with_sink in (False, True):
        got: list[FrameBundle] = []
        cap = FakeCapture([1, 2, 3])
        trk = CameraTracker(_webcam([cap]), FakeBody(), read_timeout_s=0.5)
        if with_sink:
            trk.bundle_sink = got.append
        trk.start()
        frames = []
        try:
            for f in trk.stream():  # the capture thread's published frames
                frames.append(f)
                if len(frames) == 3:
                    break
        finally:
            cap.hang.set()
            trk.stop()
        if with_sink:
            assert [b.ts for b in got] == [f.timestamp for f in frames]
            assert all(b.depth_u16 is None and b.intrinsics is None for b in got)
        else:
            assert got == [] and trk._pending_bundle is None


def test_realsense_bundle_with_fake_frames_and_unchanged_output() -> None:
    from tests.test_realsense_process_regression import _run_realsense

    plain, _, _, _ = _run_realsense(5)
    from tests import test_realsense_process_regression as reg
    from tracker.realsense_tracker import RealSenseTracker

    body, hand = reg._Body(), reg._Hand()
    trk = RealSenseTracker(body_backend=body, hand_backend=hand)
    trk._rs_pipeline = reg._Pipe()
    trk._rs_align = type("A", (), {"process": staticmethod(lambda f: f)})()
    trk._intr_params = (600.0, 600.0, 3.0, 2.0)
    got: list[FrameBundle] = []
    trk.bundle_sink = got.append
    frames = []
    for _ in range(5):
        f = trk._process_one()
        frames.append(f)
        if f is not None:
            trk._publish(f)
            assert trk.latest() is f  # a reader took it (the app's pump does)
    for a, b in zip(plain, frames, strict=True):  # the sink does not change the frames
        assert (a is None) == (b is None)
        if a is not None:
            assert a.confidence == b.confidence and a.operator_reacquired == b.operator_reacquired
            for k, v in a.keypoints.items():
                np.testing.assert_array_equal(v, b.keypoints[k])
    assert [b.ts for b in got] == [f.timestamp for f in frames if f is not None]
    assert [b.frame_id for b in got] == [1, 2, 3]
    for b, k in zip(got, (0, 1, 4), strict=True):
        assert b.depth_u16.dtype == np.uint16 and int(b.depth_u16[0, 0]) == 1000 + k
        assert int(b.color_bgr[0, 0, 0]) == 10 + k
        assert b.intrinsics == (600.0, 600.0, 3.0, 2.0) and b.depth_scale == 0.001


# ------------------------------------------------------------ config and policy
def test_recording_profiles_parse() -> None:
    for name in ("config/record_upperbody_sim.yaml", "config/record_g1.yaml",
                 "tests/fixtures/record_talos_gripper.yaml"):
        cfg = load_config(REPO / name)
        rc = parse_recorder_config(cfg)
        assert rc.fps == 30.0 and rc.queue_frames == 256 and rc.arm == "key"
        check_record_keys(rc, cfg["safety"], hotkeys=True)


@pytest.mark.parametrize(("patch", "match"), [
    ({"joint_order": []}, "joint_order"),
    ({"joint_order": ["a", "a"]}, "joint_order"),
    ({"queue_frames": 0}, "queue_frames"),
    ({"jpeg_quality": 101}, "jpeg_quality"),
    ({"fps": 0}, "fps"),
    ({"arm": "maybe"}, "arm"),
    ({"keys": {"start": "n"}}, "keys"),
    ({"max_stale_frac": 2}, "max_stale_frac"),
])
def test_bad_recorder_config_is_refused(patch: dict[str, Any], match: str) -> None:
    cfg = load_config(REPO / "config" / "record_upperbody_sim.yaml")
    cfg["recorder"].update(patch)
    with pytest.raises(ValueError, match=match):
        parse_recorder_config(cfg)
    with pytest.raises(ValueError, match="recorder: section"):
        parse_recorder_config({})


@pytest.mark.parametrize("key", ["space", "esc", "r", "y"])
def test_record_keys_must_not_overlap(key: str) -> None:
    cfg = load_config(REPO / "config" / "record_upperbody_sim.yaml")
    cfg["recorder"]["keys"]["start"] = key
    rc = parse_recorder_config(cfg)
    with pytest.raises(RecordingNotAllowedError, match="overlaps"):
        check_record_keys(rc, cfg["safety"], hotkeys=True)


def test_key_arming_needs_the_hotkey_backend() -> None:
    cfg = load_config(REPO / "config" / "record_upperbody_sim.yaml")
    with pytest.raises(RecordingNotAllowedError, match="arm: key"):
        check_record_keys(parse_recorder_config(cfg), cfg["safety"], hotkeys=False)


@pytest.mark.parametrize("kind", ["dynamixel", "udp"])
def test_record_is_simulator_only(kind: str, monkeypatch: pytest.MonkeyPatch,
                                  fake_key_state_platform: None) -> None:
    with pytest.raises(RecordingNotAllowedError, match="simulator-only"):
        check_record_policy(kind)
    for name in ("_build_publisher", "_build_tracker", "_load_config"):
        monkeypatch.setattr(app_main, name,
                            lambda *a, _n=name, **k: pytest.fail(f"{_n} reached"))
    with pytest.raises(RecordingNotAllowedError):
        app_main.run(REPO / "config" / "record_upperbody_sim.yaml", "mock", kind,
                     require_deadman=True, record=True)
    monkeypatch.setattr(sys, "argv", ["main", "--config", "x.yaml", "--publisher", kind,
                                      "--deadman", "--record"])
    with pytest.raises(SystemExit):
        app_main.main()

