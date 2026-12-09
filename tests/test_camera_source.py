"""WP6: RGB-only camera sources (webcam / video file) on the live tracker path.

No camera needed: the webcam is a fake ``cv2.VideoCapture``; the video file is
synthesised with cv2.VideoWriter (no clip is checked into the repo)."""

from __future__ import annotations

import copy
import logging
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

import app.main as app_main
from core.config import load_config
from core.safety import SafetyLayer
from tracker.body_backend import BodyDetection
from tracker.camera_source import (
    CameraSourceError,
    FrameBundle,
    FrozenFrameDetector,
    SourceEnded,
    VideoFileSource,
    WebcamSource,
)
from tracker.camera_tracker import (
    CameraTracker,
    DepthRequiredError,
    FrameIntervalWatch,
    check_depthless_pose_config,
)
from tracker.frame_tracker import PoseFrameTracker
from tracker.hand_backend import HandDetection
from tracker.mock_tracker import MockTracker

REPO_ROOT = Path(__file__).resolve().parent.parent
WEBCAM_CFG = REPO_ROOT / "config" / "webcam.yaml"
H, W = 48, 64


# ------------------------------------------------------------------ fakes
class FakeCapture:
    """cv2.VideoCapture stand-in. ``script`` per read: an int k -> frame k,
    False -> failed read, "hang" -> block until released (then a failed read),
    ("late", k) -> block until released, then frame k, ("same", k) -> the very
    same frame-k buffer every time, ("noise", seed) -> a static scene plus
    +-2 grey levels of sensor noise."""

    def __init__(self, script: list[Any], opened: bool = True, fps: float = 30.0,
                 pace: bool = True) -> None:
        self.script = list(script)
        self.opened = opened
        self.fps = fps
        self.pace = pace
        self.released = False
        self.hang = threading.Event()
        self.in_read = threading.Event()  # set while a read blocks on `hang`
        self.reads = 0
        self._same: dict[int, np.ndarray] = {}
        self._base = np.full((H, W, 3), 120, np.uint8)

    def isOpened(self) -> bool:  # noqa: N802 - cv2 API
        return self.opened

    def set(self, prop: int, value: float) -> bool:
        return True

    def get(self, prop: int) -> float:
        if prop == cv2.CAP_PROP_FPS:
            return self.fps
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            return float(W)
        if prop == cv2.CAP_PROP_FRAME_HEIGHT:
            return float(H)
        return 0.0

    def read(self) -> tuple[bool, Any]:
        self.reads += 1
        if not self.script:
            self.in_read.set()
            self.hang.wait(5.0)
            return False, None
        item = self.script.pop(0)
        if item == "hang":
            self.in_read.set()
            self.hang.wait(5.0)
            return False, None
        if item is False:
            return False, None
        if self.pace:
            time.sleep(1 / 30)  # a 30 fps camera
        if isinstance(item, tuple) and item[0] == "late":
            self.in_read.set()
            self.hang.wait(5.0)
            item = item[1]
        if isinstance(item, tuple) and item[0] == "same":
            if item[1] not in self._same:
                self._same[item[1]] = self._frame(item[1])
            return True, self._same[item[1]]
        if isinstance(item, tuple) and item[0] == "noise":
            rng = np.random.default_rng(int(item[1]))
            noise = rng.integers(-2, 3, size=self._base.shape)
            return True, np.clip(self._base.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        return True, self._frame(int(item))

    @staticmethod
    def _frame(k: int) -> np.ndarray:
        img = np.zeros((H, W, 3), np.uint8)
        img[..., 2] = k  # R channel (BGR) carries the frame number
        return img

    def release(self) -> None:
        self.released = True
        self.hang.set()


class FakeBody:
    """Returns the T-pose fixture; records what it was given."""

    def __init__(self) -> None:
        m = MockTracker(REPO_ROOT / "tests" / "fixtures" / "tpose.jsonl", loop=False)
        m._load()
        self.frame = m._frames[0]
        self.seen: list[tuple[int, int, Any]] = []
        self.cond = threading.Condition()
        self.started = self.stopped = False

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True

    def detect(self, rgb: np.ndarray, ts: int, depth: Any = None) -> BodyDetection:
        with self.cond:
            self.seen.append((int(rgb[0, 0, 0]), ts, depth))
            self.cond.notify_all()
        return BodyDetection(dict(self.frame.keypoints), dict(self.frame.confidence),
                             wrist_image_xy={"left": (0.4, 0.5), "right": (0.6, 0.5)})

    def wait_seen(self, n: int, timeout: float = 5.0) -> bool:
        with self.cond:
            return self.cond.wait_for(lambda: len(self.seen) >= n, timeout)

    def values(self) -> list[int]:
        with self.cond:
            return [r for r, _, _ in self.seen]


def _webcam(captures: list[FakeCapture], delays: dict[int, float] | None = None,
            **kw: Any) -> WebcamSource:
    """WebcamSource whose n-th open (0-based) returns captures[n], after
    ``delays[n]`` seconds (a slow driver open)."""
    it = iter(captures)
    calls = [0]

    def factory(_i: Any) -> FakeCapture:
        n = calls[0]
        calls[0] += 1
        if delays and n in delays:
            time.sleep(delays[n])
        return next(it)

    return WebcamSource(index=0, capture_factory=factory, **kw)


def _rgb_cfg() -> dict[str, Any]:
    cfg = load_config(WEBCAM_CFG)
    return app_main._tracker_pose_cfg(cfg, "webcam")


def _wait(pred: Any, timeout: float = 5.0) -> None:
    """Poll a condition owned by another thread (no event exists for it)."""
    deadline = time.perf_counter() + timeout
    while not pred():
        assert time.perf_counter() < deadline, "condition not reached"
        time.sleep(0.005)


# ------------------------------------------------- FrameBundle / tracker contract
def test_frame_bundle_without_depth_drives_the_tracker_to_skeleton_frames() -> None:
    cap = FakeCapture([1, 2, 3])
    body = FakeBody()
    trk = CameraTracker(_webcam([cap]), body_backend=body, read_timeout_s=0.5)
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
    assert [f.timestamp for f in frames] == sorted(f.timestamp for f in frames)
    # RGB order handed to the backend (R channel first), and never a depth image.
    assert [(r, d) for r, _, d in body.seen] == [(1, None), (2, None), (3, None)]
    assert set(frames[0].keypoints) == set(body.frame.keypoints)
    assert body.started and body.stopped and cap.released
    assert trk.intrinsics_params is None  # no calibrated intrinsics on a webcam
    assert not hasattr(trk, "latest_gravity_up")  # aligner falls back to the fixed config vector
    b = FrameBundle(frame_id=1, ts=1.0, color_bgr=np.zeros((2, 2, 3), np.uint8))
    assert b.depth_u16 is None and b.intrinsics is None and b.depth_scale is None and b.clock == "host"


def test_camera_tracker_and_realsense_tracker_use_the_same_pose_half_code() -> None:
    """R6-2: both trackers run PoseFrameTracker's inference / assembly code, not a
    copy (fails when a subclass overrides it); the RealSense output itself is
    pinned by tests/test_realsense_process_regression.py."""
    from tracker.realsense_tracker import RealSenseTracker

    for name in ("_skeleton_from_color", "_inject_hand_keypoints", "_publish", "latest"):
        shared = getattr(PoseFrameTracker, name)
        assert getattr(RealSenseTracker, name) is shared, name
        assert getattr(CameraTracker, name) is shared, name


def test_virtual_clock_and_non_monotonic_timestamps_are_refused() -> None:
    class Src:
        has_depth = False

        def __init__(self, bundles: list[FrameBundle]) -> None:
            self.bundles = bundles

        def read(self, timeout_s: float) -> FrameBundle:
            return self.bundles.pop(0)

        def describe(self) -> str:
            return "fake"

    img = np.zeros((H, W, 3), np.uint8)
    trk = CameraTracker(Src([FrameBundle(1, 1.0, img, clock="virtual")]), body_backend=FakeBody())
    with pytest.raises(RuntimeError, match="virtual"):
        trk._process_one()
    trk = CameraTracker(Src([FrameBundle(1, 2.0, img), FrameBundle(2, 2.0, img)]),
                        body_backend=FakeBody())
    assert trk._process_one() is not None
    with pytest.raises(RuntimeError, match="non-monotonic"):
        trk._process_one()


# ------------------------------------------------------- R6-4 / R6-10 refusals
def test_webcam_profile_passes_the_depthless_check() -> None:
    pose = _rgb_cfg()
    check_depthless_pose_config(pose, "webcam")
    assert pose["body_backend"] == "mediapipe" and pose["use_world_landmarks"] is True
    video = app_main._tracker_pose_cfg(load_config(WEBCAM_CFG), "video")
    check_depthless_pose_config(video, "video")


@pytest.mark.parametrize(("key", "value", "match"), [
    ("body_backend", "rtmpose", "rtmpose needs depth"),
    ("body_backend", "hmr2", "hmr2 metric scale"),
    ("use_world_landmarks", False, "use_world_landmarks: false"),
    ("enable_imu", True, "no IMU"),
    ("depth_lift", {"enabled": True}, "depth_lift is enabled"),
    ("depth_lift", {"window": 7}, "depth_lift is enabled"),  # enabled defaults to true
])
def test_depth_features_are_refused_on_an_rgb_source(key: str, value: Any, match: str) -> None:
    pose = _rgb_cfg()
    pose[key] = value
    with pytest.raises(DepthRequiredError, match=match):
        check_depthless_pose_config(pose, "webcam")


def test_depth_lift_disabled_is_accepted() -> None:
    pose = _rgb_cfg()
    pose["depth_lift"] = {"enabled": False, "window": 7}
    check_depthless_pose_config(pose, "webcam")


def test_build_tracker_refuses_rtmpose_before_any_backend_or_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """config/ubp.yaml (tracker.yaml: rtmpose + IMU + depth_lift) with --tracker
    webcam: refused, not silently switched to MediaPipe."""
    cfg = load_config(REPO_ROOT / "config" / "ubp.yaml")

    def boom(*a: Any, **k: Any) -> Any:
        raise AssertionError("must not be reached")

    monkeypatch.setattr(app_main, "_build_body_backend", boom)
    monkeypatch.setattr("tracker.camera_source.WebcamSource.__init__", boom)
    with pytest.raises(DepthRequiredError) as ei:
        app_main._build_tracker(cfg, "webcam", None, publisher_kind="mock")
    msg = str(ei.value)
    assert "rtmpose needs depth" in msg and "no IMU" in msg and "depth_lift is enabled" in msg


# ----------------------------------------------------- hardware start refusal
@pytest.mark.parametrize("kind", ["webcam", "video"])
@pytest.mark.parametrize("publisher", ["dynamixel", "udp"])
def test_rgb_source_is_simulator_only(
    monkeypatch: pytest.MonkeyPatch, kind: str, publisher: str
) -> None:
    def boom(*a: Any, **k: Any) -> Any:
        raise AssertionError("nothing may be built")

    for name in ("_build_tracker", "_build_publisher", "_load_config"):
        monkeypatch.setattr(app_main, name, boom)
    monkeypatch.setattr(app_main, "key_state_supported", lambda: True)
    monkeypatch.setattr(app_main, "platform_remote_session", lambda: False)
    with pytest.raises(app_main.SourceNotValidatedError, match="simulator-only"):
        app_main.run(WEBCAM_CFG, kind, publisher, require_deadman=True)
    for sim in ("mock", "mujoco", "pybullet"):
        app_main.check_source_policy(kind, sim)  # allowed
    app_main.check_source_policy("realsense", publisher)  # unchanged
    app_main.check_source_policy("mock", publisher)  # unchanged


@pytest.mark.parametrize("kind", ["webcam", "video"])
@pytest.mark.parametrize("publisher", ["dynamixel", "udp", None])
def test_build_tracker_itself_refuses_a_non_simulator_publisher(
    monkeypatch: pytest.MonkeyPatch, kind: str, publisher: str | None
) -> None:
    """Defence in depth: a script calling _build_tracker directly (without
    run()'s check) cannot build an RGB-only tracker for hardware."""
    def boom(*a: Any, **k: Any) -> Any:
        raise AssertionError("nothing may be built")

    monkeypatch.setattr(app_main, "_build_body_backend", boom)
    monkeypatch.setattr("tracker.camera_source.WebcamSource.__init__", boom)
    monkeypatch.setattr("tracker.camera_source.VideoFileSource.__init__", boom)
    cfg = load_config(WEBCAM_CFG)
    with pytest.raises(app_main.SourceNotValidatedError):
        app_main._build_tracker(cfg, kind, None, publisher_kind=publisher)


def test_config_tracker_type_selects_the_tracker_and_keeps_the_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R6-7: tracker.type (config/webcam.yaml: webcam) is used when --tracker is
    not given; the hardware refusal keys on that resolved kind, before any
    tracker / publisher is built. tracker.type realsense / mock is never used
    implicitly: mock, as before WP6 (F1)."""
    cfg = load_config(WEBCAM_CFG)
    assert app_main.resolve_tracker_kind(None, cfg) == ("webcam", "config")
    assert app_main.resolve_tracker_kind("video", cfg) == ("video", "cli")  # the CLI wins
    assert app_main.resolve_tracker_kind("realsense", cfg) == ("realsense", "cli")
    assert app_main.resolve_tracker_kind(None, {"tracker": {"type": "video"}}) == ("video", "config")
    assert app_main.resolve_tracker_kind(None, {"tracker": {}}) == ("mock", "default")
    assert app_main.resolve_tracker_kind(None, {}) == ("mock", "default")
    for implicit in ("realsense", "mock"):
        assert app_main.resolve_tracker_kind(None, {"tracker": {"type": implicit}}) == (
            "mock", "default")
    with pytest.raises(ValueError, match="unknown tracker"):
        app_main.resolve_tracker_kind(None, {"tracker": {"type": "kinect"}})

    def boom(*a: Any, **k: Any) -> Any:
        raise AssertionError("nothing may be built")

    for name in ("_build_tracker", "_build_publisher"):
        monkeypatch.setattr(app_main, name, boom)
    monkeypatch.setattr(app_main, "key_state_supported", lambda: True)
    monkeypatch.setattr(app_main, "platform_remote_session", lambda: False)
    with pytest.raises(app_main.SourceNotValidatedError, match="simulator-only"):
        app_main.run(WEBCAM_CFG, None, "dynamixel", require_deadman=True)


def _main_exit(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
               argv: list[str]) -> str:
    monkeypatch.setattr(app_main, "run", lambda **k: pytest.fail("run() reached"))
    monkeypatch.setattr(sys, "argv", ["main", *argv])
    with pytest.raises(SystemExit) as ei:
        app_main.main()
    assert ei.value.code == 2
    return capsys.readouterr().err


def test_cli_refuses_rgb_source_with_hardware_publisher(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    err = _main_exit(monkeypatch, capsys, ["--config", str(WEBCAM_CFG), "--tracker", "webcam",
                                           "--publisher", "dynamixel", "--deadman"])
    assert "simulator-only" in err
    # No --tracker: tracker.type webcam from the config is refused the same way.
    err = _main_exit(monkeypatch, capsys, ["--config", str(WEBCAM_CFG),
                                           "--publisher", "dynamixel", "--deadman"])
    assert "simulator-only" in err


def test_cli_video_and_replay_combinations(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    sim = ["--publisher", "mock", "--allow-no-deadman"]
    clip = tmp_path / "c.avi"
    clip.write_bytes(b"x")
    err = _main_exit(monkeypatch, capsys, ["--config", str(WEBCAM_CFG), "--tracker", "video",
                                           "--video", str(tmp_path / "nope.mp4"), *sim])
    assert "no such file" in err
    err = _main_exit(monkeypatch, capsys, ["--config", str(WEBCAM_CFG), "--tracker", "webcam",
                                           "--replay", str(clip), *sim])
    assert "--replay" in err
    err = _main_exit(monkeypatch, capsys, ["--config", str(WEBCAM_CFG), "--tracker", "video",
                                           "--replay", str(clip), "--video", str(clip), *sim])
    assert "--replay" in err
    err = _main_exit(monkeypatch, capsys, ["--config", str(WEBCAM_CFG), "--tracker", "mock",
                                           "--video", str(clip), *sim])
    assert "--video requires --tracker video" in err
    # tracker.type webcam (no --tracker) with --video: also refused.
    err = _main_exit(monkeypatch, capsys, ["--config", str(WEBCAM_CFG), "--video", str(clip),
                                           *sim])
    assert "--video requires --tracker video" in err
    got: dict[str, Any] = {}
    monkeypatch.setattr(app_main, "run", lambda **k: got.update(k))
    monkeypatch.setattr(sys, "argv", ["main", "--config", str(WEBCAM_CFG), *sim])
    app_main.main()
    assert got["tracker_kind"] == "webcam"


# ------------------------------------- F1: implicit tracker kind = HEAD (mock)
# Every repo profile whose tracker.type is realsense (tracker.yaml included by
# ubp / robot profiles; default.yaml; loose_visibility.yaml).
EXISTING_CFGS = ["ubp.yaml", "default.yaml", "g1.yaml", "loose_visibility.yaml", "apollo.yaml",
                 "booster_t1.yaml", "talos.yaml", "bench_first_teleop.yaml"]
FIXTURE = REPO_ROOT / "tests" / "fixtures" / "tpose.jsonl"


def _main_run_kwargs(monkeypatch: pytest.MonkeyPatch, argv: list[str]) -> dict[str, Any]:
    got: dict[str, Any] = {}
    monkeypatch.setattr(app_main, "run", lambda **k: got.update(k))
    monkeypatch.setattr(sys, "argv", ["main", *argv])
    app_main.main()
    return got


@pytest.mark.parametrize("name", EXISTING_CFGS)
def test_existing_configs_without_tracker_resolve_to_mock_as_at_head(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture, name: str,
) -> None:
    """HEAD: --tracker defaulted to mock. A config's tracker.type realsense must
    not open the live RealSense when --tracker is omitted (also not with a
    hardware publisher), and --replay is never silently ignored."""
    cfg_path = REPO_ROOT / "config" / name
    assert load_config(cfg_path)["tracker"].get("type") == "realsense"  # the risky case
    sim = ["--publisher", "mock", "--allow-no-deadman"]
    with caplog.at_level(logging.INFO, logger="app.main"):
        got = _main_run_kwargs(monkeypatch, ["--config", str(cfg_path), "--replay",
                                             str(FIXTURE), *sim])
    assert got["tracker_kind"] == "mock" and got["replay"] == FIXTURE
    assert "tracker: mock (from default)" in [r.getMessage() for r in caplog.records]
    # Without --replay (jsonl_path null): a parser error, run() never reached.
    err = _main_exit(monkeypatch, capsys, ["--config", str(cfg_path), *sim])
    assert "mock tracker requires --replay" in err
    hw = ["--publisher", "dynamixel", "--deadman"]
    assert _main_run_kwargs(monkeypatch, ["--config", str(cfg_path), "--replay", str(FIXTURE),
                                          *hw])["tracker_kind"] == "mock"
    got = _main_run_kwargs(monkeypatch, ["--config", str(cfg_path), "--tracker", "realsense", *hw])
    assert got["tracker_kind"] == "realsense"  # only explicitly
    # --replay with a non-mock kind: a parser error, never ignored.
    for argv in (["--tracker", "realsense", *sim], ["--tracker", "realsense", *hw],
                 ["--tracker", "webcam", *sim]):
        err = _main_exit(monkeypatch, capsys, ["--config", str(cfg_path), "--replay",
                                               str(FIXTURE), *argv])
        assert "--replay is the mock tracker's JSONL input" in err, argv


def test_webcam_profile_without_tracker_selects_webcam_and_refuses_replay(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    sim = ["--publisher", "mock", "--allow-no-deadman"]
    with caplog.at_level(logging.INFO, logger="app.main"):
        assert _main_run_kwargs(monkeypatch, ["--config", str(WEBCAM_CFG), *sim])[
            "tracker_kind"] == "webcam"
    assert "tracker: webcam (from config)" in [r.getMessage() for r in caplog.records]
    err = _main_exit(monkeypatch, capsys, ["--config", str(WEBCAM_CFG), "--replay", str(FIXTURE),
                                           *sim])
    assert "refused with tracker webcam (from config" in err
    with caplog.at_level(logging.INFO, logger="app.main"):
        _main_run_kwargs(monkeypatch, ["--config", str(WEBCAM_CFG), "--tracker", "mock",
                                       "--replay", str(FIXTURE), *sim])
    assert "tracker: mock (from cli)" in [r.getMessage() for r in caplog.records]


def test_run_without_tracker_is_mock_and_refuses_without_replay_as_at_head(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    """run() with tracker_kind None (programmatic): the kind is mock (as at HEAD,
    where --tracker defaulted to mock), never the RealSense, also with a
    hardware publisher. Without a replay (jsonl_path null in these configs) it
    is refused before any tracker or publisher is built; replay with a non-mock
    kind is refused before anything is built."""
    def boom(*a: Any, **k: Any) -> Any:
        raise AssertionError("must not be built")

    class Built(Exception):
        pass

    real_build = app_main._build_tracker
    built: list[tuple[str, Any]] = []

    def recording_build(cfg: dict[str, Any], kind: str, replay: Any, **kw: Any) -> Any:
        tracker = real_build(cfg, kind, replay, **kw)
        built.append((kind, tracker))
        raise Built  # stop before the publisher

    monkeypatch.setattr(app_main, "_build_tracker", recording_build)
    monkeypatch.setattr(app_main, "_build_publisher", boom)
    monkeypatch.setattr("tracker.realsense_tracker.RealSenseTracker.__init__", boom)
    monkeypatch.setattr(app_main, "key_state_supported", lambda: True)
    monkeypatch.setattr(app_main, "platform_remote_session", lambda: False)
    for name in ("default.yaml", "ubp.yaml"):
        cfg_path = REPO_ROOT / "config" / name
        built.clear()
        with caplog.at_level(logging.INFO, logger="app.main"):
            with pytest.raises(FileNotFoundError, match="mock tracker requires --replay"):
                app_main.run(cfg_path, None, "dynamixel", require_deadman=True)
        assert "tracker: mock (from default)" in [r.getMessage() for r in caplog.records]
        assert built == []  # refused before the tracker (and the publisher) is built
        with caplog.at_level(logging.INFO, logger="app.main"):
            with pytest.raises(Built):
                app_main.run(cfg_path, None, "dynamixel", replay=FIXTURE, require_deadman=True)
        assert built[0][0] == "mock" and isinstance(built[0][1], MockTracker)
        assert built[0][1]._path == FIXTURE
        with pytest.raises(ValueError, match="refused with tracker realsense"):
            app_main.run(cfg_path, "realsense", "dynamixel", replay=FIXTURE,
                         require_deadman=True)
        with pytest.raises(Built):
            app_main.run(cfg_path, None, "mock", replay=FIXTURE)
        assert built[-1][0] == "mock" and built[-1][1]._path == FIXTURE
    # A nonexistent --replay: the same FileNotFoundError, before anything is built.
    monkeypatch.setattr(app_main, "_build_tracker", boom)
    with pytest.raises(FileNotFoundError, match="mock tracker requires --replay"):
        app_main.run(REPO_ROOT / "config" / "default.yaml", None, "dynamixel",
                     replay=REPO_ROOT / "nope.jsonl", require_deadman=True)


def test_webcam_profile_with_hardware_publisher_is_refused_before_anything_opens(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    def boom(*a: Any, **k: Any) -> Any:
        raise AssertionError("nothing may be opened")

    real_run = app_main.run  # _main_exit replaces app_main.run
    monkeypatch.setattr("tracker.camera_source._default_capture", boom)
    monkeypatch.setattr(app_main, "_build_publisher", boom)
    monkeypatch.setattr(app_main, "_build_tracker", boom)
    err = _main_exit(monkeypatch, capsys, ["--config", str(WEBCAM_CFG), "--publisher",
                                           "dynamixel", "--deadman"])
    assert "simulator-only" in err
    monkeypatch.setattr(app_main, "key_state_supported", lambda: True)
    monkeypatch.setattr(app_main, "platform_remote_session", lambda: False)
    with pytest.raises(app_main.SourceNotValidatedError):
        real_run(WEBCAM_CFG, None, "dynamixel", require_deadman=True)


def test_webcam_profile_leaves_realsense_and_mock_timing_as_default() -> None:
    """F5: config/webcam.yaml changes no safety.* key; its webcam timeout lives
    under tracker.webcam and is applied only for webcam / video."""
    web, default = load_config(WEBCAM_CFG), load_config(REPO_ROOT / "config" / "default.yaml")
    assert web["safety"] == default["safety"]
    assert web["safety"]["source_timeout_s"] is None
    for kind in ("webcam", "video"):
        cfg = copy.deepcopy(web)
        app_main._apply_source_timeout(cfg, kind)
        assert cfg["safety"]["source_timeout_s"] == pytest.approx(0.18)


def test_webcam_profile_run_as_mock_keeps_the_default_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = _recording_step(monkeypatch)
    app_main.run(WEBCAM_CFG, "mock", "mock", replay=FIXTURE, duration_s=0.2)

    class NoFrames:  # stands in for the RealSense (no camera here)
        def start(self) -> None: ...
        def stop(self) -> None: ...
        def stream(self) -> Any:
            return iter(())

    monkeypatch.setattr(app_main, "_build_tracker", lambda *a, **k: NoFrames())
    app_main.run(WEBCAM_CFG, "realsense", "mock", duration_s=0.2)
    assert len(seen) == 2
    for cycle, timeout in seen:
        assert cycle == pytest.approx(1 / 30)  # tracker.realsense.fps, as at HEAD
        assert timeout == pytest.approx(2 / 30)  # 2 x cycle default, not the webcam 0.18 s


# ---------------------------------------------------------- config validation
@pytest.mark.parametrize(("key", "value", "match"), [
    ("read_timeout_s", float("nan"), "read_timeout_s must be finite"),
    ("read_timeout_s", 0, "read_timeout_s must be finite"),
    ("open_timeout_s", -1.0, "open_timeout_s must be finite"),
    ("open_timeout_s", float("inf"), "open_timeout_s must be finite"),
    ("read_timeout_s", "soon", "read_timeout_s must be a number"),
    ("fps", float("inf"), "fps must be finite"),
    ("fps", 0, "fps must be finite"),
    ("width", 0, "width must be >= 1"),
    ("height", 480.5, "integer tracker.webcam.height"),
    ("fail_limit", 0, "fail_limit must be >= 1"),
    ("frozen_frames", 0, "frozen_frames must be >= 1"),
    ("frozen_tolerance", -1, "frozen_tolerance must be finite"),
    ("frozen_history", 0, "frozen_history must be >= 1"),
    ("index", -1, "index must be >= 0"),
    ("min_fps", 0, "min_fps must be finite"),
])
def test_webcam_source_config_is_validated(key: str, value: Any, match: str) -> None:
    cfg = load_config(WEBCAM_CFG)
    cfg["tracker"]["webcam"][key] = value
    with pytest.raises(ValueError, match=match) as ei:
        app_main._build_tracker(cfg, "webcam", None, publisher_kind="mock")
    assert "register" not in str(ei.value)


@pytest.mark.parametrize("fps", [1, 14.9, 61, 240])
def test_requested_webcam_fps_outside_the_bounds_is_refused_before_opening(
    monkeypatch: pytest.MonkeyPatch, fps: float
) -> None:
    opened: list[Any] = []
    monkeypatch.setattr("tracker.camera_source._default_capture", lambda a: opened.append(a))
    cfg = load_config(WEBCAM_CFG)
    cfg["tracker"]["webcam"]["fps"] = fps
    with pytest.raises(ValueError, match=r"outside tracker.webcam.min_fps / max_fps \[15, 60\]"):
        app_main._build_tracker(cfg, "webcam", None, publisher_kind="mock")
    assert opened == []


@pytest.mark.parametrize(("lo", "hi", "ok"), [
    (1, 60, False),  # min_fps 1: 1 s cycle, 4 s watchdog -> refused
    (9.9, 60, False),
    (10, 60, True),  # the hard floor itself
    (15, 61, False),
    (15, 240, False),
    (20, 30, True),  # narrowing is allowed
])
def test_fps_hard_limits_cannot_be_widened_from_the_config(
    monkeypatch: pytest.MonkeyPatch, lo: float, hi: float, ok: bool
) -> None:
    """F4: [FPS_HARD_MIN, FPS_HARD_MAX] = [10, 60] in code; min_fps / max_fps
    only narrow it. Refused before any device is opened."""
    assert (app_main.FPS_HARD_MIN, app_main.FPS_HARD_MAX) == (10.0, 60.0)
    opened: list[Any] = []
    monkeypatch.setattr("tracker.camera_source._default_capture", lambda a: opened.append(a))
    cfg = load_config(WEBCAM_CFG)
    cfg["tracker"]["webcam"].update(min_fps=lo, max_fps=hi, fps=max(lo, 20))
    if ok:
        app_main._build_tracker(cfg, "webcam", None, publisher_kind="mock")
        assert app_main._fps_bounds(cfg["tracker"]["webcam"], "webcam") == (lo, hi)
    else:
        with pytest.raises(ValueError, match=r"widen the hard limits \[10, 60\]"):
            app_main._build_tracker(cfg, "webcam", None, publisher_kind="mock")
    assert opened == []


# ------------------------------------------------------------- R6-6 source loss
def test_stalled_webcam_yields_no_frames_and_never_repeats_one() -> None:
    cap = FakeCapture([1, 2, "hang"])
    src = _webcam([cap])
    src.start(timeout_s=1.0)
    try:
        got = [src.read(1.0), src.read(1.0)]
        t0 = time.perf_counter()
        nothing = src.read(0.2)
        waited = time.perf_counter() - t0
    finally:
        cap.hang.set()  # let the "driver" return so the grabber can exit
        src.stop()
    assert [int(b.color_bgr[0, 0, 2]) for b in got] == [1, 2]
    assert got[0].ts < got[1].ts and got[0].frame_id < got[1].frame_id
    assert nothing is None and 0.15 <= waited <= 1.0  # bounded wait, no stale replay


def test_tracker_publishes_nothing_new_while_the_webcam_is_stalled() -> None:
    cap = FakeCapture([1, 2, 3, "hang"])
    src = _webcam([cap])
    empty_reads = threading.Semaphore(0)
    real_read = src.read

    def counting_read(timeout_s: float) -> Any:
        b = real_read(timeout_s)
        if b is None:
            empty_reads.release()
        return b

    src.read = counting_read  # type: ignore[method-assign]
    body = FakeBody()
    trk = CameraTracker(src, body_backend=body, read_timeout_s=0.05)
    trk.start()
    try:
        assert body.wait_seen(3)
        assert cap.in_read.wait(5.0)  # the driver is now stalled
        for _ in range(2):  # drain read timeouts that may predate the stall
            assert empty_reads.acquire(timeout=5.0)
        first = trk.latest()
        assert first is not None
        for _ in range(4):  # 4 more read timeouts while stalled
            assert empty_reads.acquire(timeout=5.0)
        assert trk.latest() is first  # nothing new published, nothing re-stamped
        assert body.values() == [1, 2, 3]
    finally:
        cap.hang.set()
        trk.stop()


def test_unplugged_webcam_raises_then_reconnects_with_backoff() -> None:
    lost = FakeCapture([1, False, False, False])
    refused = FakeCapture([], opened=False)
    back = FakeCapture([5, 6, "hang"])
    body = FakeBody()
    trk = CameraTracker(_webcam([lost, refused, back], fail_limit=3), body_backend=body,
                        read_timeout_s=0.2, open_timeout_s=1.0)
    trk.start()
    try:
        assert body.wait_seen(3)
    finally:
        back.hang.set()
        trk.stop()
    assert body.values() == [1, 5, 6]
    assert trk.reconnects == 1 and trk.reopen_failures == 1
    assert lost.released and refused.released


def test_reopen_that_times_out_keeps_retrying_and_the_late_open_is_released() -> None:
    """Review item 1: the second open is slower than open_timeout_s. The source
    stays in its error state (the tracker retries with backoff instead of
    reading None forever); the late open is released and never read; a later
    open succeeds."""
    lost = FakeCapture([1, False, False, False])
    slow = FakeCapture([7, 7, 7])  # opened 0.8 s late: must never be read
    back = FakeCapture([5, 6, "hang"])
    src = _webcam([lost, slow, back], delays={1: 0.8}, fail_limit=3)
    body = FakeBody()
    trk = CameraTracker(src, body_backend=body, read_timeout_s=0.1, open_timeout_s=0.3)
    trk.start()
    try:
        assert body.wait_seen(3, timeout=10.0)
    finally:
        back.hang.set()
        trk.stop()
    assert body.values() == [1, 5, 6]
    assert slow.released and slow.reads == 0
    assert trk.reconnects == 1 and trk.reopen_failures >= 1


def test_a_grabber_blocked_in_the_driver_never_coexists_with_a_new_one() -> None:
    """Review item 2: stop() cannot join a grabber blocked in cap.read; start()
    is refused while it is alive; when the driver returns late with a frame the
    old grabber releases its capture and writes nothing; then a new generation
    starts and only its frames are delivered."""
    old = FakeCapture([1, ("late", 99)])
    new = FakeCapture([2, 3, "hang"])
    src = _webcam([old, new], join_timeout_s=0.05)
    src.start(1.0)
    try:
        assert int(src.read(1.0).color_bgr[0, 0, 2]) == 1
        assert old.in_read.wait(5.0)
        src.stop()  # join times out: the grabber is still inside cap.read
        with pytest.raises(CameraSourceError, match="still blocked"):
            src.start(1.0)
        with pytest.raises(CameraSourceError):
            src.read(0.05)  # the refused start leaves the error state
        old.hang.set()  # the driver returns frame 99 to the retired grabber
        _wait(lambda: old.released and not any(g.thread is not None and g.thread.is_alive()
                                                for g in src._stale))
        src.start(1.0)
        got = [int(src.read(1.0).color_bgr[0, 0, 2]) for _ in range(2)]
    finally:
        new.hang.set()
        src.stop()
    assert got == [2, 3]  # frame 99 was never handed out
    assert src.opens == 2


def test_backoff_resets_only_after_a_frame_is_published_after_reconnect() -> None:
    """Review item 3: a camera that opens but never delivers keeps doubling the
    backoff (no open/close loop every ~0.2 s); it returns to 0.1 s only once a
    frame was published after a reconnect."""
    caps = [
        FakeCapture([1, False, False]),
        FakeCapture([False, False], pace=False),  # opens, never delivers
        FakeCapture([False, False], pace=False),  # opens, never delivers
        FakeCapture([5, False, False]),  # delivers one frame, then is lost again
        FakeCapture([6, "hang"]),
    ]
    body = FakeBody()
    trk = CameraTracker(_webcam(caps, fail_limit=2), body_backend=body, read_timeout_s=0.1,
                        open_timeout_s=1.0)
    waits: list[float] = []
    real_wait = trk._stop.wait

    def recording_wait(timeout: float | None = None) -> bool:
        waits.append(float(timeout or 0.0))
        return real_wait(timeout)

    trk._stop.wait = recording_wait  # type: ignore[method-assign]
    trk.start()
    try:
        assert body.wait_seen(3, timeout=10.0)
        before_stop = list(waits)  # releasing the last capture fails it once more
    finally:
        caps[-1].hang.set()
        trk.stop()
    assert body.values() == [1, 5, 6]
    assert before_stop == [0.1, 0.2, 0.4, 0.1], before_stop
    assert trk.reconnects == 4


def test_webcam_open_failure_refuses_start() -> None:
    trk = CameraTracker(_webcam([FakeCapture([], opened=False)]), body_backend=FakeBody())
    with pytest.raises(CameraSourceError, match="cannot open"):
        trk.start()
    assert not trk._body_backend.started


# ---------------------------------------------------------- frozen frames
def test_frozen_detector_trips_on_bit_identical_frames_not_on_sensor_noise() -> None:
    rng = np.random.default_rng(3)
    base = np.full((480, 640, 3), 90, np.int16)
    det = FrozenFrameDetector(frames=3, tolerance=0)
    noisy = [np.clip(base + rng.integers(-2, 3, base.shape), 0, 255).astype(np.uint8)
             for _ in range(60)]
    assert not any(det.check(f) for f in noisy) and det.events == 0
    same = noisy[-1]
    flags = [det.check(same) for _ in range(6)]
    assert flags == [False, False, True, True, True, True] and det.events == 1
    assert det.check(noisy[0]) is False and det.repeats == 0  # a new frame ends it


@pytest.mark.parametrize("cycle_len", [2, 3, 8])
def test_frozen_detector_trips_on_a_driver_cycling_old_buffers(cycle_len: int) -> None:
    """F2: a stalled driver handing out N old buffers in turn (A, B, C, A, B,
    C, ...) never repeats the previous frame, but every frame repeats a recent
    one: caught with the default history 8 (N <= 8). The previous-frame-only
    comparison (history 1) never flags it."""
    rng = np.random.default_rng(cycle_len)
    bufs = [rng.integers(0, 256, (480, 640, 3)).astype(np.uint8) for _ in range(cycle_len)]
    stream = [bufs[k % cycle_len] for k in range(cycle_len * 4)]
    det = FrozenFrameDetector(frames=3, tolerance=0)
    assert det.history == 8
    flags = [det.check(f) for f in stream]
    # The first cycle is new; repeats from the second on, flagged from the 3rd repeat.
    assert flags[:cycle_len + 2] == [False] * (cycle_len + 2)
    assert all(flags[cycle_len + 2:]) and det.events == 1
    old = FrozenFrameDetector(frames=3, tolerance=0, history=1)
    assert not any(old.check(f) for f in stream) and old.events == 0


def test_frozen_detector_history_keeps_a_noisy_static_scene_live() -> None:
    """With history 8 a noisy static scene still never matches any recent frame."""
    rng = np.random.default_rng(7)
    base = np.full((480, 640, 3), 90, np.int16)
    det = FrozenFrameDetector(frames=3, tolerance=0, history=8)
    frames = [np.clip(base + rng.integers(-2, 3, base.shape), 0, 255).astype(np.uint8)
              for _ in range(120)]
    assert not any(det.check(f) for f in frames) and det.events == 0


def test_noise_free_identical_scene_is_treated_as_frozen_fail_safe() -> None:
    """Documented: a noise-free identical image (lens cap on a flat-black
    sensor, a virtual camera placeholder), even in separate buffers, counts as
    frozen -> no new frames -> D8 source loss (fail-safe)."""
    det = FrozenFrameDetector(frames=3, tolerance=0)
    flags = [det.check(np.zeros((480, 640, 3), np.uint8)) for _ in range(5)]
    assert flags == [False, False, False, True, True] and det.events == 1
    with pytest.raises(ValueError, match="history must be >= 1"):
        FrozenFrameDetector(history=0)


def test_webcam_drops_a_cycling_frozen_driver() -> None:
    cap = FakeCapture([1, *([2, 3, 4] * 3), "hang"])
    src = _webcam([cap])
    src.start(1.0)
    got: list[int] = []
    try:
        while (b := src.read(0.5)) is not None:
            got.append(int(b.color_bgr[0, 0, 2]))
    finally:
        cap.hang.set()
        src.stop()
    # 1, 2, 3, 4 new; 2, 3 delivered as repeats 1-2; 4 (3rd repeat) on are dropped.
    assert got == [1, 2, 3, 4, 2, 3]
    assert src.frozen_events == 1 and src.frozen_dropped == 4


def test_webcam_drops_frozen_frames_so_source_loss_fires() -> None:
    cap = FakeCapture([1, *[("same", 9)] * 8, "hang"])
    src = _webcam([cap])
    src.start(1.0)
    got: list[int] = []
    try:
        while (b := src.read(0.5)) is not None:  # None: nothing new for 0.5 s
            got.append(int(b.color_bgr[0, 0, 2]))
    finally:
        cap.hang.set()
        src.stop()
    # frame 1, the first "9" and its first 2 repeats; the later repeats are dropped.
    assert got == [1, 9, 9, 9]
    assert src.frozen_events == 1 and src.frozen_dropped == 5


def test_webcam_static_scene_with_sensor_noise_is_not_frozen() -> None:
    n = 12
    cap = FakeCapture([("noise", k) for k in range(n)] + ["hang"])
    src = _webcam([cap])
    src.start(1.0)
    got = 0
    try:
        for _ in range(n):
            assert src.read(1.0) is not None
            got += 1
    finally:
        cap.hang.set()
        src.stop()
    assert got == n and src.frozen_events == 0 and src.frozen_dropped == 0


# ------------------------------------------------- frame interval vs timeout
def test_frame_interval_watch_warns_on_p95_above_the_timeout_rate_limited() -> None:
    w = FrameIntervalWatch(limit_s=0.25, every_s=10.0, min_samples=30, check_every=15)
    ts = 0.0
    assert all(w.add(ts := ts + 0.1) is None for _ in range(100))  # 100 ms < 250 ms
    # 0.3 s intervals: the rolling p95 crosses 0.25 s after 6 of them (window 105).
    hits = [p for _ in range(30) if (p := w.add(ts := ts + 0.3)) is not None]
    assert len(hits) == 1 and 0.25 < hits[0] <= 0.3
    # Rate limit: the next warning only >= 10 s (of frame time) later.
    hits = [p for _ in range(40) if (p := w.add(ts := ts + 0.3)) is not None]
    assert len(hits) == 1 and hits[0] == pytest.approx(0.3) and w.warnings == 2


def test_tracker_logs_the_slow_frame_interval(caplog: pytest.LogCaptureFixture) -> None:
    class Src:
        has_depth = False

        def __init__(self) -> None:
            self.k = 0

        def read(self, timeout_s: float) -> FrameBundle:
            self.k += 1
            return FrameBundle(self.k, 0.4 * self.k, np.zeros((H, W, 3), np.uint8))

        def describe(self) -> str:
            return "slow"

    trk = CameraTracker(Src(), body_backend=FakeBody())  # type: ignore[arg-type]
    trk.interval_watch = FrameIntervalWatch(limit_s=0.25, min_samples=5, check_every=5)
    with caplog.at_level(logging.WARNING, logger="tracker.camera_tracker"):
        for _ in range(12):
            trk._process_one()
    msgs = [r.getMessage() for r in caplog.records if "frame interval p95" in r.getMessage()]
    assert len(msgs) == 1 and "400 ms exceeds safety.source_timeout_s 250 ms" in msgs[0]


# ------------------------------------------------- nominal fps -> control cycle
def _recording_step(monkeypatch: pytest.MonkeyPatch) -> list[tuple[float, float]]:
    seen: list[tuple[float, float]] = []
    real = app_main.TeleopStep

    class Step(real):  # type: ignore[misc, valid-type]
        def __init__(self, *a: Any, **kw: Any) -> None:
            super().__init__(*a, **kw)
            seen.append((self.cycle_dt, self.source_timeout_s))

    monkeypatch.setattr(app_main, "TeleopStep", Step)
    return seen


def _patched_cfg(monkeypatch: pytest.MonkeyPatch, **rgb: Any) -> dict[str, Any]:
    """config/webcam.yaml with ``rgb`` set in tracker.webcam and tracker.video,
    served to app_main.run (None values are kept: e.g. cycle_fps=None)."""
    cfg = load_config(WEBCAM_CFG)
    for kind in ("webcam", "video"):
        cfg["tracker"][kind].update(rgb)
    monkeypatch.setattr(app_main, "_load_config", lambda p: copy.deepcopy(cfg))
    return cfg


def _fake_webcam_tracker(monkeypatch: pytest.MonkeyPatch, reported: float
                         ) -> tuple[FakeCapture, CameraTracker]:
    cap = FakeCapture(list(range(1, 60)), fps=reported)
    trk = CameraTracker(_webcam([cap]), body_backend=FakeBody(), read_timeout_s=0.1)
    monkeypatch.setattr(app_main, "_build_tracker", lambda cfg, kind, replay, **kw: trk)
    return cap, trk


def test_shipped_webcam_profile_timing_chain() -> None:
    """G: the arithmetic written in config/webcam.yaml, recomputed from the
    real constants (default.yaml safety, main.loop_rate_hz)."""
    cfg = load_config(WEBCAM_CFG)
    web, s = cfg["tracker"]["webcam"], cfg["safety"]
    assert web["fps"] == 30 and web["cycle_fps"] == 15 and web["source_timeout_s"] == 0.18
    cycle = max(1.0 / float(cfg["main"]["loop_rate_hz"]), 1.0 / web["cycle_fps"])
    watchdog = int(s["watchdog_factor"]) * cycle
    timeout = web["source_timeout_s"]
    assert cycle == pytest.approx(0.0667, abs=1e-4) and watchdog == pytest.approx(0.2667, abs=1e-4)
    assert watchdog - (timeout + cycle) == pytest.approx(0.020, abs=1e-6)  # >= ~20 ms margin
    assert timeout > 0.1591  # measured delivered-interval p99 (2026-12-10)
    assert timeout >= 2.0 * cycle  # no "below 2 frame intervals" warning
    assert timeout < s["hold_after_loss_s"]
    grace, ramp, estop = s["loss_grace_period_s"], s["ramp_to_safe_s"], s["source_estop_s"]
    assert estop == 3.0
    assert timeout + grace + cycle + ramp == pytest.approx(2.247, abs=1e-3) and \
        timeout + grace + cycle + ramp < estop
    hold = s["hold_after_loss_s"]
    assert hold + grace + cycle + ramp == pytest.approx(2.567, abs=1e-3) and \
        hold + grace + cycle + ramp < estop


def test_webcam_profile_runs_the_control_cycle_at_cycle_fps(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    """G: the camera reports 30 fps (and keeps grabbing at 30, newest frame
    wins); the control cycle is tracker.webcam.cycle_fps 15 and the D8 timeout
    tracker.webcam.source_timeout_s 0.18 s."""
    _fake_webcam_tracker(monkeypatch, 30.0)
    seen = _recording_step(monkeypatch)
    with caplog.at_level(logging.INFO, logger="app.main"):
        app_main.run(WEBCAM_CFG, "webcam", "mock", duration_s=0.3)
    assert seen[0][0] == pytest.approx(1 / 15) and seen[0][1] == pytest.approx(0.18)
    msgs = [r.getMessage() for r in caplog.records]
    assert any("source 30.0 fps, control cycle 15.0 fps (tracker.webcam.cycle_fps)" in m
               for m in msgs)
    assert not any("below 2 frame intervals" in m for m in msgs)


@pytest.mark.parametrize(("reported", "cycle"), [(15.0, 1 / 15), (30.0, 1 / 30), (0.0, 1 / 30)])
def test_webcam_control_cycle_follows_the_device_reported_rate_without_cycle_fps(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, reported: float,
    cycle: float,
) -> None:
    """cycle_fps unset: requested 30 fps; the driver reports 15 (used, both
    logged), 30, or nothing (0: the requested rate is kept)."""
    _patched_cfg(monkeypatch, cycle_fps=None, source_timeout_s=0.09)
    _fake_webcam_tracker(monkeypatch, reported)
    seen = _recording_step(monkeypatch)
    with caplog.at_level(logging.INFO, logger="app.main"):
        app_main.run(WEBCAM_CFG, "webcam", "mock", duration_s=0.3)
    assert seen and seen[0][0] == pytest.approx(cycle)
    assert seen[0][1] == pytest.approx(0.09)  # tracker.webcam.source_timeout_s
    msgs = [r.getMessage() for r in caplog.records]
    assert any("requested 30.0 fps" in m for m in msgs)
    # 15 fps: 0.09 s is below 2 frame intervals (133 ms) -> logged, not refused.
    assert any("below 2 frame intervals" in m for m in msgs) is (reported == 15.0)


@pytest.mark.parametrize(("reported", "rgb", "match"), [
    (5.0, {}, r"5.0 \(driver-reported\) is outside"),  # outside [min_fps, max_fps]
    # 60 fps, cycle = source: watchdog 4 x 16.7 = 66.7 ms < 0.18 s + one cycle
    (60.0, {"cycle_fps": None}, "the watchdog would E-stop before the D8 source-loss rule"),
    # cycle 15 fps: 0.21 + 0.0667 = 0.2767 >= watchdog 0.2667
    (30.0, {"source_timeout_s": 0.21}, "the watchdog would E-stop before the D8 source-loss"),
    # a 12 fps camera (bounds narrowed to the hard floor) below cycle_fps 15
    (12.0, {"min_fps": 10}, "cycle_fps 15 is above the source rate 12 fps"),
    (30.0, {"cycle_fps": 5}, r"5.0 \(tracker.webcam.cycle_fps\) is outside"),
    (30.0, {"cycle_fps": 0}, "cycle_fps must be finite"),
])
def test_webcam_reporting_an_unusable_rate_is_refused_and_closed(
    monkeypatch: pytest.MonkeyPatch, reported: float, rgb: dict[str, Any], match: str
) -> None:
    _patched_cfg(monkeypatch, **rgb)
    cap, _ = _fake_webcam_tracker(monkeypatch, reported)
    monkeypatch.setattr(app_main, "_build_publisher",
                        lambda *a, **k: pytest.fail("publisher built"))
    with pytest.raises(ValueError, match=match):
        app_main.run(WEBCAM_CFG, "webcam", "mock", duration_s=0.3)
    assert cap.released  # the opened device was closed again


@pytest.mark.parametrize("bad", [0, -0.1, float("nan"), "soon"])
def test_webcam_source_timeout_is_validated_before_anything_opens(
    monkeypatch: pytest.MonkeyPatch, bad: Any
) -> None:
    _patched_cfg(monkeypatch, source_timeout_s=bad)
    monkeypatch.setattr(app_main, "_build_tracker", lambda *a, **k: pytest.fail("tracker built"))
    with pytest.raises(ValueError, match="tracker.webcam.source_timeout_s must be"):
        app_main.run(WEBCAM_CFG, "webcam", "mock", duration_s=0.3)


def test_video_control_cycle_follows_cycle_fps_or_the_container_rate(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    video = _write_video(tmp_path / "c.avi", 10, 20.0)
    monkeypatch.setattr(app_main, "_build_body_backend", lambda rs, pose: FakeBody())
    monkeypatch.setattr(app_main, "_build_hand_backend", lambda rs_cfg: None)
    seen = _recording_step(monkeypatch)
    # Shipped profile: tracker.video inherits cycle_fps 15 / source_timeout_s 0.18.
    app_main.run(WEBCAM_CFG, "video", "mock", duration_s=3.0, video=video)
    assert seen[-1] == (pytest.approx(1 / 15), pytest.approx(0.18))
    with pytest.raises(ValueError, match="container fps"):
        app_main.run(WEBCAM_CFG, "video", "mock", duration_s=1.0,
                     video=_write_video(tmp_path / "slow.avi", 3, 5.0))
    # cycle_fps unset: the container rate (not tracker.realsense.fps 30).
    _patched_cfg(monkeypatch, cycle_fps=None, source_timeout_s=0.09)
    app_main.run(WEBCAM_CFG, "video", "mock", duration_s=3.0, video=video)
    assert seen[-1] == (pytest.approx(1 / 20), pytest.approx(0.09))


# ------------------------------------------- F3: early open -> always closed
def test_failure_after_the_early_open_stops_the_webcam(monkeypatch: pytest.MonkeyPatch) -> None:
    """TeleopStep (check_publisher_model) refusing after the webcam was opened
    early: the device is released and the grabber thread ends."""
    cap, trk = _fake_webcam_tracker(monkeypatch, 30.0)

    def refuse(*a: Any, **k: Any) -> Any:
        assert trk._source._cur is not None  # the webcam is open at this point
        raise ValueError("publisher model refused (fake)")

    monkeypatch.setattr(app_main, "TeleopStep", refuse)
    with pytest.raises(ValueError, match="publisher model refused"):
        app_main.run(WEBCAM_CFG, "webcam", "mock", duration_s=0.3)
    src = trk._source
    # Released, and the grabber joined (a grabber that outlived stop() would be in _stale).
    assert cap.released and src._cur is None and src._stale == []


def test_tracker_start_discards_frames_grabbed_before_it() -> None:
    """F3: a frame grabbed after the early open but before start() is dropped;
    the first processed frame is captured after start()."""
    cap = FakeCapture([1, ("late", 2), 3])
    body = FakeBody()
    trk = CameraTracker(_webcam([cap]), body_backend=body, read_timeout_s=0.2)
    trk.open_source()
    try:
        assert cap.in_read.wait(5.0)  # frame 1 is pending, the driver blocks on frame 2
        t_start = time.perf_counter()
        trk.start()
        cap.hang.set()  # frame 2 is captured now (after start)
        assert body.wait_seen(1)
        first = trk.latest()
    finally:
        trk.stop()
    assert body.values() and 1 not in body.values()  # frame 1 (pre-start) never processed
    assert first is not None and first.timestamp > t_start


# ---------------------------------------------------- F6: restart after stop
def test_restart_after_a_deferred_teardown_raises_then_works() -> None:
    release = threading.Event()
    entered = threading.Event()
    starts: list[int] = []

    class StuckOnceSource:
        has_depth = False

        def start(self, timeout_s: float) -> None:
            starts.append(1)

        def flush(self) -> None:
            pass

        def read(self, timeout_s: float) -> None:
            entered.set()
            release.wait(5.0)
            time.sleep(0.005)
            return None

        def stop(self) -> None:
            pass

        def describe(self) -> str:
            return "stuck-once"

    body = FakeBody()
    trk = CameraTracker(StuckOnceSource(), body_backend=body,  # type: ignore[arg-type]
                        join_timeout_s=0.05)
    trk.start()
    assert entered.wait(5.0)
    trk.stop()  # deferred: the thread is still inside read
    with pytest.raises(RuntimeError, match="cannot restart, the previous capture thread"):
        trk.start()
    release.set()
    _wait(lambda: body.stopped)  # the old thread released everything itself
    old = trk._thread
    _wait(lambda: old is not None and not old.is_alive())
    body.stopped = body.started = False
    trk.start()  # restarts for real
    try:
        assert trk._thread is not None and trk._thread is not old and trk._thread.is_alive()
        assert len(starts) == 2 and body.started
    finally:
        trk.stop()
    assert trk._thread is None and body.stopped


# ---------------------------------------------------------------- shutdown
def test_stop_defers_teardown_until_the_capture_thread_exits() -> None:
    """Review item 11: a capture thread stuck past the join timeout keeps its
    source and backends; it releases them itself when it returns."""
    release = threading.Event()
    entered = threading.Event()
    stopped = threading.Event()

    class StuckSource:
        has_depth = False

        def start(self, timeout_s: float) -> None:
            pass

        def read(self, timeout_s: float) -> None:
            entered.set()
            release.wait(5.0)  # a driver call that ignores the timeout
            return None

        def flush(self) -> None:
            pass

        def stop(self) -> None:
            assert not entered.is_set() or release.is_set(), "stopped under the reader"
            stopped.set()

        def describe(self) -> str:
            return "stuck"

    body = FakeBody()
    trk = CameraTracker(StuckSource(), body_backend=body,  # type: ignore[arg-type]
                        join_timeout_s=0.05)
    trk.start()
    assert entered.wait(5.0)
    trk.stop()
    assert not stopped.is_set() and not body.stopped
    release.set()
    assert stopped.wait(5.0)
    _wait(lambda: body.stopped)


# --------------------------------------------- A6-4 webcam unplug -> source_lost
def test_app_run_webcam_unplug_ends_in_source_lost_estop(monkeypatch: pytest.MonkeyPatch) -> None:
    n_good = 90  # 3 s at 30 fps: calibration (30 frames) + commands
    unplugged = FakeCapture(list(range(1, n_good + 1)) + [False] * 3)
    gone = [FakeCapture([], opened=False) for _ in range(40)]
    body = FakeBody()
    tracker = CameraTracker(_webcam([unplugged, *gone], fail_limit=3), body_backend=body,
                            read_timeout_s=0.1, open_timeout_s=0.5)
    estops: list[tuple[float, str]] = []
    updates: list[tuple[float, float]] = []

    class RecordingSafety(SafetyLayer):
        def update(self, command: Any, *a: Any, **kw: Any) -> Any:
            out = super().update(command, *a, **kw)
            updates.append((time.perf_counter(), kw.get("mean_confidence", a[0] if a else 1.0)))
            return out

        def trigger_estop(self, reason: str = "manual") -> None:
            estops.append((time.perf_counter(), reason))
            super().trigger_estop(reason)

    monkeypatch.setattr(app_main, "_build_tracker", lambda cfg, kind, replay, **kw: tracker)
    monkeypatch.setattr(app_main, "SafetyLayer", RecordingSafety)
    cfg = load_config(WEBCAM_CFG)
    monkeypatch.setattr(app_main, "_load_config", lambda p: copy.deepcopy(cfg))
    summary = app_main.run(WEBCAM_CFG, "webcam", "mock", duration_s=8.0)
    good = [u for u in updates if u[1] > 0.0]
    assert summary["frames"] >= 10 and good
    # Every frame inferred at most once, in order; none replayed. (Frames grabbed
    # while the publisher is built, after the early open, are dropped.)
    vals = body.values()
    assert vals == sorted(set(vals)) and len(vals) >= n_good - 30 and vals[-1] == n_good
    assert estops and estops[0][1] == "source lost", estops
    dt = estops[0][0] - good[-1][0]
    # D8: E-stop at safety.source_estop_s (3.0 s) after the last usable frame.
    assert 3.0 - 0.1 <= dt <= 3.0 + 0.5, dt


# ------------------------------------------------------------ video file source
def _write_video(path: Path, n: int, fps: float) -> Path:
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (W, H))
    assert vw.isOpened()
    for k in range(n):
        img = np.zeros((H, W, 3), np.uint8)
        img[..., 2] = (20 * (k + 1)) % 250
        vw.write(img)
    vw.release()
    return path


def test_video_file_source_plays_in_real_time_and_ends(tmp_path: Path) -> None:
    src = VideoFileSource(_write_video(tmp_path / "c.avi", 6, 20.0))
    assert src.nominal_fps() == pytest.approx(20.0)
    src.start(timeout_s=1.0)
    t0 = time.perf_counter()
    got: list[FrameBundle] = []
    try:
        while True:
            try:
                b = src.read(0.5)
            except SourceEnded:
                break
            if b is not None:
                got.append(b)
    finally:
        src.stop()
    elapsed = time.perf_counter() - t0
    assert len(got) == 6 and src.dropped == 0 and src.frame_count == 6
    assert [abs(int(b.color_bgr[0, 0, 2]) - 20 * (k + 1)) <= 3 for k, b in enumerate(got)] == [True] * 6
    ts = [b.ts for b in got]
    assert ts == sorted(ts) and len(set(ts)) == 6
    assert 5 / 20.0 - 0.02 <= elapsed <= 2.0  # paced at 20 fps, not as fast as possible


def test_video_file_source_skips_late_frames(tmp_path: Path) -> None:
    src = VideoFileSource(_write_video(tmp_path / "c.avi", 12, 20.0))
    src.start(timeout_s=1.0)
    try:
        src._t0 -= 0.26  # the consumer is 5+ frame periods (50 ms) behind real time
        b = src.read(0.5)
    finally:
        src.stop()
    assert b is not None and src.dropped >= 5
    # The delivered frame is the current one (index = dropped), not frame 0.
    assert abs(int(b.color_bgr[0, 0, 2]) - 20 * (src.dropped + 1)) <= 3


def test_video_file_source_loops_back_to_frame_0_and_times_out(tmp_path: Path) -> None:
    src = VideoFileSource(_write_video(tmp_path / "c.avi", 3, 5.0), loop=True)
    src.start(timeout_s=1.0)
    try:
        b0 = src.read(0.5)
        t0 = time.perf_counter()
        assert src.read(0.05) is None  # next frame due in 0.2 s: bounded wait
        assert time.perf_counter() - t0 < 0.5
        later = [src.read(0.5) for _ in range(4)]
    finally:
        src.stop()
    assert b0 is not None and all(b is not None for b in later)
    frames = [b0, *later]
    assert [b.frame_id for b in frames] == [1, 2, 3, 4, 5]  # wrapped past the end
    level = [int(b.color_bgr[0, 0, 2]) for b in frames]
    # file frames 0,1,2 then 0,1 again (R = 20, 40, 60, 20, 40)
    assert [abs(v - e) <= 3 for v, e in zip(level, [20, 40, 60, 20, 40], strict=True)] == [True] * 5


class _FakeVideo:
    """cv2.VideoCapture of a file: ``count`` frames in the container, reads
    fail from frame ``fail_at`` on."""

    def __init__(self, count: int, fail_at: int, fps: float = 1000.0 - 1) -> None:
        self.count, self.fail_at, self.fps, self.k = count, fail_at, fps, 0

    def isOpened(self) -> bool:  # noqa: N802 - cv2 API
        return True

    def get(self, prop: int) -> float:
        return {cv2.CAP_PROP_FPS: self.fps, cv2.CAP_PROP_FRAME_COUNT: float(self.count)}.get(
            prop, 0.0)

    def grab(self) -> bool:
        self.k += 1
        return self.k <= self.fail_at

    def read(self) -> tuple[bool, Any]:
        if self.k >= self.fail_at:
            return False, None
        self.k += 1
        return True, np.zeros((H, W, 3), np.uint8)

    def release(self) -> None:
        pass


def _drain(src: VideoFileSource) -> None:
    while True:  # until it raises
        src.read(1.0)


@pytest.mark.parametrize(("count", "fail_at", "loop", "error"), [
    (100, 40, False, CameraSourceError),  # decode failure / truncated mid-file
    (100, 40, True, CameraSourceError),  # also when looping (no silent restart)
    (100, 100, False, SourceEnded),  # the real end
    (100, 97, False, SourceEnded),  # within the container-count slack (5 frames)
    (0, 40, False, SourceEnded),  # frame count unknown: a failed read is the end
])
def test_video_mid_file_failure_is_not_a_normal_end(
    count: int, fail_at: int, loop: bool, error: type[Exception]
) -> None:
    src = VideoFileSource(Path("fake.mp4"), loop=loop,
                          capture_factory=lambda p: _FakeVideo(count, fail_at))
    src.start(1.0)
    with pytest.raises(error) as ei:
        _drain(src)
    if error is CameraSourceError:
        assert f"no frame at {fail_at} of {count}" in str(ei.value)


def test_video_file_missing_is_refused(tmp_path: Path) -> None:
    with pytest.raises(CameraSourceError, match="cannot open"):
        VideoFileSource(tmp_path / "nope.avi").start(1.0)
    cfg = load_config(WEBCAM_CFG)
    with pytest.raises(FileNotFoundError, match="--video"):
        app_main._build_tracker(cfg, "video", None, publisher_kind="mock")


def test_app_run_video_end_to_end_mock_publisher(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A6-2 (fake pose backend): video file -> CameraTracker -> TeleopStep ->
    mock publisher; ends cleanly at the end of the file."""
    video = _write_video(tmp_path / "c.avi", 60, 30.0)
    real_build = app_main._build_body_backend
    bodies: list[FakeBody] = []

    def fake_body(rs_cfg: dict[str, Any], pose_cfg: dict[str, Any]) -> FakeBody:
        real_build(rs_cfg, pose_cfg)  # the real (lazy) MediaPipe object is constructible
        bodies.append(FakeBody())
        return bodies[-1]

    monkeypatch.setattr(app_main, "_build_body_backend", fake_body)
    monkeypatch.setattr(app_main, "_build_hand_backend", lambda rs_cfg: None)
    t0 = time.perf_counter()
    summary = app_main.run(WEBCAM_CFG, "video", "mock", duration_s=10.0, video=video)
    assert time.perf_counter() - t0 < 8.0  # ended at the end of the 2 s file
    assert len(bodies[0].seen) == 60
    assert summary["frames"] >= 20  # commands after the 30 calibration frames


# --------------------------------------------------- A6-6 without pyrealsense2
def test_rgb_sources_import_and_build_without_pyrealsense2(tmp_path: Path) -> None:
    video = _write_video(tmp_path / "c.avi", 3, 20.0)
    code = f"""
import sys
sys.modules["pyrealsense2"] = None  # any import of it raises ImportError
sys.path.insert(0, {str(REPO_ROOT)!r})
import app.main as m
from core.config import load_config
cfg = load_config(m.Path({str(WEBCAM_CFG)!r}))
cfg["tracker"]["video"]["path"] = {str(video)!r}
t = m._build_tracker(cfg, "video", None, publisher_kind="mock")
print(type(t).__name__, t.nominal_fps())
w = m._build_tracker(cfg, "webcam", None, publisher_kind="mujoco")  # opens nothing
print(type(w).__name__, type(w._source).__name__, w.nominal_fps())
import tracker.realsense_tracker as rt
try:
    rt._import_realsense()
except rt.RealSenseUnavailableError as e:
    print("realsense unavailable", "[realsense]" in str(e))
"""
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         timeout=120, cwd=str(REPO_ROOT))
    assert out.returncode == 0, out.stderr
    assert out.stdout.split() == ["CameraTracker", "20.0", "CameraTracker", "WebcamSource",
                                  "30.0", "realsense", "unavailable", "True"]


# ------------------------------------------------ tools/camera/measure_webcam.py
class _ClockedSource:
    """Delivers bundles at the given capture times on a fake clock; None for
    ``None`` entries; raises CameraSourceError for "err" (then reopens)."""

    def __init__(self, script: list[Any], clock: list[float]) -> None:
        self.script, self.clock = list(script), clock
        self.starts = self.stops = 0
        self.frozen_events = 2

    def read(self, timeout_s: float) -> FrameBundle | None:
        if not self.script:
            self.clock[0] += 100.0  # ends the run
            return None
        item = self.script.pop(0)
        if item == "err":
            raise CameraSourceError("unplugged")
        if item is None:
            return None
        self.clock[0] = item
        img = np.zeros((H, W, 3), np.uint8)
        return FrameBundle(int(item * 100), item, img)

    def start(self, timeout_s: float) -> None:
        self.starts += 1

    def stop(self) -> None:
        self.stops += 1


class _TimedBody:
    """Detects a body on every other frame; each detect takes 20 ms (fake clock)."""

    def __init__(self, clock: list[float]) -> None:
        self.clock, self.n = clock, 0

    def detect(self, rgb: np.ndarray, ts: int, depth: Any = None) -> BodyDetection | None:
        self.clock[0] += 0.020
        self.n += 1
        if self.n % 2 == 0:
            return None
        return BodyDetection({"left_wrist": np.zeros(3)}, {"left_wrist": 0.6, "head": 0.8},
                             wrist_image_xy={"left": (0.4, 0.5), "right": (0.6, 0.5)})


class _TimedHand:
    def __init__(self, clock: list[float]) -> None:
        self.clock = clock

    def detect(self, rgb: np.ndarray, ts: int, wrists: dict[str, Any]) -> list[HandDetection]:
        self.clock[0] += 0.005
        return [HandDetection("left", {0: np.zeros(3)}, 0.9)]  # 1 of the 2 offered wrists


def test_measure_webcam_statistics_with_fakes(monkeypatch: pytest.MonkeyPatch) -> None:
    from tools.camera import measure_webcam as mw

    monkeypatch.setattr(mw.time, "sleep", lambda s: None)  # reopen backoff
    clock = [0.0]
    src = _ClockedSource([1.0, 1.1, None, 1.3, "err", 2.0, 2.05], clock)
    s = mw.measure(src, _TimedBody(clock), _TimedHand(clock), seconds=50.0,
                   clock=lambda: clock[0])
    out = mw.summarize(s, frozen_events=src.frozen_events)
    assert s.frames == 5 and s.read_timeouts == 2 and s.reopens == 1 and src.stops == 1
    # intervals 0.1, 0.2 (1.1 -> 1.3), none across the reopen, then 0.05
    assert s.intervals_s == pytest.approx([0.1, 0.2, 0.05])
    iv = out["frame_interval_ms"]
    assert iv["p50"] == pytest.approx(100.0) and iv["max"] == pytest.approx(200.0)
    assert iv["p95"] == pytest.approx(190.0) and iv["p99"] == pytest.approx(198.0)
    assert out["pose_inference_ms"] == {"p50": pytest.approx(20.0), "p95": pytest.approx(20.0)}
    assert out["hand_inference_ms"]["p50"] == pytest.approx(5.0)
    assert out["hand_inference_ms"]["frames"] == 3
    assert out["body_detection_rate"] == pytest.approx(3 / 5)
    assert out["hand_detection_rate"] == pytest.approx(3 / 6)
    assert out["mean_keypoint_confidence"] == pytest.approx(0.7)
    assert out["frozen_frame_detections"] == 2 and out["reopens"] == 1
    empty = mw.summarize(mw.Samples())
    assert empty["body_detection_rate"] is None and empty["frame_interval_ms"]["p95"] is None


def test_measure_webcam_resolves_lite_and_heavy_models_from_the_config() -> None:
    from tools.camera import measure_webcam as mw

    pose = _rgb_cfg()
    assert mw._resolve_model(pose, "lite").endswith("pose_landmarker_lite.task")
    assert mw._resolve_model(pose, "heavy").endswith("pose_landmarker_heavy.task")
    assert mw._resolve_model(pose, None) == pose["model_asset_path"]
    with pytest.raises(SystemExit, match="pose_model_paths.lite"):
        mw._resolve_model({"model_asset_path": "x"}, "lite")


def test_measure_webcam_system_load_with_and_without_psutil(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import types

    from tools.camera import measure_webcam as mw

    monkeypatch.setitem(sys.modules, "psutil", None)  # not installed -> import fails
    assert mw.system_load() is None
    fake = types.SimpleNamespace(cpu_percent=lambda interval: 37.5,
                                 getloadavg=lambda: (1.25, 1.0, 0.5))
    monkeypatch.setitem(sys.modules, "psutil", fake)
    assert mw.system_load() == {"cpu_percent_1s": 37.5, "load_avg_1min": 1.25}


def test_measure_webcam_saves_note_and_load(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import json

    from tools.camera import measure_webcam as mw

    model = tmp_path / "pose.task"
    model.write_bytes(b"x")
    pose = _rgb_cfg()
    pose.update(model_asset_path=str(model), pose_model_paths=None)

    class Src:
        actual = {"width": 64.0, "height": 48.0, "fps": 30.0}
        frozen_events = 0

        def start(self, timeout_s: float) -> None: ...
        def stop(self) -> None: ...
        def read(self, timeout_s: float) -> None:
            time.sleep(0.01)
            return None

    loads = iter([{"cpu_percent_1s": 80.0, "load_avg_1min": None},
                  {"cpu_percent_1s": 60.0, "load_avg_1min": None}])
    monkeypatch.setattr(mw, "system_load", lambda: next(loads))
    monkeypatch.setattr(app_main, "_tracker_pose_cfg", lambda cfg, kind: dict(pose))
    monkeypatch.setattr(app_main, "_build_webcam_source", lambda src_cfg: Src())
    monkeypatch.setattr(app_main, "_build_body_backend", lambda p, c: FakeBody())
    monkeypatch.setattr(app_main, "_build_hand_backend", lambda p: None)
    out = tmp_path / "m.json"
    assert mw.main(["--config", str(WEBCAM_CFG), "--seconds", "0.05", "--no-hands",
                    "--note", "person in view, machine loaded", "--out", str(out)]) == 0
    res = json.loads(out.read_text(encoding="utf-8"))
    assert res["note"] == "person in view, machine loaded"
    assert res["system_load"] == {"start": {"cpu_percent_1s": 80.0, "load_avg_1min": None},
                                  "end": {"cpu_percent_1s": 60.0, "load_avg_1min": None}}
    monkeypatch.setattr(mw, "system_load", lambda: None)
    assert mw.main(["--config", str(WEBCAM_CFG), "--seconds", "0.05", "--no-hands",
                    "--out", str(out)]) == 0
    res = json.loads(out.read_text(encoding="utf-8"))
    assert res["note"] is None and res["system_load"] == "psutil not installed"
    capsys.readouterr()
