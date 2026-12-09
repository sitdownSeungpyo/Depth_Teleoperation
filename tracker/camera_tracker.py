"""Live tracker on an RGB-only :class:`tracker.camera_source.CameraSource`
(webcam or video file), WP6.

What is lost without depth (no silent substitute; see README "Webcam / video
input"):

* 3D keypoints are MediaPipe's *model estimate* (``pose_world_landmarks``,
  hip-centred metres), not a sensor measurement. Forward/back (z) accuracy
  versus the RealSense depth path is not measured.
* No camera-relative absolute position or distance: world landmarks are
  hip-centred. The retargeter works on directions in the torso frame; nothing
  here recovers metric camera distance.
* No ``rtmpose`` (2D + depth deprojection), no ``depth_lift`` (foreground
  selection, spike rejection, segment-length gate) and no MediaPipe
  depth-deprojection mode: refused by :func:`check_depthless_pose_config`.
* No IMU: gravity-up is the fixed ``gravity_up`` from the config (a tilted
  camera puts its tilt into the shoulder angles).
* Hands use only RGB + wrist image coords, as before (detection rate on a
  webcam image: not measured).
"""

from __future__ import annotations

import logging
import threading
from collections import deque
from collections.abc import Iterator
from typing import Any

import numpy as np

from core.types import SkeletonFrame
from tracker.body_backend import BodyBackend
from tracker.camera_source import CameraSource, CameraSourceError, SourceEnded
from tracker.frame_tracker import PoseFrameTracker
from tracker.hand_backend import HandBackend

log = logging.getLogger(__name__)


class DepthRequiredError(ValueError):
    """A depth-only feature was configured for a source without depth (R6-4/R6-10)."""


def check_depthless_pose_config(pose_cfg: dict[str, Any], source: str) -> None:
    """Refuse every setting that needs depth or an IMU on an RGB-only source.

    Raised before any device is opened; nothing is switched silently."""
    problems: list[str] = []
    backend = str(pose_cfg.get("body_backend") or "mediapipe").lower()
    if backend == "rtmpose":
        problems.append("body_backend: rtmpose needs depth (2D keypoints are deprojected "
                        "with the depth image) -> set body_backend: mediapipe")
    elif backend == "hmr2":
        problems.append("body_backend: hmr2 metric scale on RGB-only input is not validated "
                        "(WP6 phase 1) -> set body_backend: mediapipe")
    elif backend != "mediapipe":
        problems.append(f"body_backend: {backend!r} is unknown")
    if not bool(pose_cfg.get("use_world_landmarks", False)):
        problems.append("use_world_landmarks: false makes MediaPipe deproject with depth "
                        "(every keypoint would get confidence 0) -> set it true")
    if bool(pose_cfg.get("enable_imu", False)):
        problems.append("enable_imu: true, but this source has no IMU -> set enable_imu: false "
                        "and a gravity_up that matches the camera mount")
    dl = pose_cfg.get("depth_lift")
    if dl is not None and (not isinstance(dl, dict) or bool(dl.get("enabled", True))):
        problems.append("depth_lift is enabled, but this source has no depth -> set "
                        "depth_lift: {enabled: false} (or null)")
    if problems:
        raise DepthRequiredError(
            f"refusing to start the {source} tracker (RGB only, no depth, no IMU): "
            + "; ".join(problems))


class FrameIntervalWatch:
    """Rolling p95 of the delivered frame interval against ``limit_s``
    (``safety.source_timeout_s``): ``add(ts)`` returns the p95 when it exceeds
    the limit and no warning was due in the last ``every_s`` (rate limit, on
    the frames' own host clock). Checked every ``check_every`` frames once
    ``min_samples`` intervals are in the ``window``."""

    def __init__(self, limit_s: float, window: int = 150, every_s: float = 10.0,
                 min_samples: int = 30, check_every: int = 15) -> None:
        self.limit_s = float(limit_s)
        self.every_s = float(every_s)
        self.min_samples = int(min_samples)
        self.check_every = max(1, int(check_every))
        self._intervals: deque[float] = deque(maxlen=int(window))
        self._last_ts: float | None = None
        self._last_warn = float("-inf")
        self._n = 0
        self.warnings = 0

    def add(self, ts: float) -> float | None:
        last, self._last_ts = self._last_ts, ts
        if last is None:
            return None
        self._intervals.append(ts - last)
        self._n += 1
        if (self._n % self.check_every or len(self._intervals) < self.min_samples
                or ts - self._last_warn < self.every_s):
            return None
        p95 = float(np.percentile(np.asarray(self._intervals), 95))
        if p95 <= self.limit_s:
            return None
        self._last_warn = ts
        self.warnings += 1
        return p95


class CameraTracker(PoseFrameTracker):
    """Capture thread: source.read -> shared pose inference -> latest slot.

    Source loss: a read that times out publishes nothing; device errors
    (including a reopen that fails or times out, which leaves the source in
    its error state) are retried with exponential backoff (0.1 s doubling to
    2 s, as RealSenseTracker) while no frame is published, so the control
    loop's D8 rule ramps to the safe pose and E-stops ("source lost") after
    ``safety.source_estop_s``. The backoff returns to 0.1 s only after a frame
    was published following a reconnect (a camera that opens but never
    delivers keeps the long backoff). A reconnect never clears that E-stop.

    Any other error, including an exception from the pose backend, ends the
    stream with that error (the app latches an E-stop); unlike
    RealSenseTracker, which reopens its pipeline, nothing is retried.

    ``stop`` releases the source and the backends only once the capture thread
    has exited: if it does not join within ``join_timeout_s`` the thread does
    that itself when it returns. ``start`` after such a deferred stop raises
    RuntimeError while that thread is alive and restarts normally once it has
    exited.

    ``start`` flushes the frame the source captured before it (an early-opened
    webcam keeps grabbing while the app builds the publisher), so the first
    processed frame is captured after ``start``; latency is still measured
    from each frame's capture time."""

    def __init__(
        self,
        source: CameraSource,
        body_backend: BodyBackend | None,
        hand_backend: HandBackend | None = None,
        read_timeout_s: float = 0.5,
        open_timeout_s: float = 5.0,
        join_timeout_s: float = 2.0,
    ) -> None:
        super().__init__(body_backend=body_backend, hand_backend=hand_backend)
        if source.has_depth:
            raise ValueError("CameraTracker is the RGB-only path; use RealSenseTracker for depth")
        self._source = source
        self._read_timeout_s = float(read_timeout_s)
        self._open_timeout_s = float(open_timeout_s)
        self._join_timeout_s = float(join_timeout_s)
        self._error: BaseException | None = None
        self._last_ts = float("-inf")
        self._teardown_lock = threading.Lock()
        self._run_done = True
        self._teardown_deferred = False
        self.reconnects = 0
        self.reopen_failures = 0
        # Set by the app (safety.source_timeout_s) before start(); None: off.
        self.interval_watch: FrameIntervalWatch | None = None

    def nominal_fps(self) -> float:
        return self._source.nominal_fps()

    def reported_fps(self) -> float | None:
        return self._source.reported_fps()

    def open_source(self) -> None:
        """Open the source before start() (the app reads the device-reported
        frame rate before it sizes the control cycle). start() keeps it open."""
        self._source.start(self._open_timeout_s)

    def start(self) -> None:
        t = self._thread
        if t is not None:
            if t.is_alive() and not self._stop.is_set():
                return  # already running
            if t.is_alive():
                # stop() could not join it (deferred teardown): the old thread
                # still owns the source and backends until it exits.
                raise RuntimeError(
                    f"{self._source.describe()}: cannot restart, the previous capture thread "
                    "has not exited yet (stop() deferred its teardown); retry after it exits")
            with self._teardown_lock:
                deferred = self._teardown_deferred
            if deferred:
                self._thread = None  # it exited and released source and backends itself
            else:
                self.stop()  # ended on its own (e.g. end of file): normal teardown first
        if self._body_backend is None:
            raise ValueError("CameraTracker requires a body_backend")
        self._source.start(self._open_timeout_s)  # CameraSourceError -> start refused
        try:
            self._body_backend.start()
            if self._hand_backend is not None:
                self._hand_backend.start()
        except BaseException:
            self._source.stop()
            raise
        lock = getattr(self._body_backend, "operator_lock", None)
        if lock is not None:
            lock.forget()  # each run enrolls its own operator
        # The app opens a webcam early (open_source, to read its rate) and
        # builds the publisher / safety layer meanwhile: drop what was grabbed
        # before now, so the first processed frame is captured after start.
        self._source.flush()
        self._operator_acquisitions = 0
        self._reacquired_pending = False
        self._error = None
        self._stop.clear()
        with self._teardown_lock:
            self._run_done = False
            self._teardown_deferred = False
        self._thread = threading.Thread(target=self._run, name="camera-tracker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        t = self._thread
        if t is not None:
            t.join(timeout=self._join_timeout_s)
            with self._teardown_lock:
                if not self._run_done:
                    # Still inside source.read / inference: never release the
                    # source or the backends under it; _run does it on exit.
                    self._teardown_deferred = True
                    log.error("camera tracker thread did not stop within %.1f s; the source "
                              "and backends are released when it exits", self._join_timeout_s)
                    return
            self._thread = None
        self._teardown()

    def _teardown(self) -> None:
        try:
            self._source.stop()
        finally:
            for backend in (self._body_backend, self._hand_backend):
                if backend is not None:
                    try:
                        backend.stop()
                    except Exception:  # noqa: BLE001
                        pass

    def stream(self) -> Iterator[SkeletonFrame]:
        yield from super().stream()
        if self._error is not None:
            raise self._error

    def _process_one(self) -> SkeletonFrame | None:
        bundle = self._source.read(self._read_timeout_s)
        if bundle is None:
            return None  # nothing new: never re-publish the previous frame
        if bundle.clock != "host":
            raise RuntimeError(f"{self._source.describe()}: clock {bundle.clock!r} is not the "
                               "host clock; refused on the live path (R6-3)")
        if not bundle.ts > self._last_ts:
            raise RuntimeError(f"{self._source.describe()}: non-monotonic timestamp "
                               f"{bundle.ts} after {self._last_ts}")
        self._last_ts = bundle.ts
        watch = self.interval_watch
        if watch is not None:
            p95 = watch.add(bundle.ts)
            if p95 is not None:
                log.warning("%s: delivered frame interval p95 %.0f ms exceeds "
                            "safety.source_timeout_s %.0f ms: the D8 rule will see source "
                            "loss between frames (re-derive source_timeout_s from a measured "
                            "frame interval)", self._source.describe(), p95 * 1000.0,
                            watch.limit_s * 1000.0)
        self._latest_color = bundle.color_bgr
        frame = self._skeleton_from_color(bundle.color_bgr, None, bundle.ts)
        if frame is not None and self.bundle_sink is not None:
            self._pending_bundle = bundle  # handed to the recorder by _publish (WP1)
        return frame

    def _run(self) -> None:
        try:
            self._capture_loop()
        finally:
            self._stop.set()  # ends stream(): a normal end, or raises self._error
            with self._teardown_lock:
                self._run_done = True
                deferred = self._teardown_deferred
            if deferred:
                self._teardown()

    def _capture_loop(self) -> None:
        backoff = 0.1
        reconnected = False  # reconnected, no frame published since
        while not self._stop.is_set():
            try:
                frame = self._process_one()
            except SourceEnded as end:
                log.info("%s", end)
                break
            except CameraSourceError as exc:
                log.warning("%s; reopening in %.1f s", exc, backoff)
                self._source.stop()
                if self._stop.wait(backoff):
                    break
                backoff = min(backoff * 2.0, 2.0)
                try:
                    self._source.start(self._open_timeout_s)
                except CameraSourceError as restart_exc:
                    # The source stays in its error state: the next read raises
                    # and this branch retries with the (longer) backoff.
                    self.reopen_failures += 1
                    log.warning("reopen failed: %s", restart_exc)
                    continue
                self.reconnects += 1
                reconnected = True
                log.warning("%s reopened (reconnect %d); an E-stop latched meanwhile "
                            "still needs the operator reset", self._source.describe(),
                            self.reconnects)
                continue
            except Exception as exc:  # noqa: BLE001 - handed to the stream consumer
                log.exception("camera tracker failed")
                self._error = exc
                break
            if frame is not None:
                self._publish(frame)
                if reconnected:
                    backoff, reconnected = 0.1, False
