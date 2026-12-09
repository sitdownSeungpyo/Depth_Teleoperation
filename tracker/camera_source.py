"""Camera sources for the live tracker (WP6 R6-1): an ordinary webcam and a
video file, both RGB only (no depth, no intrinsics, no IMU).

A source delivers :class:`FrameBundle` objects through ``read(timeout_s)``:

* ``read`` never blocks longer than ``timeout_s`` and returns None when no NEW
  frame arrived in time. A frame is handed out at most once, so a stalled or
  unplugged camera produces no frames at all -- never a replay of the last one.
  The control loop's existing D8 source-loss rule (``core/teleop_step.py``:
  ``source_lost``, conf-0 ramp after ``safety.source_timeout_s``, E-stop after
  ``safety.source_estop_s``) then handles it.
* ``read`` raises :class:`CameraSourceError` when the device reports a failure
  (open failed or timed out, N consecutive failed grabs = unplugged) and
  :class:`SourceEnded` at the normal end of a non-looping video file. A source
  whose (re)open failed stays in that error state: every ``read`` raises until
  a later ``start`` succeeds, so the tracker keeps retrying.
* ``FrameBundle.ts`` is host ``time.perf_counter()`` taken right after the
  frame was grabbed (same rule as ``RealSenseTracker``), so it is monotonic and
  latency is measured from capture.

RealSense capture stays inside :class:`tracker.realsense_tracker.RealSenseTracker`
(color + aligned depth + IMU in one frameset); it shares the pose half
(:class:`tracker.frame_tracker.PoseFrameTracker`) with these sources.

This module imports cv2 lazily and never imports pyrealsense2.
"""

from __future__ import annotations

import logging
import threading
import time
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class FrameBundle:
    """One captured frame. ``depth_u16`` / ``intrinsics`` / ``depth_scale`` are
    None for an RGB-only source: missing depth is never filled with zeros."""

    frame_id: int
    ts: float  # host time.perf_counter() at capture
    color_bgr: NDArray[np.uint8]
    depth_u16: NDArray[np.uint16] | None = None
    intrinsics: tuple[float, float, float, float] | None = None  # fx, fy, ppx, ppy
    depth_scale: float | None = None
    # "host": ts is perf_counter at capture (live safety may use it). A virtual
    # clock (k / fps) must say so and is refused by the live tracker (R6-3).
    clock: str = "host"


class CameraSourceError(RuntimeError):
    """The source could not be opened, or the device stopped delivering frames."""


class SourceEnded(Exception):
    """A non-looping video file reached its end (a normal end of the run)."""


class CameraSource(ABC):
    """start / stop / read(timeout) -> FrameBundle | None."""

    has_depth: bool = False
    has_imu: bool = False

    @abstractmethod
    def start(self, timeout_s: float) -> None:
        """Open the device; raise CameraSourceError if it is not open within ``timeout_s``."""

    @abstractmethod
    def stop(self) -> None:
        """Release the device. Safe to call more than once."""

    @abstractmethod
    def read(self, timeout_s: float) -> FrameBundle | None:
        """Next new frame, or None when none arrived within ``timeout_s``."""

    def describe(self) -> str:
        return type(self).__name__

    @abstractmethod
    def nominal_fps(self) -> float:
        """Requested (webcam) or container (video) frame rate, known before start."""

    def reported_fps(self) -> float | None:
        """Frame rate the open device reports, or None (not open / not reported)."""
        return None

    def flush(self) -> None:  # noqa: B027 - optional hook, a no-op for sources without a buffer
        """Discard a frame captured but not yet read (no-op by default)."""


def _default_capture(arg: Any) -> Any:
    import cv2

    return cv2.VideoCapture(arg)


class FrozenFrameDetector:
    """Flags a driver that keeps handing out the same buffer(s).

    Each frame is sampled on a pixel grid (every ``stride``-th row and column)
    and compared with the last ``history`` DISTINCT frames. A frame whose
    sampled pixels all differ by at most ``tolerance`` grey levels from any of
    them is a repeat, so a stalled driver cycling through 2..``history`` old
    buffers (A, B, C, A, B, C, ...) is caught as well as one repeating a
    single buffer. From the ``frames``-th consecutive repeat on, ``check``
    returns True (the frame must not be delivered). The first frame that
    matches none of them ends the episode. ``history`` 1 compares with the
    previous frame only.

    Assumption: a live camera never delivers bit-identical frames, because
    sensor noise changes at least one sampled pixel even in a perfectly static
    scene. With the default ``tolerance`` 0 a noisy static scene therefore
    never trips it; only an exact repeat does. A noise-free identical scene
    (lens cap on a sensor that outputs flat black, a virtual camera's
    placeholder image, a driver that de-noises to identical output) IS treated
    as frozen: frames stop being delivered and the D8 source-loss rule ramps
    to the safe pose / E-stops. That is fail-safe (no tracking is lost that
    could be trusted). Not validated on real drivers.
    """

    def __init__(self, frames: int = 3, tolerance: float = 0.0, stride: int = 8,
                 history: int = 8) -> None:
        if int(frames) < 1:
            raise ValueError(f"frozen frames must be >= 1, got {frames!r}")
        if not (np.isfinite(tolerance) and tolerance >= 0.0):
            raise ValueError(f"frozen tolerance must be finite and >= 0, got {tolerance!r}")
        if int(history) < 1:
            raise ValueError(f"frozen history must be >= 1, got {history!r}")
        self.frames = int(frames)
        self.tolerance = float(tolerance)
        self.stride = max(1, int(stride))
        self.history = int(history)
        self.repeats = 0  # consecutive repeats of the current episode
        self.events = 0  # episodes that reached `frames` repeats
        self._recent: deque[NDArray[np.int16]] = deque(maxlen=self.history)

    def check(self, bgr: NDArray[np.uint8]) -> bool:
        sample = bgr[:: self.stride, :: self.stride].astype(np.int16)
        repeat = any(
            prev.shape == sample.shape
            and int(np.abs(sample - prev).max(initial=0)) <= self.tolerance
            for prev in self._recent
        )
        if not repeat:
            self._recent.append(sample)  # only distinct frames enter the history
            self.repeats = 0
            return False
        self.repeats += 1
        if self.repeats == self.frames:
            self.events += 1
        return self.repeats >= self.frames


@dataclass
class _Grabber:
    """One open of the webcam (one generation): its own stop / opened events."""

    gen: int
    frozen: FrozenFrameDetector
    stop: threading.Event = field(default_factory=threading.Event)
    opened: threading.Event = field(default_factory=threading.Event)
    thread: threading.Thread | None = None


class WebcamSource(CameraSource):
    """``cv2.VideoCapture(index)`` read by a grabber thread.

    ``cv2.VideoCapture.read`` has no timeout, so a dedicated thread grabs and
    keeps only the newest frame; ``read(timeout_s)`` waits on it with a
    deadline. ``fail_limit`` consecutive failed grabs (camera unplugged) end
    the grabber and make ``read`` raise CameraSourceError; the tracker then
    reopens with backoff.

    Every ``start`` runs a new grabber generation with its own stop event. A
    grabber that is no longer the current generation (its open timed out, or
    ``stop`` could not join it) releases its capture and never writes the frame
    slot or the error of a later generation. While such an old grabber is
    still alive (blocked in the driver), ``start`` is refused with
    CameraSourceError, so two grabbers never hold the device.

    A driver that hangs inside ``cap.read`` (no error, no frame) just yields no
    frames: ``read`` keeps returning None and the control loop's source-loss
    rule ends in the "source lost" E-stop; it is never reopened.

    Frozen frames (the same buffer, or a short cycle of old buffers, handed out
    again and again) are dropped by :class:`FrozenFrameDetector`: such a
    source delivers no new frames, so the same source-loss rule acts.

    Newest frame wins: the camera may run faster than the consumer (e.g. 30 fps
    grabbed, pose inference ~10-12 Hz); every grab overwrites the one pending
    frame, so a read always gets the most recent capture and the skipped ones
    are never processed late.
    """

    def __init__(
        self,
        index: int = 0,
        width: int | None = None,
        height: int | None = None,
        fps: float | None = None,
        fail_limit: int = 10,
        capture_factory: Callable[[Any], Any] | None = None,
        frozen_frames: int = 3,
        frozen_tolerance: float = 0.0,
        join_timeout_s: float = 2.0,
        frozen_history: int = 8,
    ) -> None:
        self._index = int(index)
        self._width, self._height, self._fps = width, height, fps
        self._fail_limit = max(1, int(fail_limit))
        self._factory = capture_factory or _default_capture
        self._frozen_frames = int(frozen_frames)
        self._frozen_tolerance = float(frozen_tolerance)
        self._frozen_history = int(frozen_history)
        self._new_detector()  # validates
        self._join_timeout_s = float(join_timeout_s)
        self._cond = threading.Condition()
        self._pending: FrameBundle | None = None
        self._error: CameraSourceError | None = None
        self._cur: _Grabber | None = None
        self._stale: list[_Grabber] = []  # retired grabbers that may still be alive
        self._gens = 0
        self._seq = 0
        self.actual: dict[str, float] = {}  # width / height / fps the driver reports
        self.opens = 0  # successful opens
        self.frozen_events = 0  # frozen-frame episodes detected
        self.frozen_dropped = 0  # frames dropped as frozen

    def _new_detector(self) -> FrozenFrameDetector:
        return FrozenFrameDetector(self._frozen_frames, self._frozen_tolerance,
                                   history=self._frozen_history)

    def describe(self) -> str:
        return f"webcam index {self._index}"

    def flush(self) -> None:
        """Drop the frame captured but not yet read (e.g. grabbed while the app
        was still building the publisher after the early open), so the next
        ``read`` returns a frame captured after this call."""
        with self._cond:
            self._pending = None

    def nominal_fps(self) -> float:
        # The REQUESTED rate (30 when unset); reported_fps() is what the driver says.
        return float(self._fps) if self._fps else 30.0

    def reported_fps(self) -> float | None:
        with self._cond:
            if self._cur is None or not self.actual:
                return None
            return self.actual.get("fps")

    def start(self, timeout_s: float) -> None:
        with self._cond:
            if self._cur is not None:
                return
            self._stale = [g for g in self._stale if g.thread is not None and g.thread.is_alive()]
            if self._stale:
                self._error = CameraSourceError(
                    f"{self.describe()}: a previous grabber is still blocked in the driver; "
                    "not reopening while it holds the device")
                raise self._error
            self._gens += 1
            g = _Grabber(self._gens, self._new_detector())
            self._cur = g
            self._pending, self._error = None, None
        g.thread = threading.Thread(target=self._grab_loop, args=(g,),
                                    name=f"webcam-grabber-{g.gen}", daemon=True)
        g.thread.start()
        # Opening a webcam can block for seconds (Windows MSMF): bounded wait.
        if not g.opened.wait(timeout_s):
            self._fail_start(g, CameraSourceError(
                f"{self.describe()}: not opened within {timeout_s:.1f} s"))
        with self._cond:
            err = self._error if self._cur is g else None
        if err is not None:
            self._fail_start(g, err)

    def _fail_start(self, g: _Grabber, err: CameraSourceError) -> None:
        """Retire generation ``g`` and stay in the error state (read raises)."""
        g.stop.set()
        with self._cond:
            if self._cur is g:
                self._cur = None
            self._pending = None
            self._error = err
            self._cond.notify_all()
            if g.thread is not None and g.thread.is_alive():
                self._stale.append(g)  # it releases its capture when the driver returns
        raise err

    def _post_error(self, g: _Grabber, err: CameraSourceError) -> None:
        with self._cond:
            if self._cur is g:
                self._error = err
                self._cond.notify_all()

    def _grab_loop(self, g: _Grabber) -> None:
        cap = None
        try:
            cap = self._factory(self._index)
            if g.stop.is_set():
                return  # retired while opening: release (finally), write nothing
            if cap is None or not cap.isOpened():
                self._post_error(g, CameraSourceError(f"{self.describe()}: cannot open"))
                return
            actual = self._apply_settings(cap)
            with self._cond:
                if self._cur is not g:
                    return
                self.actual = actual
                self.opens += 1
            g.opened.set()
            fails = 0
            while not g.stop.is_set():
                ok, bgr = cap.read()
                ts = time.perf_counter()
                if not ok or bgr is None:
                    fails += 1
                    if fails >= self._fail_limit:
                        self._post_error(g, CameraSourceError(
                            f"{self.describe()}: {fails} consecutive failed reads "
                            "(unplugged or stopped delivering frames)"))
                        return
                    g.stop.wait(0.01)
                    continue
                fails = 0
                frozen = g.frozen.check(bgr)
                with self._cond:
                    if self._cur is not g:
                        return  # a late old grabber never writes the new generation
                    if frozen:
                        self.frozen_dropped += 1
                        if g.frozen.repeats == g.frozen.frames:
                            self.frozen_events += 1
                            log.warning("%s: %d identical frames in a row (frozen driver "
                                        "buffer); dropping them as no new frame",
                                        self.describe(), g.frozen.repeats + 1)
                        continue
                    self._seq += 1
                    # Only the newest frame is kept: a slow consumer drops frames.
                    self._pending = FrameBundle(frame_id=self._seq, ts=ts, color_bgr=bgr)
                    self._cond.notify_all()
        except Exception as exc:  # noqa: BLE001 - reported through read()
            self._post_error(g, CameraSourceError(
                f"{self.describe()}: {type(exc).__name__}: {exc}"))
        finally:
            g.opened.set()  # wake start() also on failure
            if cap is not None:
                try:
                    cap.release()
                except Exception:  # noqa: BLE001
                    pass

    def _apply_settings(self, cap: Any) -> dict[str, float]:
        import cv2

        if self._width:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self._width))
        if self._height:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self._height))
        if self._fps:
            cap.set(cv2.CAP_PROP_FPS, float(self._fps))
        actual = {
            "width": float(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": float(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": float(cap.get(cv2.CAP_PROP_FPS)),
        }
        log.info("%s opened: requested %sx%s @ %s fps, driver reports %.0fx%.0f @ %.1f fps",
                 self.describe(), self._width, self._height, self._fps,
                 actual["width"], actual["height"], actual["fps"])
        return actual

    def read(self, timeout_s: float) -> FrameBundle | None:
        deadline = time.perf_counter() + max(0.0, timeout_s)
        with self._cond:
            while True:
                if self._pending is not None:
                    bundle, self._pending = self._pending, None  # handed out once
                    return bundle
                if self._error is not None:
                    raise self._error
                if self._cur is None:
                    raise CameraSourceError(f"{self.describe()}: not started")
                remaining = deadline - time.perf_counter()
                if remaining <= 0.0:
                    return None
                self._cond.wait(remaining)

    def stop(self) -> None:
        with self._cond:
            g, self._cur = self._cur, None
            self._pending = None
            self._cond.notify_all()
        if g is None:
            return
        g.stop.set()
        if g.thread is not None:
            g.thread.join(timeout=self._join_timeout_s)
            if g.thread.is_alive():
                with self._cond:
                    self._stale.append(g)
                log.error("%s: grabber thread blocked in the driver, not stopped within "
                          "%.1f s; it releases the device when the driver returns",
                          self.describe(), self._join_timeout_s)


class VideoFileSource(CameraSource):
    """A video file played back in real time (RGB only).

    Frame k is due at ``t0 + k / fps``. ``read`` sleeps at most ``timeout_s``
    for it; when the consumer falls behind by a frame or more, the late frames
    are skipped (``dropped``) like a live camera would, so the file behaves
    like a webcam showing the recording. ``ts`` is host perf_counter at
    delivery (clock "host"). ``loop``: reopen at the end, else SourceEnded.

    End of file: a failed read at frame k is a normal end only when the
    container's frame count is unknown or k is within the last max(5, 1 %)
    frames of it; earlier, the file is truncated or a frame failed to decode
    -> CameraSourceError (not SourceEnded), also when looping.
    """

    def __init__(
        self,
        path: Path,
        loop: bool = False,
        capture_factory: Callable[[Any], Any] | None = None,
    ) -> None:
        self._path = Path(path)
        self._loop = bool(loop)
        self._factory = capture_factory or _default_capture
        self._cap: Any = None
        self.fps = 0.0
        self.frame_count = 0  # container frame count (0: unknown)
        self._t0 = 0.0
        self._k = 0  # index of the next frame to deliver (since the last (re)open)
        self._seq = 0
        self.dropped = 0

    def describe(self) -> str:
        return f"video file {self._path}"

    def nominal_fps(self) -> float:
        if self._cap is None:
            self._open()  # validates the file and reads its rate
            self.stop()  # nothing stays open before start()
        return self.fps

    def reported_fps(self) -> float | None:
        return self.fps if self._cap is not None else None

    def _open(self) -> None:
        import cv2

        cap = self._factory(str(self._path))
        if cap is None or not cap.isOpened():
            raise CameraSourceError(f"{self.describe()}: cannot open")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not (fps > 0.0 and fps < 1000.0):
            cap.release()
            raise CameraSourceError(f"{self.describe()}: no usable frame rate ({fps!r})")
        count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        self._cap, self.fps = cap, fps
        self.frame_count = int(count) if np.isfinite(count) and count > 0 else 0
        self._t0, self._k = time.perf_counter(), 0

    def start(self, timeout_s: float) -> None:
        if self._cap is None:
            self._open()  # playback clock (t0, k) starts here
        log.info("%s opened: %.2f fps, %s frames, loop=%s", self.describe(), self.fps,
                 self.frame_count or "unknown", self._loop)

    def _check_end(self) -> None:
        """A failed read at frame ``_k``: raise unless it is the real end.

        The container frame count is an estimate for some formats (webm clips
        in tools/eval_video: count 1503 / 1859 vs 1501 / 1855 frames decoded,
        2026-12-10), so the last max(5, 1 %) frames count as the end."""
        slack = max(5, int(np.ceil(0.01 * self.frame_count)))
        if self.frame_count and self._k < self.frame_count - slack:
            raise CameraSourceError(
                f"{self.describe()}: no frame at {self._k} of {self.frame_count} "
                "(truncated file or decode failure)")
        if not self.frame_count:
            log.warning("%s: frame count unknown; treating the failed read at frame %d as "
                        "the end of the file", self.describe(), self._k)

    def read(self, timeout_s: float) -> FrameBundle | None:
        if self._cap is None:
            raise CameraSourceError(f"{self.describe()}: not started")
        due = self._t0 + self._k / self.fps
        wait = due - time.perf_counter()
        if wait > timeout_s:
            time.sleep(max(0.0, timeout_s))
            return None
        if wait > 0.0:
            time.sleep(wait)
        # Behind real time by a whole frame or more: skip to the current one.
        late = int((time.perf_counter() - self._t0) * self.fps) - self._k
        for _ in range(max(0, late)):
            if not self._cap.grab():
                break
            self._k += 1
            self.dropped += 1
        ok, bgr = self._cap.read()
        if not ok or bgr is None:
            self._check_end()
            if not self._loop:
                raise SourceEnded(f"{self.describe()}: end of file")
            self._cap.release()
            self._cap = None
            self._open()
            ok, bgr = self._cap.read()
            if not ok or bgr is None:
                raise CameraSourceError(f"{self.describe()}: no frame after reopening")
        ts = time.perf_counter()
        self._k += 1
        self._seq += 1
        return FrameBundle(frame_id=self._seq, ts=ts, color_bgr=bgr)

    def stop(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:  # noqa: BLE001
                pass
            self._cap = None
