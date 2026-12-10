"""Shared pose-inference half of the live trackers (WP6 R6-2).

:class:`PoseFrameTracker` turns one captured color frame (+ optional aligned
depth) into a :class:`core.types.SkeletonFrame`: body backend -> operator-lock
re-acquisition handling -> hand backend -> frame. It also holds the
latest-frame slot the control loop reads. The capture half lives in the
subclasses: :class:`tracker.realsense_tracker.RealSenseTracker` (pyrealsense2,
color + depth + optional IMU) and :class:`tracker.camera_tracker.CameraTracker`
(a :class:`tracker.camera_source.CameraSource`: webcam or video file, RGB only).

This module must not import pyrealsense2 (webcam / video installs run without it).
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
from numpy.typing import NDArray

from core.types import SkeletonFrame
from tracker.body_backend import BodyBackend
from tracker.hand_backend import (
    HAND_GRIPPER_LANDMARK_TO_SUFFIX,
    HAND_LANDMARK_TO_SUFFIX,
    HandBackend,
)

log = logging.getLogger(__name__)


class PoseFrameTracker:
    """Latest-frame slot + color frame -> SkeletonFrame (no capture)."""

    def __init__(
        self,
        body_backend: BodyBackend | None = None,
        hand_backend: HandBackend | None = None,
    ) -> None:
        # Body backend produces the 11 canonical keypoints + bbox + wrist image
        # coords. MediaPipe by default; can be swapped to HMR2 for occlusion
        # robustness via config (see tracker.body_backend).
        self._body_backend = body_backend
        # Optional hand backend for wrist orientation + upper-arm twist (sh_yaw).
        # When None, hands are skipped; retargeter falls back to 0 for w_yaw/w_pitch.
        self._hand_backend = hand_backend
        # WP4(a): also forward the thumb / index tips (keypoints only, no confidence
        # entry; core/gripper.py). Set by the caller when gripper.enabled; off by default.
        self.forward_gripper_landmarks = False
        self._operator_acquisitions = 0
        self._reacquired_pending = False  # a flagged frame not yet read (see _publish)
        self._lock = threading.Lock()
        self._latest: SkeletonFrame | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        # Exposed for live monitors (app.viz_teleop): most recent BGR color frame
        # and pinhole intrinsics (fx, fy, ppx, ppy). Written by the capture thread,
        # read by the UI thread; a numpy reference swap is atomic in CPython so no
        # lock is needed for a best-effort viz snapshot.
        self._latest_color: NDArray[np.uint8] | None = None
        self._intr_params: tuple[float, float, float, float] | None = None
        # Most recent raw body detection (bbox + wrist image coords) for monitors.
        self._latest_detection: Any = None
        self._last_mp_timestamp_ms: int = 0  # body backends in VIDEO mode need monotonic ts
        # WP1 recorder (EXTENSION_SPEC WP1 §6): when set, the capture half puts
        # the FrameBundle of each published SkeletonFrame in _pending_bundle and
        # _publish hands it to this sink inside the same lock section as the
        # frame (bundle.ts == frame.timestamp). None (default): no bundle is
        # built or copied and _publish is unchanged apart from one None check.
        # The sink must not block (the recorder only appends to its queue).
        self.bundle_sink: Callable[[Any], None] | None = None
        self._pending_bundle: Any = None
        self.bundle_sink_errors = 0

    def latest(self) -> SkeletonFrame | None:
        with self._lock:
            frame = self._latest
            if frame is not None and getattr(frame, "operator_reacquired", False):
                self._reacquired_pending = False  # the flagged frame reached a reader
            return frame

    def _publish(self, frame: SkeletonFrame) -> None:
        """Store ``frame`` as the latest. ``operator_reacquired`` is a one-frame
        event: if a flagged frame is replaced before any reader took it, the
        flag moves to the replacing frame (sticky until delivered)."""
        with self._lock:
            if getattr(frame, "operator_reacquired", False):
                self._reacquired_pending = True
            elif self._reacquired_pending:
                frame.operator_reacquired = True
            self._latest = frame
            bundle = self._pending_bundle
            if bundle is not None:
                self._pending_bundle = None
                sink = self.bundle_sink
                if sink is not None:
                    try:
                        sink(bundle)
                    except Exception:  # noqa: BLE001 - recording never stops tracking
                        self.bundle_sink_errors += 1

    def latest_color(self) -> NDArray[np.uint8] | None:
        """Most recent BGR color frame (for live monitors). None until first capture."""
        return self._latest_color

    @property
    def intrinsics_params(self) -> tuple[float, float, float, float] | None:
        """Color-stream pinhole intrinsics (fx, fy, ppx, ppy). None until started,
        and always None for a source without calibrated intrinsics (webcam)."""
        return self._intr_params

    def latest_detection(self) -> Any:
        """Most recent body detection (bbox + wrist image coords), or None on miss.

        Reliable image-space info for monitors — independent of the backend's 3D
        coordinate scale (HMR2's virtual-camera metric won't reproject onto the
        RealSense image, but the bbox/wrist pixels always will)."""
        return self._latest_detection

    def stream(self) -> Iterator[SkeletonFrame]:
        # The threaded design exposes frames via latest(); a blocking iterator just
        # polls. Most callers should use the Protocol's latest() instead.
        last_ts = 0.0
        while not self._stop.is_set():
            frame = self.latest()
            if frame is not None and frame.timestamp != last_ts:
                last_ts = frame.timestamp
                yield frame
            else:
                time.sleep(0.001)

    def _skeleton_from_color(
        self,
        color_image: NDArray[np.uint8],
        depth_image: NDArray[np.uint16] | None,
        ts: float,
    ) -> SkeletonFrame | None:
        """Pose inference + SkeletonFrame assembly for one captured BGR frame
        stamped ``ts`` (host perf_counter). ``depth_image`` is the aligned depth,
        or None for an RGB-only source."""
        # Backends in VIDEO mode require strictly monotonic ms timestamps.
        timestamp_ms = max(int(ts * 1000), self._last_mp_timestamp_ms + 1)
        self._last_mp_timestamp_ms = timestamp_ms

        # MediaPipe / HMR2 expect RGB.
        rgb = color_image[..., ::-1].copy()

        assert self._body_backend is not None
        body_det = self._body_backend.detect(rgb, timestamp_ms, depth_image)
        self._latest_detection = body_det  # expose for monitors (None on miss)
        if body_det is None:
            return None

        keypoints = dict(body_det.keypoints)
        confidence = dict(body_det.confidence)

        # The body backend's operator lock (tracker/operator_lock.py) acquired the
        # operator on this frame (first acquisition or a re-acquisition, possibly
        # of someone else): the backend already rebuilt its depth-lift state; the
        # hand backend's temporal state belongs to the previous track. Core
        # latches a HOLD on the flag (deadman release -> press to resume).
        reacquired = bool(getattr(body_det, "reacquired", False))
        if reacquired:
            log.warning("operator %sacquired by the body backend's operator lock",
                        "re-" if self._operator_acquisitions else "")
            self._operator_acquisitions += 1
            reset = getattr(self._hand_backend, "reset", None)
            if callable(reset):
                reset()

        # Hand landmarks — optional, for wrist orientation + upper-arm twist.
        if self._hand_backend is not None and body_det.wrist_image_xy:
            self._inject_hand_keypoints(
                rgb, timestamp_ms, body_det.wrist_image_xy, keypoints, confidence
            )

        frame = SkeletonFrame(timestamp=ts, keypoints=keypoints, confidence=confidence)
        frame.operator_reacquired = reacquired  # core/types.py field (protocol minor 1 contract)
        return frame

    def _inject_hand_keypoints(
        self,
        rgb_image: NDArray[np.uint8],
        timestamp_ms: int,
        wrist_image_xy: dict[str, tuple[float, float]],
        keypoints: dict[str, NDArray[np.float64]],
        confidence: dict[str, float],
    ) -> None:
        """Delegate to the configured HandBackend and merge results into the frame.

        Backends return wrist-relative metric vectors in image-aligned axes
        (same convention as pose_world_landmarks); we translate them onto the
        body wrist position so the aligner rotates everything together into the
        torso frame in one shot.
        """
        assert self._hand_backend is not None
        try:
            detections = self._hand_backend.detect(
                rgb_image, timestamp_ms, wrist_image_xy
            )
        except Exception as exc:  # noqa: BLE001
            log.debug("hand backend detect failed: %s", exc)
            return

        for det in detections:
            body_wrist_key = f"{det.side}_wrist"
            if body_wrist_key not in keypoints:
                continue
            body_wrist_pos = keypoints[body_wrist_key]
            if float(np.linalg.norm(body_wrist_pos)) < 1e-6:
                # Body wrist itself failed visibility — anchoring on (0,0,0) would
                # corrupt downstream geometry.
                continue
            for idx, rel in det.landmarks.items():
                suffix = HAND_LANDMARK_TO_SUFFIX.get(idx)
                if suffix is None:
                    tip = HAND_GRIPPER_LANDMARK_TO_SUFFIX.get(idx)
                    if tip is not None and self.forward_gripper_landmarks:
                        # No confidence entry: mean_confidence unchanged (the gripper
                        # gates on <side>_hand_wrist's, the same detection's).
                        keypoints[f"{det.side}_{tip}"] = body_wrist_pos + rel
                    continue
                keypoints[f"{det.side}_{suffix}"] = body_wrist_pos + rel
                confidence[f"{det.side}_{suffix}"] = det.confidence
