"""M1 — RealSense D435i + MediaPipe Pose tracker (spec §4.1).

Implemented to spec but verified by smoke test only when hardware is connected.
The Phase 1 acceptance path uses :class:`tracker.mock_tracker.MockTracker` instead.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

import numpy as np
from numpy.typing import NDArray

from core.types import SkeletonFrame
from tracker.body_backend import BodyBackend
from tracker.frame_tracker import PoseFrameTracker
from tracker.hand_backend import HandBackend

log = logging.getLogger(__name__)

# Re-exported for backward compatibility (used by app.viz_camera). Pose+depth
# logic now lives in tracker.body_backend.MediaPipeBodyBackend.
MEDIAPIPE_LANDMARK_TO_NAME: dict[int, str] = {
    0: "head",
    11: "left_shoulder",
    12: "right_shoulder",
    13: "left_elbow",
    14: "right_elbow",
    15: "left_wrist",
    16: "right_wrist",
    23: "left_hip",
    24: "right_hip",
}


class RealSenseUnavailableError(RuntimeError):
    """Raised when pyrealsense2 / mediapipe wheels are missing or no D435i is found."""


def _import_realsense() -> Any:
    try:
        import pyrealsense2 as rs  # type: ignore
    except ImportError as exc:
        raise RealSenseUnavailableError(
            "pyrealsense2 not installed; install with `pip install -e .[realsense]` "
            "(or `pip install pyrealsense2`)"
        ) from exc
    return rs


def median_depth_3x3(depth_image: NDArray[np.uint16], px: int, py: int) -> float:
    """Return the 3x3 median depth (in meters, after applying ``depth_scale`` upstream).

    Caller passes depth in metres already scaled. We use a 3x3 window around (px, py),
    skipping zeros (invalid depth), to suppress speckle (FR-1.5).
    """
    h, w = depth_image.shape
    x0, x1 = max(0, px - 1), min(w, px + 2)
    y0, y1 = max(0, py - 1), min(h, py + 2)
    window = depth_image[y0:y1, x0:x1].ravel()
    valid = window[window > 0]
    if valid.size == 0:
        return 0.0
    return float(np.median(valid))


class RealSenseTracker(PoseFrameTracker):
    """Capture color+depth from a D435i and emit 3D keypoints in the camera frame.

    Capture only; pose inference + SkeletonFrame assembly is the shared
    :class:`tracker.frame_tracker.PoseFrameTracker` (WP6 R6-2)."""

    def __init__(
        self,
        color_resolution: tuple[int, int] = (640, 480),
        depth_resolution: tuple[int, int] = (640, 480),
        fps: int = 30,
        depth_max_m: float = 4.0,
        body_backend: BodyBackend | None = None,
        hand_backend: HandBackend | None = None,
        enable_imu: bool = False,
        accel_fps: int = 200,
        gravity_lpf_alpha: float = 0.02,
        gravity_warmup_frames: int = 10,
        gravity_norm_tol: float = 0.30,
        gravity_axis_sign: float = 1.0,
    ) -> None:
        super().__init__(body_backend=body_backend, hand_backend=hand_backend)
        self._color_resolution = color_resolution
        self._depth_resolution = depth_resolution
        self._fps = fps
        self._depth_max_m = depth_max_m
        # IMU gravity: when enabled, the D435i accelerometer is streamed and a
        # measured torso-up vector is produced for the aligner (replaces the
        # hard-coded config gravity_up). Pure estimation logic in tracker.gravity.
        self._enable_imu = bool(enable_imu)
        self._accel_fps = int(accel_fps)
        self._gravity_est: Any = None
        if self._enable_imu:
            from tracker.gravity import GravityEstimator

            self._gravity_est = GravityEstimator(
                lpf_alpha=gravity_lpf_alpha,
                warmup_frames=gravity_warmup_frames,
                norm_tol=gravity_norm_tol,
                axis_sign=gravity_axis_sign,
            )
        self._R_accel_optical: NDArray[np.float64] | None = None  # accel->color rot
        self._latest_gravity_up: NDArray[np.float64] | None = None
        self._rs_pipeline: Any = None
        self._rs_align: Any = None
        self._depth_scale: float = 0.001
        self._intrinsics: Any = None
        self._hw_offset: float | None = None  # rs_hw_ts - perf_counter offset
        self._bundle_seq = 0  # FrameBundle.frame_id, counted only while bundle_sink is set (WP1)

    def _open_pipeline(self) -> None:
        rs = _import_realsense()
        cfg = rs.config()
        cfg.enable_stream(
            rs.stream.color, self._color_resolution[0], self._color_resolution[1],
            rs.format.bgr8, self._fps,
        )
        cfg.enable_stream(
            rs.stream.depth, self._depth_resolution[0], self._depth_resolution[1],
            rs.format.z16, self._fps,
        )
        if self._enable_imu:
            # Accelerometer only (gyro not needed for gravity-up on a static mount).
            # D435i accel offers 100/200/400 fps — the rate MUST be given or
            # pipeline.start raises "Couldn't resolve requests".
            cfg.enable_stream(rs.stream.accel, rs.format.motion_xyz32f, self._accel_fps)
        self._rs_pipeline = rs.pipeline()
        profile = self._rs_pipeline.start(cfg)
        self._rs_align = rs.align(rs.stream.color)
        depth_sensor = profile.get_device().first_depth_sensor()
        self._depth_scale = float(depth_sensor.get_depth_scale())
        color_profile = profile.get_stream(rs.stream.color)
        self._intrinsics = color_profile.as_video_stream_profile().get_intrinsics()
        self._intr_params = (
            float(self._intrinsics.fx),
            float(self._intrinsics.fy),
            float(self._intrinsics.ppx),
            float(self._intrinsics.ppy),
        )
        if self._enable_imu:
            # Rotation that maps an accel-frame vector into the color optical frame,
            # so gravity comes out in the same frame as the keypoints. If anything
            # fails (no IMU / extrinsics), degrade gracefully to the fixed vector.
            try:
                accel_profile = profile.get_stream(rs.stream.accel)
                extr = accel_profile.get_extrinsics_to(color_profile)
                self._R_accel_optical = np.array(extr.rotation, dtype=np.float64).reshape(
                    3, 3, order="F"
                )
            except Exception as exc:  # noqa: BLE001
                log.warning("IMU extrinsics unavailable (%s); disabling gravity IMU", exc)
                self._enable_imu = False
                self._R_accel_optical = None

    def _open_backends(self) -> None:
        if self._body_backend is None:
            raise RealSenseUnavailableError(
                "RealSenseTracker requires a body_backend (use MediaPipeBodyBackend or Hmr2BodyBackend)"
            )
        # If the body backend (or its inner mediapipe helper for HMR2) needs depth
        # deprojection, wire it up now that intrinsics + depth_scale are known.
        self._inject_deprojector(self._body_backend)
        self._body_backend.start()
        if self._hand_backend is not None:
            self._hand_backend.start()

    def _inject_deprojector(self, backend: Any) -> None:
        rs = _import_realsense()
        intr = self._intrinsics
        depth_scale = self._depth_scale

        def deproject(px: float, py: float, depth_m: float) -> tuple[float, float, float]:
            xyz = rs.rs2_deproject_pixel_to_point(intr, [px, py], depth_m)
            return float(xyz[0]), float(xyz[1]), float(xyz[2])

        if hasattr(backend, "set_deprojector"):
            backend.set_deprojector(deproject, depth_scale)
        # For composite backends (e.g. Hmr2BodyBackend wraps a MediaPipeBodyBackend),
        # also walk into the inner helper.
        inner = getattr(backend, "_mediapipe", None)
        if inner is not None and hasattr(inner, "set_deprojector"):
            inner.set_deprojector(deproject, depth_scale)

    def start(self) -> None:
        if self._thread is not None:
            return
        self._open_pipeline()
        self._open_backends()
        lock = getattr(self._body_backend, "operator_lock", None)
        if lock is not None:
            lock.forget()  # each run enrolls its own operator
        self._operator_acquisitions = 0
        self._reacquired_pending = False
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, name="realsense-tracker", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._rs_pipeline is not None:
            try:
                self._rs_pipeline.stop()
            except Exception:  # noqa: BLE001
                pass
            self._rs_pipeline = None
        if self._body_backend is not None:
            try:
                self._body_backend.stop()
            except Exception:  # noqa: BLE001
                pass
        if self._hand_backend is not None:
            try:
                self._hand_backend.stop()
            except Exception:  # noqa: BLE001
                pass

    def _update_gravity(self, frames: Any) -> None:
        """Extract one accel sample, rotate into the optical frame, feed estimator."""
        rs = _import_realsense()
        accel = frames.first_or_default(rs.stream.accel)
        if not accel or self._R_accel_optical is None:
            return
        m = accel.as_motion_frame().get_motion_data()
        a_sensor = np.array([m.x, m.y, m.z], dtype=np.float64)
        a_optical = self._R_accel_optical @ a_sensor
        up = self._gravity_est.update(a_optical)
        if up is not None:
            self._latest_gravity_up = up

    def latest_gravity_up(self) -> NDArray[np.float64] | None:
        """Measured torso-up vector (color optical frame), or None until the IMU
        estimate is warmed up / when IMU is disabled. Callers fall back to the
        fixed config gravity_up when this is None."""
        return self._latest_gravity_up

    def _convert_hw_ts(self, hw_ts_ms: float) -> float:
        # RealSense gives milliseconds in its own clock; lock to perf_counter on
        # the first frame so downstream code reads a monotonic perf_counter scale.
        now = time.perf_counter()
        if self._hw_offset is None:
            self._hw_offset = now - hw_ts_ms / 1000.0
        return self._hw_offset + hw_ts_ms / 1000.0

    def _process_one(self) -> SkeletonFrame | None:
        try:
            frames = self._rs_pipeline.wait_for_frames(timeout_ms=1000)
        except RuntimeError as exc:
            log.warning("RealSense wait_for_frames failed (%s); will retry", exc)
            return None

        # IMU gravity: read the accelerometer from the RAW frameset (motion frames
        # are not part of the color-aligned set) and update the gravity estimate.
        if self._enable_imu and self._gravity_est is not None:
            self._update_gravity(frames)

        aligned = self._rs_align.process(frames)
        color_frame = aligned.get_color_frame()
        depth_frame = aligned.get_depth_frame()
        if not color_frame or not depth_frame:
            return None

        color_image = np.asanyarray(color_frame.get_data())
        depth_image: NDArray[np.uint16] = np.asanyarray(depth_frame.get_data())
        # Expose the live BGR frame for monitors even when detection later fails.
        self._latest_color = color_image

        # 라이브 latency 측정에는 hw 클록 변환 대신 호스트 perf_counter 사용.
        # RealSense hw 클록과 perf_counter 사이 drift (1ms/sec 정도)로 인해
        # 변환된 timestamp가 미래 시간처럼 보여 latency가 음수가 되는 문제를 회피.
        _hw_ts_unused = self._convert_hw_ts(float(color_frame.get_timestamp()))
        ts = time.perf_counter()

        frame = self._skeleton_from_color(color_image, depth_image, ts)
        if frame is not None and self.bundle_sink is not None:
            # WP1 recorder only: librealsense reuses the frame buffers once the
            # frameset is released, so the recorder gets copies (made after
            # inference; nothing above changes). Not run on a real camera yet.
            # Imported here so the RealSense import graph is unchanged when off.
            from tracker.camera_source import FrameBundle

            self._bundle_seq += 1
            self._pending_bundle = FrameBundle(
                frame_id=self._bundle_seq,
                ts=ts,
                color_bgr=np.array(color_image, copy=True),
                depth_u16=np.array(depth_image, copy=True),
                intrinsics=self._intr_params,
                depth_scale=self._depth_scale,
            )
        return frame

    def _run(self) -> None:
        rs = _import_realsense()
        backoff = 0.1
        while not self._stop.is_set():
            try:
                frame = self._process_one()
            except RuntimeError as exc:
                log.warning("RealSense pipeline error (%s); reopening", exc)
                try:
                    self._rs_pipeline.stop()
                except Exception:  # noqa: BLE001
                    pass
                time.sleep(backoff)
                backoff = min(backoff * 2.0, 2.0)
                try:
                    self._open_pipeline()
                    backoff = 0.1
                except Exception as restart_exc:  # noqa: BLE001
                    log.warning("RealSense restart failed: %s", restart_exc)
                continue
            _ = rs  # keep symbol referenced for potential future use
            if frame is None:
                continue
            self._publish(frame)
