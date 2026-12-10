"""Phase 1 entrypoint — wires tracker, aligner, retargeter, filter, safety, publisher.

Usage (PowerShell):
    .\\scripts\\run.ps1 --config .\\config\\default.yaml --tracker mock --publisher mock \\
        --replay .\\tests\\fixtures\\arm_circle.jsonl
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import math
import os
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from core.aligner import resolve_gravity_up
from core.gripper import gripper_config
from core.safety import PynputHotkey, SafetyLayer, key_state_supported, platform_remote_session
from core.teleop_step import (
    SIM_PUBLISHERS,
    TeleopStep,
    build_filter,
    build_safety_config,
    check_gripper_publisher,
    check_publisher_model,
    cycle_dt_from_cfg,
    source_loss_limits,
)
from core.types import JointCommand
from publisher.mock_publisher import MockPublisher
from publisher.udp_publisher import UdpPublisherSkeleton
from tracker.body_backend import BodyBackend, MediaPipeBodyBackend
from tracker.hand_backend import HandBackend, MediaPipeHandBackend
from tracker.mock_tracker import MockTracker

log = logging.getLogger(__name__)


class DeadmanRequiredError(ValueError):
    """A non-simulator publisher (real hardware) was asked to run without the
    deadman / E-stop hotkeys."""


def check_deadman_policy(publisher_kind: str, require_deadman: bool) -> None:
    """Every non-sim publisher (dynamixel incl. --dxl-jog, udp, ...) needs the
    deadman hotkey: without it core.teleop_step sets allow_without_deadman and
    commands flow with no deadman and no E-stop key. No override exists.
    They also need a real key-state source (Windows GetAsyncKeyState): the
    listener's events alone stay "held" after a lost key-up."""
    if publisher_kind not in SIM_PUBLISHERS and not require_deadman:
        raise DeadmanRequiredError(
            f"refusing to run publisher {publisher_kind!r} without --deadman: it drives real "
            "hardware, and without the hotkey backend there is no deadman and no E-stop key. "
            "Re-run with --deadman (--allow-no-deadman is simulator-only)."
        )
    if publisher_kind not in SIM_PUBLISHERS and not key_state_supported():
        raise DeadmanRequiredError(
            f"refusing to run publisher {publisher_kind!r} on {sys.platform}: the deadman "
            "level must be confirmed against the real key state (GetAsyncKeyState, Windows "
            "only); listener events alone stay held after a lost key-up."
        )
    if publisher_kind not in SIM_PUBLISHERS and platform_remote_session():
        # As C++ AppRunner (--hotkey win32 is refused in a Remote Desktop
        # session); PynputHotkey re-checks it on every read.
        raise DeadmanRequiredError(
            f"refusing to run publisher {publisher_kind!r} in a Remote Desktop session: a "
            "stalled link leaves the deadman key reading held; run at the robot's console."
        )


DEPTHLESS_TRACKERS = ("webcam", "video")


class SourceNotValidatedError(ValueError):
    """An RGB-only camera source was asked to drive a non-simulator publisher."""


def check_source_policy(tracker_kind: str, publisher_kind: str) -> None:
    """Webcam / video-file input is simulator-only until it is validated on the
    robot (WP6): no depth, no IMU, and its keypoint accuracy, confidence
    distribution and latency are not measured. Every hardware publisher is
    refused before any device is opened; the RealSense and mock paths are
    unchanged."""
    if tracker_kind in DEPTHLESS_TRACKERS and publisher_kind not in SIM_PUBLISHERS:
        raise SourceNotValidatedError(
            f"refusing to run publisher {publisher_kind!r} with --tracker {tracker_kind}: "
            "RGB-only input (no depth, no IMU, accuracy and latency not measured) is "
            f"simulator-only ({', '.join(sorted(SIM_PUBLISHERS))}) until validated on hardware."
        )


def _tracker_pose_cfg(cfg: dict[str, Any], tracker_kind: str) -> dict[str, Any]:
    """Pose / hand backend settings for ``tracker_kind``: ``tracker.realsense``,
    and for webcam / video that section overlaid with ``tracker.<kind>`` (so a
    webcam profile overrides e.g. body_backend, enable_imu, gravity_up there)."""
    from core.config import _deep_merge

    t_cfg = cfg.get("tracker", {}) or {}
    base = dict(t_cfg.get("realsense", {}) or {})
    if tracker_kind in DEPTHLESS_TRACKERS:
        return _deep_merge(base, dict(t_cfg.get(tracker_kind, {}) or {}))
    return base


def _load_config(path: Path) -> dict[str, Any]:
    # Resolves the include: list in config/ubp.yaml and deep-merges the
    # purpose-split files (tracker/retarget/robot/filter/joint_limit/...).
    from core.config import load_config

    return load_config(path)


def _build_publisher(cfg: dict[str, Any], publisher_kind: str, dxl_jog: str | None = None) -> Any:
    pub_cfg = cfg.get("publisher", {})
    rate_hz = int(pub_cfg.get("rate_hz", 100))
    if publisher_kind == "mock":
        log_path = pub_cfg.get("log_path")
        return MockPublisher(rate_hz=rate_hz, log_path=Path(log_path) if log_path else None)
    if publisher_kind == "udp":
        udp = pub_cfg.get("udp", {})
        return UdpPublisherSkeleton(
            host=str(udp.get("host", "127.0.0.1")),
            port=int(udp.get("port", 9000)),
            rate_hz=rate_hz,
        )
    if publisher_kind == "pybullet":
        from publisher.pybullet_publisher import PyBulletPublisher

        pb_cfg = pub_cfg.get("pybullet", {})
        return PyBulletPublisher(
            urdf_path=Path(pb_cfg.get("urdf_path", "./models/ubp.urdf")),
            rate_hz=rate_hz,
            gui=bool(pb_cfg.get("gui", True)),
            fixed_base=bool(pb_cfg.get("fixed_base", True)),
            init_pose=tuple(pb_cfg.get("init_pose", [0.0, 0.0, 0.0])),
        )
    if publisher_kind == "mujoco":
        from publisher.mujoco_publisher import MuJoCoPublisher

        mj_cfg = pub_cfg.get("mujoco", {})
        return MuJoCoPublisher(
            model_path=Path(mj_cfg.get("model_path", "./models/ubp.xml")),
            rate_hz=rate_hz,
            gui=bool(mj_cfg.get("gui", True)),
        )
    if publisher_kind == "dynamixel":
        from publisher.dynamixel_publisher import (
            DynamixelPublisher,
            build_directions_from_config,
            build_servo_reverse_from_config,
            build_servos_from_config,
        )

        dxl_cfg = pub_cfg.get("dynamixel", {})
        jd_cfg = dxl_cfg.get("joint_directions") or {}
        servos = build_servos_from_config(dxl_cfg["servos"])
        # D8 ramp / E-stop safe pose must cover every servo (hw-safety F-D).
        uncovered = sorted(set(servos) - set((cfg.get("safety") or {}).get("safe_pose") or {}))
        if uncovered:
            raise ValueError("safety.safe_pose is missing dynamixel servo joint(s): "
                             + ", ".join(uncovered))
        return DynamixelPublisher(
            port=str(dxl_cfg["port"]),
            baud=int(dxl_cfg.get("baud", 1_000_000)),
            servos=servos,
            rate_hz=rate_hz,
            directions=build_directions_from_config(jd_cfg.get("joints")),
            directions_validated=bool(jd_cfg.get("validated", False)),
            mechanical_limits={j: (float(lo), float(hi)) for j, (lo, hi)
                               in (cfg.get("filter") or {}).get("mechanical_limits", {}).items()},
            mode="jog" if dxl_jog else "teleop",
            jog_joint=dxl_jog,
            # No code defaults for the servo-side backstop: unset -> start refused.
            profile_velocity=_opt_int(dxl_cfg.get("profile_velocity")),
            profile_acceleration=_opt_int(dxl_cfg.get("profile_acceleration")),
            on_exit=str(dxl_cfg.get("on_exit", "hold")),
            hw_error_check_hz=float(dxl_cfg.get("hw_error_check_hz", 4.0)),
            read_fail_limit=int(dxl_cfg.get("read_fail_limit", 3)),
            servo_reverse=build_servo_reverse_from_config(jd_cfg.get("joints")),
        )
    raise ValueError(f"unknown publisher: {publisher_kind}")


def _opt_int(value: Any, what: str = "register value") -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or float(value) != int(value):
        raise ValueError(f"expected an integer {what}, got {value!r}")
    return int(value)


def _build_body_backend(rs_cfg: dict[str, Any], pose_cfg: dict[str, Any]) -> BodyBackend:
    """Build the body-pose backend selected by ``tracker.realsense.body_backend``.

    Options: ``mediapipe`` (default) or ``hmr2`` (4D-Humans / HMR2.0,
    SMPL-prior, GPU; better under upper-body occlusion). HMR2 wraps a
    MediaPipe helper internally for the body bbox + wrist image coords.
    """
    backend_name = (rs_cfg.get("body_backend") or "mediapipe").lower()
    model_path = rs_cfg.get("model_asset_path")
    if not model_path:
        raise ValueError("tracker.realsense.model_asset_path is required")
    min_visibility = float(pose_cfg.get("min_visibility", 0.5))
    use_world = bool(rs_cfg.get("use_world_landmarks", False))
    depth_max_m = float(rs_cfg.get("depth_max_m", 4.0))

    mp_backend = MediaPipeBodyBackend(
        model_asset_path=str(model_path),
        min_visibility=min_visibility,
        use_world_landmarks=use_world,
        depth_max_m=depth_max_m,
    )
    if backend_name == "mediapipe":
        return mp_backend
    if backend_name == "hmr2":
        try:
            from tracker.hmr2_body_backend import Hmr2BodyBackend
        except ImportError as exc:
            log.warning("HMR2 backend unavailable (%s); falling back to MediaPipe", exc)
            return mp_backend
        return Hmr2BodyBackend(
            mediapipe_helper=mp_backend,
            device=str(rs_cfg.get("hmr2_device", "cuda")),
            checkpoint_path=rs_cfg.get("hmr2_checkpoint_path"),
            bbox_padding=float(rs_cfg.get("hmr2_bbox_padding", 0.15)),
        )
    if backend_name == "rtmpose":
        try:
            from tracker.rtmpose_body_backend import RTMPoseBodyBackend
        except ImportError as exc:
            log.warning("RTMPose backend unavailable (%s); falling back to MediaPipe", exc)
            return mp_backend
        # RTMPose is 2D-only -> always the depth-deproject path (use_world_landmarks
        # is ignored here; it only applies to the MediaPipe fallback).
        return RTMPoseBodyBackend(
            mode=str(rs_cfg.get("rtmpose_mode", "balanced")),
            device=str(rs_cfg.get("rtmpose_device", "cuda")),
            onnx_backend=str(rs_cfg.get("rtmpose_onnx_backend", "onnxruntime")),
            min_visibility=min_visibility,
            depth_max_m=depth_max_m,
            depth_lift=rs_cfg.get("depth_lift"),
        )
    raise ValueError(f"unknown body_backend: {backend_name!r}")


def _build_hand_backend(rs_cfg: dict[str, Any]) -> HandBackend | None:
    """Build the hand backend selected by ``tracker.realsense.hand_backend``.

    Options: ``mediapipe`` (default, CPU, 7.5 MB model) or ``hamer`` (GPU,
    requires PyTorch + HaMeR + MANO; see scripts/install_hamer.ps1). When the
    backend is ``null`` or its model is missing, returns None and the
    retargeter falls back to 0 for sh_yaw/w_yaw/w_pitch.
    """
    backend_name = (rs_cfg.get("hand_backend") or "mediapipe").lower()
    if backend_name in ("none", "off", "null"):
        return None
    if backend_name == "hamer":
        try:
            from tracker.hamer_hand_backend import HamerHandBackend
        except ImportError as exc:
            log.warning("HaMeR backend unavailable (%s); skipping hand tracking", exc)
            return None
        return HamerHandBackend(
            device=str(rs_cfg.get("hamer_device", "cuda")),
            checkpoint_path=rs_cfg.get("hamer_checkpoint_path"),
            mano_dir=rs_cfg.get("mano_dir"),
        )
    if backend_name == "mediapipe":
        model_path = rs_cfg.get("hand_model_asset_path")
        if not model_path:
            return None
        return MediaPipeHandBackend(
            model_asset_path=str(model_path),
            min_confidence=float(rs_cfg.get("hand_min_confidence", 0.5)),
        )
    raise ValueError(f"unknown hand_backend: {backend_name!r}")


TRACKER_KINDS = ("mock", "realsense", "webcam", "video")


def resolve_tracker_kind(cli_kind: str | None, cfg: dict[str, Any]) -> tuple[str, str]:
    """R6-7: ``(kind, origin)`` with origin ``cli`` / ``config`` / ``default``.

    ``--tracker`` when given. Without it the kind is ``mock`` (the CLI default
    before WP6) UNLESS the config's ``tracker.type`` is ``webcam`` or ``video``:
    those RGB-only, simulator-only kinds are the only ones a config may select
    implicitly. ``tracker.type: realsense`` (config/tracker.yaml, default.yaml,
    loose_visibility.yaml) never opens the live camera without ``--tracker
    realsense``. An unknown ``tracker.type`` is refused. Every policy check runs
    on the returned kind, before anything is opened."""
    if cli_kind is not None:
        if cli_kind not in TRACKER_KINDS:
            raise ValueError(f"unknown tracker {cli_kind!r} (--tracker): "
                             f"expected one of {', '.join(TRACKER_KINDS)}")
        return cli_kind, "cli"
    cfg_kind = (cfg.get("tracker") or {}).get("type")
    if cfg_kind in DEPTHLESS_TRACKERS:
        return str(cfg_kind), "config"
    if cfg_kind is not None and cfg_kind not in TRACKER_KINDS:
        raise ValueError(f"unknown tracker {cfg_kind!r} (tracker.type): expected one of "
                         f"{', '.join(TRACKER_KINDS)}")
    return "mock", "default"


def _src_float(src_cfg: dict[str, Any], key: str, default: float, kind: str,
               allow_zero: bool = False) -> float:
    value = src_cfg.get(key, default)
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"tracker.{kind}.{key} must be a number, got {value!r}") from None
    if isinstance(value, bool) or not math.isfinite(v) or v < 0.0 or (v == 0.0 and not allow_zero):
        raise ValueError(f"tracker.{kind}.{key} must be finite and {'>=' if allow_zero else '>'} "
                         f"0, got {value!r}")
    return v


def _src_int(src_cfg: dict[str, Any], key: str, default: int | None, kind: str,
             minimum: int = 1) -> int | None:
    v = _opt_int(src_cfg.get(key, default), f"tracker.{kind}.{key}")
    if v is not None and v < minimum:
        raise ValueError(f"tracker.{kind}.{key} must be >= {minimum}, got {v!r}")
    return v


# Hard limits for an RGB-only source's frame rate and control cycle; NOT
# configurable (tracker.<kind>.min_fps / max_fps may only narrow them).
# Floor 10 fps (cycle 100 ms), from the timing chain (core/teleop_step.py,
# config/default.yaml safety: watchdog_factor 4, loss_grace_period_s 0.5,
# ramp_to_safe_s 1.5, hold_after_loss_s 0.5, source_estop_s 3.0):
#   - watchdog 4 x 100 = 400 ms; check_source_timing admits source_timeout_s
#     < watchdog - cycle = 300 ms, still 200 ms below hold_after_loss_s 0.5 s
#     (the loss is seen before the HOLD latches; that bound alone needs > 6 fps,
#     3 x cycle < 0.5 s);
#   - HOLD-branch ramp end ~ 0.5 + 0.5 + 0.1 + 1.5 = 2.6 s < source_estop_s 3.0 s
#     (commanding branch at the largest timeout: 0.3 + 0.5 + 0.1 + 1.5 = 2.4 s);
#   - slew time-step cap 4 x cycle = 0.4 s.
# Ceiling 60 fps: main.loop_rate_hz 60; above it cycle_dt is the loop period anyway.
FPS_HARD_MIN = 10.0
FPS_HARD_MAX = 60.0


def _fps_bounds(src_cfg: dict[str, Any], kind: str) -> tuple[float, float]:
    """``tracker.<kind>.{min_fps, max_fps}`` (default 15 / 60), inside the hard
    limits [FPS_HARD_MIN, FPS_HARD_MAX]. Every safety timing scales with the
    control cycle 1 / fps (D8 default timeout 2x, watchdog 4x, slew time-step
    cap 4x), so a low rate would loosen them."""
    lo = _src_float(src_cfg, "min_fps", 15.0, kind)
    hi = _src_float(src_cfg, "max_fps", 60.0, kind)
    if lo < FPS_HARD_MIN or hi > FPS_HARD_MAX:
        raise ValueError(
            f"tracker.{kind}.min_fps / max_fps [{lo:g}, {hi:g}] widen the hard limits "
            f"[{FPS_HARD_MIN:g}, {FPS_HARD_MAX:g}] (app/main.py, not configurable): the "
            "control cycle, watchdog and source timeouts are derived from the rate")
    if lo > hi:
        raise ValueError(f"tracker.{kind}.min_fps {lo} > max_fps {hi}")
    return lo, hi


def check_source_fps(fps: float, src_cfg: dict[str, Any], kind: str, what: str) -> float:
    lo, hi = _fps_bounds(src_cfg, kind)
    if not (math.isfinite(fps) and lo <= fps <= hi):
        raise ValueError(
            f"{kind} source frame rate {fps!r} ({what}) is outside tracker.{kind}.min_fps / "
            f"max_fps [{lo:g}, {hi:g}]: the control cycle, watchdog and source timeouts are "
            "derived from it")
    return float(fps)


def _source_cycle_fps(cfg: dict[str, Any], kind: str, tracker: Any) -> float:
    """Frame rate that sets the control cycle for an RGB-only source, bounded
    by :func:`check_source_fps`. Webcam: opens the device
    (``tracker.open_source``) and uses the rate the driver reports when it
    differs from the request (both logged); a driver that reports none keeps
    the requested rate. Video: the container rate."""
    requested = float(tracker.nominal_fps())
    fps, what = requested, "container fps"
    if kind == "webcam":
        tracker.open_source()
        reported = tracker.reported_fps()
        what = "requested; the driver reports none"
        if reported is None or not (math.isfinite(reported) and reported > 0.0):
            log.warning("webcam: requested %.1f fps, the driver reports no frame rate (%r); "
                        "the control cycle uses the requested rate", requested, reported)
        elif abs(reported - requested) > 1e-3 * requested:
            log.warning("webcam: requested %.1f fps, the driver reports %.1f fps; the control "
                        "cycle uses the driver's rate", requested, reported)
            fps, what = float(reported), "driver-reported"
        else:
            log.info("webcam: requested %.1f fps, the driver reports %.1f fps",
                     requested, reported)
            what = "driver-reported"
    return check_source_fps(fps, _source_cfg(cfg, kind), kind, what)


def _control_cycle_fps(cfg: dict[str, Any], kind: str, source_fps: float) -> float:
    """Control-cycle rate for an RGB-only source: ``tracker.<kind>.cycle_fps``
    when set (pose inference slower than the camera: the camera keeps
    delivering its own rate, newest frame wins), else the source rate. Bounded
    like a source rate and never above it (a cycle faster than the frames
    would only tighten the timeouts against frames that cannot arrive)."""
    src_cfg = _source_cfg(cfg, kind)
    if src_cfg.get("cycle_fps") is None:
        return source_fps
    what = f"tracker.{kind}.cycle_fps"
    cycle_fps = check_source_fps(_src_float(src_cfg, "cycle_fps", source_fps, kind), src_cfg,
                                 kind, what)
    if cycle_fps > source_fps:
        raise ValueError(f"{what} {cycle_fps:g} is above the source rate {source_fps:g} fps: "
                         "the control cycle must not be faster than the frames")
    log.info("%s: source %.1f fps, control cycle %.1f fps (%s)", kind, source_fps, cycle_fps,
             what)
    return cycle_fps


def _apply_source_timeout(cfg: dict[str, Any], kind: str) -> None:
    """``tracker.<kind>.source_timeout_s`` (webcam / video only) becomes
    ``safety.source_timeout_s`` for this run. Kept under the tracker kind so a
    profile such as config/webcam.yaml never changes the RealSense / mock
    timing when run with ``--tracker realsense`` / ``mock``."""
    src_cfg = _source_cfg(cfg, kind)
    if src_cfg.get("source_timeout_s") is None:
        return
    cfg.setdefault("safety", {})["source_timeout_s"] = _src_float(
        src_cfg, "source_timeout_s", 0.0, kind)


def check_source_timing(cfg: dict[str, Any], kind: str, loop_dt: float) -> None:
    """RGB-only sources: the D8 source timeout must fire before the safety
    watchdog. Liveness is refreshed only by commands / D8 updates, so with
    ``source_timeout_s + cycle_dt >= watchdog_factor * cycle_dt`` a frame gap
    would E-stop("watchdog") before the D8 grace / ramp ever runs -> refused.
    A timeout below 2 frame intervals is allowed but logged (one late frame
    already counts as source loss)."""
    cycle = cycle_dt_from_cfg(cfg, loop_dt)
    timeout, _ = source_loss_limits(cfg, cycle)
    factor = int((cfg.get("safety") or {}).get("watchdog_factor", 4))
    watchdog = factor * cycle
    if timeout + cycle >= watchdog:
        raise ValueError(
            f"{kind}: safety.source_timeout_s {timeout:.3f} s + one control cycle "
            f"({cycle * 1000:.1f} ms) is not below the watchdog ({factor} x cycle = "
            f"{watchdog * 1000:.1f} ms): the watchdog would E-stop before the D8 source-loss "
            "rule runs. Lower source_timeout_s for this frame rate (re-derive it from "
            "tools/camera/measure_webcam.py)")
    if timeout < 2.0 * cycle:
        log.warning("%s: safety.source_timeout_s %.0f ms is below 2 frame intervals (%.0f ms): "
                    "one late frame already counts as source loss", kind, timeout * 1000.0,
                    2000.0 * cycle)


def _source_cfg(cfg: dict[str, Any], kind: str) -> dict[str, Any]:
    return (cfg.get("tracker") or {}).get(kind, {}) or {}


def _build_webcam_source(src_cfg: dict[str, Any]) -> Any:
    """WebcamSource from ``tracker.webcam`` (validated; opens nothing)."""
    from tracker.camera_source import WebcamSource

    fps = None
    if src_cfg.get("fps") is not None:
        fps = check_source_fps(_src_float(src_cfg, "fps", 30.0, "webcam"), src_cfg, "webcam",
                               "tracker.webcam.fps")
    return WebcamSource(
        index=int(_src_int(src_cfg, "index", 0, "webcam", minimum=0) or 0),
        width=_src_int(src_cfg, "width", None, "webcam"),
        height=_src_int(src_cfg, "height", None, "webcam"),
        fps=fps,
        fail_limit=int(_src_int(src_cfg, "fail_limit", 10, "webcam") or 10),
        frozen_frames=int(_src_int(src_cfg, "frozen_frames", 3, "webcam") or 3),
        frozen_tolerance=_src_float(src_cfg, "frozen_tolerance", 0.0, "webcam", allow_zero=True),
        frozen_history=int(_src_int(src_cfg, "frozen_history", 8, "webcam") or 8),
    )


def mock_replay_path(cfg: dict[str, Any], replay: Path | None) -> Path:
    """The mock tracker's JSONL: ``replay``, else ``tracker.mock.jsonl_path``.

    Refused when unset, empty, a directory, nonexistent, or a file with no
    non-blank line in its first 1 MiB (``Path("")`` is ``Path(".")``, which
    exists); a malformed ``tracker`` / ``tracker.mock`` / ``jsonl_path`` is a
    ValueError. Reads only the argument, the config and the start of the file,
    so run() / main() call it before anything is built or opened."""
    raw: Any = replay
    if raw is None:
        t_cfg = cfg.get("tracker") or {}
        mock_cfg = t_cfg.get("mock") if isinstance(t_cfg, dict) else None
        if not isinstance(t_cfg, dict) or not isinstance(mock_cfg, dict | None):
            raise ValueError("tracker / tracker.mock must be a mapping")
        raw = (mock_cfg or {}).get("jsonl_path")
    if raw is not None and not isinstance(raw, str | os.PathLike):
        raise ValueError(f"mock tracker replay path must be a path string, got {raw!r}")
    path = Path(raw) if raw is not None and str(raw) != "" else None
    if path is None or not path.is_file() or not _has_nonblank_line(path):
        raise FileNotFoundError(f"mock tracker requires --replay <jsonl> (a file with at least "
                                f"one non-blank line); got {path!r}")
    return path


def _has_nonblank_line(path: Path, limit: int = 1 << 20) -> bool:
    """True if the first ``limit`` bytes of ``path`` hold a non-whitespace byte."""
    with path.open("rb") as f:
        while limit > 0:
            chunk = f.read(min(limit, 65536))
            if not chunk:
                return False
            if chunk.strip():
                return True
            limit -= len(chunk)
    return False


def _build_tracker(cfg: dict[str, Any], tracker_kind: str, replay: Path | None,
                   publisher_kind: str | None = None) -> Any:
    if tracker_kind in DEPTHLESS_TRACKERS:
        from tracker.camera_source import VideoFileSource
        from tracker.camera_tracker import CameraTracker, check_depthless_pose_config

        # Defence in depth: refused here too, so a caller that skips run()'s
        # check_source_policy cannot build an RGB-only tracker for hardware.
        if publisher_kind is None:
            raise SourceNotValidatedError(
                f"--tracker {tracker_kind}: the publisher kind is required to build an "
                "RGB-only tracker (simulator publishers only)")
        check_source_policy(tracker_kind, publisher_kind)
        pose_cfg = _tracker_pose_cfg(cfg, tracker_kind)
        # R6-4 / R6-10: refused before any backend or device is opened.
        check_depthless_pose_config(pose_cfg, tracker_kind)
        src_cfg = _source_cfg(cfg, tracker_kind)
        read_timeout_s = _src_float(src_cfg, "read_timeout_s", 0.5, tracker_kind)
        open_timeout_s = _src_float(src_cfg, "open_timeout_s", 5.0, tracker_kind)
        source: Any
        if tracker_kind == "webcam":
            source = _build_webcam_source(src_cfg)
        else:
            path = Path(src_cfg["path"]) if src_cfg.get("path") else None
            if path is None or not path.is_file():
                raise FileNotFoundError(f"video tracker requires --video <file> or "
                                        f"tracker.video.path; got {path!r}")
            source = VideoFileSource(path, loop=bool(src_cfg.get("loop", False)))
            # The container rate (read by opening the file; no device).
            check_source_fps(source.nominal_fps(), src_cfg, "video", f"container fps of {path}")
        return CameraTracker(
            source,
            body_backend=_build_body_backend(pose_cfg, cfg["tracker"]["pose"]),
            hand_backend=_build_hand_backend(pose_cfg),
            read_timeout_s=read_timeout_s,
            open_timeout_s=open_timeout_s,
        )
    if tracker_kind == "mock":
        path = mock_replay_path(cfg, replay)
        return MockTracker(jsonl_path=path, loop=bool(cfg["tracker"]["mock"].get("loop", True)))
    if tracker_kind == "realsense":
        from tracker.realsense_tracker import RealSenseTracker

        rs_cfg = cfg["tracker"]["realsense"]
        body_backend = _build_body_backend(rs_cfg, cfg["tracker"]["pose"])
        hand_backend = _build_hand_backend(rs_cfg)
        imu_cfg = rs_cfg.get("imu", {}) or {}
        return RealSenseTracker(
            color_resolution=tuple(rs_cfg["color_resolution"]),
            depth_resolution=tuple(rs_cfg["depth_resolution"]),
            fps=int(rs_cfg["fps"]),
            depth_max_m=float(rs_cfg["depth_max_m"]),
            body_backend=body_backend,
            hand_backend=hand_backend,
            enable_imu=bool(rs_cfg.get("enable_imu", False)),
            accel_fps=int(imu_cfg.get("accel_fps", 200)),
            gravity_lpf_alpha=float(imu_cfg.get("lpf_alpha", 0.02)),
            gravity_warmup_frames=int(imu_cfg.get("warmup_frames", 10)),
            gravity_norm_tol=float(imu_cfg.get("norm_tol", 0.30)),
            gravity_axis_sign=float(imu_cfg.get("axis_sign", 1.0)),
        )
    raise ValueError(f"unknown tracker: {tracker_kind}")


# Kept as a module-level name: app/sim_teleop.py and app/viz_teleop.py import it.
_build_filter = build_filter


def _build_safety(
    cfg: dict[str, Any],
    publisher: Any,
    loop_dt: float,
    with_hotkey: bool,
    publisher_kind: str,
    extra_keys: tuple[str, ...] = (),
) -> tuple[SafetyLayer, PynputHotkey | None, str]:
    """Build the SafetyLayer. Returns (safety, hotkey backend or None, reset key).
    ``extra_keys``: further keys the hotkey backend listens to (the WP1
    recorder keys, simulator runs only); empty = the keys as before."""
    reset_key = str(cfg["safety"].get("reset_key", "r"))
    # main.py runs Mode A (TeleopStep's default): with mock, the self-collision
    # backstop checks the Mode A kinematics model.
    safety_cfg = build_safety_config(cfg, loop_dt, with_hotkey, publisher_kind, mode="analytic")
    if not with_hotkey:
        log.warning(
            "!!! DEADMAN DISABLED: running without a deadman switch "
            "(allow_without_deadman=True). Sim/CI only — use --deadman on hardware. !!!"
        )
    hotkey = (
        PynputHotkey(
            [safety_cfg.deadman_key, safety_cfg.estop_key, reset_key, *extra_keys],
            deadman_key=safety_cfg.deadman_key,
            estop_key=safety_cfg.estop_key,
            reset_key=reset_key,
            require_key_state=publisher_kind not in SIM_PUBLISHERS,
        )
        if with_hotkey
        else None
    )
    safety = SafetyLayer(publisher=publisher, config=safety_cfg, hotkey=hotkey)
    return safety, hotkey, reset_key


def _safety_status(safety: Any, step: Any = None) -> str:
    """Suffix of the periodic status log line: what the safety layer is
    blocking and why (SafetyLayer.status(); hw-safety round 2 C1c), and the
    arms the self-collision avoidance keeps stalled (TeleopStep
    .avoidance_stalled()). "" when nothing is blocked."""
    get = getattr(safety, "status", None)
    st = get() if callable(get) else {}
    parts = []
    if st.get("arm_refused"):
        parts.append(f"ARM REFUSED: {st['arm_refused']}")
    elif st.get("estopped"):
        parts.append(f"E-STOP: {st.get('estop_reason') or '?'}")
    if st.get("hold_latched"):
        parts.append(f"HOLD: {st['hold_latched']}")
    if st.get("collision_held"):
        parts.append("self-collision held: " + ",".join(st["collision_held"]))
    get_stalled = getattr(step, "avoidance_stalled", None)
    stalled = get_stalled() if callable(get_stalled) else {}
    if stalled:
        parts.append("avoidance stalled: " + ", ".join(f"{a} ({k})" for a, k in sorted(stalled.items())))
    return "".join(f" | {x}" for x in parts)


def _poll_reset_key(safety: SafetyLayer, hotkey: Any, reset_key: str, was_pressed: bool) -> bool:
    """Operator E-stop reset: on a press edge of ``reset_key`` while E-stopped,
    reset the latch and log the outcome. Returns the current pressed state for
    the next call.

    With a timestamped backend (PynputHotkey.take_press_edge) the edge is the
    listener's press edge, consumed on EVERY call (also when not E-stopped), so
    a tap during the loop's wait is not lost. As C++ AppRunner::poll_human
    (hw-safety re-review #7 F1): an edge older than 2 control cycles is ignored
    (stale: the loop was blocked), and reset_estop_pressed_at() gets the start
    of the poll window that saw the press (the previous call), so a latch
    anywhere in that window refuses it — R pressed before an ESC tap or a
    watchdog-thread latch, and also ESC + R inside one window (re-review #6
    item 1). Refused while the deadman or the E-stop key is held. A level-only
    backend: level edge, reset_estop()."""
    if hotkey is None:
        return False
    pressed = bool(hotkey.is_pressed(reset_key))
    take = getattr(hotkey, "take_press_edge", None)
    if callable(take):
        got = take(reset_key)
        edge = got is not None
        if got is not None:
            window_start, press_t, now = got
            age = now - press_t
            if age > 2.0 * safety.cycle_dt_s:
                log.warning("E-stop reset key (%s) edge ignored: stale (%.3f s old); press it "
                            "again", reset_key, age)
                return pressed
            press_t = min(window_start, press_t)
        else:
            press_t = None
    else:
        press_t, edge = None, pressed and not was_pressed
    if edge and safety.estopped:
        ok = safety.reset_estop() if press_t is None else safety.reset_estop_pressed_at(press_t)
        if ok:
            log.warning("E-stop reset by operator (%s); press the deadman to resume", reset_key)
        elif safety.deadman_held():
            log.warning("E-stop reset refused (%s): release the deadman, then retry", reset_key)
        else:
            log.warning("E-stop reset refused (%s): press it again", reset_key)
    return pressed


def _run_jog_scripted(
    safety: SafetyLayer,
    hotkey: Any,
    reset_key: str,
    joint: str,
    loop_dt: float,
    duration_s: float | None,
    clock: Any = time.perf_counter,
    sleep: Any = time.sleep,
) -> dict[str, float]:
    """--dxl-jog-scripted: no tracker; ``joint`` follows jog_script_target(t)
    (fixed sine, |A| 0.15 rad, peak 0.24 rad/s) through the normal safety layer
    (deadman / E-stop hold / slew / watchdog) and the publisher's jog window and
    rate limit. For bench direction checks without an operator in view."""
    from publisher.dynamixel_publisher import jog_script_target

    log.warning("!!! scripted jog: %s follows a fixed sine (amplitude 0.15 rad) while the "
                "deadman is held — NOT the tracked pose !!!", joint)
    sent = 0
    reset_was_pressed = False
    t0 = clock()
    try:
        safety.start()
        next_tick = clock()
        while True:
            now = clock()
            if duration_s is not None and now - t0 > duration_s:
                break
            reset_was_pressed = _poll_reset_key(safety, hotkey, reset_key, reset_was_pressed)
            safety.update(JointCommand(timestamp=now,
                                       positions={joint: jog_script_target(now - t0)},
                                       source_frame_ts=now), 1.0)
            sent += 1
            next_tick += loop_dt
            delay = next_tick - clock()
            if delay > 0:
                sleep(delay)
            else:
                next_tick = clock()
    except Exception as exc:
        log.exception("scripted jog failed")
        if not safety.estopped:
            safety.trigger_estop(f"control error: {type(exc).__name__}")
        raise
    finally:
        safety.stop()
    return {"frames": float(sent), "rate_hz": sent / max(clock() - t0, 1e-6),
            "latency_p95_s": 0.0, "latency_p50_s": 0.0}


def _offer_drop_oldest(slot: "queue.Queue[Any]", frame: Any) -> None:
    """Put ``frame`` into the 1-slot queue, dropping an untaken older frame.

    ``operator_reacquired`` is sticky until consumed: if the dropped frame
    carried it, the replacement carries it too (otherwise the HOLD latched on
    re-acquisition would be lost). Only the pump thread produces."""
    try:
        slot.put_nowait(frame)
        return
    except queue.Full:
        pass
    try:
        dropped = slot.get_nowait()
    except queue.Empty:  # the control loop took it meanwhile: nothing lost
        dropped = None
    if (dropped is not None and getattr(dropped, "operator_reacquired", False)
            and not getattr(frame, "operator_reacquired", False)):
        if dataclasses.is_dataclass(frame) and not isinstance(frame, type):
            frame = dataclasses.replace(frame, operator_reacquired=True)
        else:
            frame.operator_reacquired = True
    slot.put_nowait(frame)


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values), p))


def run(
    config_path: Path,
    tracker_kind: str | None,
    publisher_kind: str,
    replay: Path | None = None,
    duration_s: float | None = None,
    require_deadman: bool = False,
    dxl_jog: str | None = None,
    dxl_jog_scripted: bool = False,
    video: Path | None = None,
    record: bool = False,
) -> dict[str, float]:
    # Before anything touches a device (camera, serial port).
    check_deadman_policy(publisher_kind, require_deadman)
    if tracker_kind is not None:
        check_source_policy(tracker_kind, publisher_kind)
    rcfg: Any = None
    if record:
        from recorder.session import check_record_policy

        check_record_policy(publisher_kind)  # simulator publishers only
        if dxl_jog_scripted:
            raise ValueError("--record cannot be combined with --dxl-jog-scripted")
    if dxl_jog is not None and publisher_kind != "dynamixel":
        raise ValueError("--dxl-jog requires --publisher dynamixel")
    if dxl_jog_scripted and dxl_jog is None:
        raise ValueError("--dxl-jog-scripted requires --dxl-jog JOINT")
    cfg = _load_config(config_path)
    # WP4(a): gripper.enabled is sim-only; refused before any device opens (no-op when off).
    check_gripper_publisher(cfg, publisher_kind)
    # tracker_kind None: mock, or tracker.type webcam / video from the config
    # (R6-7); the policy is checked again on the resolved kind, still before
    # any device opens. main() resolves (and logs) the kind itself.
    implicit = tracker_kind is None
    tracker_kind, origin = resolve_tracker_kind(tracker_kind, cfg)
    if implicit:
        log.info("tracker: %s (from %s)", tracker_kind, origin)
    check_source_policy(tracker_kind, publisher_kind)
    if replay is not None and tracker_kind != "mock":
        raise ValueError(f"replay {replay} is the mock tracker's JSONL input; refused with "
                         f"tracker {tracker_kind} ({origin})")
    if tracker_kind == "mock" and not dxl_jog_scripted:
        # Before any tracker / publisher / serial port / safety layer is built.
        mock_replay_path(cfg, replay)
    if tracker_kind in DEPTHLESS_TRACKERS:
        # Webcam / video timeout only for these kinds (validated before any open).
        _apply_source_timeout(cfg, tracker_kind)
    if video is not None:
        cfg.setdefault("tracker", {}).setdefault("video", {})["path"] = str(video)
    if record:
        from recorder.session import check_record_keys, parse_recorder_config

        # WP1 recorder config and key checks (R1-5, R1-10), before any device opens.
        rcfg = parse_recorder_config(cfg)
        check_record_keys(rcfg, cfg.get("safety") or {}, hotkeys=require_deadman)
    main_cfg = cfg.get("main", {})
    loop_rate = float(main_cfg.get("loop_rate_hz", 60))
    loop_dt = 1.0 / loop_rate
    log_every = int(main_cfg.get("latency_log_every", 30))
    p95_budget = float(main_cfg.get("latency_p95_budget_s", 0.1))

    if dxl_jog_scripted:
        # Same robot check as the TeleopStep paths (Mode A kinematics = the
        # publisher's robot), before the publisher touches the bus.
        check_publisher_model(cfg, publisher_kind, "analytic")
        publisher = _build_publisher(cfg, publisher_kind, dxl_jog)
        safety, hotkey, reset_key = _build_safety(
            cfg, publisher, loop_dt, with_hotkey=require_deadman, publisher_kind=publisher_kind
        )
        return _run_jog_scripted(safety, hotkey, reset_key, str(dxl_jog), loop_dt, duration_s)

    depthless = tracker_kind in DEPTHLESS_TRACKERS
    if depthless:
        tracker = _build_tracker(cfg, tracker_kind, replay, publisher_kind=publisher_kind)
    else:
        tracker = _build_tracker(cfg, tracker_kind, replay)
    if gripper_config(cfg) is not None:
        from tracker.hand_backend import warn_if_no_gripper_landmarks

        if hasattr(tracker, "forward_gripper_landmarks"):
            tracker.forward_gripper_landmarks = True  # WP4(a) thumb / index tips
            warn_if_no_gripper_landmarks(getattr(tracker, "_hand_backend", None),
                                         f"{tracker_kind} tracker")
        else:
            warn_if_no_gripper_landmarks(None, f"{tracker_kind} tracker: tips only if the replay has them")
    try:
        if depthless:
            # The control cycle / watchdog / D8 default timeout follow
            # tracker.realsense.fps (cycle_dt_from_cfg); use this source's rate
            # (bounded; webcam: what the opened device reports), or the slower
            # tracker.<kind>.cycle_fps when inference cannot keep up with it.
            cfg["tracker"].setdefault("realsense", {})["fps"] = _control_cycle_fps(
                cfg, tracker_kind, _source_cycle_fps(cfg, tracker_kind, tracker))
            check_source_timing(cfg, tracker_kind, loop_dt)
        publisher = _build_publisher(cfg, publisher_kind, dxl_jog)
        safety, hotkey, reset_key = _build_safety(
            cfg, publisher, loop_dt, with_hotkey=require_deadman, publisher_kind=publisher_kind,
            extra_keys=tuple(rcfg.keys.values()) if rcfg is not None and require_deadman else (),
        )
        reset_was_pressed = False

        # Gravity-aligned aligner — 운영자 토르소 tilt 의 영향을 제거.
        # config.tracker.realsense.gravity_up (list[3]) 가 있으면 body-relative 대신 사용.
        # webcam / video: tracker.<kind>.gravity_up overrides it (_tracker_pose_cfg).
        gravity_up_cfg = _tracker_pose_cfg(cfg, tracker_kind).get("gravity_up")
        gravity_up: "np.ndarray | None" = (
            np.asarray(gravity_up_cfg, dtype=np.float64) if gravity_up_cfg else None
        )
        if tracker_kind in DEPTHLESS_TRACKERS:
            # R6-5: no IMU on this source -> gravity-up is never measured.
            log.warning(
                "%s input: no IMU, gravity-up is the FIXED config value %s%s; a tilted camera "
                "puts its tilt into the shoulder angles (set tracker.%s.gravity_up for the "
                "mount)",
                tracker_kind,
                None if gravity_up is None else gravity_up.tolist(),
                " (body-relative: operator torso tilt is not removed)" if gravity_up is None
                else "",
                tracker_kind,
            )

        step = TeleopStep(
            cfg, safety, cycle_dt=cycle_dt_from_cfg(cfg, loop_dt), publisher_kind=publisher_kind
        )
        if depthless:
            from tracker.camera_tracker import FrameIntervalWatch

            # Rate-limited warning when the delivered frame interval (rolling p95)
            # exceeds the D8 source timeout (conf-0 updates between frames).
            tracker.interval_watch = FrameIntervalWatch(step.source_timeout_s)
            log.info("%s: control cycle %.1f ms, safety.source_timeout_s %.0f ms, "
                     "source_estop_s %.2f s", tracker_kind, step.cycle_dt * 1000.0,
                     step.source_timeout_s * 1000.0, step.source_estop_s)
        log.info(
            "[CALIBRATION] 양팔 자연스럽게 내리고 어깨 편안히 (~%.1fs hold). "
            "자동으로 rest pose 캡쳐 후 robot zero 로 매핑됩니다.",
            step.target_calib_frames / loop_rate,
        )
        rec: Any = None
        if rcfg is not None:
            from recorder.session import setup_recording

            # WP1: observer on publisher.set_target, tracker bundle sink, state source.
            rec = setup_recording(cfg, rcfg, config_path, tracker_kind=tracker_kind,
                                  tracker=tracker, publisher_kind=publisher_kind,
                                  publisher=publisher, safety=safety, step=step, hotkey=hotkey)

        latencies: list[float] = []
        start = time.perf_counter()
        post_calib_start: float | None = None
        frame_count = 0

        # D8 (cpp/docs/APP_LOOP_AND_IPC.md §5.5): the control loop never blocks in
        # tracker.stream(). A pump thread iterates it into a 1-slot drop-oldest
        # queue; the loop waits at most one cycle for a frame and runs the
        # source-loss rule on EVERY wake-up (conf-0 ramp after source_timeout_s,
        # E-stop("source lost") after source_estop_s). The watchdog thread stays the
        # backstop for a stalled control loop.
        slot: "queue.Queue[Any]" = queue.Queue(maxsize=1)
        stream_done = threading.Event()
        stream_error: list[BaseException] = []
        pump_stop = threading.Event()

        def _pump() -> None:
            try:
                for f in tracker.stream():
                    if pump_stop.is_set():
                        break
                    _offer_drop_oldest(slot, f)
            except BaseException as exc:  # noqa: BLE001 - reported to the control loop
                stream_error.append(exc)
            finally:
                stream_done.set()

        pump = threading.Thread(target=_pump, name="tracker-pump", daemon=True)
    except BaseException:
        # Every failure between the early open and the main loop (incl.
        # TeleopStep's check_publisher_model refusal) releases the webcam and
        # its grabber thread.
        if depthless:
            tracker.stop()  # the webcam may already be open
        raise

    # Start-up is inside the try: a failed start (e.g. the publisher refusing,
    # after rolling back its own torque enables) still stops the safety layer /
    # publisher and the tracker in the finally block.
    rec_summary: dict[str, float] = {}
    try:
        if rec is not None:
            rec.recorder.start()  # session directory + writer thread
        tracker.start()
        safety.start()
        pump.start()
        step.start(time.perf_counter())
        while True:
            # Wake at least every cycle, and exactly at the next D8 threshold.
            timeout = step.cycle_dt
            deadline = step.next_source_deadline(time.perf_counter())
            if deadline is not None:
                timeout = min(timeout, max(deadline - time.perf_counter(), 0.0))
            try:
                frame = slot.get(timeout=timeout)
            except queue.Empty:
                frame = None
            now = time.perf_counter()
            if duration_s is not None and now - start > duration_s:
                break
            if frame is None and stream_done.is_set() and slot.empty():
                if stream_error:
                    safety.trigger_estop("source lost (tracker error)")
                    raise stream_error[0]
                break  # end of a non-looping replay
            reset_was_pressed = _poll_reset_key(safety, hotkey, reset_key, reset_was_pressed)
            lost = step.on_source_timeout(now)
            if rec is not None and (lost is not None or frame is None):
                rec.tick(now, lost, None)  # WP1: never raises
            if frame is None:
                continue
            res = step.on_frame(
                frame, now=now, gravity_up=resolve_gravity_up(tracker, gravity_up)
            )
            if rec is not None:
                rec.tick(now, res, frame)
            if post_calib_start is None and res.calibration_done is not None:
                post_calib_start = time.perf_counter()
            if res.stage != "cmd":
                continue
            cmd = res.filtered
            safety.watchdog_tick()

            # Latency = time from frame capture to *after* the command is forwarded.
            latencies.append(time.perf_counter() - frame.timestamp)
            frame_count += 1
            if frame_count % log_every == 0:
                p95 = _percentile(latencies[-200:], 95)
                base = post_calib_start if post_calib_start is not None else start
                rate = frame_count / max(time.perf_counter() - base, 1e-6)
                # Joint diagnostics — side-by-side L vs R 비교 (양팔 symmetry 진단).
                r_sp = cmd.positions.get("r_shoulder_pitch", 0.0)
                l_sp = cmd.positions.get("l_shoulder_pitch", 0.0)
                r_sr = cmd.positions.get("r_shoulder_roll", 0.0)
                l_sr = cmd.positions.get("l_shoulder_roll", 0.0)
                r_elb = cmd.positions.get("r_elbow", 0.0)
                l_elb = cmd.positions.get("l_elbow", 0.0)
                status = _safety_status(safety, step)
                (log.warning if status else log.info)(
                    "loop %.1f Hz p95 %.0fms | "
                    "SP r=%+.2f l=%+.2f Δ=%+.2f | "
                    "SR r=%+.2f l=%+.2f Δ=%+.2f | "
                    "ELB r=%+.2f l=%+.2f Δ=%+.2f%s",
                    rate, p95 * 1000,
                    r_sp, l_sp, r_sp - l_sp,
                    r_sr, l_sr, r_sr - l_sr,
                    r_elb, l_elb, r_elb - l_elb,
                    status,
                )
    except Exception as exc:
        # Any unexpected control-loop failure must latch the E-stop (log + on_estop
        # hook) before the finally block stops the stack. The tracker-error path
        # above already latched, so don't overwrite its reason.
        log.exception("control loop failed")
        if not safety.estopped:
            safety.trigger_estop(f"control error: {type(exc).__name__}")
        raise
    finally:
        pump_stop.set()
        try:
            safety.stop()
        finally:
            try:
                tracker.stop()
                if pump.ident is not None:
                    pump.join(timeout=2.0)
                    if pump.is_alive():
                        log.error("tracker pump thread did not stop within 2 s")
            finally:
                if rec is not None:
                    # Ends an open episode ("shutdown"), flushes with a bounded wait.
                    rec_summary = rec.close(time.perf_counter())

    end = time.perf_counter()
    base = post_calib_start if post_calib_start is not None else start
    elapsed = max(end - base, 1e-6)
    summary = {
        "frames": float(frame_count),
        "rate_hz": frame_count / elapsed,
        "latency_p95_s": _percentile(latencies, 95),
        "latency_p50_s": _percentile(latencies, 50),
        **rec_summary,
    }
    if rec_summary:
        print(f"recorder: episodes={rec_summary['rec_episodes']:.0f} "
              f"dropped={rec_summary['rec_dropped']:.0f} "
              f"flushed={'yes' if rec_summary['rec_flushed'] else 'NO'}")
    print(
        f"frames={summary['frames']:.0f} "
        f"rate={summary['rate_hz']:.1f} Hz "
        f"latency p50={summary['latency_p50_s']*1000:.1f} ms "
        f"p95={summary['latency_p95_s']*1000:.1f} ms"
    )
    if summary["latency_p95_s"] > p95_budget:
        log.warning("p95 latency %.1f ms exceeds budget %.1f ms",
                    summary['latency_p95_s']*1000, p95_budget*1000)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Imitation upper-body controller (Phase 1)")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--tracker", choices=TRACKER_KINDS, default=None,
        help="default: mock, unless tracker.type in --config is webcam / video (a config "
             "never selects realsense implicitly). webcam / video: RGB only (no depth, no "
             "IMU), MediaPipe world landmarks; simulator publishers only",
    )
    parser.add_argument("--video", type=Path, default=None,
                        help="video file for --tracker video (overrides tracker.video.path)")
    parser.add_argument(
        "--publisher",
        choices=("mock", "udp", "pybullet", "mujoco", "dynamixel"),
        default="mock",
    )
    parser.add_argument("--replay", type=Path, default=None, help="JSONL fixture for mock tracker")
    parser.add_argument("--duration", type=float, default=None, help="seconds before exit")
    parser.add_argument(
        "--deadman",
        action="store_true",
        help="require dead-man hotkey to be held for commands to flow. REQUIRED for every "
             "non-simulator publisher (dynamixel, udp)",
    )
    parser.add_argument(
        "--allow-no-deadman",
        action="store_true",
        help="simulator publishers only (mock/mujoco/pybullet): run WITHOUT a deadman / "
             "E-stop key. Refused with any hardware publisher",
    )
    parser.add_argument(
        "--dxl-jog",
        default=None,
        metavar="JOINT",
        help="dynamixel bench jog mode: only JOINT moves, within +-0.2 rad at <= 0.3 rad/s "
             "(the only mode allowed with joint_directions.validated: false). JOINT still "
             "FOLLOWS THE LIVE TRACKED POSE; see --dxl-jog-scripted",
    )
    parser.add_argument(
        "--dxl-jog-scripted",
        action="store_true",
        help="with --dxl-jog: ignore tracking (no camera); JOINT follows a fixed sine "
             "(amplitude 0.15 rad, peak 0.24 rad/s) while the deadman is held",
    )
    parser.add_argument(
        "--record",
        action="store_true",
        help="WP1 demonstration recorder (simulator publishers only): raw episodes under "
             "recorder.root (default ./recordings, gitignored; contains the operator's camera "
             "image, never uploaded). Needs a recorder: section with joint_order in --config",
    )
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()
    if args.record and args.publisher not in SIM_PUBLISHERS:
        parser.error(f"--record is simulator-only; refused with --publisher {args.publisher}")
    if args.publisher not in SIM_PUBLISHERS:
        if args.allow_no_deadman:
            parser.error(f"--allow-no-deadman is simulator-only; refused with --publisher "
                         f"{args.publisher} (real hardware)")
        if not args.deadman:
            parser.error(f"--publisher {args.publisher} drives real hardware: --deadman is "
                         "required (deadman + E-stop hotkeys)")
    elif not args.deadman and not args.allow_no_deadman:
        parser.error("no deadman: pass --deadman, or --allow-no-deadman to run this simulator "
                     "without one")
    if args.dxl_jog_scripted and args.dxl_jog is None:
        parser.error("--dxl-jog-scripted requires --dxl-jog JOINT")
    tracker_kind, tracker_origin = args.tracker, "cli"
    if tracker_kind is None:
        # R6-7: mock, or tracker.type webcam / video from the config (reads a
        # file, opens nothing); tracker.type realsense is never used implicitly.
        try:
            tracker_kind, tracker_origin = resolve_tracker_kind(None, _load_config(args.config))
        except (OSError, ValueError) as exc:
            parser.error(f"--tracker not given and tracker.type could not be read: {exc}")
    try:
        check_source_policy(tracker_kind, args.publisher)
    except SourceNotValidatedError as exc:
        parser.error(str(exc))
    if args.video is not None and tracker_kind != "video":
        parser.error(f"--video requires --tracker video (tracker is {tracker_kind})")
    if args.video is not None and not args.video.is_file():
        parser.error(f"--video {args.video}: no such file")
    if args.replay is not None and tracker_kind != "mock":
        parser.error(f"--replay is the mock tracker's JSONL input; refused with tracker "
                     f"{tracker_kind} (from {tracker_origin}; use --video for a video file)")
    if tracker_kind == "mock" and not args.dxl_jog_scripted:
        # --dxl-jog-scripted builds no tracker; every other mock run needs the JSONL.
        try:
            mock_replay_path(_load_config(args.config), args.replay)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    logging.basicConfig(level=args.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    log.info("tracker: %s (from %s)", tracker_kind, tracker_origin)
    if args.allow_no_deadman and not args.deadman:
        log.warning("!!! --allow-no-deadman: simulator %s runs WITHOUT a deadman or E-stop key !!!",
                    args.publisher)
    run(
        config_path=args.config,
        tracker_kind=tracker_kind,
        publisher_kind=args.publisher,
        replay=args.replay,
        duration_s=args.duration,
        require_deadman=args.deadman,
        dxl_jog=args.dxl_jog,
        dxl_jog_scripted=args.dxl_jog_scripted,
        video=args.video,
        record=args.record,
    )


if __name__ == "__main__":
    main()
