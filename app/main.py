"""Phase 1 entrypoint — wires tracker, aligner, retargeter, filter, safety, publisher.

Usage (PowerShell):
    .\\scripts\\run.ps1 --config .\\config\\default.yaml --tracker mock --publisher mock \\
        --replay .\\tests\\fixtures\\arm_circle.jsonl
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from core.aligner import resolve_gravity_up
from core.safety import PynputHotkey, SafetyLayer, key_state_supported, platform_remote_session
from core.teleop_step import (
    SIM_PUBLISHERS,
    TeleopStep,
    build_filter,
    build_safety_config,
    check_publisher_model,
    cycle_dt_from_cfg,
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


def _opt_int(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or float(value) != int(value):
        raise ValueError(f"expected an integer register value, got {value!r}")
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


def _build_tracker(cfg: dict[str, Any], tracker_kind: str, replay: Path | None) -> Any:
    if tracker_kind == "mock":
        path = replay or Path(cfg.get("tracker", {}).get("mock", {}).get("jsonl_path") or "")
        if not path or not path.exists():
            raise FileNotFoundError(f"mock tracker requires --replay <jsonl>; got {path!r}")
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
) -> tuple[SafetyLayer, PynputHotkey | None, str]:
    """Build the SafetyLayer. Returns (safety, hotkey backend or None, reset key)."""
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
            [safety_cfg.deadman_key, safety_cfg.estop_key, reset_key],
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
    tracker_kind: str,
    publisher_kind: str,
    replay: Path | None = None,
    duration_s: float | None = None,
    require_deadman: bool = False,
    dxl_jog: str | None = None,
    dxl_jog_scripted: bool = False,
) -> dict[str, float]:
    # Before anything touches a device (camera, serial port).
    check_deadman_policy(publisher_kind, require_deadman)
    if dxl_jog is not None and publisher_kind != "dynamixel":
        raise ValueError("--dxl-jog requires --publisher dynamixel")
    if dxl_jog_scripted and dxl_jog is None:
        raise ValueError("--dxl-jog-scripted requires --dxl-jog JOINT")
    cfg = _load_config(config_path)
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

    tracker = _build_tracker(cfg, tracker_kind, replay)
    publisher = _build_publisher(cfg, publisher_kind, dxl_jog)
    safety, hotkey, reset_key = _build_safety(
        cfg, publisher, loop_dt, with_hotkey=require_deadman, publisher_kind=publisher_kind
    )
    reset_was_pressed = False

    # Gravity-aligned aligner — 운영자 토르소 tilt 의 영향을 제거.
    # config.tracker.realsense.gravity_up (list[3]) 가 있으면 body-relative 대신 사용.
    gravity_up_cfg = cfg.get("tracker", {}).get("realsense", {}).get("gravity_up")
    gravity_up: "np.ndarray | None" = (
        np.asarray(gravity_up_cfg, dtype=np.float64) if gravity_up_cfg else None
    )

    step = TeleopStep(
        cfg, safety, cycle_dt=cycle_dt_from_cfg(cfg, loop_dt), publisher_kind=publisher_kind
    )
    log.info(
        "[CALIBRATION] 양팔 자연스럽게 내리고 어깨 편안히 (~%.1fs hold). "
        "자동으로 rest pose 캡쳐 후 robot zero 로 매핑됩니다.",
        step.target_calib_frames / loop_rate,
    )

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

    # Start-up is inside the try: a failed start (e.g. the publisher refusing,
    # after rolling back its own torque enables) still stops the safety layer /
    # publisher and the tracker in the finally block.
    try:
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
            step.on_source_timeout(now)
            if frame is None:
                continue
            res = step.on_frame(
                frame, now=now, gravity_up=resolve_gravity_up(tracker, gravity_up)
            )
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
            tracker.stop()
            if pump.ident is not None:
                pump.join(timeout=2.0)
                if pump.is_alive():
                    log.error("tracker pump thread did not stop within 2 s")

    end = time.perf_counter()
    base = post_calib_start if post_calib_start is not None else start
    elapsed = max(end - base, 1e-6)
    summary = {
        "frames": float(frame_count),
        "rate_hz": frame_count / elapsed,
        "latency_p95_s": _percentile(latencies, 95),
        "latency_p50_s": _percentile(latencies, 50),
    }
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
    parser.add_argument("--tracker", choices=("mock", "realsense"), default="mock")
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
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()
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
    logging.basicConfig(level=args.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.allow_no_deadman and not args.deadman:
        log.warning("!!! --allow-no-deadman: simulator %s runs WITHOUT a deadman or E-stop key !!!",
                    args.publisher)
    run(
        config_path=args.config,
        tracker_kind=args.tracker,
        publisher_kind=args.publisher,
        replay=args.replay,
        duration_s=args.duration,
        require_deadman=args.deadman,
        dxl_jog=args.dxl_jog,
        dxl_jog_scripted=args.dxl_jog_scripted,
    )


if __name__ == "__main__":
    main()
