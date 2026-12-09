"""Deterministic per-frame teleop composition (Mode A, analytic).

Extracted verbatim from the per-frame body of ``app/main.py::run`` (P4.1,
cpp/docs/APP_LOOP_AND_IPC.md §3.2): keypoint smoothing -> torso alignment ->
calibration -> retarget -> output gain -> filter -> ``safety.update`` /
``safety.note_alive``; since then: self-collision avoidance before the filter
(:meth:`TeleopStep._avoid_self_collision`, both modes). No clock reads and no
I/O besides logging: the caller passes ``now`` and the resolved gravity-up
vector.

``tests/test_teleop_step.py`` pins this against a per-stage golden dumped from
the pre-refactor loop body (tests/tools/dump_prerefactor_stages.py).

Mode N (``mode="numik"``, APP_LOOP_AND_IPC.md D6 / P6) is ``app/sim_teleop.py
--ik numeric`` plus safety: keypoint smoothing -> torso alignment -> per-arm
numerical IK (core.robot_model / core.numik, no calibration) -> non-finite
check (``nan_hold``) -> self-collision avoidance -> filter -> ``safety.update``. sim_teleop couples the
IK warm start to the filter by writing the FILTERED angles back to qpos; here
that coupling is explicit: before each frame's IK every arm joint's qpos is set
to the last filtered command (model ``qpos0`` for joints never commanded).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from core.aligner import AlignedFrame, AlignmentError, align_to_torso
from core.filter import (
    FilterAndLimiter,
    JointLimits,
    JointLimiterConfig,
    KeypointSmoother,
    OneEuroParams,
)
from core.gripper import GripperChannel, gripper_config
from core.retarget import (
    Calibration,
    CalibrationCollector,
    RobotGeometry,
    REST_OFFSET_JOINTS,
    SingularConfigurationError,
    kinematics_for,
    retarget_full_upper_body,
)
from core.safety import SafetyConfig, SafetyLayer
from core.self_collision import (
    MAX_HW_AVOID_ITERS,
    MAX_HW_GATE_TOLERANCE_M,
    STALL_CLEAR,
    AvoidanceConfig,
    CollisionModel,
    SelfCollisionGateConfig,
    avoid_arms,
    resolve_model_path,
)
from core.types import REQUIRED_LIMIT_JOINTS, JointCommand, SkeletonFrame

log = logging.getLogger(__name__)

# Simulator publishers (no physical robot). Every OTHER publisher kind is treated
# as real hardware: the safety layer then never sends a joint it has no slew
# reference for (fail-closed default for any new hardware backend).
SIM_PUBLISHERS = {"mock", "mujoco", "pybullet"}


def _optional_positive(section: dict[str, Any], key: str) -> float | None:
    """section[key] as a finite float > 0; absent / null -> None (off)."""
    v = section.get(key)
    if v is None:
        return None
    x = float(v)
    if not (math.isfinite(x) and x > 0.0):
        raise ValueError(f"filter.{key} must be finite and > 0 (or null), got {v!r}")
    return x


def mechanical_limits(cfg: dict[str, Any]) -> dict[str, tuple[float, float]]:
    """``filter.mechanical_limits`` as joint -> (lo, hi); every pair must be
    finite with lo < hi (ValueError otherwise; hw-safety re-review #8 F2: a
    [-.inf, .inf] or .nan entry was a joint with no position limit). The one
    check every commanding path goes through (build_filter and
    build_safety_config; C++ mechanical_limits())."""
    out: dict[str, tuple[float, float]] = {}
    for joint, v in (cfg["filter"].get("mechanical_limits") or {}).items():
        if not isinstance(v, (list, tuple)) or len(v) != 2:
            raise ValueError(f"filter.mechanical_limits.{joint} must be [lo, hi], got {v!r}")
        lo, hi = float(v[0]), float(v[1])
        if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
            raise ValueError(
                f"filter.mechanical_limits.{joint} must be finite with lo < hi, got [{lo!r}, {hi!r}]"
            )
        out[str(joint)] = (lo, hi)
    return out


def build_filter(cfg: dict[str, Any]) -> FilterAndLimiter:
    f_cfg = cfg["filter"]
    one_euro = OneEuroParams(
        min_cutoff=float(f_cfg["one_euro"]["min_cutoff"]),
        beta=float(f_cfg["one_euro"]["beta"]),
        d_cutoff=float(f_cfg["one_euro"].get("d_cutoff", 1.0)),
    )
    missing = [j for j in REQUIRED_LIMIT_JOINTS if f_cfg["mechanical_limits"].get(j) is None]
    if missing:
        # Fail closed: an unlisted joint would be commanded with no soft limit,
        # velocity / acceleration clamp or violation check (re-review #8).
        raise ValueError(
            "filter.mechanical_limits has no entry for " + ", ".join(missing)
            + "; refusing to command a joint without position / velocity limits"
        )
    factor = float(f_cfg["joint_limits_factor"])
    # (0, 1]: a factor > 1 would put the soft limit past the mechanical one
    # (hw-safety re-review #9 F1).
    if not (math.isfinite(factor) and 0.0 < factor <= 1.0):
        raise ValueError(f"filter.joint_limits_factor must be finite and in (0, 1], got {factor!r}")
    max_v = float(f_cfg["max_velocity_rad_s"])
    limits: dict[str, JointLimits] = {}
    for joint, (lo, hi) in mechanical_limits(cfg).items():
        # Intersected with the mechanical range: x factor alone moves a bound of
        # a range that excludes 0 outward (elbow [0.05, ...] x 0.9 -> 0.045).
        # The factor only shrinks bounds AWAY from 0: a bound at 0 or on the
        # far side of it (lo >= 0 / hi <= 0) keeps NO margin (soft = mechanical;
        # elbow [0, 2.79] -> soft_min 0). Every shipped range has lo <= 0 <= hi.
        soft_lo, soft_hi = max(lo * factor, lo), min(hi * factor, hi)
        if not soft_lo < soft_hi:
            raise ValueError(
                f"filter.mechanical_limits.{joint} x joint_limits_factor {factor!r} leaves "
                f"an empty soft range [{soft_lo!r}, {soft_hi!r}]"
            )
        limits[joint] = JointLimits(soft_min=soft_lo, soft_max=soft_hi, max_velocity=max_v)
    gcfg = gripper_config(cfg)
    if gcfg is not None:
        # WP4(a): the gripper's own velocity limit on the filter OUTPUT too (the channel
        # rate-limits the target; One-Euro catch-up can step slightly past it). Off: unchanged.
        for gj in gcfg.joints:
            lim = limits[gj.joint]  # present: gripper_config requires the mechanical limit
            limits[gj.joint] = JointLimits(lim.soft_min, lim.soft_max, gcfg.max_velocity_rad_s)
    return FilterAndLimiter(
        one_euro=one_euro,
        limiter=JointLimiterConfig(
            limits=limits,
            velocity_violation_factor=float(f_cfg.get("velocity_violation_factor", 5.0)),
            max_dt_s=float(f_cfg.get("max_dt_s", 0.15)),
            max_acceleration=_optional_positive(f_cfg, "max_acceleration_rad_s2"),
        ),
    )


def default_loop_dt(cfg: dict[str, Any]) -> float:
    """1 / main.loop_rate_hz (default 60 Hz), as ``app/main.py::run`` computes it."""
    return 1.0 / float(cfg.get("main", {}).get("loop_rate_hz", 60))


def cycle_dt_from_cfg(cfg: dict[str, Any], loop_dt: float) -> float:
    """max(loop_dt, 1 / tracker.realsense.fps) — the control cycle (§3.3)."""
    # The main loop is paced by the camera fps, not loop_rate_hz: the watchdog
    # budget must be based on the slower of the two, otherwise a single dropped
    # camera frame trips it.
    cam_fps = float(cfg.get("tracker", {}).get("realsense", {}).get("fps", 0) or 0)
    frame_dt = 1.0 / cam_fps if cam_fps > 0 else loop_dt
    return max(loop_dt, frame_dt)


def source_loss_limits(cfg: dict[str, Any], cycle_dt: float) -> tuple[float, float]:
    """(source_timeout_s, source_estop_s) from ``safety.*`` (D8, §5.5).

    ``source_timeout_s`` absent or null -> 2 x cycle_dt; ``source_estop_s``
    absent or null -> 3.0 s. Both must be finite and > 0, estop >= timeout.
    """
    s_cfg = cfg.get("safety", {})
    timeout = s_cfg.get("source_timeout_s")
    estop = s_cfg.get("source_estop_s")
    timeout_s = 2.0 * cycle_dt if timeout is None else float(timeout)
    estop_s = 3.0 if estop is None else float(estop)
    if not (math.isfinite(timeout_s) and timeout_s > 0.0):
        raise ValueError(f"safety.source_timeout_s must be finite and > 0, got {timeout_s!r}")
    if not (math.isfinite(estop_s) and estop_s >= timeout_s):
        raise ValueError(
            f"safety.source_estop_s must be finite and >= source_timeout_s "
            f"({timeout_s!r}), got {estop_s!r}"
        )
    return timeout_s, estop_s


def self_collision_gate_config(
    cfg: dict[str, Any], publisher_kind: str, mode: str | None = None
) -> SelfCollisionGateConfig | None:
    """The SafetyLayer self-collision backstop for ``publisher_kind``: the
    collision model (``self_collision.models``) of the robot it drives
    (:func:`publisher_model_name`; ``mock`` drives nothing: the model the
    command is computed for when ``mode`` is given, else no backstop). Required
    (ValueError) for every non-sim publisher, with ``gate.tolerance_m`` <=
    MAX_HW_GATE_TOLERANCE_M, ``avoidance.enabled`` true and
    ``avoidance.max_iters`` in [1, MAX_HW_AVOID_ITERS]; a sim robot without a model
    gets no backstop."""
    robot = publisher_model_name(cfg, publisher_kind)
    if robot is None and mode is not None:
        robot = command_model_name(cfg, mode)
    sc = cfg.get("self_collision") or {}
    path = (sc.get("models") or {}).get(robot) if robot is not None else None
    if path is None:
        if publisher_kind not in SIM_PUBLISHERS:
            raise ValueError(
                f"self_collision.models has no collision model for robot {robot!r}: the "
                f"self-collision backstop is required for publisher {publisher_kind!r} (not a sim)"
            )
        return None
    gate = sc.get("gate") or {}
    if "tolerance_m" not in gate:
        raise ValueError("self_collision.gate.tolerance_m is required with self_collision.models")
    hardware = publisher_kind not in SIM_PUBLISHERS
    tolerance = float(gate["tolerance_m"])
    if hardware and not tolerance <= MAX_HW_GATE_TOLERANCE_M:
        raise ValueError(
            f"self_collision.gate.tolerance_m {tolerance!r} is outside the allowed range "
            f"<= {MAX_HW_GATE_TOLERANCE_M} m for publisher {publisher_kind!r} (not a sim)"
        )
    if hardware and not (sc.get("avoidance") or {}).get("enabled", False):
        # No opt-out: on hardware the backstop alone holds arms at contact
        # (gate-only replay: ubp holds 3.6 / 6.1 % of frames, up to 1 s).
        raise ValueError(
            f"self_collision.avoidance.enabled must be true for publisher {publisher_kind!r} "
            "(not a sim)"
        )
    if hardware:
        iters = int((sc.get("avoidance") or {})["max_iters"])
        # >= 1: max_iters 0 silently turns the avoidance off (the backstop alone
        # holds arms at contact); <= MAX_HW_AVOID_ITERS: bounded per-frame cost
        # on the control path.
        if not 1 <= iters <= MAX_HW_AVOID_ITERS:
            raise ValueError(
                f"self_collision.avoidance.max_iters {iters} is outside the allowed range "
                f"[1, {MAX_HW_AVOID_ITERS}] for publisher {publisher_kind!r} (not a sim)"
            )
    return SelfCollisionGateConfig(
        robot=str(robot), model_path=str(path), tolerance_m=tolerance,
        inflation_m=float(sc.get("inflation_m", 0.0)), verify_source=hardware,
        check_first_pose=True,
    )


def build_avoidance(
    cfg: dict[str, Any], robot: str
) -> tuple[CollisionModel, AvoidanceConfig] | None:
    """IK-side self-collision avoidance for ``robot`` (the model the command is
    computed for): None when ``self_collision.avoidance.enabled`` is false or
    the robot has no collision model."""
    sc = cfg.get("self_collision") or {}
    a = sc.get("avoidance") or {}
    path = (sc.get("models") or {}).get(robot)
    if not a.get("enabled", False) or path is None:
        return None
    acfg = AvoidanceConfig(
        margin_m=float(a["margin_m"]), max_iters=int(a["max_iters"]),
        damping_m=float(a["damping_m"]), max_step_rad=float(a["max_step_rad"]),
    )
    model = CollisionModel.load(resolve_model_path(path), float(sc.get("inflation_m", 0.0)))
    if model.robot != robot:
        raise ValueError(f"self_collision.models.{robot} ({path}) is the collision model of "
                         f"robot {model.robot!r}")
    return model, acfg


def build_safety_config(
    cfg: dict[str, Any],
    loop_dt: float,
    with_hotkey: bool,
    publisher_kind: str,
    mode: str | None = None,
) -> SafetyConfig:
    """``publisher_kind`` is required (no default: a forgotten kind must not
    silently get the sim rules). ``mode`` (analytic / numik): the mode the
    commands are computed in; only used to pick the self-collision model for ``mock``
    (:func:`self_collision_gate_config`)."""
    s_cfg = cfg["safety"]
    cycle_dt = cycle_dt_from_cfg(cfg, loop_dt)
    acc = _optional_positive(cfg["filter"], "max_acceleration_rad_s2")
    if acc is None and publisher_kind not in SIM_PUBLISHERS:
        # Re-review #4 F7: the speed-up limit is mandatory on hardware.
        raise ValueError(
            f"filter.max_acceleration_rad_s2 is required (finite > 0) for publisher "
            f"{publisher_kind!r} (not a sim)"
        )
    position_limits = mechanical_limits(cfg)
    missing = [j for j in REQUIRED_LIMIT_JOINTS if j not in position_limits]
    if missing and publisher_kind not in SIM_PUBLISHERS:
        # Re-review #9 F2: no position bound on hardware (empty = none at all).
        raise ValueError(
            f"filter.mechanical_limits has no entry for {', '.join(missing)}: the final "
            f"position bound is required for publisher {publisher_kind!r} (not a sim)"
        )
    return SafetyConfig(
        deadman_key=str(s_cfg["deadman"]["key"]),
        estop_key=str(s_cfg["estop_key"]),
        confidence_threshold=float(s_cfg["confidence_threshold"]),
        loss_grace_period_s=float(s_cfg["loss_grace_period_s"]),
        ramp_to_safe_s=float(s_cfg["ramp_to_safe_s"]),
        # 4 x 33 ms = 133 ms at 30 fps: tolerates 2 consecutive dropped frames.
        watchdog_factor=int(s_cfg.get("watchdog_factor", 4)),
        cycle_dt_s=cycle_dt,
        safe_pose=dict(s_cfg["safe_pose"]),
        # Without --deadman there is no hotkey backend; SafetyLayer is fail-closed
        # by default, so opt in explicitly to keep the headless/sim behaviour.
        allow_without_deadman=not with_hotkey,
        max_output_velocity_rad_s=float(s_cfg.get("max_output_velocity_rad_s", 3.0)),
        require_reference=publisher_kind not in SIM_PUBLISHERS,
        # Same speed-up limit as the filter (hw-safety re-review #3, item 2).
        max_output_acceleration_rad_s2=acc,
        # Final position bound of what is sent = the MECHANICAL limits (not
        # x joint_limits_factor): the filter already clamps to the soft limits,
        # so this never engages in normal operation; it bounds what bypasses
        # or follows the filter (D8 ramp) by the configured mechanical range
        # (hw-safety re-review #8 F6) — a software clamp, not verified against
        # the physical stops.
        position_limits=position_limits,
        self_collision=self_collision_gate_config(cfg, publisher_kind, mode),
        # A D8 ramp the backstop keeps blocking ends like a source loss does.
        ramp_blocked_estop_s=source_loss_limits(cfg, cycle_dt)[1],
    )


# Hardware publishers drive the UBP: its joint names / directions are the ubp
# table (models/ubp.xml / ubp.urdf). Pinned, not configurable.
HARDWARE_ROBOT_MODEL = "ubp"


_ARM_POINTS = tuple(
    f"{side}_{n}" for side in ("left", "right")
    for n in ("shoulder", "elbow", "wrist", "hand_middle_mcp", "hand_index_mcp", "hand_pinky_mcp")
)


def _without_rejected_arm_points(aligned: AlignedFrame, frame: SkeletonFrame) -> AlignedFrame:
    """Mode A: an arm / hand keypoint the tracker rejected (confidence 0) is
    removed before retargeting even when it carries stale non-zero coordinates
    (replay / IPC) — its arm or hand is then omitted (held by the filter)."""
    # Only FINITE stale points: a non-finite one still makes the frame nan_hold
    # (same order as Mode N: finiteness first, D8 unchanged).
    drop = [
        n for n in _ARM_POINTS
        if n in aligned.keypoints
        and frame.confidence.get(n, 1.0) <= 0.0
        and bool(np.all(np.isfinite(aligned.keypoints[n])))
    ]
    if not drop:
        return aligned
    kp = {k: v for k, v in aligned.keypoints.items() if k not in drop}
    return AlignedFrame(keypoints=kp, rotation=aligned.rotation, rpy=aligned.rpy)


def publisher_model_name(cfg: dict[str, Any], publisher_kind: str) -> str | None:
    """Robot model (file stem / kinematics table name) a publisher drives, or
    None for ``mock`` (drives nothing). mujoco / pybullet: their model file;
    every other kind is hardware (dynamixel, udp, ...): HARDWARE_ROBOT_MODEL."""
    if publisher_kind == "mock":
        return None
    p_cfg = cfg.get("publisher", {}) or {}
    if publisher_kind == "mujoco":
        return Path(str((p_cfg.get("mujoco") or {}).get("model_path", "./models/ubp.xml"))).stem
    if publisher_kind == "pybullet":
        return Path(str((p_cfg.get("pybullet") or {}).get("urdf_path", "./models/ubp.urdf"))).stem
    return HARDWARE_ROBOT_MODEL


def command_model_name(cfg: dict[str, Any], mode: str) -> str:
    """Robot model the command is computed for: Mode N ``robot.model_path``
    (file stem), Mode A ``retarget.robot.kinematics`` (default ubp)."""
    if mode == "numik":
        return Path(str(cfg["robot"]["model_path"])).stem
    return str(((cfg.get("retarget") or {}).get("robot") or {}).get("kinematics", "ubp"))


def check_publisher_model(cfg: dict[str, Any], publisher_kind: str, mode: str) -> None:
    """Refuse (ValueError) to drive a publisher whose robot is not the model the
    command is computed for: Mode A = ``retarget.robot.kinematics``, Mode N =
    ``robot.model_path``. E.g. config/ubp.yaml pairs the upperbody_sim IK model
    with ubp publishers: upperbody_sim pitch/roll/yaw values sent to UBP joints
    of the same name would move the real arms in other directions. Hardware
    kinds are pinned to HARDWARE_ROBOT_MODEL in both modes."""
    target = publisher_model_name(cfg, publisher_kind)
    if target is None:
        return
    model = command_model_name(cfg, mode)
    if mode == "numik":
        what = "Mode N IK model (robot.model_path)"
    else:
        what = "Mode A kinematics (retarget.robot.kinematics)"
    if model != target:
        raise ValueError(
            f"{what} {model!r} does not match the {publisher_kind!r} publisher's robot "
            f"{target!r}; refusing to send its joint values (Mode N: set robot.model_path, "
            "the arms' body/joint names and robot.operator_to_robot_R for that robot; "
            "Mode A: retarget.robot.kinematics)"
        )


def check_numik_publisher(cfg: dict[str, Any], publisher_kind: str) -> None:
    """Mode N form of :func:`check_publisher_model`."""
    check_publisher_model(cfg, publisher_kind, "numik")


def check_gripper_publisher(cfg: dict[str, Any], publisher_kind: str) -> None:
    """Refuse (ValueError) ``gripper.enabled`` with any publisher that is not a simulator:
    the WP4(a) gripper channel (core/gripper.py) is simulation-only until it is validated on
    hardware (EXTENSION_SPEC WP4, §7 Q7 / Q9). Also validates the gripper section; no-op
    when the feature is off (the default)."""
    if gripper_config(cfg) is None:
        return
    if publisher_kind not in SIM_PUBLISHERS:
        raise ValueError(
            f"gripper.enabled is simulation-only (not validated on hardware): refusing "
            f"publisher {publisher_kind!r}; use one of {sorted(SIM_PUBLISHERS)} or set "
            "gripper.enabled: false"
        )


Stage = Literal[
    "align_err", "no_body", "calib", "retarget_err", "cmd", "source_lost", "nan_hold",
    "no_arms",
]


@dataclass
class StepResult:
    stage: Stage
    raw_targets: dict[str, float] | None  # after output_gain, before filter (cmd only)
    filtered: JointCommand | None  # filter output (cmd only)
    mean_confidence: float
    # Diagnostics (not part of the §3.4 record): smoothed input, aligned frame,
    # and the calibration when it was finalised on THIS frame.
    smoothed: SkeletonFrame | None = None
    aligned: AlignedFrame | None = None
    calibration_done: Calibration | None = None


_IK_SIDES = ("right", "left")  # solve order (app/sim_teleop.py::_SIDES)


def _canonical(joint: str) -> str:
    return joint[:-6] if joint.endswith("_joint") else joint


class TeleopStep:
    """Mode A (analytic, default) or Mode N (``mode="numik"``). Deterministic:
    no clock reads, no I/O.

    Owns the safety calls: ``on_frame`` calls ``safety.update`` (stage ``cmd``)
    or ``safety.note_alive`` (every other stage) itself. The caller still runs
    ``safety.watchdog_tick()`` after a ``cmd`` step, as ``app/main.py`` did.

    Source loss (D8, APP_LOOP_AND_IPC.md §5.5; the hold pose is the per-joint
    union of all filtered commands): the caller calls
    ``on_source_timeout(now)`` on every tick / control wake-up. Usable frames are
    stages ``calib``, ``cmd`` and ``retarget_err``; ``no_body``, ``align_err``,
    ``nan_hold`` (non-finite joint targets), ``no_arms`` (Mode N) and no frame at
    all are not. ``start(now)`` sets the "time of start" the
    rule counts from (default 0.0, the lockstep virtual clock origin).

    Mode N: no calibration (direction-based IK), so the stages are ``no_body``,
    ``align_err``, ``nan_hold`` (a non-finite shoulder/elbow/wrist keypoint of
    either arm, checked BEFORE the solver so MuJoCo never sees NaN, or a
    non-finite IK result), ``no_arms`` (torso aligned but no arm solvable:
    keypoint missing / all-zero / confidence 0 or a degenerate direction — NOT usable, so a
    sustained arm occlusion ramps and E-stops through D8) and ``cmd``. The DLS IK never fails on
    finite input: on non-convergence it returns its last iterate clamped to the
    joint limits (core/numik.py), which is forwarded like any other result.
    ``robot_model`` (tests) replaces the one built from ``cfg["robot"]``.
    ``publisher_kind`` (required): a publisher whose robot is not the model the
    command is computed for is refused (ValueError, :func:`check_publisher_model`);
    ``mock`` drives nothing.
    """

    def __init__(
        self,
        cfg: dict[str, Any],
        safety: SafetyLayer,
        cycle_dt: float | None = None,
        mode: Literal["analytic", "numik"] = "analytic",
        robot_model: Any = None,
        *,
        publisher_kind: str,
    ) -> None:
        if mode not in ("analytic", "numik"):
            raise ValueError(f"mode must be 'analytic' or 'numik', got {mode!r}")
        check_publisher_model(cfg, publisher_kind, mode)
        check_gripper_publisher(cfg, publisher_kind)
        self.mode = mode
        self._cfg = cfg
        self._safety = safety
        self.cycle_dt = (
            cycle_dt_from_cfg(cfg, default_loop_dt(cfg)) if cycle_dt is None else float(cycle_dt)
        )
        self.source_timeout_s, self.source_estop_s = source_loss_limits(cfg, self.cycle_dt)
        hold = cfg["safety"].get("hold_after_loss_s")
        self.hold_after_loss_s = 0.5 if hold is None else float(hold)
        if not (math.isfinite(self.hold_after_loss_s) and self.hold_after_loss_s > 0.0):
            raise ValueError(f"safety.hold_after_loss_s must be finite and > 0, got {hold!r}")
        self._last_usable_t = 0.0
        self._last_filtered: JointCommand | None = None
        self._filt = build_filter(cfg)
        # WP4(a) gripper channel (core/gripper.py, sim only): None when gripper.enabled is
        # off (the default) — then no frame, target or reseed below involves it.
        gcfg = gripper_config(cfg)
        self._gripper = None if gcfg is None else GripperChannel(gcfg, self.cycle_dt)
        # Gripper freeze below this frame confidence (the SafetyLayer's tracking-loss input).
        self._gripper_conf = (
            float(cfg["safety"]["confidence_threshold"]) if gcfg is not None else 0.0)
        # Continuity reference of the analytic decomposition: the union of the
        # raw retarget outputs so far (retarget units, latest value per joint).
        # Invalidated (-> canonical solution) after an interruption (see
        # _resync_after_interruption) and per arm after ARM_OMIT_FRAMES frames
        # without that arm (hw-safety F-B: a stale reference after a 2 s gap
        # picked a far branch and froze the arm off target).
        self._last_raw: dict[str, float] = {}
        self._arm_missing: dict[str, int] = {"r": 0, "l": 0}
        self._resync = False
        self._seeded = False  # filter seeded from pose feedback before the first cmd
        # The last frame was a cmd frame tracked from a reseeded filter and
        # sent: only then may a source timeout re-command _last_filtered
        # (on_source_timeout). Cleared by an interruption seen on any frame
        # and by an operator re-acquisition (hw-safety F1, fail closed).
        self._loss_commanding = False
        # Retarget-unit soft limits (filter soft range / output_gain) for the
        # limit-aware shoulder branch choice.
        self._retarget_limits: dict[str, tuple[float, float]] = {}

        # Keypoint smoothing — IK 직선팔 singularity 노이즈 억제. retarget 전에 적용.
        kp_cfg = cfg["filter"].get("keypoint_smoother", {})
        self._kp_smoother = KeypointSmoother(
            OneEuroParams(
                min_cutoff=float(kp_cfg.get("min_cutoff", 0.5)),
                beta=float(kp_cfg.get("beta", 0.005)),
                d_cutoff=float(kp_cfg.get("d_cutoff", 1.0)),
            )
        )

        # Per-joint motion scaling — robot은 운영자 motion의 N%만큼만 따라가도록 dampen.
        # 운영자 작은 motion → IK가 큰 robot angle 산출하는 amplification 억제.
        # config.retarget.output_gain[joint_name] (기본 1.0). 0.5 = 50% 만 따라감.
        self._output_gain: dict[str, float] = dict(cfg["retarget"].get("output_gain", {}))
        for j, lim in self._filt.limiter.limits.items():
            g = float(self._output_gain.get(j, 1.0))
            if g != 0.0:
                lo, hi = lim.soft_min / g, lim.soft_max / g
                self._retarget_limits[j] = (min(lo, hi), max(lo, hi))

        # Decoupled shoulder_pitch ↔ elbow (Yi 2012 식 3에서 `-theta_5` 제거).
        # MediaPipe elbow 노이즈가 sh_p 로 propagate 되는 것 차단.
        self._decouple_pitch_elbow = bool(
            cfg.get("retarget", {}).get("decouple_pitch_elbow", False)
        )

        robot_cfg = cfg["retarget"]["robot"]
        self._robot = RobotGeometry(
            upper_arm_length=float(robot_cfg["upper_arm_length"]),
            lower_arm_length=float(robot_cfg["lower_arm_length"]),
            shoulder_offset=tuple(robot_cfg["shoulder_offset"]),
            kinematics=str(robot_cfg.get("kinematics", "ubp")),
        )
        kinematics_for(self._robot.kinematics)  # unknown table -> ValueError at startup
        self._fallback_arm_length = float(cfg["retarget"]["fixed_arm_length"])
        self.target_calib_frames = int(cfg["retarget"].get("calibration_frames", 30))
        self._collector = CalibrationCollector(target_frames=self.target_calib_frames)
        self.calibration: Calibration | None = None

        # Last filtered command per joint (reseeded to the sent pose / pose
        # feedback after an interruption): Mode N's IK warm start, and where
        # the self-collision avoidance tracks from (both modes).
        self.ik_seed: dict[str, float] = {}
        # Mode N: robot model.
        self._rm: Any = None
        if mode == "numik":
            if robot_model is None:
                from core.robot_model import RobotModel  # needs mujoco

                robot_model = RobotModel(dict(cfg["robot"]))
            self._rm = robot_model

        # Self-collision avoidance (self_collision.avoidance) on the model the
        # command is computed for, before the filter; the SafetyLayer backstop
        # must check the same robot.
        robot = command_model_name(cfg, mode)
        gate_robot = getattr(safety, "self_collision_robot", None)
        if gate_robot is not None and gate_robot != robot:
            raise ValueError(
                f"the SafetyLayer self-collision backstop checks robot {gate_robot!r} but the "
                f"commands are computed for {robot!r}"
            )
        self._avoid = build_avoidance(cfg, robot)
        if gate_robot is not None and self._avoid is None:
            # The backstop alone holds arms at contact: it needs the avoidance in
            # front of it (C++ ControlPipeline::check_backstop_avoidance, both
            # constructors).
            raise ValueError(
                f"the SafetyLayer self-collision backstop checks robot {gate_robot!r} but no "
                "self-collision avoidance is set (self_collision.avoidance.enabled)"
            )
        # Joint limits the avoidance keeps: Mode A the filter's soft limits,
        # Mode N the IK limits (robot.joint_limits / model ranges).
        self._avoid_limits: dict[str, tuple[float, float]] = {
            j: (lim.soft_min, lim.soft_max) for j, lim in self._filt.limiter.limits.items()
        }
        if self._rm is not None:
            for arm in self._rm.arms.values():
                for n, lo, hi in zip(arm.ik.joint_names, arm.ik.lo, arm.ik.hi):
                    self._avoid_limits[_canonical(n)] = (float(lo), float(hi))
        # Arms the avoidance keeps stalled (avoid_arms: arm -> kind) as of the
        # last commanding frame, and per arm the start (first STALL_CLEAR frame)
        # of its stall episode; the operator HOLD latches once an episode
        # reaches the backstop's tracked-hold window (ramp_blocked_estop_s =
        # source_estop_s, C1b).
        self._avoid_stalled: dict[str, str] = {}
        self._avoid_stalled_since: dict[str, float] = {}
        self._avoid_stall_hold_s = self.source_estop_s

    def avoidance_stalled(self) -> dict[str, str]:
        """Arms the self-collision avoidance kept at their last command on the
        last commanding frame although their targets differ, -> kind
        (STALL_CLEAR: target clear, HOLD if it persists; STALL_INSIDE: target
        inside the margin, resting against an obstacle, shown only). Status
        line; read-only."""
        return dict(self._avoid_stalled)

    def start(self, now: float) -> None:
        """Start the D8 source-loss timer at ``now`` (call when frames may flow)."""
        self._last_usable_t = now

    def next_source_deadline(self, now: float) -> float | None:
        """Absolute time of the next D8 threshold after ``now`` (timeout, then
        E-stop), or None once both have passed. Live loops cap their frame wait
        with it so the thresholds fire on time, not up to one cycle late."""
        last = self._last_usable_t
        for limit in (self.source_timeout_s, self.source_estop_s):
            # First double d with `d - last >= limit` (what on_source_timeout
            # tests); in floating point that can be 1-2 ulp after last + limit,
            # and waking at the plain sum would miss it by one cycle.
            deadline = last + limit
            if not (math.isfinite(deadline) and math.isfinite(now)):
                return None
            for _ in range(8):
                if deadline - last >= limit:
                    break
                deadline = math.nextafter(deadline, math.inf)
            if deadline > now:
                return deadline
        return None

    # An arm absent from the retarget output for more than this many frames in a
    # row loses its continuity reference (canonical solution when it returns).
    ARM_OMIT_FRAMES = 3

    def _retarget_prev(self) -> dict[str, float] | None:
        """The previous raw retarget outputs (retarget units) — the continuity
        reference of the decomposition (branch / wrap / singularity blends).
        None before the first one or after an interruption (canonical)."""
        return dict(self._last_raw) if self._last_raw else None

    def _remember_raw(self, raw: dict[str, float]) -> None:
        self._last_raw.update(raw)
        for p in ("r", "l"):
            if f"{p}_shoulder_pitch" in raw:
                self._arm_missing[p] = 0
                continue
            self._arm_missing[p] += 1
            if self._arm_missing[p] > self.ARM_OMIT_FRAMES:
                for j in [k for k in self._last_raw if k.startswith(f"{p}_")]:
                    del self._last_raw[j]

    def _requires_reference(self) -> bool:
        """SafetyLayer.require_reference (hardware); False for a safety object
        without it (test spies; C++ SafetyCalls::require_reference default)."""
        return bool(getattr(self._safety, "require_reference", False))

    def _safety_update(self, cmd: JointCommand, mean_conf: float, deadman: bool,
                       withhold: bool) -> Any:
        """This frame's safety.update() with the real deadman sample; on a
        withheld frame (nothing to reseed from, hardware) with withhold=True, so
        nothing is commanded while the HOLD bookkeeping still sees the real
        deadman (C++ SafetyCalls::update_withheld). Test spies without
        require_reference never withhold and keep the plain call."""
        if withhold:
            return self._safety.update(cmd, mean_confidence=mean_conf, deadman=deadman,
                                       withhold=True)
        return self._safety.update(cmd, mean_confidence=mean_conf, deadman=deadman)

    def _resync_after_interruption(self, now: float) -> tuple[bool, bool]:
        """After source loss (D8), a D8 ramp, an E-stop reset, a deadman press
        or an operator-HOLD clear: restart the filter from the pose actually
        SENT and take the decomposition's continuity reference from it too
        (sent / output_gain), so output resumes from where the robot was
        commanded to be — on ITS shoulder branch (hw-safety re-review #4 F1: a
        canonical restart switched branch at the press, hand 0.5-0.7 m off,
        158-198 deg of joint travel). Nothing sent yet (e.g. the first deadman
        press after calibrating with it released, while the filter tracked the
        operator): from the pose feedback (initial_reference_pose(), hardware)
        instead; canonical only when there is neither — on hardware
        (require_reference) never: the resync stays armed and the frame is
        withheld (not commanded) until a feedback read succeeds.

        Returns (deadman, withhold). deadman: this frame's single deadman
        sample: the same reading decides "paused" here (hold_pending too) and
        is passed to this frame's safety.update(), so a press landing between
        the two cannot command toward a target that was not reseeded (hw-safety
        re-review #6 item 2). withhold: nothing to reseed from (above); the
        sample stays the real one, so update() never sees a made-up release."""
        st = self._safety.debug_state()
        held = bool(self._safety.deadman_held())
        # Not commanding: E-stopped, deadman released (the filter keeps tracking
        # while the robot holds) or the operator HOLD still blocking -> resync
        # on the first commanding frame (the deadman press edge / reset). The
        # HOLD-clearing press already counts (hold_pending() False there):
        # update() clears the latch later in this frame (re-review #5 item 2).
        paused = st["estopped"] or not held or self._safety.hold_pending(held)
        if paused or st["ramping"]:
            self._resync = True
            self._avoid_stalled, self._avoid_stalled_since = {}, {}  # not commanding
        if paused:
            # A source loss must not resume the pre-interruption target (F1).
            # Not on ramping alone: the D8 ramp of a loss runs through the
            # commanding timeout path and must not be stalled by an unusable
            # frame in between.
            self._loss_commanding = False
        if not self._resync or paused:
            return held, False
        sent = self._safety.sent_pose()
        if not sent:
            sent = self._safety.initial_reference_pose()
            if sent:
                self._seeded = True  # the start seed is this reseed
            elif self._requires_reference():
                # Hardware with nothing to reseed from (feedback read failed or
                # in its retry backoff): keep the resync armed and do not
                # command this frame — the filter tracked the operator, and the
                # slew stage would otherwise move from the robot pose toward
                # it once a feedback read succeeds. Retried on the next frame.
                return held, True
        if sent:
            # Reference time one cycle back: this frame's step is a normal
            # one-cycle step from the sent pose (at `now` itself dt would be
            # ~0 and every joint would trip the velocity-violation hold).
            self._filt.reseed(sent, now - self.cycle_dt)
            self.ik_seed.update(sent)
            if self._gripper is not None:
                self._gripper.reseed(sent)
        self._last_raw = {}
        for j, v in sent.items():
            g = self._output_gain.get(j, 1.0)
            if g != 0.0:
                self._last_raw[j] = v / g
        self._resync = False
        return held, False

    def _end_loss_commanding_if_paused(self) -> None:
        """no_body / align_err return before _resync_after_interruption: the
        same "paused" check (E-stopped, deadman released or the operator HOLD
        blocking) on this frame's own sample, so an interruption seen on such
        a frame also ends what was being commanded (hw-safety F1). The later
        non-commanding returns (calib, retarget_err, nan_hold, no_arms) come
        after _resync_after_interruption, which clears it itself. With no
        interruption the flag stays: the D8 grace -> ramp keeps running from
        the first timeout of a sustained unusable stream (occlusion)."""
        st = self._safety.debug_state()
        held = bool(self._safety.deadman_held())
        if st["estopped"] or not held or self._safety.hold_pending(held):
            self._loss_commanding = False

    def _remember_filtered(self, cmd: JointCommand) -> None:
        """D8 hold pose = per-joint UNION of every filtered command so far (latest
        value per joint), so a joint missing from the last cmd (one arm dropped)
        still ramps to safe_pose on source loss. Also recorded on withheld /
        paused frames (it arms the source-loss HOLD latch and E-stop, and keeps
        the joint union current); whether a timeout may command it is decided
        by _loss_commanding."""
        prev = self._last_filtered
        positions = dict(cmd.positions) if prev is None else {**prev.positions, **cmd.positions}
        self._last_filtered = JointCommand(
            timestamp=cmd.timestamp, positions=positions, source_frame_ts=cmd.source_frame_ts
        )

    def on_source_timeout(self, now: float) -> StepResult | None:
        """D8 rule (§5.5). None while a usable frame arrived < source_timeout_s ago.

        Timed out: before the first ``cmd`` only ``note_alive`` (never ramps or
        E-stops); after it, ``safety.update(last filtered @ now, conf=0)`` so the
        safety layer's grace + ramp runs, and once the loss lasts
        >= source_estop_s, ``trigger_estop("source lost")``.

        That update may track the last filtered command only while it continues
        what was being commanded: the last cmd frame was tracked from a
        reseeded filter and sent (_loss_commanding), and no deadman release or
        E-stop was seen since. Otherwise (nothing sent yet on hardware, a resync
        pending: paused, released, withheld, E-stopped, untracked) the filter
        state was never reseeded from the robot: the update gets this call's
        real deadman sample with withhold=True (liveness, E-stop key, HOLD
        release/press bookkeeping; nothing commanded, the sent pose held), or,
        while the operator HOLD stays latched through it, the plain update (its
        HOLD path commands only the sent pose or the D8 ramp from it), and the
        resync stays armed.

        The next frame resyncs (filter restart from the sent pose) only when
        the loss changed what was sent: HOLD (>= hold_after_loss_s), the D8
        ramp running, or update() not tracking the last filtered command. A
        single dropped frame (no frame at all, gap = source_timeout_s) right
        after a cmd frame re-sends the last filtered command, the filter state
        still matches it, and it continues without a restart from rest (no
        hitch); so does a sustained unusable stream (no_body, align_err,
        nan_hold, no_arms frames: the D8 grace -> ramp runs from the first
        timeout). An interruption seen on any frame in between (E-stopped,
        deadman released, operator HOLD blocking), an operator re-acquisition
        (and in C++ a new session) clears _loss_commanding (F1): the timeout
        then withholds and the next commanding frame resyncs.

        Timing: loss detection (source_timeout_s), the HOLD latch
        (hold_after_loss_s) and the E-stop (source_estop_s) count from the last
        usable frame on both branches. The D8 grace -> ramp does not: the
        SafetyLayer starts its loss grace at the first conf-0 update that is
        not withheld and has the deadman held (_maybe_ramp). Commanding, that
        is the first timeout (lost_for ~ source_timeout_s). Not commanding with
        the deadman held and no HOLD pending, the timeouts are withheld updates
        (no grace) until the HOLD latches at lost_for >= hold_after_loss_s and
        its HOLD-path update starts the grace: the ramp then starts
        (hold_after_loss_s - source_timeout_s) later (~0.43 s at 0.5 s /
        2 x 1/30 s) and has that much less time before the E-stop. With the
        deadman released nothing ramps (the sent pose is held) until the E-stop.
        """
        lost_for = now - self._last_usable_t
        if lost_for < self.source_timeout_s:
            return None
        safety = self._safety
        last = self._last_filtered
        if last is None:
            safety.note_alive()
            return StepResult("source_lost", None, None, 0.0)
        if lost_for >= self.hold_after_loss_s:
            # Source / operator lock lost >= hold_after_loss_s: HOLD until a
            # deadman release -> press edge (hw-safety re-review #3, item 1).
            safety.latch_hold("source lost")
            self._resync = True
        cmd = JointCommand(
            timestamp=now,
            positions=dict(last.positions),
            source_frame_ts=last.source_frame_ts,
        )
        held = bool(safety.deadman_held())  # this call's deadman sample (as a frame's)
        if self._loss_commanding:
            tracked = safety.update(cmd, mean_confidence=0.0, deadman=held)
            if not (held and safety.deadman_held()) or safety.debug_state()["estopped"]:
                # A release (or E-stop) ends what was being commanded: a later
                # press must not resume toward the last filtered command.
                self._loss_commanding = False
        else:
            if safety.hold_pending(held):
                # The HOLD stays latched through this update: its HOLD path
                # never tracks `cmd` (sent pose held, or the D8 ramp from it).
                safety.update(cmd, mean_confidence=0.0, deadman=held)
            else:
                self._safety_update(cmd, 0.0, held, True)
            tracked = False
            self._resync = True
        # False: held / backstop / ramp under HOLD (None, a test spy: tracked).
        if tracked is False or safety.debug_state()["ramping"]:
            self._resync = True
        if lost_for >= self.source_estop_s:
            safety.trigger_estop("source lost")
        return StepResult("source_lost", None, None, 0.0)

    def on_frame(
        self,
        frame: SkeletonFrame | None,
        now: float,
        gravity_up: np.ndarray | None,
    ) -> StepResult:
        safety = self._safety
        if self._last_filtered is not None and now - self._last_usable_t >= self.hold_after_loss_s:
            # A gap this long ended without on_source_timeout seeing it
            # (the loop slept through it): same HOLD rule.
            safety.latch_hold("source lost")
            self._resync = True
        if frame is None:  # no body detected (not produced by app/main.py today)
            safety.note_alive()
            self._end_loss_commanding_if_paused()
            return StepResult("no_body", None, None, 0.0)

        if frame.operator_reacquired:
            # First acquisition or a re-acquisition (possibly a different
            # person, e.g. a bystander): HOLD until a deadman release -> press,
            # and calibrate again (arm length / rest offsets are the previous
            # person's; no commands until the window is collected; re-review
            # #4 F11). Numik has no calibration.
            safety.latch_hold("operator re-acquired")
            self._resync = True
            self._loss_commanding = False  # the previous operator's target (F1)
            if self.calibration is not None:
                log.warning("operator re-acquired: recalibrating (%d frames)",
                            self.target_calib_frames)
            self.calibration = None
            self._collector = CalibrationCollector(target_frames=self.target_calib_frames)
        if self._gripper is not None:
            # The unsmoothed hand keypoints (the hysteresis absorbs their jitter; no
            # smoother lag); applied on this frame only if it commands (_with_gripper).
            self._gripper.observe(frame, now)
        # Smooth keypoints BEFORE alignment + IK (singularity 노이즈 억제)
        frame = self._kp_smoother.smooth(frame)
        mean_conf = frame.mean_confidence()
        try:
            aligned = align_to_torso(frame, gravity_up=gravity_up)
        except AlignmentError as exc:
            log.warning("aligner skipped frame: %s", exc)
            safety.note_alive()
            self._end_loss_commanding_if_paused()
            return StepResult("align_err", None, None, mean_conf, smoothed=frame)

        deadman, withhold = self._resync_after_interruption(now)
        hw_unseeded = (not self._seeded and self._requires_reference()
                       and not safety.sent_pose())
        if not self._seeded and (self._last_filtered is None or hw_unseeded):
            # Hardware (require_reference) with pose feedback: the filter starts
            # from where the robot is, so the first command does not step from
            # the operator's pose toward it at full speed.
            # Retried on aligned frames until the feedback is there (the bus
            # read itself is rate-limited by initial_reference_pose()); on
            # hardware nothing is commanded before it (also with the deadman
            # held from the start, when no resync runs).
            pose = safety.initial_reference_pose()
            if pose:
                self._filt.reseed(pose, now - self.cycle_dt)
                self.ik_seed.update(pose)
                if self._gripper is not None:
                    self._gripper.reseed(pose)
                self._seeded = True
            elif hw_unseeded:
                withhold = True  # update() holds (nothing sent); seed retried next frame
        if self._rm is not None:
            return self._numik_frame(frame, aligned, now, mean_conf, deadman, withhold)

        calibration_done: Calibration | None = None
        if self.calibration is None:
            self._collector.push(aligned)
            if self._collector.ready():
                try:
                    calibration = self._collector.finalise(
                        robot=self._robot,
                        decouple_pitch_elbow=self._decouple_pitch_elbow,
                    )
                    # Config rest_offsets (if any) override auto-captured values
                    # per joint — auto for unspecified joints, manual for the rest.
                    rest_cfg = self._cfg["retarget"].get("rest_offsets") or {}
                    if rest_cfg:
                        calibration.rest_offsets = {
                            **calibration.rest_offsets,
                            **{k: float(v) for k, v in rest_cfg.items()},
                        }
                    # WARNING level on purpose (hw-safety F-E): the wrist offsets are
                    # session-dependent (captured only when the hands were seen in
                    # >= half the calibration frames) and move the wrist zero.
                    missing = [j for j in REST_OFFSET_JOINTS if j not in calibration.rest_offsets]
                    log.warning(
                        "calibration done: operator_arm_length=%.3f m; rest offsets (deg) %s; "
                        "NOT captured (zero offset): %s",
                        calibration.operator_arm_length,
                        {j: round(math.degrees(v), 1) for j, v in sorted(calibration.rest_offsets.items())},
                        missing or "none",
                    )
                except SingularConfigurationError:
                    calibration = Calibration(operator_arm_length=self._fallback_arm_length)
                self.calibration = calibration
                calibration_done = calibration
            else:
                safety.note_alive()
                self._last_usable_t = now
                return StepResult("calib", None, None, mean_conf, smoothed=frame, aligned=aligned)

        try:
            joint_targets = retarget_full_upper_body(
                _without_rejected_arm_points(aligned, frame), self._robot, self.calibration,
                decouple_pitch_elbow=self._decouple_pitch_elbow,
                prev=self._retarget_prev(),
                limits=self._retarget_limits,
            )
        except SingularConfigurationError as exc:
            log.warning("retarget skipped frame: %s", exc)
            safety.note_alive()
            self._last_usable_t = now
            return StepResult(
                "retarget_err", None, None, mean_conf,
                smoothed=frame, aligned=aligned, calibration_done=calibration_done,
            )

        self._remember_raw(joint_targets)
        # Apply per-joint motion scaling (1.0 = pass through)
        if self._output_gain:
            joint_targets = {
                j: v * self._output_gain.get(j, 1.0)
                for j, v in joint_targets.items()
            }

        if not all(math.isfinite(v) for v in joint_targets.values()):
            # Non-finite targets (e.g. a NaN wrist): the filter would only re-emit
            # its last command, and forwarding that with this frame's confidence
            # would refresh liveness and reset the tracking-loss state forever.
            # Unusable frame instead: note_alive only, so a persistent NaN source
            # ramps and E-stops through the D8 rule like any other loss.
            log.warning("non-finite joint target; frame not used (nan_hold)")
            safety.note_alive()
            return StepResult(
                "nan_hold", None, None, mean_conf,
                smoothed=frame, aligned=aligned, calibration_done=calibration_done,
            )

        joint_targets = self._with_gripper(
            self._avoid_self_collision(joint_targets, now), now, mean_conf, deadman, withhold)
        cmd = self._filt(joint_targets, timestamp=now, source_frame_ts=frame.timestamp)
        if self._safety_update(cmd, mean_conf, deadman, withhold) is False:
            # Not tracked although the resync sample said held (e.g. update()'s
            # own deadman read saw a release): reseed on the next commanding
            # frame (hw-safety re-review #7 F3; None, a test spy: tracked, as
            # C++ SafetyCalls::update_tracked's default).
            self._resync = True
        # A source loss after this frame may continue it only if it was tracked
        # from a reseeded filter and sent (on hardware: something was sent).
        self._loss_commanding = not (self._resync or withhold) and (
            not self._requires_reference() or bool(safety.sent_pose()))
        self._remember_filtered(cmd)
        self._last_usable_t = now
        self.ik_seed.update(cmd.positions)  # self-collision avoidance tracks from it
        return StepResult(
            "cmd", joint_targets, cmd, mean_conf,
            smoothed=frame, aligned=aligned, calibration_done=calibration_done,
        )

    def _with_gripper(self, targets: dict[str, float], now: float, mean_conf: float,
                      deadman: bool, withhold: bool) -> dict[str, float]:
        """``targets`` plus the gripper joints' targets (core/gripper.py), after the
        self-collision avoidance (the gripper moves no capsule) and before the filter: from
        here the gripper is an ordinary joint. ``targets`` itself, unchanged, when the
        gripper is off.

        Normal tracking only (hw-safety review F1): on a frame whose confidence is below
        safety.confidence_threshold (the SafetyLayer's grace -> ramp input, also while the
        ramp runs), or E-stopped, deadman released, operator HOLD pending, ramping or
        withheld, the gripper is FROZEN at the value actually sent: the channel target is
        that value and the filter is reseeded to it for the gripper joints only, so the
        filter outputs exactly that value. The SafetyLayer then blends it with itself in the
        D8 / confidence ramp (gripper not in safe_pose) and re-sends it under hold states."""
        if self._gripper is None:
            return targets
        safety = self._safety
        st = safety.debug_state()
        tracking = (mean_conf >= self._gripper_conf and deadman and not withhold
                    and not st["estopped"] and not st["ramping"]
                    and not safety.hold_pending(deadman))
        if tracking:
            return {**targets, **self._gripper.targets(now)}
        sent = safety.sent_pose()
        held = self._gripper.hold(
            {j: sent[j] for j in self._gripper.joints if j in sent}, now)
        self._filt.reseed(held, now - self.cycle_dt)
        return {**targets, **held}

    def gripper_status(self, now: float) -> dict[str, dict[str, Any]]:
        """Per gripper joint g / r / lost (core/gripper.py GripperChannel.status); {} when
        the gripper is off. Read-only."""
        return {} if self._gripper is None else self._gripper.status(now)

    def _avoid_self_collision(self, targets: dict[str, float], now: float) -> dict[str, float]:
        """Self-collision avoidance (core/self_collision.avoid_arms) of the
        finite joint targets, before the filter: each arm with all four
        position joints in ``targets`` keeps ``margin_m`` clearance from the
        body and the other arm, tracking from its last filtered command
        (``ik_seed``); the arms are solved in turn, each clear of where the
        other still is. An arm it keeps stalled at its last command does not
        move, so the backstop never reports it: every stall is shown
        (avoidance_stalled()). Per arm, a stall episode starts on a frame it is
        stalled with a CLEAR target (no clear path toward it) and ends only on
        a frame it is not stalled; frames stalled with the target inside the
        margin (resting against an obstacle) neither start nor end one, so a
        raw clearance flickering around margin_m cannot keep it from
        escalating. An episode reaching source_estop_s (the backstop's C1b
        window) from its first CLEAR frame latches the operator HOLD with the
        reason. Resting alone never does. No-op when disabled."""
        if self._avoid is None:
            return targets
        model, acfg = self._avoid
        out, stalled = avoid_arms(model, targets, self.ik_seed, acfg, self._avoid_limits)
        self._avoid_stalled = stalled
        since = self._avoid_stalled_since
        for arm in [a for a in since if a not in stalled]:
            del since[arm]  # a frame without a stall ends the episode
        for arm, kind in stalled.items():
            if kind == STALL_CLEAR and arm not in since:
                since[arm] = now
        due = sorted(a for a, t0 in since.items() if now - t0 >= self._avoid_stall_hold_s)
        if due:
            reason = (f"self-collision avoidance kept {', '.join(due)} at its last command for "
                      f"{now - min(since[a] for a in due):.2f} s (target clear, no clear path to it)")
            log.warning("%s: operator HOLD", reason)
            self._safety.latch_hold(reason)
            since.clear()
            self._resync = True
        return out

    # ------------------------------------------------------------------ Mode N
    def _seed_ik(self) -> None:
        """Warm start: every IK joint's qpos = last filtered value (canonical
        name), else the model's qpos0; then mj_forward (sim_teleop's write-back
        + mj_forward, made explicit). Discards whatever an earlier solve left."""
        import mujoco

        rm = self._rm
        for arm in rm.arms.values():
            for name, adr in zip(arm.ik.joint_names, arm.ik.qadr):
                v = self.ik_seed.get(_canonical(name))
                rm.data.qpos[adr] = float(rm.model.qpos0[adr]) if v is None else float(v)
        mujoco.mj_forward(rm.model, rm.data)

    def _numik_frame(
        self, frame: SkeletonFrame, aligned: AlignedFrame, now: float, mean_conf: float,
        deadman: bool, withhold: bool,
    ) -> StepResult:
        safety = self._safety
        kp = aligned.keypoints
        arms: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
        finite = True
        for side in _IK_SIDES:
            if side not in self._rm.arms:
                continue
            pts = [kp.get(f"{side}_{n}") for n in ("shoulder", "elbow", "wrist")]
            if any(p is None for p in pts):
                continue
            vs = [np.asarray(p, dtype=np.float64) for p in pts]
            if not all(bool(np.all(np.isfinite(v))) for v in vs):
                finite = False
                continue
            # app/sim_teleop.py::_valid: an all-zero keypoint is "missing"; so is
            # a rejected one (confidence 0), whatever coordinates it carries.
            if any(float(np.linalg.norm(v)) < 1e-6 for v in vs) or any(
                frame.confidence.get(f"{side}_{n}", 1.0) <= 0.0
                for n in ("shoulder", "elbow", "wrist")
            ):
                continue
            arms.append((side, vs[0], vs[1], vs[2]))

        joint_targets: dict[str, float] = {}
        if finite:
            self._seed_ik()
            for side, sh, el, wr in arms:
                sol = self._rm.solve_arm(side, sh, el, wr)
                if sol:
                    for n, val in sol.items():
                        joint_targets[_canonical(n)] = val
            finite = all(math.isfinite(v) for v in joint_targets.values())

        if not finite:
            # Same rule as Mode A: unusable frame, note_alive only (D8 applies).
            log.warning("non-finite IK input/target; frame not used (nan_hold)")
            safety.note_alive()
            return StepResult("nan_hold", None, None, mean_conf, smoothed=frame, aligned=aligned)

        if not joint_targets:
            # Unusable (unlike Mode A's one-off retarget_err): an occluded pair of
            # arms must not hold the pose forever — D8 ramps and E-stops.
            log.warning("numik skipped frame: no arm solvable (no_arms)")
            safety.note_alive()
            return StepResult("no_arms", None, None, mean_conf, smoothed=frame, aligned=aligned)

        joint_targets = self._with_gripper(
            self._avoid_self_collision(joint_targets, now), now, mean_conf, deadman, withhold)
        cmd = self._filt(joint_targets, timestamp=now, source_frame_ts=frame.timestamp)
        if self._safety_update(cmd, mean_conf, deadman, withhold) is False:
            # Not tracked although the resync sample said held (e.g. update()'s
            # own deadman read saw a release): reseed on the next commanding
            # frame (hw-safety re-review #7 F3; None, a test spy: tracked, as
            # C++ SafetyCalls::update_tracked's default).
            self._resync = True
        # A source loss after this frame may continue it only if it was tracked
        # from a reseeded filter and sent (on hardware: something was sent).
        self._loss_commanding = not (self._resync or withhold) and (
            not self._requires_reference() or bool(safety.sent_pose()))
        self._remember_filtered(cmd)
        self._last_usable_t = now
        self.ik_seed.update(cmd.positions)  # next frame warm-starts from the filtered pose
        return StepResult("cmd", joint_targets, cmd, mean_conf, smoothed=frame, aligned=aligned)
