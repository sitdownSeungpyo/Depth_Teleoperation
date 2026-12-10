"""Main-loop side of the recorder (EXTENSION_SPEC WP1): config, policy checks,
state sources, session metadata and the per-wake-up :class:`RecordingController`.

Everything here runs on the control-loop thread only when ``--record`` is on.
``RecordingController.tick`` reads the SafetyLayer through its read-only
accessors (``status()``, ``deadman_held()``) right after ``on_frame`` /
``on_source_timeout``, as the periodic status log already does (R1-4), and
hands one record to the bounded queue. It never raises into the loop: any
error disables recording and is logged once (R1-7).
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from core.safety import _keys_overlap, hotkey_vk_from_name
from core.teleop_step import SIM_PUBLISHERS, command_model_name
from recorder.episode import Boundary, EpisodeStateMachine, Tick
from recorder.raw_store import Recorder

log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
REGISTRY = REPO_ROOT / "config" / "robots.yaml"
KEY_ROLES = ("start", "label_success", "label_fail", "discard")
LABELS = {"label_success": "success", "label_fail": "fail", "discard": "discard"}


class RecordingNotAllowedError(ValueError):
    """--record was asked for a combination the recorder refuses."""


@dataclass(frozen=True)
class RecorderConfig:
    root: Path
    fps: float
    queue_frames: int
    jpeg_quality: int
    joint_order: tuple[str, ...]
    keys: dict[str, str]
    arm: str  # "key" | "auto"
    max_stale_frac: float
    min_episode_s: float
    collision_hold_abort_s: float
    writer_join_timeout_s: float
    task: str
    queue_bytes: int = 256 * 1024 * 1024
    export_joints: tuple[str, ...] = ()  # subset of joint_order the exporter uses (F2)


def _pos(rc: dict[str, Any], key: str, default: float) -> float:
    v = rc.get(key, default)
    if isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v) or v <= 0:
        raise ValueError(f"recorder.{key} must be a finite number > 0, got {v!r}")
    return float(v)


def parse_recorder_config(cfg: dict[str, Any]) -> RecorderConfig:
    """``recorder.*`` of the merged profile. ``joint_order`` is required (R1-10)."""
    rc = cfg.get("recorder")
    if not isinstance(rc, dict):
        raise ValueError("--record needs a recorder: section in the profile (see "
                         "config/recorder.yaml and config/record_upperbody_sim.yaml)")
    order = rc.get("joint_order")
    if (not isinstance(order, list) or not order
            or not all(isinstance(j, str) and j for j in order) or len(set(order)) != len(order)):
        raise ValueError(f"recorder.joint_order must be a non-empty list of distinct joint "
                         f"names, got {order!r}")
    keys = rc.get("keys") or {}
    if not isinstance(keys, dict) or set(keys) != set(KEY_ROLES) or not all(
            isinstance(k, str) and k for k in keys.values()):
        raise ValueError(f"recorder.keys must name exactly {', '.join(KEY_ROLES)}, got {keys!r}")
    arm = rc.get("arm", "key")
    if arm not in ("key", "auto"):
        raise ValueError(f"recorder.arm must be 'key' or 'auto', got {arm!r}")
    frac = rc.get("max_stale_frac", 0.05)
    if isinstance(frac, bool) or not isinstance(frac, int | float) or not 0.0 <= frac <= 1.0:
        raise ValueError(f"recorder.max_stale_frac must be in [0, 1], got {frac!r}")
    export = rc.get("export_joints", order)
    if (not isinstance(export, list) or not export or len(set(export)) != len(export)
            or not set(export) <= set(order)):
        raise ValueError(f"recorder.export_joints must be a non-empty list of distinct joints "
                         f"from recorder.joint_order {order}, got {export!r}")
    q = rc.get("queue_frames", 256)
    qb = rc.get("queue_bytes", 256 * 1024 * 1024)
    jq = rc.get("jpeg_quality", 95)
    for name, v, lo, hi in (("queue_frames", q, 1, None), ("queue_bytes", qb, 1, None),
                            ("jpeg_quality", jq, 0, 100)):
        if isinstance(v, bool) or not isinstance(v, int) or v < lo or (hi is not None and v > hi):
            raise ValueError(f"recorder.{name} must be an integer in [{lo}, {hi or 'inf'}], "
                             f"got {v!r}")
    return RecorderConfig(
        root=resolve_root(rc.get("root")),
        fps=_pos(rc, "fps", 30.0),
        queue_frames=int(q),
        jpeg_quality=int(jq),
        joint_order=tuple(order),
        keys={k: str(v).lower() for k, v in keys.items()},
        arm=str(arm),
        max_stale_frac=float(frac),
        min_episode_s=_pos(rc, "min_episode_s", 2.0),
        collision_hold_abort_s=_pos(rc, "collision_hold_abort_s", 1.0),
        writer_join_timeout_s=_pos(rc, "writer_join_timeout_s", 5.0),
        task=str(rc.get("task") or ""),
        queue_bytes=int(qb),
        export_joints=tuple(export),
    )


def resolve_root(root: Any) -> Path:
    """``recorder.root``: a relative path is taken relative to the REPOSITORY
    root, not the current directory, so the default ``./recordings`` is always
    the gitignored ``recordings/`` of this repository. An absolute path is used
    as given (logged by setup_recording when it is outside the repository:
    nothing ignores it there)."""
    p = Path(str(root or "./recordings"))
    return p if p.is_absolute() else (REPO_ROOT / p).resolve()


def check_record_policy(publisher_kind: str) -> None:
    """Recording is simulator-only for now: every non-sim publisher drives the
    frozen ubp, and measured hardware state needs a SafetyLayer feedback
    accessor that does not exist yet (FeedbackSnapshotState is designed and
    tested with fakes only)."""
    if publisher_kind not in SIM_PUBLISHERS:
        raise RecordingNotAllowedError(
            f"--record is refused with publisher {publisher_kind!r}: recording is simulator-only "
            f"({', '.join(sorted(SIM_PUBLISHERS))}); hardware recording is not validated")


def check_record_keys(rcfg: RecorderConfig, safety_cfg: dict[str, Any], hotkeys: bool) -> None:
    """R1-5: record keys must differ from each other and from the deadman /
    E-stop / reset keys. ``arm: key`` needs the hotkey backend (--deadman)."""
    if rcfg.arm == "key" and not hotkeys:
        raise RecordingNotAllowedError(
            "recorder.arm: key needs the hotkey backend (--deadman); without it set "
            "recorder.arm: auto (episodes then start on their own and stay unlabelled)")
    s = safety_cfg or {}
    taken = {
        "deadman": str(((s.get("deadman") or {}).get("key")) or "space"),
        "estop": str(s.get("estop_key", "esc")),
        "reset": str(s.get("reset_key", "r")),
    }
    roles = list(rcfg.keys.items())
    for role, key in roles:
        # F3: a name outside the virtual-key table would make PynputHotkey (sim,
        # require_key_state=False) drop the GetAsyncKeyState confirmation of
        # EVERY key, deadman and E-stop included. Refused before anything is built.
        try:
            hotkey_vk_from_name(key)
        except ValueError as exc:
            raise RecordingNotAllowedError(f"recorder.keys.{role}: {exc}") from None
    for i, (ra, a) in enumerate(roles):
        for rb, b in [*roles[i + 1:], *taken.items()]:
            if _keys_overlap(a, b):
                raise RecordingNotAllowedError(
                    f"recorder.keys.{ra} ({a!r}) overlaps the {rb} key ({b!r}); refusing to start")


# ------------------------------------------------------------ state sources
class CommandedState:
    """mock / pybullet: no measured state; the command last sent is used and
    tagged ``commanded`` (never presented as measured, R1-9)."""

    source = "commanded"

    def __init__(self, recorder: Recorder) -> None:
        self._rec = recorder

    def sample(self) -> tuple[float, dict[str, float]] | None:
        last = self._rec.last_action
        return None if last is None else (last[0], last[1].positions)


class MuJoCoCachedState:
    """MuJoCo qpos copied by the publisher at the end of each emit (no lock)."""

    source = "measured_sim"

    def __init__(self, publisher: Any) -> None:
        publisher.enable_state_cache()
        self._get = publisher.cached_joint_state

    def sample(self) -> tuple[float, dict[str, float]] | None:
        return self._get()


class FeedbackSnapshotState:
    """Hardware design (not wired: --record refuses non-sim publishers): the
    pose feedback the SafetyLayer already read, through a read-only getter
    returning (read time, positions) or None. The recorder must never call the
    Dynamixel current_joint_state() itself (bus read, latches a fault on
    failure). Requires a SafetyLayer accessor that does not exist yet."""

    source = "measured"

    def __init__(self, getter: Callable[[], tuple[float, dict[str, float]] | None]) -> None:
        self._get = getter

    def sample(self) -> tuple[float, dict[str, float]] | None:
        return self._get()


def state_source_for(publisher_kind: str, publisher: Any, recorder: Recorder) -> Any:
    if publisher_kind == "mujoco":
        return MuJoCoCachedState(publisher)
    return CommandedState(recorder)


# ---------------------------------------------------------------- metadata
def git_info(cwd: Path = REPO_ROOT, timeout_s: float = 5.0) -> dict[str, Any]:
    def run(*args: str) -> str:
        out = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True,
                             timeout=timeout_s, check=True)
        return out.stdout.strip()

    try:
        return {"commit": run("rev-parse", "HEAD"),
                "dirty": bool(run("status", "--porcelain", "--untracked-files=no"))}
    except (OSError, subprocess.SubprocessError) as exc:
        return {"commit": None, "dirty": None, "error": f"{type(exc).__name__}: {exc}"}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def registry_entry(robot: str, path: Path = REGISTRY) -> dict[str, Any] | None:
    try:
        robots = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("robots") or {}
    except (OSError, yaml.YAMLError):
        return None
    entry = robots.get(robot)
    return entry if isinstance(entry, dict) else None


def build_session_meta(
    cfg: dict[str, Any], rcfg: RecorderConfig, config_path: Path, *, mode: str,
    tracker_kind: str, tracker: Any, publisher_kind: str, state_source: str,
    clock: Callable[[], float] = time.perf_counter,
) -> dict[str, Any]:
    robot = command_model_name(cfg, mode)
    entry = registry_entry(robot)
    source = getattr(tracker, "_source", None)
    has_color = hasattr(tracker, "bundle_sink")  # camera trackers; the mock replay has none
    has_depth = tracker_kind == "realsense"
    try:
        profile_sha = _sha256_bytes(Path(config_path).read_bytes())
    except OSError:
        profile_sha = None
    perf, wall = clock(), time.time()
    return {
        "robot": robot,
        "robot_registered": entry is not None,
        "robot_sim_only": None if entry is None else bool(entry.get("sim_only")),
        "ik_mode": mode,
        "profile": str(config_path),
        "profile_sha256": profile_sha,
        "config_sha256": _sha256_bytes(
            json.dumps(cfg, sort_keys=True, default=str).encode("utf-8")),
        "git": git_info(),
        "python": sys.version.split()[0],
        "publisher": publisher_kind,
        "state_source": state_source,
        "joint_order": list(rcfg.joint_order),
        "fps_nominal": rcfg.fps,
        "max_stale_frac": rcfg.max_stale_frac,
        "min_episode_s": rcfg.min_episode_s,
        "task": rcfg.task,
        "camera": {
            "tracker": tracker_kind,
            "source": None if source is None else source.describe(),
            "has_color": has_color,
            "has_depth": has_depth,
            "intrinsics": getattr(tracker, "intrinsics_params", None),
            "depth_scale": getattr(tracker, "_depth_scale", None) if has_depth else None,
        },
        "clock": {"name": "time.perf_counter", "unit": "s",
                  "anchor": {"perf_counter": perf, "unix_time": wall}},
        "privacy": "contains the operator's camera image; local only, never uploaded",
    }


# --------------------------------------------------------------- controller
class RecordingController:
    def __init__(
        self,
        recorder: Recorder,
        rcfg: RecorderConfig,
        safety: Any,
        step: Any,
        state: Any,
        *,
        mode: str = "analytic",
        hotkey: Any = None,
        confidence_threshold: float | None = None,
    ) -> None:
        self.recorder = recorder
        self._conf_threshold = confidence_threshold
        self._resent_seen = 0  # recorder.resent_actions already attributed to a step
        self._absent_warned = False
        self.rcfg = rcfg
        self.machine = EpisodeStateMachine(rcfg.collision_hold_abort_s,
                                           auto_arm=rcfg.arm == "auto")
        self._safety = safety
        self._step = step
        self._state = state
        self._mode = mode
        self._hotkey = hotkey
        self._key_level: dict[str, bool] = {}
        self._index = 0
        self._active_index: int | None = None
        self._last_ended: int | None = None
        self._drops_at_start: dict[str, int] = {}
        self.disabled = False
        self.boundaries: list[Boundary] = []

    # ------------------------------------------------------------- public
    def tick(self, now: float, res: Any, frame: Any) -> None:
        """One control-loop wake-up: ``res`` is the StepResult of this wake-up
        (None: none ran), ``frame`` the SkeletonFrame it processed (or None)."""
        if self.disabled:
            return
        try:
            self._tick(now, res, frame)
        except Exception:  # noqa: BLE001 - recording never stops the control loop
            log.exception("recorder: tick failed; recording disabled for this run")
            self._disable(now, "recorder_error")

    def close(self, now: float) -> dict[str, float]:
        """End an open episode (``shutdown``) and flush the writer (bounded)."""
        try:
            if self.machine.active:
                b = self.machine.force_end(now, "ended", "shutdown")
                if b is not None:
                    self._emit_end(b)
            flushed = self.recorder.close(self.rcfg.writer_join_timeout_s)
        except Exception:  # noqa: BLE001
            log.exception("recorder: close failed")
            flushed = False
        rec = self.recorder
        summary = {
            "rec_episodes": float(self._index),
            "rec_dropped": float(rec.dropped_total()),
            "rec_flushed": 1.0 if flushed else 0.0,
            "rec_queue_high_water": float(rec.high_water),
            "rec_failed": 0.0 if rec.failed is None else 1.0,
        }
        log.info("recorder: %d episode(s) in %s, dropped %s, queue high water %d, %s",
                 self._index, rec.session_dir, rec.dropped, rec.high_water,
                 "flushed" if flushed else "NOT flushed (incomplete)")
        return summary

    # ------------------------------------------------------------ internal
    def _disable(self, now: float, reason: str) -> None:
        self.disabled = True
        try:
            if self.machine.active:
                b = self.machine.force_end(now, "aborted", reason)
                if b is not None:
                    self._emit_end(b)
            self.machine.disarm()
        except Exception:  # noqa: BLE001
            log.exception("recorder: could not end the episode after an error")

    def _edge(self, role: str) -> bool:
        hk = self._hotkey
        if hk is None:
            return False
        key = self.rcfg.keys[role]
        consume = getattr(hk, "consume_press", None)
        if callable(consume):
            return bool(consume(key))
        level = bool(hk.is_pressed(key))
        edge = level and not self._key_level.get(key, False)
        self._key_level[key] = level
        return edge

    def _poll_keys(self) -> None:
        if self._edge("start"):
            was = (self.machine.active, self.machine.armed)
            self.machine.toggle()
            if not was[0]:
                log.warning("recorder: %s", "armed: the episode starts on the next command "
                            "frame with the deadman held" if self.machine.armed else "disarmed")
        for role, label in LABELS.items():
            if self._edge(role):
                if self._last_ended is None or self.machine.active:
                    log.warning("recorder: label key %r ignored (no ended episode to label)",
                                self.rcfg.keys[role])
                else:
                    self.recorder.label_episode(self._last_ended, label)
                    log.warning("recorder: episode %d labelled %s", self._last_ended, label)

    def _tick(self, now: float, res: Any, frame: Any) -> None:
        self._poll_keys()
        if self.recorder.failed is not None:
            log.warning("recorder: writer failed (%s); recording disabled for this run",
                        self.recorder.failed)
            self._disable(now, "recorder_error")
            return
        # Read-only SafetyLayer accessors only (R1-4): status(), debug_state(),
        # deadman_held(). Nothing here changes the safety state.
        status = self._safety.status()
        ramping = bool(self._safety.debug_state().get("ramping"))
        deadman = bool(self._safety.deadman_held())
        resent_total = self.recorder.resent_actions
        resent = resent_total - self._resent_seen
        self._resent_seen = resent_total
        stage = None if res is None else res.stage
        reacquired = bool(getattr(frame, "operator_reacquired", False))
        tick = Tick(
            t=now, stage=stage, deadman=deadman, estopped=bool(status["estopped"]),
            hold_latched=status["hold_latched"], collision_held=tuple(status["collision_held"]),
            calibrated=self._mode == "numik" or self._step.calibration is not None,
            reacquired=reacquired, ramping=ramping,
        )
        boundary = self.machine.update(tick)
        if boundary is not None and boundary.kind == "start":
            if not self._start(boundary, res):
                return
        if self._active_index is not None and res is not None:
            flags = self._flags(res, deadman, status, ramping, resent)
            self.recorder.put_step(self._step_record(now, res, frame, deadman, status, flags))
        if boundary is not None and boundary.kind == "end":
            self._emit_end(boundary)

    def _start(self, b: Boundary, res: Any) -> bool:
        joints = set(res.filtered.positions) if res is not None and res.filtered else set()
        extra = sorted(joints - set(self.rcfg.joint_order))
        if extra:  # R1-10
            log.error("recorder: the command has joint(s) %s outside recorder.joint_order %s; "
                      "recording refused for this run", extra, list(self.rcfg.joint_order))
            self.machine.active = False
            self.machine.disarm()
            self.disabled = True
            return False
        index = self._index
        self._index += 1
        self._active_index = index
        self._drops_at_start = dict(self.recorder.dropped)
        cal = getattr(self._step, "calibration", None)
        self.recorder.start_episode(index, {
            "t_start": b.t, "start_reason": b.reason, "unix_time_start": time.time(),
            "operator_calibration": None if cal is None else {
                "operator_arm_length": float(cal.operator_arm_length),
                "rest_offsets": {k: float(v) for k, v in (cal.rest_offsets or {}).items()},
            },
        })
        log.warning("recorder: episode %d started", index)
        return True

    def _emit_end(self, b: Boundary) -> None:
        index = self._active_index
        if index is None:
            return
        self._active_index = None
        self._last_ended = index
        dropped = {k: v - self._drops_at_start.get(k, 0)
                   for k, v in self.recorder.dropped.items()}
        self.recorder.end_episode(index, {
            "t_end": b.t, "outcome": b.outcome, "end_reason": b.reason,
            "unix_time_end": time.time(), "dropped": dropped,
            "dropped_total": sum(dropped.values()),
        })
        self.boundaries.append(b)
        log.warning("recorder: episode %d %s (%s)", index, b.outcome, b.reason)

    def _flags(self, res: Any, deadman: bool, status: dict[str, Any], ramping: bool,
               resent: int) -> dict[str, Any]:
        """F1: why this step's command may not be the operator's demonstration.
        ``held``: the SafetyLayer did not (fully) track the operator on this
        step -- E-stop, deadman released, HOLD latched, a self-collision
        backstop hold (any group), or a command re-sent as is (SafetyLayer
        _hold re-sends the very same JointCommand object: non-finite input,
        withheld, ...). ``ramping``: the D8 ramp toward safe_pose is running
        (debug_state). ``low_confidence``: mean confidence below the safety
        threshold (still tracked during the grace period)."""
        reasons = []
        if status["estopped"]:
            reasons.append("estop")
        if not deadman:
            reasons.append("deadman_released")
        if status["hold_latched"] is not None:
            reasons.append(f"hold: {status['hold_latched']}")
        if status["collision_held"]:
            reasons.append("collision_backstop: " + ",".join(status["collision_held"]))
        if resent and not reasons:
            reasons.append("resent")
        thr = self._conf_threshold
        return {
            "ramping": ramping,
            "held": bool(reasons),
            "held_reason": "; ".join(reasons) or None,
            "resent_actions": resent,
            "low_confidence": None if thr is None else float(res.mean_confidence) < thr,
        }

    def _gripper_status(self, now: float) -> dict[str, Any] | None:
        get = getattr(self._step, "gripper_status", None)  # TeleopStep read-only accessor
        status = get(now) if callable(get) else None
        return status or None

    def _step_record(self, now: float, res: Any, frame: Any, deadman: bool,
                     status: dict[str, Any], flags: dict[str, Any]) -> dict[str, Any]:
        sample = self._state.sample()
        state = None
        if sample is not None:
            t_s, positions = sample
            # F2: joints the state source has no value for are listed, never filled.
            absent = [j for j in self.rcfg.joint_order if j not in positions]
            state = {"t": float(t_s), "t_sampled": now, "age_s": now - float(t_s),
                     "source": self._state.source,
                     "positions": {j: float(positions[j]) for j in self.rcfg.joint_order
                                   if j in positions},
                     "absent": absent}
            missing = sorted(set(absent) & set(self.rcfg.export_joints))
            if missing and not self._absent_warned:
                self._absent_warned = True
                log.error("recorder: the %s state has no value for export joint(s) %s; the "
                          "exporter will reject these episodes (set recorder.export_joints)",
                          self._state.source, missing)
        frame_ts = None if frame is None else float(frame.timestamp)
        return {
            "t": now,
            "frame_ts": frame_ts,
            "frame_age_s": None if frame_ts is None else now - frame_ts,
            "stage": res.stage,
            "mean_confidence": float(res.mean_confidence),
            "raw_targets": None if res.raw_targets is None else dict(res.raw_targets),
            "filtered": None if res.filtered is None else dict(res.filtered.positions),
            "operator_reacquired": bool(getattr(frame, "operator_reacquired", False)),
            "flags": flags,
            # WP4(a) R4-4: per-hand normalised g / ratio / lost (diagnostic sidecar; the
            # gripper joints themselves are in joint_order). None when the gripper is off.
            "gripper": self._gripper_status(now),
            "safety": {
                "deadman": deadman,
                "estopped": bool(status["estopped"]),
                "estop_reason": status.get("estop_reason"),
                "hold_latched": status["hold_latched"],
                "collision_held": list(status["collision_held"]),
                "arm_refused": status.get("arm_refused"),
            },
            "state": state,
        }


def new_session_dir(root: Path) -> Path:
    return Path(root) / f"{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}"


def setup_recording(
    cfg: dict[str, Any], rcfg: RecorderConfig, config_path: Path, *, tracker_kind: str,
    tracker: Any, publisher_kind: str, publisher: Any, safety: Any, step: Any,
    hotkey: Any = None, mode: str = "analytic", session_dir: Path | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> RecordingController:
    """Build the recorder and wire its hooks: the publisher's set_target
    observer, the MuJoCo state cache (mujoco only) and the tracker's bundle
    sink (camera trackers only). Opens nothing; ``controller.recorder.start()``
    creates the session directory and starts the writer thread."""
    check_record_policy(publisher_kind)
    check_publisher_instance(publisher_kind, publisher)
    state_name = "measured_sim" if publisher_kind == "mujoco" else "commanded"
    meta = build_session_meta(cfg, rcfg, config_path, mode=mode, tracker_kind=tracker_kind,
                              tracker=tracker, publisher_kind=publisher_kind,
                              state_source=state_name)
    # Read of the SafetyLayer's own threshold (a config value; no accessor exists).
    threshold = getattr(getattr(safety, "_cfg", None), "confidence_threshold", None)
    meta["confidence_threshold"] = threshold
    meta["export_joints"] = list(rcfg.export_joints or rcfg.joint_order)
    root = Path(rcfg.root)
    if not root.resolve().is_relative_to(REPO_ROOT):
        log.warning("recorder: recorder.root %s is outside the repository: it is NOT covered by "
                    ".gitignore (operator images)", root)
    recorder = Recorder(session_dir or new_session_dir(root), meta,
                        queue_frames=rcfg.queue_frames, queue_bytes=rcfg.queue_bytes,
                        jpeg_quality=rcfg.jpeg_quality, min_episode_s=rcfg.min_episode_s,
                        clock=clock)
    state = state_source_for(publisher_kind, publisher, recorder)
    publisher.set_observer(recorder.on_command)  # TypeError on a non-simulator class (F5)
    if hasattr(tracker, "bundle_sink"):
        tracker.bundle_sink = recorder.on_bundle
    if state_name == "commanded":
        log.warning("recorder: publisher %s has no measured joint state: observation.state is "
                    "the COMMANDED pose (state_source=commanded); the exporter refuses it "
                    "without --allow-commanded-state", publisher_kind)
    log.warning("recorder: recording to %s (operator camera images stay on this machine; "
                "the directory is gitignored)", recorder.session_dir)
    return RecordingController(recorder, rcfg, safety, step, state, mode=mode, hotkey=hotkey,
                               confidence_threshold=threshold)


def check_publisher_instance(publisher_kind: str, publisher: Any) -> None:
    """F5: the publisher OBJECT must be the simulator class its kind names and
    accept an observer; the kind string alone is not trusted."""
    from publisher.mock_publisher import MockPublisher

    expected: tuple[type, ...]
    if publisher_kind == "mock":
        expected = (MockPublisher,)
    elif publisher_kind == "mujoco":
        from publisher.mujoco_publisher import MuJoCoPublisher

        expected = (MuJoCoPublisher,)
    elif publisher_kind == "pybullet":
        from publisher.pybullet_publisher import PyBulletPublisher

        expected = (PyBulletPublisher,)
    else:
        raise RecordingNotAllowedError(f"--record: unknown simulator kind {publisher_kind!r}")
    if not isinstance(publisher, expected) or not getattr(type(publisher), "ALLOWS_OBSERVER",
                                                          False):
        raise RecordingNotAllowedError(
            f"--record: publisher {type(publisher).__name__} is not the {publisher_kind} "
            "simulator publisher (or refuses an observer); recording is simulator-only")
