"""Dump a per-stage golden of the PRE-REFACTOR ``app/main.py::run`` loop body.

P4.1 (cpp/docs/APP_LOOP_AND_IPC.md §3.2): before the per-frame body of
``app/main.py::run`` (then lines 403-465) was extracted into
``core/teleop_step.py``, this script copied that body — and the setup code it
depends on (``_build_filter``, the SafetyConfig part of ``_build_safety``, the
smoother/robot/calibration setup of ``run``) — VERBATIM, and drove it with a
fake clock (``now = frame.timestamp``) and a capturing publisher. The output,
``tests/golden/teleop_step_prerefactor.json``, is what ``tests/test_teleop_step.py``
requires ``TeleopStep`` to reproduce exactly.

This file is frozen: do NOT edit the copied code to follow later changes of
main.py / TeleopStep. It imports only ``core/*`` and ``tracker.mock_tracker``.

Usage (repo root):
    python tests/tools/dump_prerefactor_stages.py            # (re)write the golden
    python tests/tools/dump_prerefactor_stages.py --check    # compare, exit 1 on drift
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

from core.aligner import AlignmentError, align_to_torso, resolve_gravity_up  # noqa: E402
from core.config import load_config  # noqa: E402
from core.filter import (  # noqa: E402
    FilterAndLimiter,
    JointLimits,
    JointLimiterConfig,
    KeypointSmoother,
    OneEuroParams,
)
from core.retarget import (  # noqa: E402
    Calibration,
    CalibrationCollector,
    RobotGeometry,
    SingularConfigurationError,
    retarget_full_upper_body,
)
from core.safety import SafetyConfig, SafetyLayer  # noqa: E402
from core.teleop_step import self_collision_gate_config  # noqa: E402  (POST-FREEZE)
from core.types import JointCommand, SkeletonFrame  # noqa: E402
from tracker.mock_tracker import _frame_from_dict  # noqa: E402

log = logging.getLogger("dump_prerefactor_stages")

CONFIG = REPO_ROOT / "config" / "default.yaml"
FIXTURES = REPO_ROOT / "tests" / "fixtures"
GOLDEN = REPO_ROOT / "tests" / "golden" / "teleop_step_prerefactor.json"

# Scenarios: (name, fixture, publisher_kind, feedback, lowconf_from, drop_head)
#  - publisher_kind "dynamixel" -> require_reference=True (fail-closed hardware path)
#  - feedback "zeros"           -> publisher reports a 0-rad pose for safe_pose joints
#  - lowconf_from               -> confidences scaled x0.3 from that frame on, which
#                                  drives the tracking-loss grace + ramp
#  - drop_head (lo, hi)         -> "head" removed from frames lo..hi-1 (align_err)
SCENARIOS: list[tuple[str, str, str, str | None, int | None, tuple[int, int] | None]] = [
    ("arm_circle", "arm_circle.jsonl", "mock", None, None, None),
    ("tpose", "tpose.jsonl", "mock", None, None, None),
    ("arm_circle_hw_ref", "arm_circle.jsonl", "dynamixel", "zeros", None, None),
    ("arm_circle_hw_noref", "arm_circle.jsonl", "dynamixel", None, None, None),
    ("arm_circle_lowconf", "arm_circle.jsonl", "mock", None, 120, None),
    ("arm_circle_nohead", "arm_circle.jsonl", "mock", None, None, (100, 105)),
    ("tpose_nohead_calib", "tpose.jsonl", "mock", None, None, (10, 14)),
]


# ---------------------------------------------------------------- verbatim copies
# app/main.py:219-239 (_build_filter), pre-refactor.
def _build_filter(cfg: dict[str, Any]) -> FilterAndLimiter:
    f_cfg = cfg["filter"]
    one_euro = OneEuroParams(
        min_cutoff=float(f_cfg["one_euro"]["min_cutoff"]),
        beta=float(f_cfg["one_euro"]["beta"]),
        d_cutoff=float(f_cfg["one_euro"].get("d_cutoff", 1.0)),
    )
    factor = float(f_cfg["joint_limits_factor"])
    max_v = float(f_cfg["max_velocity_rad_s"])
    limits = {
        joint: JointLimits(soft_min=lo * factor, soft_max=hi * factor, max_velocity=max_v)
        for joint, (lo, hi) in f_cfg["mechanical_limits"].items()
    }
    return FilterAndLimiter(
        one_euro=one_euro,
        limiter=JointLimiterConfig(
            limits=limits,
            velocity_violation_factor=float(f_cfg.get("velocity_violation_factor", 5.0)),
            max_dt_s=float(f_cfg.get("max_dt_s", 0.15)),
            # POST-FREEZE (hw-safety F-A): arm speed-up limit, as build_filter.
            max_acceleration=(
                None if f_cfg.get("max_acceleration_rad_s2") is None
                else float(f_cfg["max_acceleration_rad_s2"])
            ),
        ),
    )


_SIM_PUBLISHERS = {"mock", "mujoco", "pybullet"}


# app/main.py:256-279 (SafetyConfig part of _build_safety), pre-refactor.
def _build_safety_config(
    cfg: dict[str, Any], loop_dt: float, with_hotkey: bool, publisher_kind: str
) -> SafetyConfig:
    s_cfg = cfg["safety"]
    cam_fps = float(cfg.get("tracker", {}).get("realsense", {}).get("fps", 0) or 0)
    frame_dt = 1.0 / cam_fps if cam_fps > 0 else loop_dt
    cycle_dt = max(loop_dt, frame_dt)
    safety_cfg = SafetyConfig(
        deadman_key=str(s_cfg["deadman"]["key"]),
        estop_key=str(s_cfg["estop_key"]),
        confidence_threshold=float(s_cfg["confidence_threshold"]),
        loss_grace_period_s=float(s_cfg["loss_grace_period_s"]),
        ramp_to_safe_s=float(s_cfg["ramp_to_safe_s"]),
        watchdog_factor=int(s_cfg.get("watchdog_factor", 4)),
        cycle_dt_s=cycle_dt,
        safe_pose=dict(s_cfg["safe_pose"]),
        allow_without_deadman=not with_hotkey,
        max_output_velocity_rad_s=float(s_cfg.get("max_output_velocity_rad_s", 3.0)),
        require_reference=publisher_kind not in _SIM_PUBLISHERS,
        # POST-FREEZE (re-review #3 item 2 / #4 F7): the safety speed-up limit.
        max_output_acceleration_rad_s2=(
            None if cfg["filter"].get("max_acceleration_rad_s2") is None
            else float(cfg["filter"]["max_acceleration_rad_s2"])
        ),
        # POST-FREEZE (re-review #8 F6): final position bound = mechanical limits.
        position_limits={
            str(j): (float(lo), float(hi))
            for j, (lo, hi) in cfg["filter"]["mechanical_limits"].items()
        },
        # POST-FREEZE (self-collision backstop, required for non-sim publishers).
        self_collision=self_collision_gate_config(cfg, publisher_kind),
    )
    return safety_cfg


# ---------------------------------------------------------------- harness
class _Clock:
    t = 0.0


class CapturePublisher:
    """set_target appends a deep copy; no interpolation thread."""

    def __init__(self, feedback: dict[str, float] | None) -> None:
        self.sent: list[JointCommand] = []
        self._feedback = feedback
        if feedback is not None:
            self.current_joint_state = lambda: dict(self._feedback)  # type: ignore[assignment]

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def set_target(self, command: JointCommand) -> None:
        self.sent.append(copy.deepcopy(command))

    def current(self) -> JointCommand | None:
        return self.sent[-1] if self.sent else None


class _NoImuTracker:
    """Stands in for MockTracker in resolve_gravity_up (no latest_gravity_up)."""


def _f(v: float) -> float:
    return float(v)


def _positions(d: dict[str, float]) -> dict[str, float]:
    return {k: _f(v) for k, v in d.items()}


def _cmd(c: JointCommand | None) -> dict[str, Any] | None:
    if c is None:
        return None
    return {
        "timestamp": _f(c.timestamp),
        "source_frame_ts": None if c.source_frame_ts is None else _f(c.source_frame_ts),
        "positions": _positions(c.positions),
    }


def _safety_state(safety: SafetyLayer) -> dict[str, Any]:
    # Pre-refactor SafetyLayer has no debug_state(); read the same fields directly.
    started = safety._loss.started_at  # noqa: SLF001
    return {
        "estopped": bool(safety._estopped),  # noqa: SLF001
        "ramping": bool(safety._loss.ramping),  # noqa: SLF001
        "loss_started_at": None if started is None else _f(started),
        "armed": bool(safety._armed),  # noqa: SLF001
    }


def load_frames(
    path: Path, lowconf_from: int | None, drop_head: tuple[int, int] | None = None
) -> list[SkeletonFrame]:
    frames: list[SkeletonFrame] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            frames.append(_frame_from_dict(json.loads(line)))
    if lowconf_from is not None:
        for i, fr in enumerate(frames):
            if i >= lowconf_from:
                fr.confidence = {k: v * 0.3 for k, v in fr.confidence.items()}
    if drop_head is not None:
        for i in range(*drop_head):
            frames[i].keypoints.pop("head", None)
            frames[i].confidence.pop("head", None)
    return frames


def run_scenario(
    cfg: dict[str, Any],
    frames: list[SkeletonFrame],
    publisher_kind: str,
    feedback: str | None,
) -> dict[str, Any]:
    main_cfg = cfg.get("main", {})
    loop_rate = float(main_cfg.get("loop_rate_hz", 60))
    loop_dt = 1.0 / loop_rate

    clock = _Clock()
    clock.t = frames[0].timestamp
    fb = (
        {j: 0.0 for j in cfg["safety"]["safe_pose"]} if feedback == "zeros" else None
    )
    publisher = CapturePublisher(fb)
    filt = _build_filter(cfg)
    safety_cfg = _build_safety_config(cfg, loop_dt, with_hotkey=False, publisher_kind=publisher_kind)
    safety = SafetyLayer(
        publisher=publisher,
        config=replace(safety_cfg, watchdog_thread=False),
        hotkey=None,
        clock=lambda: clock.t,
    )
    tracker = _NoImuTracker()

    # ---- app/main.py:338-373, verbatim (pre-refactor) ----
    kp_cfg = cfg["filter"].get("keypoint_smoother", {})
    kp_smoother = KeypointSmoother(
        OneEuroParams(
            min_cutoff=float(kp_cfg.get("min_cutoff", 0.5)),
            beta=float(kp_cfg.get("beta", 0.005)),
            d_cutoff=float(kp_cfg.get("d_cutoff", 1.0)),
        )
    )
    output_gain: dict[str, float] = dict(cfg["retarget"].get("output_gain", {}))
    gravity_up_cfg = cfg.get("tracker", {}).get("realsense", {}).get("gravity_up")
    gravity_up: "np.ndarray | None" = (
        np.asarray(gravity_up_cfg, dtype=np.float64) if gravity_up_cfg else None
    )
    decouple_pitch_elbow = bool(cfg.get("retarget", {}).get("decouple_pitch_elbow", False))
    robot_cfg = cfg["retarget"]["robot"]
    robot = RobotGeometry(
        upper_arm_length=float(robot_cfg["upper_arm_length"]),
        lower_arm_length=float(robot_cfg["lower_arm_length"]),
        shoulder_offset=tuple(robot_cfg["shoulder_offset"]),
    )
    fallback_arm_length = float(cfg["retarget"]["fixed_arm_length"])
    target_calib_frames = int(cfg["retarget"].get("calibration_frames", 30))
    collector = CalibrationCollector(target_frames=target_calib_frames)
    calibration: Calibration | None = None

    safety.start()
    records: list[dict[str, Any]] = []
    last_filtered: JointCommand | None = None
    # POST-FREEZE (hw-safety F-B), as TeleopStep: continuity reference = union of
    # the raw retarget outputs (per-arm pruning after 3 missing frames),
    # limit-aware branch choice, and a resync (canonical decomposition + filter
    # reseeded from the sent pose) after a D8 ramp / E-stop.
    from core.teleop_step import cycle_dt_from_cfg

    reseed_dt = cycle_dt_from_cfg(cfg, loop_dt)
    last_raw: dict[str, float] = {}
    arm_missing = {"r": 0, "l": 0}
    resync = False
    seeded = False
    retarget_limits = {}
    for j, lim in filt.limiter.limits.items():
        g = float(output_gain.get(j, 1.0))
        if g != 0.0:
            retarget_limits[j] = (min(lim.soft_min / g, lim.soft_max / g),
                                  max(lim.soft_min / g, lim.soft_max / g))
    for i, frame in enumerate(frames):
        clock.t = frame.timestamp
        n_sent_before = len(publisher.sent)
        rec: dict[str, Any] = {"i": i, "t": _f(frame.timestamp)}
        smoothed = aligned = joint_targets = cmd = None
        calib_now = None
        stage = None
        # ---- app/main.py:404-465, verbatim except: `now` from the fake clock,
        #      `continue` -> stage label (the loop body ends at the same points) ----
        while True:
            now = frame.timestamp
            frame = kp_smoother.smooth(frame)
            smoothed = frame
            try:
                gu = resolve_gravity_up(tracker, gravity_up)  # IMU if available
                aligned = align_to_torso(frame, gravity_up=gu)
            except AlignmentError as exc:
                log.warning("aligner skipped frame: %s", exc)
                safety.note_alive()
                stage = "align_err"
                break

            if not seeded and last_filtered is None:  # POST-FREEZE: seed from feedback
                pose0 = safety.initial_reference_pose()
                if pose0:
                    filt.reseed(pose0, now - reseed_dt)
                seeded = True
            st = safety.debug_state()  # POST-FREEZE resync (see above)
            if st["estopped"] or st["ramping"]:
                resync = True
            if resync and not st["estopped"]:
                sent_now = safety.sent_pose()
                if sent_now:
                    filt.reseed(sent_now, now - reseed_dt)
                # continuity from the sent pose (re-review #4 F1)
                last_raw = {j: v / output_gain.get(j, 1.0) for j, v in sent_now.items()
                            if output_gain.get(j, 1.0) != 0.0}
                resync = False

            if calibration is None:
                collector.push(aligned)
                if collector.ready():
                    try:
                        calibration = collector.finalise(
                            robot=robot,
                            decouple_pitch_elbow=decouple_pitch_elbow,
                        )
                        rest_cfg = cfg["retarget"].get("rest_offsets") or {}
                        if rest_cfg:
                            calibration.rest_offsets = {
                                **calibration.rest_offsets,
                                **{k: float(v) for k, v in rest_cfg.items()},
                            }
                    except SingularConfigurationError:
                        calibration = Calibration(operator_arm_length=fallback_arm_length)
                    calib_now = calibration
                else:
                    safety.note_alive()
                    stage = "calib"
                    break

            try:
                joint_targets = retarget_full_upper_body(
                    aligned, robot, calibration,
                    decouple_pitch_elbow=decouple_pitch_elbow,
                    # POST-FREEZE behaviour update (hw-safety F1/F2/F-B): the
                    # decomposition is continuous with the previous raw outputs,
                    # as TeleopStep._retarget_prev, and limit-aware.
                    prev=dict(last_raw) if last_raw else None,
                    limits=retarget_limits,
                )
            except SingularConfigurationError as exc:
                log.warning("retarget skipped frame: %s", exc)
                safety.note_alive()
                stage = "retarget_err"
                break

            last_raw.update(joint_targets)
            for p_ in ("r", "l"):
                if f"{p_}_shoulder_pitch" in joint_targets:
                    arm_missing[p_] = 0
                    continue
                arm_missing[p_] += 1
                if arm_missing[p_] > 3:
                    for j in [k for k in last_raw if k.startswith(f"{p_}_")]:
                        del last_raw[j]

            if output_gain:
                joint_targets = {
                    j: v * output_gain.get(j, 1.0)
                    for j, v in joint_targets.items()
                }

            cmd = filt(joint_targets, timestamp=now, source_frame_ts=frame.timestamp)
            last_filtered = cmd
            safety.update(cmd, mean_confidence=frame.mean_confidence())
            safety.watchdog_tick()
            stage = "cmd"
            break
        # ---- end of verbatim body ----
        rec["stage"] = stage
        rec["mean_conf"] = _f(smoothed.mean_confidence())
        rec["smoothed"] = {k: [_f(x) for x in v] for k, v in smoothed.keypoints.items()}
        rec["rotation"] = (
            None if aligned is None else [[_f(x) for x in row] for row in aligned.rotation]
        )
        rec["calibration"] = (
            None
            if calib_now is None
            else {
                "operator_arm_length": _f(calib_now.operator_arm_length),
                "rest_offsets": _positions(calib_now.rest_offsets),
            }
        )
        rec["raw"] = None if stage != "cmd" else _positions(joint_targets)
        rec["filtered"] = _cmd(cmd) if stage == "cmd" else None
        rec["sent"] = [_cmd(c) for c in publisher.sent[n_sent_before:]]
        rec.update(_safety_state(safety))
        records.append(rec)
    safety.stop()
    return {
        "safety_config": {k: v for k, v in asdict(safety_cfg).items()},
        "records": records,
    }


def build_golden() -> dict[str, Any]:
    cfg = load_config(CONFIG)
    out: dict[str, Any] = {
        "_comment": (
            "Per-stage golden of the PRE-REFACTOR app/main.py::run loop body "
            "(tests/tools/dump_prerefactor_stages.py). Do not regenerate after the "
            "P4.1 refactor unless the reference behaviour is intentionally changed."
        ),
        "config": "config/default.yaml",
        "scenarios": {},
    }
    for name, fixture, publisher_kind, feedback, lowconf_from, drop_head in SCENARIOS:
        frames = load_frames(FIXTURES / fixture, lowconf_from, drop_head)
        res = run_scenario(cfg, frames, publisher_kind, feedback)
        out["scenarios"][name] = {
            "fixture": fixture,
            "publisher_kind": publisher_kind,
            "feedback": feedback,
            "lowconf_from": lowconf_from,
            "drop_head": None if drop_head is None else list(drop_head),
            **res,
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="compare with the committed golden")
    ap.add_argument("--out", type=Path, default=GOLDEN)
    args = ap.parse_args()
    logging.basicConfig(level=logging.ERROR)
    golden = build_golden()
    text = json.dumps(golden, sort_keys=True) + "\n"
    if args.check:
        if not args.out.exists() or args.out.read_text(encoding="utf-8") != text:
            print(f"PRE-REFACTOR GOLDEN DRIFT: {args.out}")
            return 1
        print("PRE-REFACTOR GOLDEN CHECK OK")
        return 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {args.out} ({len(text)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
