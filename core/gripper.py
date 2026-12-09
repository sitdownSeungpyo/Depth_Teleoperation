"""WP4(a) gripper open/close channel (docs/EXTENSION_SPEC.md WP4). SIMULATION ONLY.

One scalar per hand from the hand keypoints the tracker already produces:

    r = |thumb_tip - index_tip| / |hand_wrist - hand_middle_mcp|

(MediaPipe hand landmarks 4, 8, 0, 9; the ratio makes it independent of the hand's size and of
its distance to the camera). ``g`` in [0, 1] (0 = open, 1 = closed):

* ``binary`` (default): hysteresis, r < r_closed -> closed, r > r_open -> open, in between the
  previous state is kept;
* ``proportional``: g = clip((r_open - r) / (r_open - r_closed), 0, 1).

``g`` maps per robot to the gripper joint, q = q_open + g (q_closed - q_open), and the joint
target is rate limited here (``max_velocity_rad_s``) before it joins the arm targets. From
there the gripper is an ordinary joint: FilterAndLimiter (soft limits, velocity clamp,
One-Euro) and SafetyLayer (position limits, slew, deadman / HOLD / E-stop hold, the D8 ramp)
act on it like on any other joint.

Measurement gating, per hand: the four keypoints present and finite, the hand detection's
confidence (carried by ``<side>_hand_wrist``) >= ``min_confidence``, and a non-degenerate
hand-size reference. A hand that fails it (not seen, low confidence, non-finite) never moves
``g``: the last state is held, so a lost hand never snaps the gripper open or closed. After
``lost_hold_ms`` without a valid measurement the side is reported ``lost`` in
:meth:`GripperChannel.status` (diagnostic; ``g`` is held either way).

The thumb / index tips have NO confidence entry in the SkeletonFrame (the tracker adds them
only when this feature is on, see tracker/frame_tracker.py): ``SkeletonFrame.mean_confidence``
(the SafetyLayer's tracking-loss input) is the same with and without them.

All thresholds are PROPOSED VALUES, not validated by measurement (EXTENSION_SPEC WP4 §2, §8).
Off unless ``gripper.enabled`` is true; :func:`gripper_config` returns None then and nothing
in the pipeline changes.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from core.types import SkeletonFrame

log = logging.getLogger(__name__)
# State-change / lost-transition log lines: at most one per joint per this many seconds
# (later ones in the window are counted and reported with the next line).
STATE_LOG_INTERVAL_S = 1.0

# Pipeline joint prefix -> SkeletonFrame side. Operator right hand -> robot r_gripper (the
# sim profiles map the operator's right arm to the robot's right arm, no mirror).
GRIPPER_SIDES: tuple[tuple[str, str], ...] = (("r", "right"), ("l", "left"))
# Keypoint suffixes (tracker/hand_backend.py HAND_GRIPPER_LANDMARK_TO_SUFFIX: 4, 8).
THUMB_TIP = "hand_thumb_tip"
INDEX_TIP = "hand_index_tip"
HAND_WRIST = "hand_wrist"
HAND_MIDDLE_MCP = "hand_middle_mcp"
# Numerical guard only (a zero-length hand-size reference), not a tuned threshold.
_MIN_REF_M = 1e-4
MODES = ("binary", "proportional")


def gripper_joint(prefix: str) -> str:
    return f"{prefix}_gripper"


@dataclass(frozen=True)
class GripperJoint:
    joint: str  # pipeline joint name, e.g. r_gripper
    side: str  # SkeletonFrame side, "right" / "left"
    q_open: float
    q_closed: float

    def q(self, g: float) -> float:
        return self.q_open + g * (self.q_closed - self.q_open)


@dataclass(frozen=True)
class GripperConfig:
    mode: str
    r_closed: float
    r_open: float
    min_confidence: float
    max_velocity_rad_s: float
    lost_hold_s: float
    initial_g: float
    joints: tuple[GripperJoint, ...]


def _finite(section: dict[str, Any], key: str, default: Any = None) -> float:
    v = section.get(key, default)
    if v is None or isinstance(v, bool):
        raise ValueError(f"gripper.{key} must be a finite number, got {v!r}")
    x = float(v)
    if not math.isfinite(x):
        raise ValueError(f"gripper.{key} must be finite, got {v!r}")
    return x


def gripper_config(cfg: dict[str, Any]) -> GripperConfig | None:
    """The validated ``gripper`` section, or None when it is absent or ``enabled`` is false
    (the default: every profile without the section has the feature off). Fail closed
    (ValueError) on anything else: a non-bool ``enabled``, thresholds out of order, a
    gripper joint without ``filter.mechanical_limits`` (its command would be dropped by the
    filter and the SafetyLayer, or pass unlimited), q_open / q_closed outside the filter's
    soft range (they would be clamped silently), a gripper joint in ``safety.safe_pose``
    (the defined behaviour on tracking loss is HOLD, EXTENSION_SPEC §7 Q7), or a gripper
    velocity not below the SafetyLayer's output slew."""
    g = cfg.get("gripper")
    if g is None:
        return None
    if not isinstance(g, dict):
        raise ValueError(f"gripper must be a mapping, got {type(g).__name__}")
    enabled = g.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError(f"gripper.enabled must be true or false, got {enabled!r}")
    if not enabled:
        return None
    mode = str(g.get("mode", "binary"))
    if mode not in MODES:
        raise ValueError(f"gripper.mode must be one of {MODES}, got {mode!r}")
    r_closed = _finite(g, "r_closed")
    r_open = _finite(g, "r_open")
    if not 0.0 < r_closed < r_open:
        raise ValueError(f"gripper needs 0 < r_closed < r_open, got {r_closed!r}, {r_open!r}")
    min_conf = _finite(g, "min_confidence")
    if not 0.0 <= min_conf <= 1.0:
        raise ValueError(f"gripper.min_confidence must be in [0, 1], got {min_conf!r}")
    vmax = _finite(g, "max_velocity_rad_s")
    if not vmax > 0.0:
        raise ValueError(f"gripper.max_velocity_rad_s must be > 0, got {vmax!r}")
    slew = float((cfg.get("safety") or {}).get("max_output_velocity_rad_s", 3.0))
    if slew > 0.0 and not vmax < slew:
        raise ValueError(
            f"gripper.max_velocity_rad_s {vmax!r} must be below the SafetyLayer output slew "
            f"safety.max_output_velocity_rad_s {slew!r} (EXTENSION_SPEC WP4 §3)")
    lost_ms = _finite(g, "lost_hold_ms")
    if not lost_ms > 0.0:
        raise ValueError(f"gripper.lost_hold_ms must be > 0, got {lost_ms!r}")
    initial = str(g.get("initial", "open"))
    if initial not in ("open", "closed"):
        raise ValueError(f"gripper.initial must be 'open' or 'closed', got {initial!r}")

    f_cfg = cfg.get("filter") or {}
    mech = f_cfg.get("mechanical_limits") or {}
    factor = float(f_cfg.get("joint_limits_factor", 1.0))
    safe_pose = (cfg.get("safety") or {}).get("safe_pose") or {}
    joints_cfg = g.get("joints")
    if not isinstance(joints_cfg, dict) or not joints_cfg:
        raise ValueError("gripper.joints must map 'r' and / or 'l' to {q_open, q_closed}")
    unknown = sorted(set(map(str, joints_cfg)) - {p for p, _ in GRIPPER_SIDES})
    if unknown:
        raise ValueError(f"gripper.joints has unknown side(s) {unknown} (allowed: r, l)")
    joints: list[GripperJoint] = []
    for prefix, side in GRIPPER_SIDES:
        jc = joints_cfg.get(prefix)
        if jc is None:
            continue
        name = gripper_joint(prefix)
        if not isinstance(jc, dict):
            raise ValueError(f"gripper.joints.{prefix} must be a mapping, got {jc!r}")
        q_open = _finite(jc, "q_open")
        q_closed = _finite(jc, "q_closed")
        if q_open == q_closed:
            raise ValueError(f"gripper.joints.{prefix}: q_open == q_closed ({q_open!r})")
        lim = mech.get(name)
        if lim is None:
            raise ValueError(
                f"gripper is enabled but filter.mechanical_limits has no entry for {name}; "
                "refusing to command a gripper joint without position / velocity limits")
        lo, hi = float(lim[0]), float(lim[1])
        soft_lo, soft_hi = max(lo * factor, lo), min(hi * factor, hi)
        for k, q in (("q_open", q_open), ("q_closed", q_closed)):
            if not soft_lo <= q <= soft_hi:
                raise ValueError(
                    f"gripper.joints.{prefix}.{k} {q!r} is outside {name}'s soft range "
                    f"[{soft_lo!r}, {soft_hi!r}] (filter.mechanical_limits x joint_limits_factor)")
        if name in safe_pose:
            raise ValueError(
                f"safety.safe_pose lists {name}: the gripper must hold on tracking loss "
                "(EXTENSION_SPEC WP4 §5, §7 Q7); remove it from safe_pose")
        joints.append(GripperJoint(name, side, q_open, q_closed))
    return GripperConfig(
        mode=mode, r_closed=r_closed, r_open=r_open, min_confidence=min_conf,
        max_velocity_rad_s=vmax, lost_hold_s=lost_ms / 1000.0,
        initial_g=0.0 if initial == "open" else 1.0, joints=tuple(joints),
    )


def hand_ratio(frame: SkeletonFrame, side: str, min_confidence: float) -> float | None:
    """r for ``side`` ("right" / "left"), or None when the hand is not usable: a keypoint
    missing or non-finite, the hand confidence below ``min_confidence`` (or absent), or a
    degenerate hand-size reference."""
    conf = frame.confidence.get(f"{side}_{HAND_WRIST}")
    if conf is None or not math.isfinite(conf) or conf < min_confidence or conf <= 0.0:
        return None
    pts = []
    for suffix in (THUMB_TIP, INDEX_TIP, HAND_WRIST, HAND_MIDDLE_MCP):
        p = frame.keypoints.get(f"{side}_{suffix}")
        if p is None:
            return None
        v = np.asarray(p, dtype=np.float64)
        if v.shape != (3,) or not bool(np.all(np.isfinite(v))):
            return None
        pts.append(v)
    ref = float(np.linalg.norm(pts[2] - pts[3]))
    if not ref > _MIN_REF_M:
        return None
    return float(np.linalg.norm(pts[0] - pts[1])) / ref


class GripperChannel:
    """Per gripper joint: ``g`` from :meth:`observe` (hysteresis / proportional, held while
    the hand is not usable) and a rate-limited joint target from :meth:`targets`.
    Deterministic: no clock reads (the caller passes ``now``)."""

    def __init__(self, gcfg: GripperConfig, cycle_dt: float) -> None:
        if not (math.isfinite(cycle_dt) and cycle_dt > 0.0):
            raise ValueError(f"cycle_dt must be finite and > 0, got {cycle_dt!r}")
        self.cfg = gcfg
        self._cycle_dt = float(cycle_dt)
        self._g: dict[str, float] = {j.joint: gcfg.initial_g for j in gcfg.joints}
        self._r: dict[str, float | None] = {j.joint: None for j in gcfg.joints}
        self._seen_at: dict[str, float | None] = {j.joint: None for j in gcfg.joints}
        # Rate limiter state: the last target per joint (None until seeded / first output).
        self._q: dict[str, float | None] = {j.joint: None for j in gcfg.joints}
        self._out_at: float | None = None
        # Diagnostics only (logging): last reported lost flag, rate limiter per joint.
        self._lost: dict[str, bool] = {j.joint: True for j in gcfg.joints}
        self._log_at: dict[str, float] = {}
        self._log_skipped: dict[str, int] = {j.joint: 0 for j in gcfg.joints}

    @property
    def joints(self) -> tuple[str, ...]:
        return tuple(j.joint for j in self.cfg.joints)

    def observe(self, frame: SkeletonFrame, now: float) -> None:
        """Update ``g`` from ``frame``; a side whose hand is not usable keeps its ``g``."""
        c = self.cfg
        for j in c.joints:
            r = hand_ratio(frame, j.side, c.min_confidence)
            self._r[j.joint] = r
            g_before = self._g[j.joint]
            if r is not None:
                self._seen_at[j.joint] = now
                if c.mode == "proportional":
                    self._g[j.joint] = min(1.0, max(0.0, (c.r_open - r) / (c.r_open - c.r_closed)))
                elif r < c.r_closed:
                    self._g[j.joint] = 1.0
                elif r > c.r_open:
                    self._g[j.joint] = 0.0
            seen = self._seen_at[j.joint]
            lost = seen is None or now - seen > c.lost_hold_s
            r_txt = f"{r:.3f}" if r is not None else "nan"
            if lost != self._lost[j.joint]:
                self._lost[j.joint] = lost
                self._log(j.joint, now,
                          f"hand lost (no valid measurement > {c.lost_hold_s * 1000.0:.0f} ms): "
                          f"holding g={self._g[j.joint]:.2f}" if lost
                          else f"hand seen again (r={r_txt})")
            if c.mode == "binary" and self._g[j.joint] != g_before:
                state = "closed" if self._g[j.joint] == 1.0 else "open"
                self._log(j.joint, now, f"{state} (r={r_txt})")

    def _log(self, joint: str, now: float, msg: str) -> None:
        """INFO line for a state change / lost transition, at most one per joint per
        STATE_LOG_INTERVAL_S (the suppressed ones are counted in the next line)."""
        last = self._log_at.get(joint)
        if last is not None and now - last < STATE_LOG_INTERVAL_S:
            self._log_skipped[joint] += 1
            return
        skipped, self._log_skipped[joint] = self._log_skipped[joint], 0
        self._log_at[joint] = now
        log.info("gripper %s: %s%s", joint, msg,
                 f" ({skipped} more change(s) since the last line)" if skipped else "")

    def hold(self, positions: dict[str, float], now: float) -> dict[str, float]:
        """Freeze: each joint's target = ``positions[joint]`` (the value actually sent; the
        last target if absent / non-finite, q(initial state) if none yet), not moved toward
        q(g). TeleopStep calls this instead of :meth:`targets` on every frame that is not
        normal tracking (tracking loss, ramp, HOLD, E-stop, deadman released, withheld)."""
        self.reseed(positions)
        out: dict[str, float] = {}
        for j in self.cfg.joints:
            q = self._q[j.joint]
            if q is None:
                q = j.q(self.cfg.initial_g)
                self._q[j.joint] = q
            out[j.joint] = q
        self._out_at = now
        return out

    def targets(self, now: float) -> dict[str, float]:
        """Joint targets for this commanding frame: each moves from its last target toward
        q(g) by at most max_velocity_rad_s x dt, dt = time since the last call capped at one
        control cycle (a gap never allows a larger step). Before any seed the last target is
        q(initial state)."""
        dt = self._cycle_dt if self._out_at is None else min(max(now - self._out_at, 0.0),
                                                             self._cycle_dt)
        step = self.cfg.max_velocity_rad_s * dt
        out: dict[str, float] = {}
        for j in self.cfg.joints:
            goal = j.q(self._g[j.joint])
            q = self._q[j.joint]
            if q is None:
                q = j.q(self.cfg.initial_g)
            q = min(max(goal, q - step), q + step)
            self._q[j.joint] = q
            out[j.joint] = q
        self._out_at = now
        return out

    def reseed(self, positions: dict[str, float]) -> None:
        """Restart each gripper joint's rate limiter from ``positions`` (the pose actually
        sent, or pose feedback): TeleopStep calls it wherever it reseeds the filter, so after
        an interruption the gripper moves on from where it was commanded / is."""
        for name in self._q:
            v = positions.get(name)
            if v is not None and math.isfinite(v):
                self._q[name] = float(v)

    def status(self, now: float) -> dict[str, dict[str, Any]]:
        """Per joint: g, the last measured ratio (None: hand not usable on the last frame),
        and ``lost`` (no valid measurement for longer than lost_hold_ms, or never)."""
        out: dict[str, dict[str, Any]] = {}
        for name in self._g:
            seen = self._seen_at[name]
            out[name] = {
                "g": self._g[name],
                "r": self._r[name],
                "lost": seen is None or now - seen > self.cfg.lost_hold_s,
            }
        return out
