"""M4 — Filter & Limiter (spec §4.4).

OneEuro filter (Casiez et al. 2012) per joint, plus position/velocity clamping and a
NaN/inf rejection rule that holds the previous valid command.

KeypointSmoother는 retarget 전에 3D 키포인트 좌표를 미리 부드럽게 만들어 직선팔
singularity 근처에서 IK 사잇각이 폭주하는 것을 막는다.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from core.types import ARM_GROUPS, JointCommand

if TYPE_CHECKING:
    import numpy as np

    from core.types import SkeletonFrame

log = logging.getLogger(__name__)


def _unwrap(target: float, prev: float) -> float:
    """Add ±2π to ``target`` so its principal-value distance to ``prev`` is ≤ π.

    atan2-based joint angles wrap at ±π; without unwrap, a small operator motion that
    crosses the branch cut shows up as a ~2π jump and trips the velocity guard.
    """
    diff = target - prev
    if diff > math.pi:
        return target - 2.0 * math.pi
    if diff < -math.pi:
        return target + 2.0 * math.pi
    return target


@dataclass
class OneEuroParams:
    min_cutoff: float = 1.0
    beta: float = 0.05
    d_cutoff: float = 1.0


class OneEuroFilter:
    """Single-channel One Euro filter.

    Reference: Casiez, Roussel, Vogel — "1€ Filter" (CHI 2012).
    """

    def __init__(self, params: OneEuroParams) -> None:
        self._p = params
        self._x_prev: float | None = None
        self._dx_prev: float = 0.0
        self._t_prev: float | None = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None

    def update(self, x: float, t: float) -> float:
        if self._t_prev is None or self._x_prev is None:
            self._t_prev = t
            self._x_prev = x
            return x
        dt = max(t - self._t_prev, 1e-6)
        dx = (x - self._x_prev) / dt
        a_d = self._alpha(self._p.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev
        cutoff = self._p.min_cutoff + self._p.beta * abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1.0 - a) * self._x_prev
        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = t
        return x_hat


class KeypointSmoother:
    """OneEuro filter per (keypoint, coordinate) — 3D keypoint를 매끄럽게 만든다.

    confidence == 0 (zero-vector로 거부된) keypoint는 smoothing을 우회하고 그대로 전달
    (다음에 회복했을 때 큰 점프가 생기지 않도록 필터 상태도 reset).

    retarget 전에 적용하면 singularity(직선팔) 근처에서 IK 각도 노이즈가 크게 줄어듦.
    """

    def __init__(self, params: OneEuroParams) -> None:
        self._params = params
        self._filters: dict[str, list[OneEuroFilter]] = {}

    def _filters_for(self, name: str) -> list[OneEuroFilter]:
        f = self._filters.get(name)
        if f is None:
            f = [OneEuroFilter(self._params) for _ in range(3)]
            self._filters[name] = f
        return f

    def smooth(self, frame: "SkeletonFrame") -> "SkeletonFrame":
        import numpy as np

        from core.types import SkeletonFrame

        out_kp: dict[str, "np.ndarray"] = {}
        for name, pos in frame.keypoints.items():
            conf = frame.confidence.get(name, 0.0)
            # A non-finite keypoint is treated like a rejected one: a NaN fed into
            # the One-Euro state would poison it permanently (every later output
            # NaN). Downstream, the aligner / TeleopStep reject the NaN frame.
            if conf < 1e-6 or not (
                math.isfinite(pos[0]) and math.isfinite(pos[1]) and math.isfinite(pos[2])
            ):
                # 거부된 keypoint: 그대로 전달 + 필터 reset (다음 valid frame에서 점프 방지)
                self._filters.pop(name, None)
                out_kp[name] = pos
                continue
            filters = self._filters_for(name)
            out_kp[name] = np.array(
                [filters[i].update(float(pos[i]), frame.timestamp) for i in range(3)],
                dtype=np.float64,
            )
        return SkeletonFrame(
            timestamp=frame.timestamp,
            keypoints=out_kp,
            confidence=frame.confidence,
            operator_reacquired=frame.operator_reacquired,
        )

    def reset(self) -> None:
        self._filters.clear()


@dataclass
class JointLimits:
    soft_min: float
    soft_max: float
    max_velocity: float


@dataclass
class JointLimiterConfig:
    limits: dict[str, JointLimits]
    velocity_violation_factor: float = 5.0
    # Cap on the per-joint dt used by the velocity checks. Without it a joint that
    # reappears after a long gap would get a huge dt and effectively bypass both
    # the 5x violation check and the per-step clamp. 0.15 s ~ 4-5 frames at 30 fps;
    # continuous joints (dt = one frame) are unaffected.
    max_dt_s: float = 0.15
    # Speed-up limit, rad/s^2; None = off (arm groups coordinated, other joints
    # per joint; re-review #4 F8). A joint's step may
    # be at most (its previous velocity along the new step's direction, >= 0,
    # + max_acceleration * dt) * dt: a released / reseeded / reversing arm
    # accelerates from rest instead of stepping to the full velocity cap
    # (hw-safety F-A: after an elbow-limit freeze the shoulder jumped straight
    # to -3 rad/s). Stopping is not limited (no overshoot past the target).
    max_acceleration: float | None = None


_GROUP_OF = {j: i for i, g in enumerate(ARM_GROUPS) for j in g}


@dataclass
class FilterAndLimiter:
    """Per-joint OneEuro + soft limits + per-step velocity clamp + NaN guard.

    Every joint ever output stays in the command: one missing from the input is
    held at its last output value (see ``__call__``). A joint with no entry in
    ``limiter.limits`` is never output (dropped, warned once per joint;
    hw-safety re-review #8 F1): it would otherwise pass unclamped.

    Capsule self-collision (FR-4.5) is not handled here: core/self_collision.py
    (avoidance before this filter in TeleopStep, backstop in SafetyLayer).
    """

    one_euro: OneEuroParams
    limiter: JointLimiterConfig
    _filters: dict[str, OneEuroFilter] = field(default_factory=dict)
    _last: JointCommand | None = None
    # Per-joint (last output value, timestamp), accumulated: a joint that drops out
    # of the input (e.g. one arm's IK failed) keeps its reference, so when it comes
    # back it is velocity-checked/clamped against where it was last commanded
    # instead of passing through unclamped.
    _prev: dict[str, tuple[float, float]] = field(default_factory=dict)
    # Per-joint velocity of the last output step (rad/s; 0 when held/reseeded).
    _vel: dict[str, float] = field(default_factory=dict)
    # Joints dropped for having no limits (warned once each).
    _unlimited_warned: set[str] = field(default_factory=set)
    # Joints in a velocity-violation hold episode -> (timestamp of the first
    # held sample, samples held): logged once at the start and once at the end.
    _violation_hold: dict[str, tuple[float, int]] = field(default_factory=dict)

    def _filter_for(self, joint: str) -> OneEuroFilter:
        f = self._filters.get(joint)
        if f is None:
            f = OneEuroFilter(self.one_euro)
            self._filters[joint] = f
        return f

    def _unwrap_in_range(self, joint: str, target: float, prev_value: float) -> float:
        u = _unwrap(target, prev_value)
        lim = self.limiter.limits.get(joint)
        if lim is not None and not (lim.soft_min <= u <= lim.soft_max) and (
            lim.soft_min <= target <= lim.soft_max
        ):
            return target
        return u

    def reseed(self, positions: dict[str, float], timestamp: float) -> None:
        """Restart every given joint from ``positions`` (e.g. the pose actually
        sent to the robot after a D8 ramp or an E-stop): reference = that value
        at ``timestamp``, velocity 0, One-Euro state reset. The next command
        moves from there (velocity + acceleration limited) instead of from the
        pre-interruption filter state. A joint without limits is ignored (it
        is never output)."""
        for joint, value in positions.items():
            if not math.isfinite(value) or joint not in self.limiter.limits:
                continue
            self._prev[joint] = (float(value), timestamp)
            self._vel[joint] = 0.0
            f = self._filters.get(joint)
            if f is not None:
                f.reset()
        # Non-finite input after a reseed holds the reseeded pose.
        self._last = JointCommand(
            timestamp=timestamp,
            positions={j: v for j, (v, _t) in self._prev.items()},
            source_frame_ts=timestamp,
        )

    def __call__(
        self, raw_positions: dict[str, float], timestamp: float, source_frame_ts: float
    ) -> JointCommand:
        # A joint without limits would pass with no position / velocity clamp:
        # never output it (hw-safety re-review #8 F1; e.g. Mode A torso_yaw
        # with config/ubp.yaml). Dropped BEFORE the non-finite check: a NaN on
        # a joint that is never output must not hold the others (review #9).
        if any(j not in self.limiter.limits for j in raw_positions):
            for j in raw_positions:
                if j not in self.limiter.limits and j not in self._unlimited_warned:
                    log.warning(
                        "joint %s has no filter limits (filter.mechanical_limits); "
                        "dropped from the command", j,
                    )
                    self._unlimited_warned.add(j)
            raw_positions = {j: v for j, v in raw_positions.items() if j in self.limiter.limits}

        if any(not math.isfinite(v) for v in raw_positions.values()):
            log.warning("non-finite joint value, holding last command")
            if self._last is not None:
                return self._last
            # No prior command yet — substitute zeros (clamp will pull into limits below).
            raw_positions = {j: 0.0 for j in raw_positions}

        prev = self._prev

        # Unwrap atan2-style discontinuities against the previous command — but
        # never into a value outside the joint's soft range when the original
        # one is inside it: a joint limited to less than ±π cannot pass ±π, and
        # an unwrapped target beyond the limit pinned the joint at the limit
        # while the raw angle was well inside the range (r_wrist_yaw "stuck").
        raw_positions = {
            joint: self._unwrap_in_range(joint, target, prev[joint][0]) if joint in prev else target
            for joint, target in raw_positions.items()
        }

        out_positions: dict[str, float] = {}
        # Arm joints are limited as a unit (see ARM_GROUPS); collect their
        # candidate steps first. joint -> (ref value, smoothed target, dt,
        # limits, violated)
        grouped: dict[str, tuple[float, float, float, JointLimits, bool]] = {}
        for joint, target in raw_positions.items():
            limits = self.limiter.limits.get(joint)
            ref = prev.get(joint)
            # dt is per joint (time since this joint was last output, capped at
            # max_dt_s); for a joint present every sample it equals the global step.
            dt = (
                min(max(timestamp - ref[1], 1e-6), self.limiter.max_dt_s)
                if ref is not None
                else 1e-6
            )
            in_group = joint in _GROUP_OF and ref is not None and limits is not None

            # 5x velocity violation → drop *this joint's* update and hold its previous
            # value; let the other joints flow (an arm joint holds its whole arm).
            # Logged once per hold episode: at its start, and at its end with
            # the duration (a hold can last as long as the target stays far
            # away, e.g. after a reseed; see config/default.yaml).
            if ref is not None and limits is not None:
                if abs(target - ref[0]) > limits.max_velocity * dt * (
                    self.limiter.velocity_violation_factor
                ):
                    episode = self._violation_hold.get(joint)
                    if episode is None:
                        log.warning("velocity violation on %s, holding that joint", joint)
                        self._violation_hold[joint] = (timestamp, 1)
                    else:
                        self._violation_hold[joint] = (episode[0], episode[1] + 1)
                    if in_group:
                        grouped[joint] = (ref[0], ref[0], dt, limits, True)
                    else:
                        out_positions[joint] = ref[0]
                        self._vel[joint] = 0.0
                    continue
            episode = self._violation_hold.pop(joint, None)
            if episode is not None:
                log.warning(
                    "velocity violation on %s ended after %.2f s (%d samples held)",
                    joint, timestamp - episode[0], episode[1],
                )

            smoothed = self._filter_for(joint).update(target, timestamp)

            if in_group and ref is not None and limits is not None:
                grouped[joint] = (ref[0], smoothed, dt, limits, False)
                continue
            if limits is not None:
                # Per-step velocity clamp (+ the speed-up limit for wrists /
                # head / torso, per joint; re-review #4 F8).
                if ref is not None:
                    delta_max = limits.max_velocity * dt
                    acc = self.limiter.max_acceleration
                    if acc is not None and smoothed != ref[0]:
                        v_along = max(0.0, math.copysign(1.0, smoothed - ref[0]) * self._vel.get(joint, 0.0))
                        delta_max = min(delta_max, (v_along + acc * dt) * dt)
                    smoothed = max(ref[0] - delta_max, min(smoothed, ref[0] + delta_max))
                # Position clamp.
                smoothed = max(limits.soft_min, min(smoothed, limits.soft_max))
                if ref is not None:
                    self._vel[joint] = (smoothed - ref[0]) / dt

            out_positions[joint] = smoothed

        # Coordinated arm limiting. Each joint's target is first clamped to its
        # soft range (a joint at its limit -- e.g. a straight elbow at 0 -- just
        # stays there; it must not freeze the arm, and the result must not
        # depend on whether a target lands at -1e-17 or +1e-17). Then every
        # joint of the arm moves the same fraction s of its (clamped) step,
        # s = min over the arm of cap / |step| (<= 1): the arm's configuration
        # is interpolated instead of distorted by per-joint velocity clamping
        # (pitch stalled while yaw kept turning -> forearm 176° off). Continuous
        # in its inputs; a velocity violation gives s = 0 (the arm holds). Each
        # joint's step stays <= its own cap (velocity, and the speed-up limit
        # ``max_acceleration``).
        acc = self.limiter.max_acceleration
        for group in ARM_GROUPS:
            members = [j for j in group if j in grouped]
            if not members:
                continue
            s = 1.0
            steps: dict[str, float] = {}
            for j in members:
                ref_v, tgt, dt, lim, violated = grouped[j]
                d = max(lim.soft_min, min(tgt, lim.soft_max)) - ref_v
                steps[j] = d
                if violated:
                    s = 0.0
                    continue
                cap = lim.max_velocity * dt
                if acc is not None and d != 0.0:
                    v_along = max(0.0, math.copysign(1.0, d) * self._vel.get(j, 0.0))
                    cap = min(cap, (v_along + acc * dt) * dt)
                if abs(d) > cap:
                    s = min(s, cap / abs(d))
            for j in members:
                ref_v, _tgt, dt, lim, _violated = grouped[j]
                v = max(lim.soft_min, min(ref_v + s * steps[j], lim.soft_max))
                out_positions[j] = v
                self._vel[j] = (v - ref_v) / dt

        for joint, value in out_positions.items():
            self._prev[joint] = (value, timestamp)
        # A joint that was output before but is absent from this input (hand not
        # detected, one arm occluded) is HELD at its last output — never dropped
        # from the command and never synthesised as 0 — so the safety layer's
        # ramp / hold and every publisher see the full joint set. Its reference
        # timestamp is not refreshed: on return it is clamped against the time
        # it was last really output (dt capped at max_dt_s).
        positions = dict(out_positions)
        for joint, (value, _t) in prev.items():
            if joint not in positions:
                positions[joint] = value
                self._vel[joint] = 0.0  # held
        cmd = JointCommand(
            timestamp=timestamp,
            positions=positions,
            source_frame_ts=source_frame_ts,
        )
        self._last = cmd
        return cmd


def default_limits_from_mechanical(
    mechanical: dict[str, tuple[float, float]],
    factor: float,
    max_velocity: float,
) -> JointLimiterConfig:
    """Build a JointLimiterConfig from per-joint mechanical (min, max) bounds:
    soft = (lo, hi) x factor intersected with (lo, hi), as build_filter (x factor
    alone moves a bound of a range that excludes 0 outward). No validation."""
    limits = {
        joint: JointLimits(
            soft_min=max(lo * factor, lo),
            soft_max=min(hi * factor, hi),
            max_velocity=max_velocity,
        )
        for joint, (lo, hi) in mechanical.items()
    }
    return JointLimiterConfig(limits=limits)
