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


_GROUP_OF = {j: i for i, g in enumerate(ARM_GROUPS) for j in g}


@dataclass
class FilterAndLimiter:
    """Per-joint OneEuro + soft limits + per-step velocity clamp + NaN guard.

    Every joint ever output stays in the command: one missing from the input is
    held at its last output value (see ``__call__``).

    Capsule self-collision (FR-4.5) is left as :meth:`check_self_collision` — a no-op
    here so the interface is stable when a real check lands.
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

    def check_self_collision(self, _positions: dict[str, float]) -> bool:
        # Capsule check — to be implemented when robot geometry is wired up.
        return False

    def __call__(
        self, raw_positions: dict[str, float], timestamp: float, source_frame_ts: float
    ) -> JointCommand:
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
        # candidate steps first. joint -> (ref value, smoothed target, step cap,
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
            if ref is not None and limits is not None:
                if abs(target - ref[0]) > limits.max_velocity * dt * (
                    self.limiter.velocity_violation_factor
                ):
                    log.warning("velocity violation on %s, holding that joint", joint)
                    if in_group:
                        grouped[joint] = (ref[0], ref[0], 0.0, limits, True)
                    else:
                        out_positions[joint] = ref[0]
                    continue

            smoothed = self._filter_for(joint).update(target, timestamp)

            if in_group and ref is not None and limits is not None:
                grouped[joint] = (ref[0], smoothed, limits.max_velocity * dt, limits, False)
                continue
            if limits is not None:
                # Per-step velocity clamp.
                if ref is not None:
                    delta_max = limits.max_velocity * dt
                    smoothed = max(ref[0] - delta_max, min(smoothed, ref[0] + delta_max))
                # Position clamp.
                smoothed = max(limits.soft_min, min(smoothed, limits.soft_max))

            out_positions[joint] = smoothed

        # Coordinated arm limiting: every joint of an arm moves the same fraction
        # s of its step toward its target, s = the largest value for which no
        # joint of the arm exceeds its step cap (max_velocity * dt) or soft
        # limit; a velocity violation gives s = 0 (the arm holds). Clamping the
        # joints independently instead changed the arm's configuration (e.g.
        # pitch stuck at its limit while yaw kept turning -> forearm 176° off).
        # Each joint's step stays <= its own cap.
        for group in ARM_GROUPS:
            members = [j for j in group if j in grouped]
            if not members:
                continue
            s = 1.0
            for j in members:
                ref_v, tgt, cap, lim, violated = grouped[j]
                d = tgt - ref_v
                if violated:
                    s = 0.0
                    continue
                if abs(d) > cap:
                    s = min(s, cap / abs(d))
                if lim.soft_min <= ref_v <= lim.soft_max:
                    if ref_v + d > lim.soft_max:
                        s = min(s, (lim.soft_max - ref_v) / d)
                    elif ref_v + d < lim.soft_min:
                        s = min(s, (lim.soft_min - ref_v) / d)
            s = max(0.0, s)
            for j in members:
                ref_v, tgt, _cap, lim, _violated = grouped[j]
                v = ref_v + s * (tgt - ref_v)
                out_positions[j] = max(lim.soft_min, min(v, lim.soft_max))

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
    """Build a JointLimiterConfig from per-joint mechanical (min, max) bounds."""
    limits = {
        joint: JointLimits(
            soft_min=lo * factor,
            soft_max=hi * factor,
            max_velocity=max_velocity,
        )
        for joint, (lo, hi) in mechanical.items()
    }
    return JointLimiterConfig(limits=limits)
