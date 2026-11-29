"""M3 — Kinematic Retargeter (spec §4.3; replaces paper Eq. 1-3).

Exact closed-form joint decomposition per robot model. Input: operator
keypoints in the aligner's torso frame T (+x right, +y up, +z forward — see
core.aligner.AlignedFrame). Output: joint angles such that the model's FK
reproduces the operator's upper-arm and forearm directions expressed in T
(the arm is scale-free: only directions matter, so the operator's link lengths
never enter) and, with hand keypoints, the palm-across direction (wrist yaw) and
hand flexion about the wrist-pitch axis (wrist pitch).

Each model arm is the serial chain pitch -> roll -> yaw -> elbow -> wrist_yaw
-> wrist_pitch with all axes known at the zero pose (arm hanging along -y_T,
palm-across along the wrist-pitch axis). :data:`KINEMATICS` lists those axes in
T, read from the MJCF files:

    upperbody_sim (local frame == T)    R: pitch -y  roll +z  yaw -y  elbow -x
                                        L: pitch +y  roll -z  yaw -y  elbow -x
    ubp (T -> ubp world = (-z, -x, y))  R: pitch +x  roll +z  yaw +y  elbow -x
                                        L: pitch +x  roll -z  yaw +y  elbow -x
    (wrist yaw parallel to the shoulder yaw axis, wrist pitch to the elbow axis)

Shoulder (pitch th1, roll th2) from the upper-arm direction u: if the pitch axis
is parallel to the rest arm (upperbody_sim) th2 = arccos(u.a1 / d0.a1) in [0, pi];
otherwise (ubp, pitch about the lateral axis) th2 = arcsin(u.a1 / b.a1) in
[-pi/2, pi/2] with b = a_roll x d0; th1 = signed angle about the pitch axis
from the zero-pose reference to u's component perpendicular to it, wrapped
into (pitch_lo, pitch_lo + 2 pi] so the numeric cut lies in an anatomically
unreachable direction. Shoulder yaw = signed angle about the yaw axis from the
elbow axis at yaw 0 to u x f; elbow = arccos(u.f).

Continuity and singularities (deterministic; ``prev`` = last filtered command):
- two shoulder branches (pitch, roll) and (pitch + π, ∓roll / π - roll) reach
  every upper-arm direction; with ``prev`` the one nearest the previous command
  is used (hysteresis BRANCH_HYSTERESIS), every angle as the representative
  nearest the previous one (bounded by REP_MARGIN), so e.g. a ubp arm raised
  sideways through the horizontal keeps pitch ~0 and rolls past 90° instead of
  flipping pitch to ±180°.
- pitch axis parallel to u (upperbody_sim: arm hanging/overhead; ubp: arm
  straight out sideways, the T-pose) = gimbal lock: inside SHOULDER_CONE the
  pitch is held at / blended toward the previous pitch and yaw is solved from
  it (forearm stays exact relative to the commanded upper arm; upper-arm error
  bounded by ~2n). Straight arm (|u x f| inside ELBOW_CONE): shoulder yaw held
  at / blended toward the previous yaw. Both blends are continuous.
- without ``prev`` (calibration, first frame): canonical branch, blends toward
  0 — stateless and deterministic.

Joint sign convention: whatever the model axes give — positive values are NOT
renormalised to "anatomical" signs. E.g. on ubp the operator reaching forward
is r/l_shoulder_pitch = -pi/2 (its pitch axis +x_T swings the arm toward -z_T
for positive angles); on upperbody_sim it is +pi/2 with roll +pi/2.
"""

from __future__ import annotations

import logging
import math
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Literal, Mapping

import numpy as np
from numpy.typing import NDArray

from core.aligner import AlignedFrame

log = logging.getLogger(__name__)

Side = Literal["left", "right"]


class SingularConfigurationError(RuntimeError):
    """Raised when a joint angle cannot be computed (zero-length vector or near-zero norm)."""


@dataclass
class RobotGeometry:
    upper_arm_length: float
    lower_arm_length: float
    shoulder_offset: tuple[float, float, float]
    # Joint-axis table in :data:`KINEMATICS` ("ubp" = models/ubp.xml/urdf, the
    # Mode A publisher target; "upperbody_sim" = models/upperbody_sim.xml).
    kinematics: str = "ubp"


@dataclass
class Calibration:
    """Cached operator arm length + per-joint rest-pose offsets (FR-3.5).

    ``rest_offsets`` map joint name → angle (rad). Subtracted from retargeter output
    so the operator's natural rest pose maps to the robot's zero pose (auto-captured
    for REST_OFFSET_JOINTS = elbow / wrist pitch / wrist yaw only, each when
    well-conditioned, see :class:`CalibrationCollector`).
    """

    operator_arm_length: float
    rest_offsets: dict[str, float] = field(default_factory=dict)

    @classmethod
    def from_tpose_frames(cls, frames: Iterable[AlignedFrame]) -> "Calibration":
        """Average shoulder→wrist distance across both arms over a held T-pose."""
        lengths: list[float] = []
        for frame in frames:
            for side in ("left", "right"):
                shoulder = frame.keypoints[f"{side}_shoulder"]
                wrist = frame.keypoints[f"{side}_wrist"]
                lengths.append(float(np.linalg.norm(wrist - shoulder)))
        if not lengths:
            raise SingularConfigurationError("calibration received no frames")
        return cls(operator_arm_length=float(np.mean(lengths)))


def _safe_arccos(x: float) -> float:
    # Clip first: floating-point drift just past ±1 makes arccos return NaN.
    return float(np.arccos(np.clip(x, -1.0, 1.0)))


def _wrap_pi(angle: float) -> float:
    """Wrap a scalar angle into (-π, π] (π maps to π, -π to π). Needed after
    offset subtraction so joints whose raw value lives near ±π (sh_yaw, w_yaw)
    don't blow up across the discontinuity."""
    r = math.remainder(angle, 2.0 * math.pi)  # IEEE: [-π, π]
    return r + 2.0 * math.pi if r <= -math.pi else r


def _wrap_from(angle: float, lo: float) -> float:
    """Wrap into (lo, lo + 2π] (identity on _wrap_pi for lo = -π)."""
    c = lo + math.pi
    return _wrap_pi(angle - c) + c


def _circular_mean(values: list[float]) -> float:
    """Mean of angles, handling the ±π wrap. Arithmetic mean of e.g. [+3.0, -3.0]
    is 0 (wrong); circular mean is π (correct)."""
    if not values:
        return 0.0
    s = float(np.mean(np.sin(values)))
    c = float(np.mean(np.cos(values)))
    if abs(s) < 1e-12 and abs(c) < 1e-12:
        return 0.0
    return float(np.arctan2(s, c))


def _circular_std(values: list[float]) -> float:
    """sqrt(-2 ln R), R = mean resultant length (inf when the mean is undefined)."""
    if not values:
        return math.inf
    s = float(np.mean(np.sin(values)))
    c = float(np.mean(np.cos(values)))
    r = math.hypot(s, c)
    if r < 1e-12:
        return math.inf
    return math.sqrt(max(0.0, -2.0 * math.log(min(r, 1.0))))


def _safe_normalize(
    v: NDArray[np.float64], min_norm: float = 1e-6
) -> NDArray[np.float64] | None:
    n = float(np.linalg.norm(v))
    if n < min_norm:
        return None
    return v / n


# ----------------------------------------------------------- model kinematics
Vec3 = tuple[float, float, float]


@dataclass(frozen=True)
class ArmChain:
    """One arm's joint axes in the torso frame T at the zero pose (arm hanging
    along -y_T, palm-across along ``palm_across``), base -> tip."""

    pitch: Vec3
    roll: Vec3
    yaw: Vec3
    elbow: Vec3
    wrist_yaw: Vec3
    wrist_pitch: Vec3
    palm_across: Vec3  # index_mcp - pinky_mcp direction at wrist yaw 0
    pitch_lo: float  # shoulder pitch is wrapped into (pitch_lo, pitch_lo + 2π]
    # Wrist yaw is wrapped into (wrist_yaw_lo, wrist_yaw_lo + 2π]: the cut sits at
    # "palm facing laterally" (hyper-supination, not reachable), so supinated ->
    # neutral -> pronated (palm back) never crosses it.
    wrist_yaw_lo: float = -math.pi


@dataclass(frozen=True)
class ModelKinematics:
    right: ArmChain
    left: ArmChain
    # head_pitch = head_pitch_sign * torso forward lean (rpy pitch); + moves the
    # model's face down (ubp axis -y_ubp = +x_T; upperbody_sim axis -x_T).
    head_pitch_sign: float


_PI = math.pi
# Palm-across at zero = the wrist-pitch axis direction (so wrist pitch is hand
# flexion): +x_T (lateral) for the right hand, -x_T for the left, i.e. the
# palm faces forward (+z_T, anatomical / supinated position) at wrist yaw 0.
KINEMATICS: dict[str, ModelKinematics] = {
    # models/upperbody_sim.xml: local frame == T. The pitch axis is vertical, so
    # pitch is wrapped into (-3π/4, 5π/4]: the cut is the arm pointing
    # medially-backward (through the torso).
    "upperbody_sim": ModelKinematics(
        right=ArmChain((0, -1, 0), (0, 0, 1), (0, -1, 0), (-1, 0, 0), (0, -1, 0), (-1, 0, 0),
                       (1, 0, 0), -0.75 * _PI, -0.5 * _PI),
        left=ArmChain((0, 1, 0), (0, 0, -1), (0, -1, 0), (-1, 0, 0), (0, -1, 0), (-1, 0, 0),
                      (-1, 0, 0), -0.75 * _PI, -1.5 * _PI),
        head_pitch_sign=-1.0,
    ),
    # models/ubp.xml / ubp.urdf, axes mapped into T by (x, y, z)_ubp -> (-y, z, -x)_T
    # (forward = -x_ubp, the side the elbow flexes to). The pitch axis is
    # lateral, so pitch is wrapped into (-5π/4, 3π/4]: the cut is the arm
    # pointing up-backward (45° above horizontal, behind the body).
    "ubp": ModelKinematics(
        right=ArmChain((1, 0, 0), (0, 0, 1), (0, 1, 0), (-1, 0, 0), (0, 1, 0), (-1, 0, 0),
                       (1, 0, 0), -1.25 * _PI, -1.5 * _PI),
        left=ArmChain((1, 0, 0), (0, 0, -1), (0, 1, 0), (-1, 0, 0), (0, 1, 0), (-1, 0, 0),
                      (-1, 0, 0), -1.25 * _PI, -0.5 * _PI),
        head_pitch_sign=1.0,
    ),
}

_REST_DIR = np.array([0.0, -1.0, 0.0])  # zero-pose arm direction in T
SINGULAR_EPS = 1e-9  # |component| below which a free angle is not observable at all
# Singularity cones, as (hold, exact) thresholds on n = sine of the angle to the
# singular configuration. The free angle is the PREVIOUS command's value (0
# without one) for n <= hold, the exact value for n >= exact, and blended
# continuously in between with weight smoothstep((n - hold) / (exact - hold)).
# hold sits above typical keypoint direction noise (1-2°), so noise near the
# singularity can neither swing the angle (it jumped ±180° per frame) nor make
# it random-walk. Direction error inside: upper arm / forearm <= ~2 n.
SHOULDER_CONE = (0.02, 0.05)  # |u ⊥ pitch axis|: held within ~1.1°, exact beyond ~2.9°
ELBOW_CONE = (0.05, 0.12)  # |u x f|: yaw held below ~2.9° flex, exact beyond ~6.9°
# Straight-arm yaw reference: inside ELBOW_CONE the yaw is held at the value
# that puts the elbow axis along u x YAW_REF_DIR (YAW_REF_DIR = forward + up in
# T: the plane a relaxed elbow flexes in, so a bend that starts does not need a
# fast yaw swing), falling back to the previous yaw where that reference is
# ill-defined (|u x YAW_REF_DIR| < YAW_REF_CONE, arm within ~17° of it).
YAW_REF_DIR = np.array([0.0, 1.0, 1.0]) / math.sqrt(2.0)
YAW_REF_CONE = 0.3
# A representative chosen near the previous command may not leave
# [-π - REP_MARGIN, π + REP_MARGIN] (no multi-turn drift; the canonical wrap is
# used instead).
REP_MARGIN = math.pi / 4
# The other shoulder branch must be closer to the previous command by more than
# this (rad, summed |Δ| of pitch/roll/yaw) to replace the current one.
BRANCH_HYSTERESIS = 0.2
# Branches are only switched while the upper arm is within this distance
# (|u ⊥ pitch axis|, ~20°) of the pole where they meet; elsewhere the branch
# the previous command is on is kept (a jump far from the pole keeps the
# canonical B1 instead of picking whichever branch happens to be nearer).
BRANCH_SWITCH_CONE = 0.35
# Joint-space distance (max |Δ| of pitch/roll/yaw) below which the two shoulder
# branches count as coinciding: a limit-driven branch switch is allowed there.
BRANCH_JUNCTION = math.radians(10.0)
LIMIT_WARN_INTERVAL_S = 1.0
_limit_warned_at: list[float] = [-math.inf]


def _warn_limited(msg: str, *args: object) -> None:
    """log.warning at most once per LIMIT_WARN_INTERVAL_S (control-rate path)."""
    now = time.monotonic()
    if now - _limit_warned_at[0] >= LIMIT_WARN_INTERVAL_S:
        _limit_warned_at[0] = now
        log.warning(msg, *args)


def kinematics_for(name: str) -> ModelKinematics:
    try:
        return KINEMATICS[name]
    except KeyError:
        raise ValueError(
            f"unknown retarget kinematics {name!r}; known: {sorted(KINEMATICS)}"
        ) from None


def kinematics_name_for_model(model_path: str | Path) -> str:
    """The :data:`KINEMATICS` table of a model file (its stem); ValueError for a
    model without one (no silent fallback to another robot's joint signs)."""
    stem = Path(model_path).stem
    kinematics_for(stem)
    return stem


def _rot(axis: NDArray[np.float64], angle: float) -> NDArray[np.float64]:
    """Rodrigues rotation matrix about a unit axis."""
    x, y, z = float(axis[0]), float(axis[1]), float(axis[2])
    k = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + math.sin(angle) * k + (1.0 - math.cos(angle)) * (k @ k)


def _signed_angle(
    a: NDArray[np.float64], b: NDArray[np.float64], axis: NDArray[np.float64]
) -> float:
    """Angle rotating a onto b about ``axis`` (a, b perpendicular to it)."""
    return float(math.atan2(float(np.dot(np.cross(a, b), axis)), float(np.dot(a, b))))


def _vec(v: Vec3) -> NDArray[np.float64]:
    return np.asarray(v, dtype=np.float64)


def _smoothstep(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


def _near(angle: float, ref: float, lo: float = -math.pi) -> float:
    """The representative angle + 2πk nearest ``ref``, unless that leaves
    [-π - REP_MARGIN, π + REP_MARGIN]: then the canonical (lo, lo + 2π] one."""
    r = ref + _wrap_pi(angle - ref)
    return r if abs(r) <= math.pi + REP_MARGIN else _wrap_from(angle, lo)


def _cone_weight(n: float, cone: tuple[float, float]) -> float:
    hold, exact = cone
    return _smoothstep((n - hold) / (exact - hold))


def _blend(exact: float | None, prev: float, w: float) -> float:
    """prev + w * (exact - prev) the short way round; ``exact`` None -> prev."""
    if exact is None:
        return prev
    return prev + w * _wrap_pi(exact - prev)


def _shoulder_branches(
    u: NDArray[np.float64], chain: ArmChain, prev_pitch: float
) -> tuple[list[tuple[float, float]], float]:
    """Both (pitch, roll) solutions of Rot(a1, pitch) Rot(a2, roll) d0 == u, and
    n = |u ⊥ pitch axis| (0 at the pole).

    Canonical branch B1: roll = arccos(.) in [0, π] (pitch axis parallel to the
    rest arm, upperbody_sim) or arcsin(.) in [-π/2, π/2] (lateral pitch axis,
    ubp); B2 = (pitch + π, -roll) resp. (pitch + π, π - roll) — the same upper
    arm reached with the roll on the other side (e.g. ubp's arm raised sideways
    above horizontal with roll > 90° instead of pitch ±180°). Inside
    SHOULDER_CONE the pitch of each branch is blended toward
    ``prev_pitch`` (at the pole both branches coincide, so the choice between
    them stays continuous) and the roll is then re-solved for that pitch (the
    roll that brings the upper arm closest to u; exact when the pitch is)."""
    a1 = _vec(chain.pitch)
    a2 = _vec(chain.roll)
    d0 = _REST_DIR
    b = np.cross(a2, d0)  # Rot(a2, t) d0 = cos t d0 + sin t b
    k = float(np.dot(u, a1))
    s_d = float(np.dot(d0, a1))
    if abs(s_d) > 0.5:  # pitch axis parallel to the rest arm (upperbody_sim)
        roll = _safe_arccos(k / s_d)  # [0, π]
        ref = b
        roll2 = -roll
    else:  # pitch axis parallel to b (ubp)
        roll = float(np.arcsin(np.clip(k / float(np.dot(b, a1)), -1.0, 1.0)))
        ref = d0
        roll2 = math.pi - roll
    perp = u - k * a1
    n = float(np.linalg.norm(perp))
    exact = None if n < SINGULAR_EPS else _signed_angle(ref, perp, a1)
    w = _cone_weight(n, SHOULDER_CONE)
    p1 = _blend(exact, prev_pitch, w)
    p2 = _blend(None if exact is None else exact + math.pi, prev_pitch, w)
    if w < 1.0:
        roll = _roll_for_pitch(u, chain, p1, roll)
        roll2 = _roll_for_pitch(u, chain, p2, roll2)
    return [(p1, roll), (p2, roll2)], n


def _nonneg(x: float) -> float:
    return 0.0 if x < 0.0 else x


def _roll_for_pitch(u: NDArray[np.float64], chain: ArmChain, pitch: float, fallback: float) -> float:
    """Roll whose upper arm Rot(a1, pitch) Rot(a2, roll) d0 is closest to u."""
    a2 = _vec(chain.roll)
    v = _rot(_vec(chain.pitch), pitch).T @ u
    v_perp = v - float(np.dot(v, a2)) * a2
    if float(np.linalg.norm(v_perp)) < SINGULAR_EPS:
        return fallback
    return _signed_angle(_REST_DIR, v_perp, a2)


def _on_canonical_branch(chain: ArmChain, roll: float) -> bool:
    """Whether a roll value lies on branch B1: [0, π] (pitch axis along the rest
    arm, upperbody_sim) or [-π/2, π/2] (lateral pitch axis, ubp), mod 2π."""
    r = _wrap_pi(roll)
    if abs(float(np.dot(_REST_DIR, _vec(chain.pitch)))) > 0.5:
        return r >= 0.0
    return abs(r) <= math.pi / 2


def _arm_angles(
    u: NDArray[np.float64],
    f: NDArray[np.float64],
    chain: ArmChain,
    prev: tuple[float, float, float] | None = None,
    violation: Callable[[tuple[float, float, float]], float] | None = None,
) -> tuple[float, float, float, float, NDArray[np.float64]]:
    """(pitch, roll, shoulder_yaw, elbow, forearm frame) for unit u, f.

    ``prev`` = previous (pitch, roll, yaw) command (raw: rest offsets added
    back). It selects the shoulder branch nearest to it (the branch it sits on
    keeps a BRANCH_HYSTERESIS bonus), the representative of each angle nearest
    to it (no ±2π jumps), and is the target of the singularity blends (pitch in
    SHOULDER_CONE, yaw in ELBOW_CONE). Without it: canonical
    branch B1 and wraps, blends toward 0 (deterministic, stateless).

    ``violation`` (pitch, roll, yaw) -> rad outside the joint soft limits
    (0 = inside): without ``prev`` (canonical start / after a resync), or near
    the branch junction (BRANCH_JUNCTION), a branch outside the limits is
    replaced by the other one when that one violates less; mid-motion the
    current branch is kept and saturates at its limit (rate-limited warning).
    Recovery from a saturated branch: pass the junction, or a resync (e.g. a
    deadman release -> press)."""
    pp, pr, py = prev if prev is not None else (0.0, 0.0, 0.0)
    cands = []
    flexes = []
    branches, n_s = _shoulder_branches(u, chain, pp)
    for pitch, roll in branches:
        r12 = _rot(_vec(chain.pitch), pitch) @ _rot(_vec(chain.roll), roll)
        yaw_axis = r12 @ _vec(chain.yaw)
        e0 = r12 @ _vec(chain.elbow)
        # Elbow + yaw from the MODEL's upper arm (r12 d0, = u outside the
        # shoulder cone): the forearm stays FK-exact even while the pitch is
        # held near the pole (only the upper arm carries the bounded error).
        um = r12 @ _REST_DIR
        flex = _safe_arccos(float(np.dot(um, f)))
        e = np.cross(um, f)
        n_e = float(np.linalg.norm(e))
        exact = None if n_e < SINGULAR_EPS else _signed_angle(e0, e, yaw_axis)
        e_ref = np.cross(um, YAW_REF_DIR)
        m = float(np.linalg.norm(e_ref))
        ref = None if m < SINGULAR_EPS else _signed_angle(e0, e_ref, yaw_axis)
        hold = _blend(ref, py, _smoothstep(m / YAW_REF_CONE))
        yaw = _blend(exact, hold, _cone_weight(n_e, ELBOW_CONE))
        flexes.append(flex)
        if prev is None:
            cands.append((_wrap_from(pitch, chain.pitch_lo), _wrap_pi(roll), _wrap_pi(yaw)))
        else:
            cands.append((_near(pitch, pp, chain.pitch_lo), _near(roll, pr), _near(yaw, py)))
    pick = 0
    if prev is not None:
        dist = [abs(c[0] - pp) + abs(c[1] - pr) + abs(c[2] - py) for c in cands]
        on = 0 if _on_canonical_branch(chain, pr) else 1
        other = 1 - on
        switch = n_s < BRANCH_SWITCH_CONE and dist[other] < dist[on] - BRANCH_HYSTERESIS
        pick = other if switch else on
    if violation is not None:
        v = [violation(c) for c in cands]
        # Escape a limit by switching branch only where the switch is not a
        # motion: with no continuity reference (canonical start / after a
        # resync) or near the junction, where both branches nearly coincide in
        # joint space. Mid-motion the current branch is kept and saturates at
        # its limit (hw-safety re-review #3, item 3: the switch swung the arm
        # ~140 deg through joint space, upper arm up to 88 deg off).
        near = max(abs(_wrap_pi(a - b)) for a, b in zip(cands[0], cands[1])) < BRANCH_JUNCTION
        if v[pick] > 0.0 and v[1 - pick] < v[pick] and (prev is None or near):
            pick = 1 - pick
        if v[pick] > 0.0:
            _warn_limited("shoulder branch outside the soft limits (%.3f rad); saturating", v[pick])
    pitch, roll, yaw = cands[pick]
    flex = flexes[pick]
    r_fore = (
        _rot(_vec(chain.pitch), pitch)
        @ _rot(_vec(chain.roll), roll)
        @ _rot(_vec(chain.yaw), yaw)
        @ _rot(_vec(chain.elbow), flex)
    )
    return pitch, roll, yaw, flex, r_fore


def _wrist_angles(
    f: NDArray[np.float64],
    r_fore: NDArray[np.float64],
    hand_dir: NDArray[np.float64],
    palm_across: NDArray[np.float64],
    chain: ArmChain,
) -> tuple[float, float]:
    """(wrist_yaw, wrist_pitch): yaw turns the zero-pose palm-across onto the
    measured one about the forearm; pitch = signed hand flexion about the
    resulting wrist-pitch axis (radial/ulnar deviation is not representable).
    Yaw is returned raw; retarget_arm wraps it at ``chain.wrist_yaw_lo``."""
    w5 = r_fore @ _vec(chain.wrist_yaw)
    p0 = r_fore @ _vec(chain.palm_across)
    p_perp = palm_across - float(np.dot(palm_across, f)) * f
    if float(np.linalg.norm(p_perp)) < SINGULAR_EPS:
        w_yaw = 0.0  # palm-across along the forearm: twist unobservable
    else:
        w_yaw = _signed_angle(p0, p_perp, w5)
    w6 = _rot(w5, w_yaw) @ (r_fore @ _vec(chain.wrist_pitch))
    w_pitch = _signed_angle(f, hand_dir - float(np.dot(hand_dir, w6)) * w6, w6)
    return w_yaw, w_pitch


def retarget_arm(
    aligned: AlignedFrame,
    side: Side,
    robot: RobotGeometry,
    calibration: Calibration,
    decouple_pitch_elbow: bool = False,
    prev: Mapping[str, float] | None = None,
    limits: Mapping[str, tuple[float, float]] | None = None,
) -> dict[str, float]:
    """Map one operator arm onto the model's arm joints (radians), exactly.

    ``limits``: {joint: (lo, hi)} soft limits of the OUTPUT values (rest offsets
    applied): the shoulder branch is chosen inside them when possible (see
    :func:`_arm_angles`). The elbow output is clamped >= 0 (no hyperextension
    from a rest offset larger than the measured flexion).

    ``prev``: the previous command ({joint: angle}, e.g. the last filtered
    command). When it holds this arm's pitch/roll/yaw the decomposition is
    continuous with it (branch + representative + singularity blends, see
    :func:`_arm_angles`); otherwise the canonical stateless solution.

    Joint values come from ``KINEMATICS[robot.kinematics]`` (module docstring).
    ``decouple_pitch_elbow`` is accepted for config compatibility and has no
    effect: the exact decomposition takes the shoulder angles from the
    upper-arm direction alone (Eq. 3's -theta_5 coupling it toggled is gone).
    """
    del decouple_pitch_elbow
    chain = getattr(kinematics_for(robot.kinematics), side)
    try:
        shoulder = aligned.keypoints[f"{side}_shoulder"]
        elbow = aligned.keypoints[f"{side}_elbow"]
        wrist = aligned.keypoints[f"{side}_wrist"]
    except KeyError as exc:  # arm keypoint missing -> unusable arm, not a crash
        raise SingularConfigurationError(f"{side} arm keypoint missing: {exc}") from None

    # confidence=0인 keypoint는 RealSenseTracker가 [0,0,0]으로 zero-vector 처리한다.
    # 이 상태로 IK를 풀면 garbage 값이 나오므로 명시적으로 거부.
    # NOTE: aligned는 confidence를 따로 들고 있지 않으므로 zero-vector check로 대체.
    if (
        float(np.linalg.norm(elbow)) < 1e-6
        or float(np.linalg.norm(wrist)) < 1e-6
    ):
        raise SingularConfigurationError(f"{side} elbow/wrist keypoint missing (zero vector)")

    u = _safe_normalize(elbow - shoulder)
    f = _safe_normalize(wrist - elbow)
    if u is None or f is None or float(np.linalg.norm(wrist - shoulder)) < 1e-6:
        raise SingularConfigurationError(f"degenerate {side} arm geometry")
    # The operator arm length / robot link lengths scale lengths only; every
    # angle below depends on directions alone.

    prefix = "r" if side == "right" else "l"
    # Subtract rest-pose offsets so the operator's natural rest maps to the
    # robot's zero (auto-captured for elbow / wrist pitch / wrist yaw only; config may set
    # any joint).
    offsets = calibration.rest_offsets
    names = [f"{prefix}_shoulder_{j}" for j in ("pitch", "roll", "yaw")]
    prev_raw: tuple[float, float, float] | None = None
    if prev is not None and all(nm in prev and math.isfinite(prev[nm]) for nm in names):
        pp, pr, py = (float(prev[nm]) + offsets.get(nm, 0.0) for nm in names)
        prev_raw = (pp, pr, py)

    def _out(name: str, raw: float, lo: float = -math.pi) -> float:
        return _wrap_from(raw - offsets.get(name, 0.0), lo)

    def _shoulder_out(name: str, raw: float, lo: float) -> float:
        if prev_raw is None:
            return _out(name, raw, lo)
        return raw - offsets.get(name, 0.0)  # representative already chosen near prev

    violation = None
    if limits:
        los = (chain.pitch_lo, -math.pi, -math.pi)

        def violation(c: tuple[float, float, float]) -> float:
            total = 0.0
            for nm, raw, lo in zip(names, c, los):
                lim = limits.get(nm)
                if lim is not None:
                    v = _shoulder_out(nm, raw, lo)
                    total += max(0.0, lim[0] - v, v - lim[1])
            return total

    pitch, roll, sh_yaw, flex, r_fore = _arm_angles(u, f, chain, prev_raw, violation)

    out = {
        f"{prefix}_shoulder_pitch": _shoulder_out(names[0], pitch, chain.pitch_lo),
        f"{prefix}_shoulder_roll": _shoulder_out(names[1], roll, -math.pi),
        # >= 0 after the rest offset; NaN propagates (a NaN arm must reach the
        # nan_hold rule, not become a finite elbow 0).
        f"{prefix}_elbow": _nonneg(_out(f"{prefix}_elbow", flex)),
        f"{prefix}_shoulder_yaw": _shoulder_out(names[2], sh_yaw, -math.pi),
    }

    # Wrist yaw / pitch — require hand keypoints (injected by tracker when
    # HandLandmarker is enabled). Missing -> omitted (the filter holds the last
    # value); degenerate hand vectors -> (0, 0).
    hm = aligned.keypoints.get(f"{side}_hand_middle_mcp")
    hi = aligned.keypoints.get(f"{side}_hand_index_mcp")
    hp = aligned.keypoints.get(f"{side}_hand_pinky_mcp")
    if (
        hm is not None
        and hi is not None
        and hp is not None
        and float(np.linalg.norm(hm - wrist)) > 1e-4
    ):
        hand_dir = _safe_normalize(hm - wrist, min_norm=1e-4)
        palm = _safe_normalize(hi - hp, min_norm=1e-4)
        w_yaw, w_pitch = 0.0, 0.0
        if hand_dir is not None and palm is not None:
            w_yaw, w_pitch = _wrist_angles(f, r_fore, hand_dir, palm, chain)
        out[f"{prefix}_wrist_yaw"] = _out(f"{prefix}_wrist_yaw", w_yaw, chain.wrist_yaw_lo)
        out[f"{prefix}_wrist_pitch"] = _out(f"{prefix}_wrist_pitch", w_pitch)

    return out


def retarget_full_upper_body(
    aligned: AlignedFrame,
    robot: RobotGeometry,
    calibration: Calibration,
    decouple_pitch_elbow: bool = False,
    prev: Mapping[str, float] | None = None,
    limits: Mapping[str, tuple[float, float]] | None = None,
) -> dict[str, float]:
    """Run :func:`retarget_arm` for both arms and append torso yaw / head pitch.

    Per-arm errors are caught and the failing arm's joints are simply omitted from
    the result, as are the wrist joints when that hand is not detected, so the
    downstream filter holds them at their previous values (never 0) rather than
    freezing the whole frame.

    ``torso_yaw`` = operator torso yaw (+ = turned to his left; neither repo
    model has the joint). ``head_pitch`` = the model's head-pitch sign x the
    operator's forward lean (aligner rpy pitch; 0 when the lean is not
    observable). ``neck_yaw`` = 0. ``decouple_pitch_elbow`` has no effect.
    """
    out: dict[str, float] = {}
    for side in ("right", "left"):
        try:
            out.update(retarget_arm(
                aligned, side, robot, calibration,
                decouple_pitch_elbow=decouple_pitch_elbow, prev=prev, limits=limits,
            ))
        except SingularConfigurationError as exc:
            log.debug("skipping %s arm: %s", side, exc)
    out["torso_yaw"] = aligned.rpy[2]
    # + 0.0: no -0.0 from a negative sign times a zero lean.
    out["head_pitch"] = kinematics_for(robot.kinematics).head_pitch_sign * aligned.rpy[1] + 0.0
    # A joint not measured this frame (failed arm, hand not detected) is OMITTED,
    # never set to 0: FilterAndLimiter holds its last value (a 0 here slewed the
    # wrist to 0 and back on every hand dropout). neck_yaw has no measurement.
    out.setdefault("neck_yaw", 0.0)        # head turning left/right
    return out


# Wrist yaw is included: its zero (palm forward, KINEMATICS palm_across) is a
# convention that is NOT bench-validated, and a relaxed hand (palm medial,
# ±90°) or a pronated one (palm back, ±180°, past the ±162° soft limit) would
# otherwise sit far from zero / at the limit. Gated like the others.
REST_OFFSET_JOINTS = (
    "r_elbow", "l_elbow", "r_wrist_pitch", "l_wrist_pitch", "r_wrist_yaw", "l_wrist_yaw",
)
REST_OFFSET_MAX_STD = 0.15  # rad (~8.6 deg) circular std across the calibration frames


class CalibrationCollector:
    """Helper that buffers AlignedFrames and finalises a Calibration on demand.

    When ``finalise`` is called with a ``robot``, the collector also runs the
    retargeter on every buffered frame and uses the per-joint circular mean of
    the well-conditioned :data:`REST_OFFSET_JOINTS` as
    :attr:`Calibration.rest_offsets`. Without ``robot`` (legacy callers like
    debug_retarget/tune_filter), only arm length is captured.
    """

    def __init__(self, target_frames: int = 30) -> None:
        self._target = target_frames
        self._buf: deque[AlignedFrame] = deque(maxlen=target_frames)

    def push(self, frame: AlignedFrame) -> None:
        self._buf.append(frame)

    def ready(self) -> bool:
        return len(self._buf) >= self._target

    def finalise(
        self,
        robot: RobotGeometry | None = None,
        decouple_pitch_elbow: bool = False,
    ) -> Calibration:
        if not self.ready():
            raise SingularConfigurationError(
                f"need {self._target} frames, have {len(self._buf)}"
            )
        cal = Calibration.from_tpose_frames(self._buf)
        if robot is None:
            return cal

        # Auto rest-pose offsets for the joints whose rest value is a real
        # operator bias (REST_OFFSET_JOINTS: elbow carry angle, wrist flexion),
        # each only when well-conditioned: measured in >= half of the buffered
        # frames with circular std <= REST_OFFSET_MAX_STD. Shoulder pitch/roll/
        # yaw are NOT auto-offset: with the arm hanging they are
        # gimbal-locked / unobservable (the old auto offsets captured noise
        # azimuth, e.g. r_shoulder_pitch -96..+139 deg).
        temp = Calibration(operator_arm_length=cal.operator_arm_length)
        accum: dict[str, list[float]] = {}
        for frame in self._buf:
            for side in ("right", "left"):
                try:
                    angles = retarget_arm(
                        frame, side, robot, temp, decouple_pitch_elbow=decouple_pitch_elbow
                    )
                except SingularConfigurationError:
                    continue
                for joint, value in angles.items():
                    if joint in REST_OFFSET_JOINTS:
                        accum.setdefault(joint, []).append(value)
        min_count = (len(self._buf) + 1) // 2
        cal.rest_offsets = {
            joint: _circular_mean(values)
            for joint, values in accum.items()
            if len(values) >= min_count and _circular_std(values) <= REST_OFFSET_MAX_STD
        }
        return cal


def estimate_arm_length(keypoints: dict[str, NDArray[np.float64]]) -> float:
    """Single-frame estimate of operator arm length (for tests / fallback paths)."""
    lengths = []
    for side in ("left", "right"):
        shoulder = keypoints[f"{side}_shoulder"]
        wrist = keypoints[f"{side}_wrist"]
        lengths.append(float(np.linalg.norm(wrist - shoulder)))
    return float(np.mean(lengths))
