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

Singularities (deterministic):
- pitch axis parallel to u (upperbody_sim: arm hanging/overhead; ubp: arm
  straight out sideways, the T-pose): th1 is not observable -> th1 = 0 when the
  perpendicular component is < 1e-9. This is the chain's gimbal lock: close to
  it th1 and yaw swing quickly under keypoint noise (both FK-exact); the
  filter's velocity limit bounds the joint speed.
- straight arm (|u x f| < ELBOW_PLANE_CONE = 0.1, elbow < ~5.7 deg): the elbow
  plane is noise, so it is blended toward the yaw-0 plane (u x f + (0.1 - |u x f|)
  * e0): a straight arm reads shoulder yaw 0, the forearm error inside that
  cone is < ~6 deg and exact outside it.

Joint sign convention: whatever the model axes give — positive values are NOT
renormalised to "anatomical" signs. E.g. on ubp the operator reaching forward
is r/l_shoulder_pitch = -pi/2 (its pitch axis +x_T swings the arm toward -z_T
for positive angles); on upperbody_sim it is +pi/2 with roll +pi/2.
"""

from __future__ import annotations

import logging
import math
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Literal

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
    for elbow / wrist pitch only, see :class:`CalibrationCollector`).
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
                       (1, 0, 0), -0.75 * _PI),
        left=ArmChain((0, 1, 0), (0, 0, -1), (0, -1, 0), (-1, 0, 0), (0, -1, 0), (-1, 0, 0),
                      (-1, 0, 0), -0.75 * _PI),
        head_pitch_sign=-1.0,
    ),
    # models/ubp.xml / ubp.urdf, axes mapped into T by (x, y, z)_ubp -> (-y, z, -x)_T
    # (forward = -x_ubp, the side the elbow flexes to). The pitch axis is
    # lateral, so pitch is wrapped into (-5π/4, 3π/4]: the cut is the arm
    # pointing up-backward (45° above horizontal, behind the body).
    "ubp": ModelKinematics(
        right=ArmChain((1, 0, 0), (0, 0, 1), (0, 1, 0), (-1, 0, 0), (0, 1, 0), (-1, 0, 0),
                       (1, 0, 0), -1.25 * _PI),
        left=ArmChain((1, 0, 0), (0, 0, -1), (0, 1, 0), (-1, 0, 0), (0, 1, 0), (-1, 0, 0),
                      (-1, 0, 0), -1.25 * _PI),
        head_pitch_sign=1.0,
    ),
}

_REST_DIR = np.array([0.0, -1.0, 0.0])  # zero-pose arm direction in T
SINGULAR_EPS = 1e-9  # |component| below which a free angle is set to 0
ELBOW_PLANE_CONE = 0.1  # |u x f| below which the elbow plane is blended to yaw 0


def kinematics_for(name: str) -> ModelKinematics:
    try:
        return KINEMATICS[name]
    except KeyError:
        raise ValueError(
            f"unknown retarget kinematics {name!r}; known: {sorted(KINEMATICS)}"
        ) from None


def kinematics_name_for_model(model_path: str | Path, default: str) -> str:
    """Model file stem when it has a :data:`KINEMATICS` table, else ``default``."""
    stem = Path(model_path).stem
    return stem if stem in KINEMATICS else default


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


def _shoulder_angles(u: NDArray[np.float64], chain: ArmChain) -> tuple[float, float]:
    """(pitch, roll) with Rot(a1, pitch) Rot(a2, roll) d0 == u (u unit)."""
    a1 = _vec(chain.pitch)
    a2 = _vec(chain.roll)
    d0 = _REST_DIR
    b = np.cross(a2, d0)  # Rot(a2, t) d0 = cos t d0 + sin t b
    k = float(np.dot(u, a1))
    s_d = float(np.dot(d0, a1))
    if abs(s_d) > 0.5:  # pitch axis parallel to the rest arm (upperbody_sim)
        roll = _safe_arccos(k / s_d)  # [0, π]
        ref = b
    else:  # pitch axis parallel to b (ubp)
        roll = float(np.arcsin(np.clip(k / float(np.dot(b, a1)), -1.0, 1.0)))
        ref = d0
    perp = u - k * a1
    if float(np.linalg.norm(perp)) < SINGULAR_EPS:
        pitch = 0.0  # gimbal lock: pitch and yaw are the same rotation
    else:
        pitch = _signed_angle(ref, perp, a1)
    return _wrap_from(pitch, chain.pitch_lo), roll


def _arm_angles(
    u: NDArray[np.float64], f: NDArray[np.float64], chain: ArmChain
) -> tuple[float, float, float, float, NDArray[np.float64]]:
    """(pitch, roll, shoulder_yaw, elbow, forearm frame) for unit u, f."""
    pitch, roll = _shoulder_angles(u, chain)
    r12 = _rot(_vec(chain.pitch), pitch) @ _rot(_vec(chain.roll), roll)
    yaw_axis = r12 @ _vec(chain.yaw)
    e0 = r12 @ _vec(chain.elbow)
    flex = _safe_arccos(float(np.dot(u, f)))
    e = np.cross(u, f)
    n = float(np.linalg.norm(e))
    if n < ELBOW_PLANE_CONE:
        e = e + (ELBOW_PLANE_CONE - n) * e0  # nearly straight arm -> yaw-0 plane
    sh_yaw = 0.0 if float(np.linalg.norm(e)) < SINGULAR_EPS else _signed_angle(e0, e, yaw_axis)
    r_fore = r12 @ _rot(_vec(chain.yaw), sh_yaw) @ _rot(_vec(chain.elbow), flex)
    return pitch, roll, sh_yaw, flex, r_fore


def _wrist_angles(
    f: NDArray[np.float64],
    r_fore: NDArray[np.float64],
    hand_dir: NDArray[np.float64],
    palm_across: NDArray[np.float64],
    chain: ArmChain,
) -> tuple[float, float]:
    """(wrist_yaw, wrist_pitch): yaw turns the zero-pose palm-across onto the
    measured one about the forearm; pitch = signed hand flexion about the
    resulting wrist-pitch axis (radial/ulnar deviation is not representable)."""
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
) -> dict[str, float]:
    """Map one operator arm onto the model's arm joints (radians), exactly.

    Joint values come from ``KINEMATICS[robot.kinematics]`` (module docstring).
    ``decouple_pitch_elbow`` is accepted for config compatibility and has no
    effect: the exact decomposition takes the shoulder angles from the
    upper-arm direction alone (Eq. 3's -theta_5 coupling it toggled is gone).
    """
    del decouple_pitch_elbow
    chain = getattr(kinematics_for(robot.kinematics), side)
    shoulder = aligned.keypoints[f"{side}_shoulder"]
    elbow = aligned.keypoints[f"{side}_elbow"]
    wrist = aligned.keypoints[f"{side}_wrist"]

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

    pitch, roll, sh_yaw, flex, r_fore = _arm_angles(u, f, chain)

    prefix = "r" if side == "right" else "l"
    # Subtract rest-pose offsets so the operator's natural rest maps to the
    # robot's zero (auto-captured for elbow / wrist pitch only; config may set
    # any joint).
    offsets = calibration.rest_offsets

    def _out(name: str, raw: float, lo: float = -math.pi) -> float:
        return _wrap_from(raw - offsets.get(name, 0.0), lo)

    out = {
        f"{prefix}_shoulder_pitch": _out(f"{prefix}_shoulder_pitch", pitch, chain.pitch_lo),
        f"{prefix}_shoulder_roll": _out(f"{prefix}_shoulder_roll", roll),
        f"{prefix}_elbow": _out(f"{prefix}_elbow", flex),
        f"{prefix}_shoulder_yaw": _out(f"{prefix}_shoulder_yaw", sh_yaw),
    }

    # Wrist yaw / pitch — require hand keypoints (injected by tracker when
    # HandLandmarker is enabled). Missing -> skipped, so retarget_full_upper_body's
    # setdefault keeps the joint at 0; degenerate hand vectors -> (0, 0).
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
        out[f"{prefix}_wrist_yaw"] = _out(f"{prefix}_wrist_yaw", w_yaw)
        out[f"{prefix}_wrist_pitch"] = _out(f"{prefix}_wrist_pitch", w_pitch)

    return out


def retarget_full_upper_body(
    aligned: AlignedFrame,
    robot: RobotGeometry,
    calibration: Calibration,
    decouple_pitch_elbow: bool = False,
) -> dict[str, float]:
    """Run :func:`retarget_arm` for both arms and append torso yaw / head pitch.

    Per-arm errors are caught and the failing arm's joints are simply omitted from
    the result, so a downstream filter can hold them at their previous values
    rather than freezing the whole frame.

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
                decouple_pitch_elbow=decouple_pitch_elbow,
            ))
        except SingularConfigurationError as exc:
            log.debug("skipping %s arm: %s", side, exc)
    out["torso_yaw"] = aligned.rpy[2]
    # + 0.0: no -0.0 from a negative sign times a zero lean.
    out["head_pitch"] = kinematics_for(robot.kinematics).head_pitch_sign * aligned.rpy[1] + 0.0
    # Passthrough = 0 for joints the decomposition can't compute this frame.
    out.setdefault("r_shoulder_yaw", 0.0)  # upper arm twist
    out.setdefault("l_shoulder_yaw", 0.0)
    out.setdefault("r_wrist_yaw", 0.0)     # forearm twist
    out.setdefault("l_wrist_yaw", 0.0)
    out.setdefault("r_wrist_pitch", 0.0)
    out.setdefault("l_wrist_pitch", 0.0)
    out.setdefault("neck_yaw", 0.0)        # head turning left/right
    return out


REST_OFFSET_JOINTS = ("r_elbow", "l_elbow", "r_wrist_pitch", "l_wrist_pitch")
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
        # yaw and wrist yaw are NOT auto-offset: with the arm hanging they are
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
