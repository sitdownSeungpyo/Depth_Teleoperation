"""M2 — Frame Aligner (spec §4.2).

Builds an operator torso basis from shoulder/head/hip keypoints, projects keypoints into
that frame so retargeting is camera-pose-invariant, and extracts torso roll/pitch/yaw.

References
----------
- Yi et al. 2012, Eq. 4-8.
- Horn et al. 1988 (closest-rotation via polar decomposition).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from core.types import SkeletonFrame


class AlignmentError(RuntimeError):
    """Raised when the operator basis cannot be constructed (rank-deficient)."""


@dataclass
class AlignedFrame:
    """Keypoints in the operator torso frame T (see :func:`align_to_torso`).

    ``keypoints``: T coordinates — +x operator RIGHT (across the shoulders),
    +y UP, +z operator FORWARD (out of the chest). T is a LEFT-handed labelling
    of physical space (right x up = back): it is the camera frame expressed in
    the proper torso basis (right, up, back) and then mirrored front/back
    (z -> -z). Both repo robot models are written in exactly this frame
    (models/upperbody_sim.xml local frame; models/ubp.xml after the proper
    rotation T -> ubp world (x,y,z) = (-z_T, -x_T, y_T)), so FK of the
    commanded joints reproduces the operator's arm directions expressed in T.
    ``rotation``: the PROPER rotation (det +1) whose columns are the torso
    axes (right, up, back) in camera coordinates, i.e. torso -> camera;
    keypoints = diag(1, 1, -1) @ rotation.T @ p_camera.
    ``rpy``: (roll, pitch, yaw) of the operator torso relative to a neutral
    operator standing upright and facing a level camera (gravity mode: upright
    = gravity_up). yaw > 0 = operator turned to HIS LEFT (counter-clockwise
    seen from above); pitch > 0 = leaning FORWARD; roll > 0 = his right
    shoulder raised. All zero for a neutral operator.
    """

    keypoints: dict[str, NDArray[np.float64]]
    rotation: NDArray[np.float64]  # 3x3 proper, torso (right, up, back) -> camera
    rpy: tuple[float, float, float]  # roll, pitch, yaw of operator torso (radians)


# T = S · (proper torso frame): mirror back -> forward.
_MIRROR_Z = np.diag([1.0, 1.0, -1.0])
# Camera optical frame (x right, y down, z away): a neutral operator facing the
# camera has his right along -x and his up along -y.
_CAM_NEUTRAL_RIGHT = np.array([-1.0, 0.0, 0.0])
_CAM_LEVEL_UP = np.array([0.0, -1.0, 0.0])


def _closest_rotation(m: NDArray[np.float64]) -> NDArray[np.float64]:
    """Polar decomposition: nearest rotation to ``m`` in Frobenius norm.

    Uses SVD (R = U Vᵀ) to avoid pulling in scipy.linalg.sqrtm; equivalent to
    Eq. 4-5 of the paper. Det-flip guards against reflections when the basis
    happens to be left-handed.
    """
    u, _, vt = np.linalg.svd(m)
    r = u @ vt
    if np.linalg.det(r) < 0.0:
        u[:, -1] *= -1.0
        r = u @ vt
    return r


def _rpy_from_rotation(r: NDArray[np.float64]) -> tuple[float, float, float]:
    """YXZ intrinsic Euler angles of a proper rotation in the (right, up, back)
    frame, returned as (roll, pitch, yaw) with the AlignedFrame.rpy signs.

    ``R = R_y(yaw) · R_x(-pitch) · R_z(roll)``: yaw about up (+ = turn left),
    pitch about right (R_x(+a) tilts up toward BACK, so pitch = -a is + for a
    forward lean), roll about back (+ = right side up).
    """
    back_tilt = float(np.arcsin(-np.clip(r[1, 2], -1.0, 1.0)))
    cp = float(np.cos(back_tilt))
    if abs(cp) < 1e-6:
        # Gimbal lock at pitch = ±π/2 — yaw underdetermined; fold into roll.
        roll = float(np.arctan2(-r[0, 1], r[0, 0]))
        yaw = 0.0
    else:
        roll = float(np.arctan2(r[1, 0], r[1, 1]))
        yaw = float(np.arctan2(r[0, 2], r[2, 2]))
    return roll, -back_tilt + 0.0, yaw


def _torso_basis(right: NDArray[np.float64], up: NDArray[np.float64]) -> NDArray[np.float64]:
    """Proper rotation with columns (right, up, back), back = right x up."""
    w = np.cross(right, up)
    if not np.all(np.isfinite(w)):  # overflow of huge finite inputs
        raise AlignmentError("operator basis is non-finite")
    if np.linalg.norm(right) < 1e-6 or np.linalg.norm(up) < 1e-6 or np.linalg.norm(w) < 1e-6:
        raise AlignmentError("operator basis is rank-deficient (degenerate pose)")
    m = np.column_stack(
        (right / np.linalg.norm(right), up / np.linalg.norm(up), w / np.linalg.norm(w))
    )
    return _closest_rotation(m)


def _usable(frame: SkeletonFrame, name: str) -> bool:
    """Present, finite, not rejected (confidence 0) and not the [0,0,0] that
    trackers write for a rejected keypoint."""
    p = frame.keypoints.get(name)
    if p is None or frame.confidence.get(name, 1.0) <= 0.0:
        return False
    p = np.asarray(p, dtype=np.float64)
    return bool(np.all(np.isfinite(p))) and float(np.linalg.norm(p)) >= 1e-6


def resolve_gravity_up(
    tracker: Any, fixed: NDArray[np.float64] | None
) -> NDArray[np.float64] | None:
    """Prefer the tracker's IMU-measured gravity-up over the fixed config vector.

    Returns the measured up (color optical frame) when the tracker exposes one
    and it's warmed up, else the fixed config vector (or None). Safe for any
    tracker — trackers without an IMU just don't have ``latest_gravity_up``.
    """
    getter = getattr(tracker, "latest_gravity_up", None)
    if getter is not None:
        measured = getter()
        if measured is not None:
            return measured
    return fixed


def align_to_torso(
    frame: SkeletonFrame,
    gravity_up: NDArray[np.float64] | None = None,
) -> AlignedFrame:
    """Express a SkeletonFrame in the operator's torso frame T (spec §4.2).

    Basis: right = right_shoulder - left_shoulder, up = ``gravity_up`` or the
    body axis (head - mid_hip, else head - mid_shoulder), back = right x up;
    orthonormalised by polar decomposition. Keypoints are returned in T =
    (+x right, +y up, +z FORWARD) — see :class:`AlignedFrame` for why T is the
    front/back mirror of that proper basis. For a camera optical frame (x right,
    y down, z away) and an operator facing the camera, the operator's forward
    is the camera's -z: right = -x_cam, up = -y_cam, back = +z_cam.

    Parameters
    ----------
    frame:
        Skeleton observation in the camera frame. ``left_shoulder`` and
        ``right_shoulder`` are always required, ``head`` only when
        ``gravity_up`` is None. A required keypoint that is missing,
        non-finite, rejected (confidence 0) or the all-zero vector trackers
        write on rejection raises :class:`AlignmentError`. Hips are preferred
        but optional — when either hip is missing, has zero confidence or is
        all-zero (e.g. a seated operator with the lower body out of frame), the
        body axis falls back to head-vs-shoulder.
    gravity_up:
        If provided, use this fixed vector as the torso-up direction instead of
        the body axis for the keypoint transform. Removes operator torso tilt
        effects (sh_r over-elevation + sh_p backward bias). Pass the world-up
        direction in the same coordinate frame as the keypoints (e.g.
        ``[0,-1,0]`` for a level camera's optical frame, +y image-down).
        ``rpy`` still reports the body-axis lean (head - hips vs gravity) when
        a usable head is present, else pitch = roll = 0.

        Reference: standard motion capture (Vicon/OptiTrack), Apple ARKit Body
        Tracking, Open-TeleVision (MIT 2024), HumanPlus (Stanford 2024) all use
        a world-fixed gravity-aligned reference instead of operator-relative.

    Returns
    -------
    AlignedFrame with all input keypoints in T, plus the proper torso rotation
    and the torso RPY relative to a neutral operator facing the camera.
    """
    required = ("left_shoulder", "right_shoulder") + (("head",) if gravity_up is None else ())
    for name in required:
        if name not in frame.keypoints:
            raise AlignmentError(f"missing required keypoint: {name}")
    for name in required:
        if not np.all(np.isfinite(np.asarray(frame.keypoints[name], dtype=np.float64))):
            raise AlignmentError(f"non-finite required keypoint: {name}")
    for name in required:
        if not _usable(frame, name):
            raise AlignmentError(f"rejected required keypoint (confidence 0 / zero vector): {name}")

    ls = frame.keypoints["left_shoulder"].astype(np.float64)
    rs = frame.keypoints["right_shoulder"].astype(np.float64)

    # Body axis (head - mid_hip, seated fallback head - mid_shoulder). Required
    # (head validated above) without gravity_up; best effort with it.
    body_up: NDArray[np.float64] | None = None
    if gravity_up is None or _usable(frame, "head"):
        head = frame.keypoints["head"].astype(np.float64)
        for name in ("left_hip", "right_hip"):
            if (
                name in frame.keypoints
                and frame.confidence.get(name, 0.0) > 0.0
                and not np.all(np.isfinite(np.asarray(frame.keypoints[name], dtype=np.float64)))
            ):
                raise AlignmentError(f"non-finite keypoint with confidence > 0: {name}")
        hips_present = all(
            name in frame.keypoints
            and frame.confidence.get(name, 0.0) > 0.0
            and float(np.linalg.norm(frame.keypoints[name])) >= 1e-6
            for name in ("left_hip", "right_hip")
        )
        if hips_present:
            mid_hip = 0.5 * (
                frame.keypoints["left_hip"].astype(np.float64)
                + frame.keypoints["right_hip"].astype(np.float64)
            )
            body_up = head - mid_hip
        else:
            body_up = head - 0.5 * (ls + rs)

    if gravity_up is not None:
        # Gravity-aligned mode: ignore operator body tilt for the keypoints.
        v = np.asarray(gravity_up, dtype=np.float64)
        ref_up = v
    else:
        assert body_up is not None
        v = body_up
        ref_up = _CAM_LEVEL_UP  # no gravity reference: assume a level camera

    # A NaN never reaches the SVD in _closest_rotation (it raises LinAlgError on
    # NaN): non-finite hips / gravity_up make the basis non-finite -> AlignmentError.
    if not np.all(np.isfinite(v)):
        raise AlignmentError("operator basis is non-finite")
    u = rs - ls  # right: across shoulders
    r = _torso_basis(u, v)

    # Orientation for rpy: body-axis basis (== r without gravity_up). With
    # gravity_up it is best effort — an unusable lean falls back to r (lean 0).
    r_body = r
    if gravity_up is not None and body_up is not None and np.all(np.isfinite(body_up)):
        try:
            r_body = _torso_basis(u, body_up)
        except AlignmentError:
            r_body = r
    up_n = ref_up / np.linalg.norm(ref_up)
    right_n = np.cross(up_n, np.array([0.0, 0.0, 1.0]))  # up x back(camera +z)
    if np.linalg.norm(right_n) < 1e-6:  # camera looking straight up/down
        right_n = _CAM_NEUTRAL_RIGHT - float(np.dot(_CAM_NEUTRAL_RIGHT, up_n)) * up_n
    neutral = _torso_basis(right_n, up_n)

    to_t = _MIRROR_Z @ r.T
    out: dict[str, NDArray[np.float64]] = {}
    for name, p in frame.keypoints.items():
        out[name] = to_t @ p.astype(np.float64)

    return AlignedFrame(keypoints=out, rotation=r, rpy=_rpy_from_rotation(neutral.T @ r_body))
