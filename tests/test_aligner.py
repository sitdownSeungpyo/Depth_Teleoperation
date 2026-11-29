from __future__ import annotations

import math

import numpy as np
import pytest

from core.aligner import AlignmentError, align_to_torso
from core.types import SkeletonFrame

# Synthetic frames are in a camera OPTICAL frame (x right, y down, z away) with
# the operator 2 m away FACING the camera: his right shoulder is at image-left
# (-x), his head at -y, his forward is -z. (The previous version used a y-up
# frame with the right shoulder at +x, which is an operator with his back to
# the camera; it only "worked" because the old aligner reported rpy relative to
# the raw camera axes, where a normal operator reads roll = 180 deg.)
Z0 = 2.0
UP = np.array([0.0, -1.0, 0.0])  # camera-frame up for a level camera


def _rot(axis: np.ndarray, angle: float) -> np.ndarray:
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * (k @ k)


def _tpose_frame(rotation: np.ndarray | None = None) -> SkeletonFrame:
    """T-pose, keypoints relative to the mid-hip; ``rotation`` (camera frame)
    is applied about the mid-hip."""
    base = {
        "head": np.array([0.0, -0.65, 0.0]),
        "left_shoulder": np.array([0.18, -0.40, 0.0]),
        "right_shoulder": np.array([-0.18, -0.40, 0.0]),
        "left_elbow": np.array([0.46, -0.40, 0.0]),
        "right_elbow": np.array([-0.46, -0.40, 0.0]),
        "left_wrist": np.array([0.73, -0.40, 0.0]),
        "right_wrist": np.array([-0.73, -0.40, 0.0]),
        "left_hip": np.array([0.10, 0.0, 0.0]),
        "right_hip": np.array([-0.10, 0.0, 0.0]),
    }
    if rotation is not None:
        base = {k: rotation @ v for k, v in base.items()}
    kp = {k: v + np.array([0.0, 0.0, Z0]) for k, v in base.items()}
    return SkeletonFrame(timestamp=0.0, keypoints=kp, confidence={k: 1.0 for k in kp})


def test_neutral_operator_yields_zero_rpy_and_right_up_forward_axes() -> None:
    aligned = align_to_torso(_tpose_frame())
    # rotation columns = torso (right, up, back) in camera coords; proper.
    assert np.allclose(aligned.rotation, np.diag([-1.0, -1.0, 1.0]), atol=1e-6)
    assert np.linalg.det(aligned.rotation) == pytest.approx(1.0)
    for v in aligned.rpy:
        assert abs(v) < 1e-6
    kp = aligned.keypoints
    # T: +x operator right, +y up, +z operator forward (toward the camera).
    d = kp["right_shoulder"] - kp["left_shoulder"]
    assert d[0] > 0.3 and abs(d[1]) < 1e-9 and abs(d[2]) < 1e-9
    assert (kp["head"] - kp["right_shoulder"])[1] > 0.0
    toward_camera = align_to_torso(_tpose_frame()).keypoints
    p_near = np.array([0.0, 0.0, Z0 - 0.3])  # a point 0.3 m in front of the chest
    f = SkeletonFrame(0.0, {**_tpose_frame().keypoints, "probe": p_near},
                      {**_tpose_frame().confidence, "probe": 1.0})
    probe = align_to_torso(f).keypoints["probe"]
    assert probe[2] - toward_camera["right_shoulder"][2] == pytest.approx(0.3)


@pytest.mark.parametrize("gravity", [None, UP])
def test_turn_left_is_positive_yaw(gravity: np.ndarray | None) -> None:
    angle = math.radians(30.0)
    # +30 deg about camera-up = counter-clockwise seen from above = operator
    # turns to HIS left.
    aligned = align_to_torso(_tpose_frame(_rot(UP, angle)), gravity_up=gravity)
    roll, pitch, yaw = aligned.rpy
    assert abs(roll) < math.radians(1.0)
    assert abs(pitch) < math.radians(1.0)
    assert yaw == pytest.approx(angle, abs=math.radians(1.0))


@pytest.mark.parametrize("gravity", [None, UP])
def test_forward_lean_is_positive_pitch_in_both_modes(gravity: np.ndarray | None) -> None:
    # Operator's right axis is camera -x; leaning forward tilts the head toward
    # the camera (-z): rotation about camera +x by +20 deg moves -y toward -z.
    aligned = align_to_torso(_tpose_frame(_rot(np.array([1.0, 0, 0]), math.radians(20))),
                             gravity_up=gravity)
    assert aligned.rpy[1] == pytest.approx(math.radians(20.0), abs=math.radians(0.5))


def test_right_shoulder_up_is_positive_roll() -> None:
    # Tilt toward his left (right shoulder up): about the camera +z (= his back)
    # axis... his right is -x; right shoulder going up = toward -y.
    aligned = align_to_torso(_tpose_frame(_rot(np.array([0, 0, 1.0]), math.radians(15))))
    assert aligned.rpy[0] == pytest.approx(math.radians(15.0), abs=math.radians(0.5))


def test_missing_required_keypoint_raises() -> None:
    frame = _tpose_frame()
    del frame.keypoints["head"]
    with pytest.raises(AlignmentError):
        align_to_torso(frame)


def test_head_not_required_in_gravity_mode() -> None:
    frame = _tpose_frame()
    del frame.keypoints["head"]
    aligned = align_to_torso(frame, gravity_up=UP)
    assert np.allclose(aligned.rotation, np.diag([-1.0, -1.0, 1.0]), atol=1e-6)
    assert aligned.rpy[1] == 0.0  # lean unobservable without a head


@pytest.mark.parametrize("name", ["left_shoulder", "right_shoulder", "head"])
@pytest.mark.parametrize("how", ["zero", "conf0"])
def test_rejected_required_keypoint_raises(name: str, how: str) -> None:
    frame = _tpose_frame()
    if how == "zero":
        frame.keypoints[name] = np.zeros(3)  # trackers write [0,0,0] on rejection
    else:
        frame.confidence[name] = 0.0
    with pytest.raises(AlignmentError):
        align_to_torso(frame)
    if name != "head":
        with pytest.raises(AlignmentError):
            align_to_torso(frame, gravity_up=UP)
    else:
        align_to_torso(frame, gravity_up=UP)  # head optional with gravity_up


def test_missing_hips_falls_back_to_shoulder_midpoint() -> None:
    # Seated operator: hips out of frame. Aligner should still produce a sane basis.
    frame = _tpose_frame()
    frame.confidence["left_hip"] = 0.0
    frame.confidence["right_hip"] = 0.0
    aligned = align_to_torso(frame)
    assert np.allclose(aligned.rotation, np.diag([-1.0, -1.0, 1.0]), atol=1e-6)


def test_zero_vector_hip_is_treated_as_missing() -> None:
    frame = _tpose_frame()
    frame.keypoints["left_hip"] = np.zeros(3)  # conf > 0 but rejected coords
    aligned = align_to_torso(frame)
    assert np.allclose(aligned.rotation, np.diag([-1.0, -1.0, 1.0]), atol=1e-6)


def test_degenerate_basis_raises() -> None:
    frame = _tpose_frame()
    frame.keypoints["left_shoulder"] = frame.keypoints["right_shoulder"].copy()
    with pytest.raises(AlignmentError):
        align_to_torso(frame)
