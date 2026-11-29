// Frame Aligner — operator torso basis + camera->torso projection (spec §4.2).
// Mirrors core/aligner.py.
#pragma once

#include "itu/types.hpp"

#include <Eigen/Core>
#include <optional>
#include <stdexcept>

namespace itu {

// Raised when the operator basis cannot be constructed (rank-deficient).
class AlignmentError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

// keypoints: torso frame T = +x operator right, +y up, +z operator FORWARD
//   (left-handed: the proper torso basis (right, up, back) mirrored z -> -z;
//   both repo robot models are written in T — see core/aligner.py).
// rotation: PROPER rotation, columns = torso (right, up, back) in camera coords
//   (torso -> camera); keypoints = diag(1,1,-1) * rotation^T * p_camera.
// rpy: (roll, pitch, yaw) relative to a neutral operator upright and facing a
//   level camera: yaw + = turned to his left, pitch + = leaning forward,
//   roll + = right shoulder up.
struct AlignedFrame {
  KeypointMap keypoints;
  Eigen::Matrix3d rotation;
  Eigen::Vector3d rpy;
};

// YXZ intrinsic Euler angles of a proper rotation in the (right, up, back)
// frame as (roll, pitch, yaw) with the AlignedFrame signs. Mirrors _rpy_from_rotation.
Eigen::Vector3d rpy_from_rotation(const Eigen::Matrix3d& r);

// Express a SkeletonFrame in the operator's torso frame T.
// left/right_shoulder are required, head only without `gravity_up`; a
// required keypoint that is missing, non-finite, confidence 0 or all-zero
// throws AlignmentError. `gravity_up` (optional): fixed torso-up direction for
// the keypoint transform (gravity-aligned mode; rpy still reports the body-axis
// lean when a usable head is present); when absent, up = head - mid_hip (or
// head - mid_shoulder when a hip is missing / zero-confidence / all-zero).
AlignedFrame align_to_torso(const SkeletonFrame& frame,
                            std::optional<Eigen::Vector3d> gravity_up = std::nullopt);

}  // namespace itu
