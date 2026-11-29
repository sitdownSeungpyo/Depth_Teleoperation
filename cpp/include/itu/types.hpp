// Core data types + naming constants shared across modules.
// Mirrors core/types.py (spec §3.1–§3.3).
#pragma once

#include <Eigen/Core>
#include <array>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace itu {

// Joints limited as one unit by FilterAndLimiter and SafetyLayer (coordinated
// step scaling). Mirrors core/types.py ARM_GROUPS.
inline const std::vector<std::vector<std::string>>& arm_groups() {
  static const std::vector<std::vector<std::string>> g = {
      {"r_shoulder_pitch", "r_shoulder_roll", "r_shoulder_yaw", "r_elbow"},
      {"l_shoulder_pitch", "l_shoulder_roll", "l_shoulder_yaw", "l_elbow"}};
  return g;
}

// Joints every filter.mechanical_limits must list (ControlPipelineConfig::from_yaml
// throws otherwise; a joint without an entry gets no position / velocity limit):
// every joint of the repo robot models — core/types.py JOINT_NAMES minus
// torso_yaw, which no repo model has. Mirrors core/types.py REQUIRED_LIMIT_JOINTS.
inline const std::vector<std::string>& required_limit_joints() {
  static const std::vector<std::string> j = {
      "r_shoulder_pitch", "l_shoulder_pitch", "r_shoulder_roll", "l_shoulder_roll",
      "r_shoulder_yaw",   "l_shoulder_yaw",   "r_elbow",         "l_elbow",
      "r_wrist_yaw",      "l_wrist_yaw",      "r_wrist_pitch",   "l_wrist_pitch",
      "neck_yaw",         "head_pitch"};
  return j;
}

// Keypoints are stored name->vec3 / name->confidence. std::map (ordered) is used
// deliberately so iteration order is deterministic — important for golden tests
// that compare per-keypoint outputs against the Python reference.
using KeypointMap = std::map<std::string, Eigen::Vector3d>;
using ConfidenceMap = std::map<std::string, double>;
using JointMap = std::map<std::string, double>;

// Required skeleton keypoint names (spec §3.1).
inline constexpr std::array<const char*, 11> KEYPOINT_NAMES = {
    "head", "neck", "torso", "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow", "left_wrist", "right_wrist",
    "left_hip", "right_hip"};

// One pose observation in the camera frame (spec §3.1).
struct SkeletonFrame {
  double timestamp = 0.0;
  KeypointMap keypoints;
  ConfidenceMap confidence;
  // Operator acquired on this frame (first acquisition / re-acquisition; IPC
  // RESULT body.operator_reacquired). Python SkeletonFrame.operator_reacquired.
  bool operator_reacquired = false;

  double mean_confidence() const {
    if (confidence.empty()) return 0.0;
    double s = 0.0;
    for (const auto& [name, c] : confidence) s += c;
    return s / static_cast<double>(confidence.size());
  }
};

// One joint setpoint frame sent to the robot (spec §3.2).
struct JointCommand {
  double timestamp = 0.0;
  JointMap positions;
  std::optional<JointMap> velocities;
  double source_frame_ts = 0.0;
};

}  // namespace itu
