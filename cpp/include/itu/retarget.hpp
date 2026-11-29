// Kinematic Retargeter — exact closed-form joint decomposition per robot model
// (joint-axis tables for ubp / upperbody_sim) + auto rest-pose calibration
// (elbow / wrist pitch only). Mirrors core/retarget.py.
#pragma once

#include "itu/aligner.hpp"
#include "itu/types.hpp"

#include <Eigen/Core>
#include <array>
#include <deque>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace itu {

enum class Side { Left, Right };
inline const char* side_name(Side s) { return s == Side::Left ? "left" : "right"; }
inline const char* side_prefix(Side s) { return s == Side::Left ? "l" : "r"; }

class SingularConfigurationError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

struct RobotGeometry {
  double upper_arm_length;
  double lower_arm_length;
  std::array<double, 3> shoulder_offset;
  // Joint-axis table (core/retarget.py KINEMATICS): "ubp" | "upperbody_sim".
  std::string kinematics = "ubp";
};

// Throws std::invalid_argument for an unknown kinematics table name.
void check_kinematics(const std::string& name);

struct Calibration {
  double operator_arm_length = 0.0;
  std::map<std::string, double> rest_offsets;

  // Average shoulder->wrist distance across both arms over held frames.
  static Calibration from_tpose_frames(const std::vector<AlignedFrame>& frames);
};

// Map one operator arm onto the model's arm joints (radians), exactly: FK of
// the result reproduces the upper-arm / forearm (and palm-across) directions in
// the torso frame. decouple_pitch_elbow is accepted and ignored (config compat).
// prev (optional): the previous raw output — the decomposition is then
// continuous with it (shoulder branch + representative + singularity blends);
// nullptr = canonical stateless solution. limits (optional): {joint: (lo, hi)}
// output soft limits; the shoulder branch is chosen inside them when possible.
// The elbow output is clamped >= 0. Mirrors Python.
// A missing arm keypoint throws SingularConfigurationError (arm unusable).
using JointRangeMap = std::map<std::string, std::pair<double, double>>;
JointMap retarget_arm(const AlignedFrame& aligned, Side side, const RobotGeometry& robot,
                      const Calibration& calibration, bool decouple_pitch_elbow = false,
                      const JointMap* prev = nullptr, const JointRangeMap* limits = nullptr);

// Both arms + torso yaw / head pitch (model sign x forward lean), with
// neck_yaw = 0; unmeasured joints (failed arm, no hand) are omitted, never 0.
JointMap retarget_full_upper_body(const AlignedFrame& aligned, const RobotGeometry& robot,
                                  const Calibration& calibration,
                                  bool decouple_pitch_elbow = false,
                                  const JointMap* prev = nullptr,
                                  const JointRangeMap* limits = nullptr);

double estimate_arm_length(const KeypointMap& keypoints);

// Buffers AlignedFrames and finalises a Calibration (incl. auto rest-offsets).
class CalibrationCollector {
 public:
  explicit CalibrationCollector(int target_frames = 30) : target_(target_frames) {}
  void push(const AlignedFrame& frame);
  bool ready() const { return static_cast<int>(buf_.size()) >= target_; }
  // robot present -> also compute circular-mean rest_offsets for the
  // well-conditioned elbow / wrist-pitch / wrist-yaw joints (>= half the
  // frames, circular std <= 0.15 rad).
  Calibration finalise(const std::optional<RobotGeometry>& robot = std::nullopt,
                       bool decouple_pitch_elbow = false);

 private:
  int target_;
  std::deque<AlignedFrame> buf_;
};

}  // namespace itu
