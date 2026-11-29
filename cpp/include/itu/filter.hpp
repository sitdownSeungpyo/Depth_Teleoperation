// Filter & Limiter — OneEuro (Casiez 2012) per joint/keypoint + clamps.
// Mirrors core/filter.py.
#pragma once

#include "itu/types.hpp"

#include <map>
#include <optional>
#include <set>
#include <utility>
#include <string>
#include <vector>

namespace itu {

struct OneEuroParams {
  double min_cutoff = 1.0;
  double beta = 0.05;
  double d_cutoff = 1.0;
};

// Single-channel One Euro filter.
class OneEuroFilter {
 public:
  explicit OneEuroFilter(OneEuroParams params = {}) : p_(params) {}
  void reset();
  double update(double x, double t);

 private:
  static double alpha(double cutoff, double dt);
  OneEuroParams p_;
  std::optional<double> x_prev_;
  double dx_prev_ = 0.0;
  std::optional<double> t_prev_;
};

// OneEuro per (keypoint, coordinate). Rejected (conf≈0) keypoints pass through
// untouched and reset their filter state.
class KeypointSmoother {
 public:
  explicit KeypointSmoother(OneEuroParams params) : params_(params) {}
  SkeletonFrame smooth(const SkeletonFrame& frame);
  void reset() { filters_.clear(); }

 private:
  OneEuroParams params_;
  std::map<std::string, std::vector<OneEuroFilter>> filters_;
};

struct JointLimits {
  double soft_min;
  double soft_max;
  double max_velocity;
};

struct JointLimiterConfig {
  std::map<std::string, JointLimits> limits;
  double velocity_violation_factor = 5.0;
  // Cap on the per-joint dt used by the velocity checks (a joint reappearing
  // after a long gap must not bypass them). Mirrors JointLimiterConfig.max_dt_s.
  double max_dt_s = 0.15;
  // Arm (arm_groups()) speed-up limit, rad/s^2; nullopt = off. Mirrors
  // JointLimiterConfig.max_acceleration (step <= (previous velocity along the
  // step, >= 0, + a dt) dt; stopping is not limited).
  std::optional<double> max_acceleration;
};

// Per-joint OneEuro + soft limits + per-step velocity clamp + NaN guard. A joint
// output before but missing from the input is held at its last output value.
class FilterAndLimiter {
 public:
  FilterAndLimiter(OneEuroParams one_euro, JointLimiterConfig limiter)
      : one_euro_(one_euro), limiter_(std::move(limiter)) {}

  JointCommand operator()(const JointMap& raw_positions, double timestamp,
                          double source_frame_ts);
  // Forget every per-joint reference (OneEuro state, last output, velocity
  // references, warning state): the next call starts like a fresh filter.
  void reset() {
    filters_.clear();
    last_.reset();
    prev_.clear();
    vel_.clear();
    velocity_warned_.clear();
  }
  // Restart the given joints from `positions` (e.g. the pose actually sent after
  // a D8 ramp / E-stop): reference = value at `timestamp`, velocity 0, OneEuro
  // state reset (Python FilterAndLimiter.reseed).
  void reseed(const JointMap& positions, double timestamp);

 private:
  OneEuroFilter& filter_for(const std::string& joint);
  OneEuroParams one_euro_;
  JointLimiterConfig limiter_;
  std::map<std::string, OneEuroFilter> filters_;
  std::optional<JointCommand> last_;
  // Per-joint (last output value, timestamp), accumulated — a joint that drops
  // out of the input keeps its reference (mirrors FilterAndLimiter._prev).
  std::map<std::string, std::pair<double, double>> prev_;
  // Per-joint velocity of the last output step (rad/s; 0 when held/reseeded).
  std::map<std::string, double> vel_;
  // Joints currently in a velocity-violation episode (warned once; re-armed when
  // the joint passes the velocity check again).
  std::set<std::string> velocity_warned_;
};

// Build a JointLimiterConfig from per-joint mechanical (min,max) bounds.
JointLimiterConfig default_limits_from_mechanical(
    const std::map<std::string, std::pair<double, double>>& mechanical, double factor,
    double max_velocity);

}  // namespace itu
