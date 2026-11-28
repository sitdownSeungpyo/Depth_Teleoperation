#include "itu/filter.hpp"

#include <Eigen/Core>
#include <algorithm>  // std::max, std::min
#include <cmath>
#include <string>

#include "itu/log.hpp"

namespace itu {

namespace {
constexpr double kPi = 3.14159265358979323846;

// Add ±2π to `target` so its principal-value distance to `prev` is ≤ π.
double unwrap(double target, double prev) {
  const double diff = target - prev;
  if (diff > kPi) return target - 2.0 * kPi;
  if (diff < -kPi) return target + 2.0 * kPi;
  return target;
}
}  // namespace

double OneEuroFilter::alpha(double cutoff, double dt) {
  const double tau = 1.0 / (2.0 * kPi * cutoff);
  return 1.0 / (1.0 + tau / dt);
}

void OneEuroFilter::reset() {
  x_prev_.reset();
  dx_prev_ = 0.0;
  t_prev_.reset();
}

double OneEuroFilter::update(double x, double t) {
  if (!t_prev_.has_value() || !x_prev_.has_value()) {
    t_prev_ = t;
    x_prev_ = x;
    return x;
  }
  const double dt = std::max(t - *t_prev_, 1e-6);
  const double dx = (x - *x_prev_) / dt;
  const double a_d = alpha(p_.d_cutoff, dt);
  const double dx_hat = a_d * dx + (1.0 - a_d) * dx_prev_;
  const double cutoff = p_.min_cutoff + p_.beta * std::abs(dx_hat);
  const double a = alpha(cutoff, dt);
  const double x_hat = a * x + (1.0 - a) * *x_prev_;
  x_prev_ = x_hat;
  dx_prev_ = dx_hat;
  t_prev_ = t;
  return x_hat;
}

SkeletonFrame KeypointSmoother::smooth(const SkeletonFrame& frame) {
  SkeletonFrame out;
  out.timestamp = frame.timestamp;
  out.confidence = frame.confidence;
  for (const auto& [name, pos] : frame.keypoints) {
    double conf = 0.0;
    if (auto it = frame.confidence.find(name); it != frame.confidence.end()) conf = it->second;
    // A non-finite keypoint is treated like a rejected one: a NaN fed into the
    // One-Euro state would poison it permanently (same rule as Python).
    if (conf < 1e-6 || !pos.allFinite()) {
      // Rejected keypoint: pass through + reset filter (avoid jump on recovery).
      filters_.erase(name);
      out.keypoints[name] = pos;
      continue;
    }
    auto it = filters_.find(name);
    if (it == filters_.end()) {
      it = filters_.emplace(name, std::vector<OneEuroFilter>{OneEuroFilter(params_),
                                                             OneEuroFilter(params_),
                                                             OneEuroFilter(params_)})
               .first;
    }
    Eigen::Vector3d v;
    for (int i = 0; i < 3; ++i) v[i] = it->second[i].update(pos[i], frame.timestamp);
    out.keypoints[name] = v;
  }
  return out;
}

OneEuroFilter& FilterAndLimiter::filter_for(const std::string& joint) {
  auto it = filters_.find(joint);
  if (it == filters_.end()) it = filters_.emplace(joint, OneEuroFilter(one_euro_)).first;
  return it->second;
}

JointCommand FilterAndLimiter::operator()(const JointMap& raw_positions_in, double timestamp,
                                          double source_frame_ts) {
  JointMap raw_positions = raw_positions_in;

  bool any_nonfinite = false;
  for (const auto& [j, v] : raw_positions) {
    if (!std::isfinite(v)) {
      any_nonfinite = true;
      break;
    }
  }
  if (any_nonfinite) {
    log_message(LogLevel::Warn, "non-finite joint value, holding last command");
    if (last_.has_value()) return *last_;
    for (auto& [j, v] : raw_positions) v = 0.0;
  }

  // Unwrap atan2-style discontinuities against the previous output of each joint.
  for (auto& [joint, target] : raw_positions) {
    auto it = prev_.find(joint);
    if (it != prev_.end()) target = unwrap(target, it->second.first);
  }

  JointMap out_positions;
  for (const auto& [joint, target_in] : raw_positions) {
    double target = target_in;
    const JointLimits* limits = nullptr;
    if (auto it = limiter_.limits.find(joint); it != limiter_.limits.end())
      limits = &it->second;
    auto pit = prev_.find(joint);
    const bool has_ref = pit != prev_.end();
    // dt is per joint (time since this joint was last output, capped at
    // max_dt_s); for a joint present every sample it equals the global step.
    const double dt =
        has_ref ? std::min(std::max(timestamp - pit->second.second, 1e-6), limiter_.max_dt_s)
                : 1e-6;

    // 5x velocity violation -> drop this joint's update, hold its previous value.
    if (has_ref && limits != nullptr) {
      if (std::abs(target - pit->second.first) >
          limits->max_velocity * dt * limiter_.velocity_violation_factor) {
        // Python logs on every violating sample; at control rate that floods a
        // blocking stderr sink, so warn once per joint per violation episode.
        if (velocity_warned_.insert(joint).second)
          log_message(LogLevel::Warn, "velocity violation on " + joint + ", holding that joint");
        out_positions[joint] = pit->second.first;
        continue;
      }
    }
    velocity_warned_.erase(joint);  // in-limit sample ends the violation episode

    double smoothed = filter_for(joint).update(target, timestamp);

    if (limits != nullptr) {
      if (has_ref) {
        const double delta_max = limits->max_velocity * dt;
        const double r = pit->second.first;
        smoothed = std::max(r - delta_max, std::min(smoothed, r + delta_max));
      }
      smoothed = std::max(limits->soft_min, std::min(smoothed, limits->soft_max));
    }
    out_positions[joint] = smoothed;
  }

  JointCommand cmd;
  cmd.timestamp = timestamp;
  cmd.positions = std::move(out_positions);
  cmd.source_frame_ts = source_frame_ts;
  last_ = cmd;
  for (const auto& [joint, value] : cmd.positions) prev_[joint] = {value, timestamp};
  return cmd;
}

JointLimiterConfig default_limits_from_mechanical(
    const std::map<std::string, std::pair<double, double>>& mechanical, double factor,
    double max_velocity) {
  JointLimiterConfig cfg;
  for (const auto& [joint, lohi] : mechanical) {
    cfg.limits[joint] = JointLimits{lohi.first * factor, lohi.second * factor, max_velocity};
  }
  return cfg;
}

}  // namespace itu
