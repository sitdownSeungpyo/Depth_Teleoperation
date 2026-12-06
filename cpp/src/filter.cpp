#include "itu/filter.hpp"

#include <Eigen/Core>
#include <algorithm>  // std::max, std::min
#include <cmath>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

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
  out.operator_reacquired = frame.operator_reacquired;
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

  // A joint without limits would pass with no position / velocity clamp: never
  // output it (hw-safety re-review #8 F1; e.g. Mode A torso_yaw with ubp.yaml).
  // Dropped BEFORE the non-finite check: a NaN on a joint that is never output
  // must not hold the others (review #9; Python FilterAndLimiter.__call__).
  for (auto it = raw_positions.begin(); it != raw_positions.end();) {
    if (limiter_.limits.count(it->first)) {
      ++it;
      continue;
    }
    if (unlimited_warned_.insert(it->first).second)
      log_message(LogLevel::Warn, "joint " + it->first +
                                      " has no filter limits (filter.mechanical_limits); "
                                      "dropped from the command");
    it = raw_positions.erase(it);
  }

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
  // ... but never into a value outside the soft range when the original one is
  // inside it (Python _unwrap_in_range).
  for (auto& [joint, target] : raw_positions) {
    auto it = prev_.find(joint);
    if (it == prev_.end()) continue;
    const double u = unwrap(target, it->second.first);
    const auto lit = limiter_.limits.find(joint);
    if (lit != limiter_.limits.end() && !(lit->second.soft_min <= u && u <= lit->second.soft_max) &&
        lit->second.soft_min <= target && target <= lit->second.soft_max)
      continue;  // keep the in-range original
    target = u;
  }

  JointMap out_positions;
  // Arm joints are limited as a unit (arm_groups()). joint -> candidate step.
  struct Grouped {
    double ref, target, dt;
    const JointLimits* limits;
    bool violated;
  };
  std::map<std::string, Grouped> grouped;
  auto in_any_group = [](const std::string& j) {
    for (const auto& g : arm_groups())
      if (std::find(g.begin(), g.end(), j) != g.end()) return true;
    return false;
  };
  for (const auto& [joint, target_in] : raw_positions) {
    double target = target_in;
    const JointLimits* limits = nullptr;
    if (auto it = limiter_.limits.find(joint); it != limiter_.limits.end())
      limits = &it->second;
    auto pit = prev_.find(joint);
    const bool has_ref = pit != prev_.end();
    const bool in_group = has_ref && limits != nullptr && in_any_group(joint);
    // dt is per joint (time since this joint was last output, capped at
    // max_dt_s); for a joint present every sample it equals the global step.
    const double dt =
        has_ref ? std::min(std::max(timestamp - pit->second.second, 1e-6), limiter_.max_dt_s)
                : 1e-6;

    // 5x velocity violation -> drop this joint's update, hold its previous value.
    // Logged once per hold episode: at its start, and at its end with the
    // duration (a hold lasts as long as the target stays far away, e.g. after
    // a reseed; see config/default.yaml). Python FilterAndLimiter.__call__.
    if (has_ref && limits != nullptr) {
      if (std::abs(target - pit->second.first) >
          limits->max_velocity * dt * limiter_.velocity_violation_factor) {
        auto [hit, started] = violation_hold_.try_emplace(joint, timestamp, 0);
        ++hit->second.second;
        if (started)
          log_message(LogLevel::Warn, "velocity violation on " + joint + ", holding that joint");
        if (in_group)
          grouped[joint] = {pit->second.first, pit->second.first, dt, limits, true};
        else {
          out_positions[joint] = pit->second.first;
          vel_[joint] = 0.0;
        }
        continue;
      }
    }
    if (auto hit = violation_hold_.find(joint); hit != violation_hold_.end()) {
      char tail[96];
      std::snprintf(tail, sizeof(tail), " ended after %.2f s (%d samples held)",
                    timestamp - hit->second.first, hit->second.second);
      log_message(LogLevel::Warn, "velocity violation on " + joint + tail);
      violation_hold_.erase(hit);  // in-limit sample ends the episode
    }

    double smoothed = filter_for(joint).update(target, timestamp);

    if (in_group) {
      grouped[joint] = {pit->second.first, smoothed, dt, limits, false};
      continue;
    }
    if (limits != nullptr) {
      if (has_ref) {
        double delta_max = limits->max_velocity * dt;
        const double r = pit->second.first;
        // Speed-up limit for wrists / head / torso, per joint (re-review #4 F8).
        if (limiter_.max_acceleration && smoothed != r) {
          const auto vit = vel_.find(joint);
          const double vprev = vit == vel_.end() ? 0.0 : vit->second;
          const double v_along = std::max(0.0, std::copysign(1.0, smoothed - r) * vprev);
          delta_max = std::min(delta_max, (v_along + *limiter_.max_acceleration * dt) * dt);
        }
        smoothed = std::max(r - delta_max, std::min(smoothed, r + delta_max));
      }
      smoothed = std::max(limits->soft_min, std::min(smoothed, limits->soft_max));
      if (has_ref) vel_[joint] = (smoothed - pit->second.first) / dt;
    }
    out_positions[joint] = smoothed;
  }

  // Coordinated arm limiting (Python FilterAndLimiter.__call__): targets clamped
  // to the soft range first, then every joint of an arm moves the same fraction
  // s = min(cap / |clamped step|) <= 1 of its clamped step; continuous in the
  // inputs; a velocity violation -> s = 0; per-joint cap also bounded by the
  // speed-up limit max_acceleration.
  const std::optional<double>& acc = limiter_.max_acceleration;
  for (const auto& group : arm_groups()) {
    std::vector<const std::string*> members;
    for (const auto& j : group)
      if (grouped.count(j)) members.push_back(&j);
    if (members.empty()) continue;
    double s = 1.0;
    std::map<std::string, double> steps;
    for (const std::string* j : members) {
      const Grouped& g = grouped.at(*j);
      const double d = std::max(g.limits->soft_min, std::min(g.target, g.limits->soft_max)) - g.ref;
      steps[*j] = d;
      if (g.violated) {
        s = 0.0;
        continue;
      }
      double cap = g.limits->max_velocity * g.dt;
      if (acc && d != 0.0) {
        const auto vit = vel_.find(*j);
        const double vprev = vit == vel_.end() ? 0.0 : vit->second;
        const double v_along = std::max(0.0, std::copysign(1.0, d) * vprev);
        cap = std::min(cap, (v_along + *acc * g.dt) * g.dt);
      }
      if (std::abs(d) > cap) s = std::min(s, cap / std::abs(d));
    }
    for (const std::string* j : members) {
      const Grouped& g = grouped.at(*j);
      const double v =
          std::max(g.limits->soft_min, std::min(g.ref + s * steps.at(*j), g.limits->soft_max));
      out_positions[*j] = v;
      vel_[*j] = (v - g.ref) / g.dt;
    }
  }

  for (const auto& [joint, value] : out_positions) prev_[joint] = {value, timestamp};
  // Joints output before but absent from this input are HELD at their last
  // output (reference timestamp not refreshed) — never dropped, never 0.
  for (const auto& [joint, ref] : prev_)
    if (out_positions.emplace(joint, ref.first).second) vel_[joint] = 0.0;  // held
  JointCommand cmd;
  cmd.timestamp = timestamp;
  cmd.positions = std::move(out_positions);
  cmd.source_frame_ts = source_frame_ts;
  last_ = cmd;
  return cmd;
}

void FilterAndLimiter::reseed(const JointMap& positions, double timestamp) {
  for (const auto& [joint, value] : positions) {
    if (!std::isfinite(value) || !limiter_.limits.count(joint)) continue;
    prev_[joint] = {value, timestamp};
    vel_[joint] = 0.0;
    if (auto it = filters_.find(joint); it != filters_.end()) it->second.reset();
  }
  // Non-finite input after a reseed holds the reseeded pose.
  JointCommand held;
  held.timestamp = timestamp;
  held.source_frame_ts = timestamp;
  for (const auto& [joint, ref] : prev_) held.positions[joint] = ref.first;
  last_ = std::move(held);
}

JointLimiterConfig default_limits_from_mechanical(
    const std::map<std::string, std::pair<double, double>>& mechanical, double factor,
    double max_velocity) {
  JointLimiterConfig cfg;
  for (const auto& [joint, lohi] : mechanical) {
    // x factor intersected with the mechanical range (as from_yaml).
    cfg.limits[joint] = JointLimits{std::max(lohi.first * factor, lohi.first),
                                    std::min(lohi.second * factor, lohi.second), max_velocity};
  }
  return cfg;
}

}  // namespace itu
