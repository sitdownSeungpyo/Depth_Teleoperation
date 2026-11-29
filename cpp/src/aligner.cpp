#include "itu/aligner.hpp"

#include "itu/mathutil.hpp"

#include <Eigen/Geometry>  // Vector3d::cross
#include <algorithm>       // std::clamp
#include <cmath>

namespace itu {

namespace {

// Proper rotation with columns (right, up, back), back = right x up. Throws
// AlignmentError on a non-finite or rank-deficient basis (as Python).
Eigen::Matrix3d torso_basis(const Eigen::Vector3d& right, const Eigen::Vector3d& up) {
  const Eigen::Vector3d w = right.cross(up);
  if (!w.allFinite()) throw AlignmentError("operator basis is non-finite");
  if (right.norm() < 1e-6 || up.norm() < 1e-6 || w.norm() < 1e-6)
    throw AlignmentError("operator basis is rank-deficient (degenerate pose)");
  Eigen::Matrix3d m;
  m.col(0) = right / right.norm();
  m.col(1) = up / up.norm();
  m.col(2) = w / w.norm();
  return mathutil::closest_rotation(m);
}

double conf_or(const SkeletonFrame& f, const std::string& name, double fallback) {
  const auto it = f.confidence.find(name);
  return it == f.confidence.end() ? fallback : it->second;
}

// Present, finite, not rejected (confidence 0) and not the [0,0,0] trackers
// write for a rejected keypoint. Mirrors _usable.
bool usable(const SkeletonFrame& f, const std::string& name) {
  const auto it = f.keypoints.find(name);
  if (it == f.keypoints.end() || conf_or(f, name, 1.0) <= 0.0) return false;
  return it->second.allFinite() && it->second.norm() >= 1e-6;
}

}  // namespace

Eigen::Vector3d rpy_from_rotation(const Eigen::Matrix3d& r) {
  // R = R_y(yaw) · R_x(-pitch) · R_z(roll) in the (right, up, back) frame.
  const double back_tilt = std::asin(-std::clamp(r(1, 2), -1.0, 1.0));
  const double cp = std::cos(back_tilt);
  double roll, yaw;
  if (std::abs(cp) < 1e-6) {
    // Gimbal lock at pitch = ±π/2 — yaw underdetermined; fold into roll.
    roll = std::atan2(-r(0, 1), r(0, 0));
    yaw = 0.0;
  } else {
    roll = std::atan2(r(1, 0), r(1, 1));
    yaw = std::atan2(r(0, 2), r(2, 2));
  }
  return Eigen::Vector3d(roll, -back_tilt + 0.0, yaw);
}

AlignedFrame align_to_torso(const SkeletonFrame& frame, std::optional<Eigen::Vector3d> gravity_up) {
  std::vector<std::string> required = {"left_shoulder", "right_shoulder"};
  if (!gravity_up.has_value()) required.emplace_back("head");
  for (const auto& name : required) {
    if (frame.keypoints.find(name) == frame.keypoints.end())
      throw AlignmentError("missing required keypoint: " + name);
  }
  for (const auto& name : required) {
    if (!frame.keypoints.at(name).allFinite())
      throw AlignmentError("non-finite required keypoint: " + name);
  }
  for (const auto& name : required) {
    if (!usable(frame, name))
      throw AlignmentError("rejected required keypoint (confidence 0 / zero vector): " + name);
  }

  const Eigen::Vector3d ls = frame.keypoints.at("left_shoulder");
  const Eigen::Vector3d rs = frame.keypoints.at("right_shoulder");

  // Body axis (head - mid_hip, seated fallback head - mid_shoulder): required
  // without gravity_up, best effort with it.
  std::optional<Eigen::Vector3d> body_up;
  if (!gravity_up.has_value() || usable(frame, "head")) {
    const Eigen::Vector3d head = frame.keypoints.at("head");
    for (const char* n : {"left_hip", "right_hip"}) {
      const auto it = frame.keypoints.find(n);
      if (it != frame.keypoints.end() && conf_or(frame, n, 0.0) > 0.0 && !it->second.allFinite())
        throw AlignmentError(std::string("non-finite keypoint with confidence > 0: ") + n);
    }
    bool hips_present = true;
    for (const char* n : {"left_hip", "right_hip"}) {
      const auto it = frame.keypoints.find(n);
      hips_present = hips_present && it != frame.keypoints.end() && conf_or(frame, n, 0.0) > 0.0 &&
                     it->second.norm() >= 1e-6;
    }
    if (hips_present) {
      const Eigen::Vector3d mid_hip =
          0.5 * (frame.keypoints.at("left_hip") + frame.keypoints.at("right_hip"));
      body_up = head - mid_hip;
    } else {
      body_up = head - 0.5 * (ls + rs);
    }
  }

  Eigen::Vector3d v, ref_up;
  if (gravity_up.has_value()) {
    v = *gravity_up;  // gravity-aligned: ignore operator body tilt for the keypoints.
    ref_up = v;
  } else {
    v = *body_up;
    ref_up = Eigen::Vector3d(0.0, -1.0, 0.0);  // no gravity reference: level camera
  }

  // A NaN never reaches the SVD in closest_rotation: non-finite hips /
  // gravity_up (or an overflowing basis) -> AlignmentError, as in Python.
  if (!v.allFinite()) throw AlignmentError("operator basis is non-finite");
  const Eigen::Vector3d u = rs - ls;  // right: across shoulders
  const Eigen::Matrix3d r = torso_basis(u, v);

  Eigen::Matrix3d r_body = r;
  if (gravity_up.has_value() && body_up.has_value() && body_up->allFinite()) {
    try {
      r_body = torso_basis(u, *body_up);
    } catch (const AlignmentError&) {
      r_body = r;
    }
  }
  const Eigen::Vector3d up_n = ref_up / ref_up.norm();
  Eigen::Vector3d right_n = up_n.cross(Eigen::Vector3d(0.0, 0.0, 1.0));  // up x back(cam +z)
  if (right_n.norm() < 1e-6) {  // camera looking straight up/down
    const Eigen::Vector3d nr(-1.0, 0.0, 0.0);
    right_n = nr - nr.dot(up_n) * up_n;
  }
  const Eigen::Matrix3d neutral = torso_basis(right_n, up_n);

  // T = diag(1, 1, -1) · (proper torso frame): +x right, +y up, +z FORWARD.
  Eigen::Matrix3d to_t = r.transpose();
  to_t.row(2) *= -1.0;
  AlignedFrame out;
  out.rotation = r;
  out.rpy = rpy_from_rotation(neutral.transpose() * r_body);
  for (const auto& [name, p] : frame.keypoints) out.keypoints[name] = to_t * p;
  return out;
}

}  // namespace itu
