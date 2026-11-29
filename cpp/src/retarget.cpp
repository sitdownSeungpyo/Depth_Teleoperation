#include "itu/retarget.hpp"

#include "itu/mathutil.hpp"

#include <Eigen/Geometry>  // Vector3d::cross
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace itu {

namespace {
constexpr double kEps = 1e-6;
constexpr double kPi = 3.14159265358979323846;
constexpr double kSingularEps = 1e-9;     // SINGULAR_EPS
constexpr double kElbowPlaneCone = 0.1;   // ELBOW_PLANE_CONE
constexpr double kRestOffsetMaxStd = 0.15;  // REST_OFFSET_MAX_STD (rad)
const Eigen::Vector3d kRestDir(0.0, -1.0, 0.0);

// One arm's joint axes in the torso frame T at the zero pose. Mirrors ArmChain.
struct ArmChain {
  Eigen::Vector3d pitch, roll, yaw, elbow, wrist_yaw, wrist_pitch, palm_across;
  double pitch_lo;
};

struct ModelKinematics {
  ArmChain right, left;
  double head_pitch_sign;
};

const ModelKinematics& kinematics_for(const std::string& name) {
  using V = Eigen::Vector3d;
  // Mirrors core/retarget.py KINEMATICS (axes read from the MJCF files).
  static const ModelKinematics kUpperbodySim{
      {V(0, -1, 0), V(0, 0, 1), V(0, -1, 0), V(-1, 0, 0), V(0, -1, 0), V(-1, 0, 0), V(1, 0, 0),
       -0.75 * kPi},
      {V(0, 1, 0), V(0, 0, -1), V(0, -1, 0), V(-1, 0, 0), V(0, -1, 0), V(-1, 0, 0), V(-1, 0, 0),
       -0.75 * kPi},
      -1.0};
  static const ModelKinematics kUbp{
      {V(1, 0, 0), V(0, 0, 1), V(0, 1, 0), V(-1, 0, 0), V(0, 1, 0), V(-1, 0, 0), V(1, 0, 0),
       -1.25 * kPi},
      {V(1, 0, 0), V(0, 0, -1), V(0, 1, 0), V(-1, 0, 0), V(0, 1, 0), V(-1, 0, 0), V(-1, 0, 0),
       -1.25 * kPi},
      1.0};
  if (name == "ubp") return kUbp;
  if (name == "upperbody_sim") return kUpperbodySim;
  throw std::invalid_argument("unknown retarget kinematics '" + name +
                              "'; known: ['ubp', 'upperbody_sim']");
}

// Rodrigues rotation about a unit axis (I + sin K + (1 - cos) K^2, as _rot).
Eigen::Matrix3d rot(const Eigen::Vector3d& a, double angle) {
  Eigen::Matrix3d k;
  k << 0.0, -a.z(), a.y(), a.z(), 0.0, -a.x(), -a.y(), a.x(), 0.0;
  return Eigen::Matrix3d::Identity() + std::sin(angle) * k + (1.0 - std::cos(angle)) * (k * k);
}

// Angle rotating a onto b about axis (a, b perpendicular to it).
double signed_angle(const Eigen::Vector3d& a, const Eigen::Vector3d& b, const Eigen::Vector3d& axis) {
  return std::atan2(a.cross(b).dot(axis), a.dot(b));
}

// (pitch, roll) with Rot(a1, pitch) Rot(a2, roll) d0 == u (u unit).
std::pair<double, double> shoulder_angles(const Eigen::Vector3d& u, const ArmChain& c) {
  const Eigen::Vector3d& a1 = c.pitch;
  const Eigen::Vector3d b = c.roll.cross(kRestDir);
  const double k = u.dot(a1);
  const double s_d = kRestDir.dot(a1);
  double roll;
  Eigen::Vector3d ref;
  if (std::abs(s_d) > 0.5) {  // pitch axis parallel to the rest arm (upperbody_sim)
    roll = mathutil::safe_arccos(k / s_d);
    ref = b;
  } else {  // pitch axis parallel to b (ubp)
    roll = std::asin(std::clamp(k / b.dot(a1), -1.0, 1.0));
    ref = kRestDir;
  }
  const Eigen::Vector3d perp = u - k * a1;
  const double pitch = perp.norm() < kSingularEps ? 0.0 : signed_angle(ref, perp, a1);
  return {mathutil::wrap_from(pitch, c.pitch_lo), roll};
}

struct ArmAngles {
  double pitch, roll, sh_yaw, elbow;
  Eigen::Matrix3d r_fore;
};

ArmAngles arm_angles(const Eigen::Vector3d& u, const Eigen::Vector3d& f, const ArmChain& c) {
  ArmAngles out;
  std::tie(out.pitch, out.roll) = shoulder_angles(u, c);
  const Eigen::Matrix3d r12 = rot(c.pitch, out.pitch) * rot(c.roll, out.roll);
  const Eigen::Vector3d yaw_axis = r12 * c.yaw;
  const Eigen::Vector3d e0 = r12 * c.elbow;
  out.elbow = mathutil::safe_arccos(u.dot(f));
  Eigen::Vector3d e = u.cross(f);
  const double n = e.norm();
  if (n < kElbowPlaneCone) e = e + (kElbowPlaneCone - n) * e0;  // straight arm -> yaw-0 plane
  out.sh_yaw = e.norm() < kSingularEps ? 0.0 : signed_angle(e0, e, yaw_axis);
  out.r_fore = r12 * rot(c.yaw, out.sh_yaw) * rot(c.elbow, out.elbow);
  return out;
}

std::pair<double, double> wrist_angles(const Eigen::Vector3d& f, const Eigen::Matrix3d& r_fore,
                                       const Eigen::Vector3d& hand_dir,
                                       const Eigen::Vector3d& palm_across, const ArmChain& c) {
  const Eigen::Vector3d w5 = r_fore * c.wrist_yaw;
  const Eigen::Vector3d p0 = r_fore * c.palm_across;
  const Eigen::Vector3d p_perp = palm_across - palm_across.dot(f) * f;
  const double w_yaw = p_perp.norm() < kSingularEps ? 0.0 : signed_angle(p0, p_perp, w5);
  const Eigen::Vector3d w6 = rot(w5, w_yaw) * (r_fore * c.wrist_pitch);
  const double w_pitch = signed_angle(f, hand_dir - hand_dir.dot(w6) * w6, w6);
  return {w_yaw, w_pitch};
}

// Look up a keypoint; nullopt if absent.
std::optional<Eigen::Vector3d> get_kp(const KeypointMap& kp, const std::string& name) {
  auto it = kp.find(name);
  if (it == kp.end()) return std::nullopt;
  return it->second;
}

// sqrt(-2 ln R), R = mean resultant length (inf when the mean is undefined).
double circular_std(const std::vector<double>& values) {
  if (values.empty()) return std::numeric_limits<double>::infinity();
  double s = 0.0, c = 0.0;
  for (double a : values) {
    s += std::sin(a);
    c += std::cos(a);
  }
  s /= static_cast<double>(values.size());
  c /= static_cast<double>(values.size());
  const double r = std::hypot(s, c);
  if (r < 1e-12) return std::numeric_limits<double>::infinity();
  return std::sqrt(std::max(0.0, -2.0 * std::log(std::min(r, 1.0))));
}

bool is_rest_offset_joint(const std::string& j) {
  return j == "r_elbow" || j == "l_elbow" || j == "r_wrist_pitch" || j == "l_wrist_pitch";
}
}  // namespace

void check_kinematics(const std::string& name) { (void)kinematics_for(name); }

Calibration Calibration::from_tpose_frames(const std::vector<AlignedFrame>& frames) {
  std::vector<double> lengths;
  for (const auto& frame : frames) {
    for (Side side : {Side::Left, Side::Right}) {
      const std::string s = side_name(side);
      const Eigen::Vector3d shoulder = frame.keypoints.at(s + "_shoulder");
      const Eigen::Vector3d wrist = frame.keypoints.at(s + "_wrist");
      lengths.push_back((wrist - shoulder).norm());
    }
  }
  if (lengths.empty()) throw SingularConfigurationError("calibration received no frames");
  Calibration c;
  c.operator_arm_length = mathutil::mean(lengths);
  return c;
}

JointMap retarget_arm(const AlignedFrame& aligned, Side side, const RobotGeometry& robot,
                      const Calibration& calibration, bool /*decouple_pitch_elbow*/) {
  const ModelKinematics& kin = kinematics_for(robot.kinematics);
  const ArmChain& chain = side == Side::Right ? kin.right : kin.left;
  const std::string s = side_name(side);
  const Eigen::Vector3d shoulder = aligned.keypoints.at(s + "_shoulder");
  const Eigen::Vector3d elbow = aligned.keypoints.at(s + "_elbow");
  const Eigen::Vector3d wrist = aligned.keypoints.at(s + "_wrist");

  if (elbow.norm() < kEps || wrist.norm() < kEps)
    throw SingularConfigurationError(s + " elbow/wrist keypoint missing (zero vector)");

  const auto u = mathutil::safe_normalize(elbow - shoulder);
  const auto f = mathutil::safe_normalize(wrist - elbow);
  if (!u || !f || (wrist - shoulder).norm() < kEps)
    throw SingularConfigurationError("degenerate " + s + " arm geometry");

  const ArmAngles a = arm_angles(*u, *f, chain);

  const std::string prefix = side_prefix(side);
  const auto& offsets = calibration.rest_offsets;
  auto out_val = [&](const std::string& name, double raw, double lo = -kPi) {
    double off = 0.0;
    if (auto it = offsets.find(name); it != offsets.end()) off = it->second;
    return mathutil::wrap_from(raw - off, lo);
  };

  JointMap out;
  out[prefix + "_shoulder_pitch"] = out_val(prefix + "_shoulder_pitch", a.pitch, chain.pitch_lo);
  out[prefix + "_shoulder_roll"] = out_val(prefix + "_shoulder_roll", a.roll);
  out[prefix + "_elbow"] = out_val(prefix + "_elbow", a.elbow);
  out[prefix + "_shoulder_yaw"] = out_val(prefix + "_shoulder_yaw", a.sh_yaw);

  auto hm = get_kp(aligned.keypoints, s + "_hand_middle_mcp");
  auto hi = get_kp(aligned.keypoints, s + "_hand_index_mcp");
  auto hp = get_kp(aligned.keypoints, s + "_hand_pinky_mcp");
  if (hm && hi && hp && (*hm - wrist).norm() > 1e-4) {
    const auto hand_dir = mathutil::safe_normalize(*hm - wrist, 1e-4);
    const auto palm = mathutil::safe_normalize(*hi - *hp, 1e-4);
    double w_yaw = 0.0, w_pitch = 0.0;
    if (hand_dir && palm) std::tie(w_yaw, w_pitch) = wrist_angles(*f, a.r_fore, *hand_dir, *palm, chain);
    out[prefix + "_wrist_yaw"] = out_val(prefix + "_wrist_yaw", w_yaw);
    out[prefix + "_wrist_pitch"] = out_val(prefix + "_wrist_pitch", w_pitch);
  }
  return out;
}

JointMap retarget_full_upper_body(const AlignedFrame& aligned, const RobotGeometry& robot,
                                  const Calibration& calibration, bool decouple_pitch_elbow) {
  JointMap out;
  for (Side side : {Side::Right, Side::Left}) {
    try {
      JointMap arm = retarget_arm(aligned, side, robot, calibration, decouple_pitch_elbow);
      for (auto& [k, v] : arm) out[k] = v;
    } catch (const SingularConfigurationError&) {
      // skip the failing arm; downstream filter holds its previous value.
    }
  }
  out["torso_yaw"] = aligned.rpy[2];
  // + 0.0: no -0.0 from a negative sign times a zero lean.
  out["head_pitch"] = kinematics_for(robot.kinematics).head_pitch_sign * aligned.rpy[1] + 0.0;
  // Passthrough defaults for joints the decomposition can't compute this frame.
  for (const char* j : {"r_shoulder_yaw", "l_shoulder_yaw", "r_wrist_yaw", "l_wrist_yaw",
                        "r_wrist_pitch", "l_wrist_pitch", "neck_yaw"}) {
    out.emplace(j, 0.0);  // setdefault: only inserts if absent
  }
  return out;
}

double estimate_arm_length(const KeypointMap& keypoints) {
  std::vector<double> lengths;
  for (Side side : {Side::Left, Side::Right}) {
    const std::string s = side_name(side);
    const Eigen::Vector3d shoulder = keypoints.at(s + "_shoulder");
    const Eigen::Vector3d wrist = keypoints.at(s + "_wrist");
    lengths.push_back((wrist - shoulder).norm());
  }
  return mathutil::mean(lengths);
}

void CalibrationCollector::push(const AlignedFrame& frame) {
  buf_.push_back(frame);
  while (static_cast<int>(buf_.size()) > target_) buf_.pop_front();
}

Calibration CalibrationCollector::finalise(const std::optional<RobotGeometry>& robot,
                                           bool decouple_pitch_elbow) {
  if (!ready())
    throw SingularConfigurationError("need " + std::to_string(target_) + " frames, have " +
                                     std::to_string(buf_.size()));
  std::vector<AlignedFrame> frames(buf_.begin(), buf_.end());
  Calibration cal = Calibration::from_tpose_frames(frames);
  if (!robot) return cal;

  // Auto rest offsets: elbow / wrist pitch only, each when well-conditioned
  // (>= half the frames, circular std <= kRestOffsetMaxStd). Mirrors Python.
  Calibration temp;
  temp.operator_arm_length = cal.operator_arm_length;
  std::map<std::string, std::vector<double>> accum;
  for (const auto& frame : frames) {
    for (Side side : {Side::Right, Side::Left}) {
      JointMap angles;
      try {
        angles = retarget_arm(frame, side, *robot, temp, decouple_pitch_elbow);
      } catch (const SingularConfigurationError&) {
        continue;
      }
      for (const auto& [joint, value] : angles)
        if (is_rest_offset_joint(joint)) accum[joint].push_back(value);
    }
  }
  const std::size_t min_count = (frames.size() + 1) / 2;
  for (const auto& [joint, values] : accum) {
    if (values.size() >= min_count && circular_std(values) <= kRestOffsetMaxStd)
      cal.rest_offsets[joint] = mathutil::circular_mean(values);
  }
  return cal;
}

}  // namespace itu
