#include "itu/retarget.hpp"

#include "itu/log.hpp"
#include "itu/mathutil.hpp"

#include <Eigen/Geometry>  // Vector3d::cross
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>

namespace itu {

namespace {
constexpr double kEps = 1e-6;
constexpr double kPi = 3.14159265358979323846;
constexpr double kSingularEps = 1e-9;  // SINGULAR_EPS
// (hold, exact) singularity cones — SHOULDER_CONE / ELBOW_CONE.
constexpr double kShoulderHold = 0.02, kShoulderExact = 0.05;
constexpr double kElbowHold = 0.05, kElbowExact = 0.12;
// Straight-arm yaw reference YAW_REF_DIR (forward + up in T) / YAW_REF_CONE.
const Eigen::Vector3d kYawRefDir = Eigen::Vector3d(0.0, 1.0, 1.0) / std::sqrt(2.0);
constexpr double kYawRefCone = 0.3;
constexpr double kBranchHysteresis = 0.2;   // BRANCH_HYSTERESIS
constexpr double kBranchSwitchCone = 0.35;  // BRANCH_SWITCH_CONE
constexpr double kBranchJunction = 10.0 * kPi / 180.0;  // BRANCH_JUNCTION
constexpr double kRepMargin = kPi / 4.0;    // REP_MARGIN
constexpr double kRestOffsetMaxStd = 0.15;  // REST_OFFSET_MAX_STD (rad)
const Eigen::Vector3d kRestDir(0.0, -1.0, 0.0);

// One arm's joint axes in the torso frame T at the zero pose. Mirrors ArmChain.
struct ArmChain {
  Eigen::Vector3d pitch, roll, yaw, elbow, wrist_yaw, wrist_pitch, palm_across;
  double pitch_lo;
  double wrist_yaw_lo;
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
       -0.75 * kPi, -0.5 * kPi},
      {V(0, 1, 0), V(0, 0, -1), V(0, -1, 0), V(-1, 0, 0), V(0, -1, 0), V(-1, 0, 0), V(-1, 0, 0),
       -0.75 * kPi, -1.5 * kPi},
      -1.0};
  static const ModelKinematics kUbp{
      {V(1, 0, 0), V(0, 0, 1), V(0, 1, 0), V(-1, 0, 0), V(0, 1, 0), V(-1, 0, 0), V(1, 0, 0),
       -1.25 * kPi, -1.5 * kPi},
      {V(1, 0, 0), V(0, 0, -1), V(0, 1, 0), V(-1, 0, 0), V(0, 1, 0), V(-1, 0, 0), V(-1, 0, 0),
       -1.25 * kPi, -0.5 * kPi},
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

double smoothstep(double x) {
  x = std::min(std::max(x, 0.0), 1.0);
  return x * x * (3.0 - 2.0 * x);
}

double cone_weight(double n, double hold, double exact) {
  return smoothstep((n - hold) / (exact - hold));
}

// The representative angle + 2πk nearest ref, unless it leaves
// [-π - REP_MARGIN, π + REP_MARGIN]: then the canonical (lo, lo + 2π] one.
double near_rep(double angle, double ref, double lo = -kPi) {
  const double r = ref + mathutil::wrap_pi(angle - ref);
  return std::abs(r) <= kPi + kRepMargin ? r : mathutil::wrap_from(angle, lo);
}

// prev + w * (exact - prev) the short way round; no exact -> prev.
double blend(std::optional<double> exact, double prev, double w) {
  if (!exact) return prev;
  return prev + w * mathutil::wrap_pi(*exact - prev);
}

// Roll whose upper arm Rot(a1, pitch) Rot(a2, roll) d0 is closest to u.
double roll_for_pitch(const Eigen::Vector3d& u, const ArmChain& c, double pitch, double fallback) {
  const Eigen::Vector3d& a2 = c.roll;
  const Eigen::Vector3d v = rot(c.pitch, pitch).transpose() * u;
  const Eigen::Vector3d v_perp = v - v.dot(a2) * a2;
  if (v_perp.norm() < kSingularEps) return fallback;
  return signed_angle(kRestDir, v_perp, a2);
}

// Both (pitch, roll) branches and n = |u ⊥ pitch axis| (Python _shoulder_branches).
std::array<std::pair<double, double>, 2> shoulder_branches(const Eigen::Vector3d& u,
                                                           const ArmChain& c, double prev_pitch,
                                                           double* n_out) {
  const Eigen::Vector3d& a1 = c.pitch;
  const Eigen::Vector3d b = c.roll.cross(kRestDir);
  const double k = u.dot(a1);
  const double s_d = kRestDir.dot(a1);
  double roll, roll2;
  Eigen::Vector3d ref;
  if (std::abs(s_d) > 0.5) {  // pitch axis parallel to the rest arm (upperbody_sim)
    roll = mathutil::safe_arccos(k / s_d);
    ref = b;
    roll2 = -roll;
  } else {  // pitch axis parallel to b (ubp)
    roll = std::asin(std::clamp(k / b.dot(a1), -1.0, 1.0));
    ref = kRestDir;
    roll2 = kPi - roll;
  }
  const Eigen::Vector3d perp = u - k * a1;
  const double n = perp.norm();
  *n_out = n;
  std::optional<double> exact;
  if (n >= kSingularEps) exact = signed_angle(ref, perp, a1);
  const double w = cone_weight(n, kShoulderHold, kShoulderExact);
  const double p1 = blend(exact, prev_pitch, w);
  const double p2 = blend(exact ? std::optional<double>(*exact + kPi) : std::nullopt, prev_pitch, w);
  if (w < 1.0) {  // roll re-solved for the held pitch (Python _roll_for_pitch)
    roll = roll_for_pitch(u, c, p1, roll);
    roll2 = roll_for_pitch(u, c, p2, roll2);
  }
  return {std::make_pair(p1, roll), std::make_pair(p2, roll2)};
}

struct ArmAngles {
  double pitch, roll, sh_yaw, elbow;
  Eigen::Matrix3d r_fore;
};

// Python _arm_angles.
using Violation = std::function<double(const std::array<double, 3>&)>;

ArmAngles arm_angles(const Eigen::Vector3d& u, const Eigen::Vector3d& f, const ArmChain& c,
                     const std::optional<std::array<double, 3>>& prev,
                     const Violation& violation) {
  const double pp = prev ? (*prev)[0] : 0.0;
  const double pr = prev ? (*prev)[1] : 0.0;
  const double py = prev ? (*prev)[2] : 0.0;
  std::array<std::array<double, 3>, 2> cands;
  std::array<double, 2> flexes{};
  double n_s = 0.0;
  const auto branches = shoulder_branches(u, c, pp, &n_s);
  for (std::size_t i = 0; i < 2; ++i) {
    const double pitch = branches[i].first, roll = branches[i].second;
    const Eigen::Matrix3d r12 = rot(c.pitch, pitch) * rot(c.roll, roll);
    const Eigen::Vector3d yaw_axis = r12 * c.yaw;
    const Eigen::Vector3d e0 = r12 * c.elbow;
    // Elbow + yaw from the MODEL's upper arm (forearm FK-exact while the pitch
    // is held near the pole; Python _arm_angles).
    const Eigen::Vector3d um = r12 * kRestDir;
    flexes[i] = mathutil::safe_arccos(um.dot(f));
    const Eigen::Vector3d e = um.cross(f);
    const double n_e = e.norm();
    std::optional<double> exact;
    if (n_e >= kSingularEps) exact = signed_angle(e0, e, yaw_axis);
    const Eigen::Vector3d e_ref = um.cross(kYawRefDir);
    const double m = e_ref.norm();
    std::optional<double> ref;
    if (m >= kSingularEps) ref = signed_angle(e0, e_ref, yaw_axis);
    const double hold = blend(ref, py, smoothstep(m / kYawRefCone));
    const double yaw = blend(exact, hold, cone_weight(n_e, kElbowHold, kElbowExact));
    if (!prev)
      cands[i] = {mathutil::wrap_from(pitch, c.pitch_lo), mathutil::wrap_pi(roll), mathutil::wrap_pi(yaw)};
    else
      cands[i] = {near_rep(pitch, pp, c.pitch_lo), near_rep(roll, pr), near_rep(yaw, py)};
  }
  int pick = 0;
  if (prev) {
    double dist[2];
    for (std::size_t i = 0; i < 2; ++i)
      dist[i] = std::abs(cands[i][0] - pp) + std::abs(cands[i][1] - pr) + std::abs(cands[i][2] - py);
    // Branch the previous command is on (roll in B1's range: upperbody_sim
    // [0, π], ubp [-π/2, π/2]); switch only near the pole (Python _arm_angles).
    const double r = mathutil::wrap_pi(pr);
    const bool on_b1 = std::abs(kRestDir.dot(c.pitch)) > 0.5 ? r >= 0.0 : std::abs(r) <= kPi / 2.0;
    const int on = on_b1 ? 0 : 1;
    const int other = 1 - on;
    const bool sw = n_s < kBranchSwitchCone && dist[other] < dist[on] - kBranchHysteresis;
    pick = sw ? other : on;
  }
  if (violation) {
    // Limit-driven branch switch only without a continuity reference or near
    // the junction (both branches within kBranchJunction in joint space);
    // mid-motion the current branch saturates (Python _arm_angles; hw-safety
    // re-review #3 item 3).
    const double v[2] = {violation(cands[0]), violation(cands[1])};
    double sep = 0.0;
    for (std::size_t k = 0; k < 3; ++k)
      sep = std::max(sep, std::abs(mathutil::wrap_pi(cands[0][k] - cands[1][k])));
    const bool near = sep < kBranchJunction;
    if (v[pick] > 0.0 && v[1 - pick] < v[pick] && (!prev || near)) pick = 1 - pick;
    if (v[pick] > 0.0) {
      // At most one warning per second (control-rate path).
      static std::atomic<double> last_warn{-1e300};
      const double t = std::chrono::duration<double>(
                           std::chrono::steady_clock::now().time_since_epoch()).count();
      if (t - last_warn.load() >= 1.0) {
        last_warn.store(t);
        log_message(LogLevel::Warn, "shoulder branch outside the soft limits (" +
                                        std::to_string(v[pick]) + " rad); saturating");
      }
    }
  }
  const std::array<double, 3>& best = cands[pick];
  ArmAngles out;
  out.pitch = best[0];
  out.roll = best[1];
  out.sh_yaw = best[2];
  out.elbow = flexes[pick];
  out.r_fore = rot(c.pitch, out.pitch) * rot(c.roll, out.roll) * rot(c.yaw, out.sh_yaw) *
               rot(c.elbow, out.elbow);
  return out;
}

// Raw (wrist_yaw, wrist_pitch); retarget_arm wraps yaw at c.wrist_yaw_lo.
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
  return j == "r_elbow" || j == "l_elbow" || j == "r_wrist_pitch" || j == "l_wrist_pitch" ||
         j == "r_wrist_yaw" || j == "l_wrist_yaw";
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
                      const Calibration& calibration, bool /*decouple_pitch_elbow*/,
                      const JointMap* prev, const JointRangeMap* limits) {
  const ModelKinematics& kin = kinematics_for(robot.kinematics);
  const ArmChain& chain = side == Side::Right ? kin.right : kin.left;
  const std::string s = side_name(side);
  const auto shoulder_o = get_kp(aligned.keypoints, s + "_shoulder");
  const auto elbow_o = get_kp(aligned.keypoints, s + "_elbow");
  const auto wrist_o = get_kp(aligned.keypoints, s + "_wrist");
  if (!shoulder_o || !elbow_o || !wrist_o)  // missing arm keypoint -> unusable arm, not a crash
    throw SingularConfigurationError(s + " arm keypoint missing");
  const Eigen::Vector3d shoulder = *shoulder_o, elbow = *elbow_o, wrist = *wrist_o;

  if (elbow.norm() < kEps || wrist.norm() < kEps)
    throw SingularConfigurationError(s + " elbow/wrist keypoint missing (zero vector)");

  const auto u = mathutil::safe_normalize(elbow - shoulder);
  const auto f = mathutil::safe_normalize(wrist - elbow);
  if (!u || !f || (wrist - shoulder).norm() < kEps)
    throw SingularConfigurationError("degenerate " + s + " arm geometry");

  const std::string prefix = side_prefix(side);
  const auto& offsets = calibration.rest_offsets;
  auto off = [&](const std::string& name) {
    const auto it = offsets.find(name);
    return it == offsets.end() ? 0.0 : it->second;
  };
  const std::array<std::string, 3> names = {prefix + "_shoulder_pitch", prefix + "_shoulder_roll",
                                            prefix + "_shoulder_yaw"};
  std::optional<std::array<double, 3>> prev_raw;
  if (prev != nullptr) {
    std::array<double, 3> v{};
    bool ok = true;
    for (std::size_t i = 0; i < 3 && ok; ++i) {
      const auto it = prev->find(names[i]);
      ok = it != prev->end() && std::isfinite(it->second);
      if (ok) v[i] = it->second + off(names[i]);
    }
    if (ok) prev_raw = v;
  }

  auto out_val = [&](const std::string& name, double raw, double lo = -kPi) {
    return mathutil::wrap_from(raw - off(name), lo);
  };
  auto shoulder_val = [&](const std::string& name, double raw, double lo) {
    return prev_raw ? raw - off(name) : out_val(name, raw, lo);
  };
  Violation violation;
  if (limits != nullptr && !limits->empty()) {
    violation = [&](const std::array<double, 3>& cand) {
      const double los[3] = {chain.pitch_lo, -kPi, -kPi};
      double total = 0.0;
      for (std::size_t i = 0; i < 3; ++i) {
        const auto it = limits->find(names[i]);
        if (it == limits->end()) continue;
        const double v = shoulder_val(names[i], cand[i], los[i]);
        total += std::max({0.0, it->second.first - v, v - it->second.second});
      }
      return total;
    };
  }

  const ArmAngles a = arm_angles(*u, *f, chain, prev_raw, violation);

  JointMap out;
  out[names[0]] = shoulder_val(names[0], a.pitch, chain.pitch_lo);
  out[names[1]] = shoulder_val(names[1], a.roll, -kPi);
  // >= 0 after the rest offset; NaN propagates (nan_hold), unlike std::max.
  const double elbow_out = out_val(prefix + "_elbow", a.elbow);
  out[prefix + "_elbow"] = elbow_out < 0.0 ? 0.0 : elbow_out;
  out[names[2]] = shoulder_val(names[2], a.sh_yaw, -kPi);

  auto hm = get_kp(aligned.keypoints, s + "_hand_middle_mcp");
  auto hi = get_kp(aligned.keypoints, s + "_hand_index_mcp");
  auto hp = get_kp(aligned.keypoints, s + "_hand_pinky_mcp");
  if (hm && hi && hp && (*hm - wrist).norm() > 1e-4) {
    const auto hand_dir = mathutil::safe_normalize(*hm - wrist, 1e-4);
    const auto palm = mathutil::safe_normalize(*hi - *hp, 1e-4);
    double w_yaw = 0.0, w_pitch = 0.0;
    if (hand_dir && palm) std::tie(w_yaw, w_pitch) = wrist_angles(*f, a.r_fore, *hand_dir, *palm, chain);
    out[prefix + "_wrist_yaw"] = out_val(prefix + "_wrist_yaw", w_yaw, chain.wrist_yaw_lo);
    out[prefix + "_wrist_pitch"] = out_val(prefix + "_wrist_pitch", w_pitch);
  }
  return out;
}

JointMap retarget_full_upper_body(const AlignedFrame& aligned, const RobotGeometry& robot,
                                  const Calibration& calibration, bool decouple_pitch_elbow,
                                  const JointMap* prev, const JointRangeMap* limits) {
  JointMap out;
  for (Side side : {Side::Right, Side::Left}) {
    try {
      JointMap arm =
          retarget_arm(aligned, side, robot, calibration, decouple_pitch_elbow, prev, limits);
      for (auto& [k, v] : arm) out[k] = v;
    } catch (const SingularConfigurationError&) {
      // skip the failing arm; downstream filter holds its previous value.
    }
  }
  out["torso_yaw"] = aligned.rpy[2];
  // + 0.0: no -0.0 from a negative sign times a zero lean.
  out["head_pitch"] = kinematics_for(robot.kinematics).head_pitch_sign * aligned.rpy[1] + 0.0;
  // Unmeasured joints (failed arm, no hand) are omitted, never 0: the filter
  // holds their last value. neck_yaw has no measurement.
  out.emplace("neck_yaw", 0.0);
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

  // Auto rest offsets: elbow / wrist pitch / wrist yaw only, each when
  // well-conditioned (>= half the frames, circular std <= kRestOffsetMaxStd).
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
