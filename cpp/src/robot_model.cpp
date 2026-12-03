#include "itu/robot_model.hpp"

#include <mujoco/mujoco.h>

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace itu {

namespace {
std::string canonical(const std::string& n) {
  const std::string suffix = "_joint";
  if (n.size() > suffix.size() && n.compare(n.size() - suffix.size(), suffix.size(), suffix) == 0)
    return n.substr(0, n.size() - suffix.size());
  return n;
}

std::optional<Eigen::Vector3d> unit(const Eigen::Vector3d& v) {
  const double n = v.norm();
  if (n < 1e-9) return std::nullopt;
  return v / n;
}
YAML::Node child(const YAML::Node& n, const char* key) {
  if (!n.IsDefined() || !n.IsMap()) return YAML::Node();
  const YAML::Node c = n[key];
  return c.IsDefined() ? c : YAML::Node();
}

bool present(const YAML::Node& n) { return n.IsDefined() && !n.IsNull(); }

template <typename T>
T as(const YAML::Node& n, const std::string& path) {
  try {
    return n.as<T>();
  } catch (const YAML::Exception&) {
    throw std::runtime_error("config: robot." + path + " has the wrong type");
  }
}

template <typename T>
T get_or(const YAML::Node& n, const char* key, T dflt, const std::string& path) {
  const YAML::Node c = child(n, key);
  return present(c) ? as<T>(c, path) : dflt;
}

YAML::Node require(const YAML::Node& n, const char* key, const std::string& path) {
  const YAML::Node c = child(n, key);
  if (!present(c)) throw std::runtime_error("config: missing key robot." + path);
  return c;
}
}  // namespace

RobotConfig robot_config_from_yaml(const YAML::Node& robot) {
  if (!present(robot) || !robot.IsMap())
    throw std::runtime_error("config: missing section robot (needed by numerical IK)");
  RobotConfig cfg;
  cfg.model_path = as<std::string>(require(robot, "model_path", "model_path"), "model_path");
  const YAML::Node R = child(robot, "operator_to_robot_R");
  if (present(R)) {
    if (!R.IsSequence() || R.size() != 3)
      throw std::runtime_error("config: robot.operator_to_robot_R must be 3x3");
    for (std::size_t i = 0; i < 3; ++i) {
      if (!R[i].IsSequence() || R[i].size() != 3)
        throw std::runtime_error("config: robot.operator_to_robot_R must be 3x3");
      for (std::size_t j = 0; j < 3; ++j)
        cfg.operator_to_robot_R(static_cast<int>(i), static_cast<int>(j)) =
            as<double>(R[i][j], "operator_to_robot_R");
    }
  }
  const YAML::Node ik = child(robot, "ik");
  cfg.ik.damping = get_or<double>(ik, "damping", cfg.ik.damping, "ik.damping");
  cfg.ik.max_iters = get_or<int>(ik, "max_iters", cfg.ik.max_iters, "ik.max_iters");
  cfg.ik.pos_tol = get_or<double>(ik, "pos_tol", cfg.ik.pos_tol, "ik.pos_tol");
  cfg.ik.step_clip = get_or<double>(ik, "step_clip", cfg.ik.step_clip, "ik.step_clip");
  cfg.ik.max_target_step_m =
      get_or<double>(ik, "max_target_step_m", cfg.ik.max_target_step_m, "ik.max_target_step_m");
  const YAML::Node jl = child(robot, "joint_limits");
  if (present(jl)) {
    if (!jl.IsMap()) throw std::runtime_error("config: robot.joint_limits must be a mapping");
    for (const auto& kv : jl) {
      const auto name = kv.first.as<std::string>();
      if (!kv.second.IsSequence() || kv.second.size() != 2)
        throw std::runtime_error("config: robot.joint_limits." + name + " must be [lo, hi]");
      cfg.joint_limits[name] = {as<double>(kv.second[0], "joint_limits." + name),
                                as<double>(kv.second[1], "joint_limits." + name)};
    }
  }
  const YAML::Node arms = require(robot, "arms", "arms");
  if (!arms.IsMap()) throw std::runtime_error("config: robot.arms must be a mapping");
  for (const auto& kv : arms) {
    const auto side = kv.first.as<std::string>();
    const std::string p = "arms." + side;
    ArmConfig a;
    a.joints = as<std::vector<std::string>>(require(kv.second, "joints", p + ".joints"), p + ".joints");
    a.shoulder_body =
        as<std::string>(require(kv.second, "shoulder_body", p + ".shoulder_body"), p + ".shoulder_body");
    a.elbow_body = as<std::string>(require(kv.second, "elbow_body", p + ".elbow_body"), p + ".elbow_body");
    a.wrist_body = as<std::string>(require(kv.second, "wrist_body", p + ".wrist_body"), p + ".wrist_body");
    cfg.arms[side] = std::move(a);
  }
  return cfg;
}

RobotModel::RobotModel(const RobotConfig& cfg)
    : frame_R_(cfg.operator_to_robot_R),
      max_target_step_(cfg.ik.max_target_step_m),
      joint_limits_(cfg.joint_limits) {
  // Validate before loading so a bad config cannot leak the mjModel; solve_arm
  // relies on qadr().back() (elbow joint listed last).
  for (const auto& [side, c] : cfg.arms) {
    if (c.joints.empty())
      throw std::invalid_argument("robot arm '" + side + "' has no joints configured");
  }
  if (!std::filesystem::exists(cfg.model_path))
    throw std::runtime_error("robot model not found: " + cfg.model_path);
  char error[1024] = {0};
  model_ = mj_loadXML(cfg.model_path.c_str(), nullptr, error, sizeof(error));
  if (model_ == nullptr) throw std::runtime_error(std::string("mj_loadXML failed: ") + error);
  data_ = mj_makeData(model_);
  if (data_ == nullptr) {
    mj_deleteModel(model_);
    model_ = nullptr;
    throw std::runtime_error("mj_makeData failed for " + cfg.model_path);
  }
  mj_forward(model_, data_);  // rest pose for length measurement

  // The destructor does not run if the constructor throws, so free the MuJoCo
  // model/data ourselves when arm setup fails (e.g. unknown body/joint names).
  try {
    build_arms(cfg);
  } catch (...) {
    arms_.clear();
    mj_deleteData(data_);
    data_ = nullptr;
    mj_deleteModel(model_);
    model_ = nullptr;
    throw;
  }
}

void RobotModel::build_arms(const RobotConfig& cfg) {
  for (const auto& [side, c] : cfg.arms) {
    ArmPositionIK ik(model_, c.joints, c.shoulder_body, c.elbow_body, c.wrist_body, cfg.ik.damping,
                     cfg.ik.max_iters, cfg.ik.pos_tol, cfg.ik.step_clip, &joint_limits_);
    const Eigen::Vector3d sh = ik.body_pos(data_, "shoulder");
    const Eigen::Vector3d el = ik.body_pos(data_, "elbow");
    const Eigen::Vector3d wr = ik.body_pos(data_, "wrist");
    const double upper_len = (el - sh).norm(), lower_len = (wr - el).norm();
    // A zero-length link has no direction to place a target along and divides
    // by its length in limit_step_on_sphere (hw-safety re-review #8 F4): refuse
    // the model (wrong body names, or bodies at the same rest position).
    for (const auto& [what, len] : {std::pair<const char*, double>{"upper arm", upper_len},
                                    std::pair<const char*, double>{"forearm", lower_len}}) {
      if (!(len > kMinLinkLengthM)) {
        std::ostringstream o;
        o.precision(17);
        o << "robot arm '" << side << "': " << what << " length " << len << " m <= "
          << kMinLinkLengthM << " m (check shoulder/elbow/wrist_body)";
        throw std::invalid_argument(o.str());
      }
    }
    arms_.emplace(side, Arm{std::move(ik), upper_len, lower_len});
  }
}

RobotModel::~RobotModel() {
  if (data_ != nullptr) mj_deleteData(data_);
  if (model_ != nullptr) mj_deleteModel(model_);
}

JointMap RobotModel::joint_qpos() const {
  JointMap out;
  for (int j = 0; j < model_->njnt; ++j) {
    const char* jn = mj_id2name(model_, mjOBJ_JOINT, j);
    if (jn == nullptr) continue;
    out[canonical(jn)] = data_->qpos[model_->jnt_qposadr[j]];
  }
  return out;
}

std::optional<JointMap> RobotModel::solve_arm(const std::string& side,
                                              const Eigen::Vector3d& op_shoulder,
                                              const Eigen::Vector3d& op_elbow,
                                              const Eigen::Vector3d& op_wrist) {
  auto ait = arms_.find(side);
  if (ait == arms_.end()) throw std::invalid_argument("unknown arm side: " + side);
  Arm& arm = ait->second;

  auto du = unit(frame_R_ * (op_elbow - op_shoulder));
  auto df = unit(frame_R_ * (op_wrist - op_elbow));
  if (!du || !df) return std::nullopt;

  // Seed the elbow joint with the directly-observable flex angle (lifts the arm
  // off the straight-arm singularity so DLS converges).
  const double flex = std::acos(std::clamp(du->dot(*df), -1.0, 1.0));
  const int eadr = arm.ik.qadr().back();  // elbow joint listed last (base->tip)
  const double elo = arm.ik.lo().back();
  const double ehi = arm.ik.hi().back();
  data_->qpos[eadr] = std::clamp(flex, elo, ehi);

  const Eigen::Vector3d shoulder = arm.ik.body_pos(data_, "shoulder");
  const Eigen::Vector3d elbow_target =
      limit_step_on_sphere(side + "_elbow", shoulder, arm.upper_len, *du);
  const Eigen::Vector3d wrist_target =
      limit_step_on_sphere(side + "_wrist", elbow_target, arm.lower_len, *df);
  return arm.ik.solve(data_, elbow_target, wrist_target);
}

// core/robot_model.py RobotModel._limit_step_on_sphere: same step bound as
// limit_step, but the clamped target stays at the link length from `center`
// (direction turned from the last target's toward `direction`), so the elbow /
// wrist target pair stays reachable. Chord clamp when no point of the sphere
// is within a step of the last target.
Eigen::Vector3d RobotModel::limit_step_on_sphere(const std::string& key,
                                                 const Eigen::Vector3d& center, double radius,
                                                 const Eigen::Vector3d& direction) {
  Eigen::Vector3d target = center + radius * direction;
  const double step = max_target_step_;
  auto it = last_targets_.find(key);
  if (step > 0.0 && it != last_targets_.end() && (target - it->second).norm() > step) {
    const Eigen::Vector3d off = it->second - center;
    const auto u = unit(off);
    if (u) {
      const double d = off.norm();
      // |center + radius*v - last| <= step  <=>  angle(v, u) <= acos(cos_max)
      const double cos_max = (radius * radius + d * d - step * step) / (2.0 * radius * d);
      const auto w = unit(direction - direction.dot(*u) * (*u));
      if (cos_max < 1.0 && w) {
        const double th = std::acos(std::max(cos_max, -1.0));
        target = center + radius * (std::cos(th) * (*u) + std::sin(th) * (*w));
        it->second = target;
        return target;
      }
    }
  }
  return limit_step(key, target);
}

Eigen::Vector3d RobotModel::limit_step(const std::string& key, const Eigen::Vector3d& target_in) {
  Eigen::Vector3d target = target_in;
  if (max_target_step_ <= 0.0) return target;
  auto it = last_targets_.find(key);
  if (it != last_targets_.end()) {
    const Eigen::Vector3d delta = target - it->second;
    const double dist = delta.norm();
    if (dist > max_target_step_) target = it->second + delta * (max_target_step_ / dist);
  }
  last_targets_[key] = target;
  return target;
}

void RobotModel::set_seed(const JointMap& seed) {
  for (const auto& [side, arm] : arms_) {
    const auto& names = arm.ik.joint_names();
    const auto& qadr = arm.ik.qadr();
    for (std::size_t k = 0; k < names.size(); ++k) {
      const auto it = seed.find(canonical(names[k]));
      const int a = qadr[k];
      data_->qpos[a] = it != seed.end() ? it->second : model_->qpos0[a];
    }
  }
  mj_forward(model_, data_);
}

std::map<std::string, std::pair<double, double>> RobotModel::joint_limits() const {
  std::map<std::string, std::pair<double, double>> out;
  for (const auto& [side, arm] : arms_) {
    const auto& names = arm.ik.joint_names();
    for (std::size_t k = 0; k < names.size(); ++k)
      out[canonical(names[k])] = {arm.ik.lo()[k], arm.ik.hi()[k]};
  }
  return out;
}

std::map<std::string, std::pair<double, double>> RobotModel::link_lengths() const {
  std::map<std::string, std::pair<double, double>> out;
  for (const auto& [side, arm] : arms_) out[side] = {arm.upper_len, arm.lower_len};
  return out;
}

}  // namespace itu
