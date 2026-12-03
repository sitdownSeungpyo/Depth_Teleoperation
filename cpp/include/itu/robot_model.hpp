// Robot-model adapter — loads a MuJoCo model, measures link lengths, turns
// operator keypoints into elbow/wrist IK targets. Mirrors core/robot_model.py.
#pragma once

#include "itu/arm_ik_solver.hpp"
#include "itu/numik.hpp"
#include "itu/types.hpp"

#include <yaml-cpp/yaml.h>

#include <Eigen/Core>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace itu {

struct ArmConfig {
  std::vector<std::string> joints;
  std::string shoulder_body;
  std::string elbow_body;
  std::string wrist_body;
};

struct IkParams {
  double damping = 0.08;
  int max_iters = 16;
  double pos_tol = 2e-3;
  double step_clip = 0.35;
  double max_target_step_m = 0.0;
};

struct RobotConfig {
  std::string model_path;
  Eigen::Matrix3d operator_to_robot_R = Eigen::Matrix3d::Identity();
  IkParams ik;
  std::map<std::string, std::pair<double, double>> joint_limits;  // canonical/full -> (lo,hi)
  std::map<std::string, ArmConfig> arms;                          // "right" / "left"
};

// RobotConfig from a config's `robot:` section (core/robot_model.py keys and
// defaults: operator_to_robot_R identity, ik.* = IkParams defaults,
// joint_limits empty). model_path is used as given (relative = cwd).
// Throws std::runtime_error on a missing / malformed key.
RobotConfig robot_config_from_yaml(const YAML::Node& robot);

// Shortest link (shoulder->elbow, elbow->wrist at the rest pose) RobotModel
// accepts (Python core/robot_model.py MIN_LINK_LENGTH_M).
inline constexpr double kMinLinkLengthM = 1e-6;

class RobotModel final : public ArmIkSolver {
 public:
  explicit RobotModel(const RobotConfig& cfg);
  ~RobotModel() override;
  RobotModel(const RobotModel&) = delete;
  RobotModel& operator=(const RobotModel&) = delete;

  // {canonical_joint_name: angle} over all model joints.
  JointMap joint_qpos() const;

  // Solve one arm. Operator points are in the torso frame (meters). Targets are
  // placed at the robot's own link lengths along the operator directions.
  // Returns nullopt if a direction is degenerate.
  std::optional<JointMap> solve_arm(const std::string& side, const Eigen::Vector3d& op_shoulder,
                                    const Eigen::Vector3d& op_elbow,
                                    const Eigen::Vector3d& op_wrist) override;

  bool has_arm(const std::string& side) const override { return arms_.count(side) != 0; }

  // Explicit IK warm start (ArmIkSolver): each arm joint's qpos = seed[canonical]
  // or model qpos0, then mj_forward. Mirrors TeleopStep._seed_ik (Mode N).
  void set_seed(const JointMap& seed) override;

  // Every arm's IK joint limits, canonical names (ArmPositionIK lo / hi).
  std::map<std::string, std::pair<double, double>> joint_limits() const override;

  std::map<std::string, std::pair<double, double>> link_lengths() const;

  // The arm's solver (last_status / last_iters diagnostics); nullptr if absent.
  const ArmPositionIK* arm_ik(const std::string& side) const {
    const auto it = arms_.find(side);
    return it == arms_.end() ? nullptr : &it->second.ik;
  }

  const mjModel* model() const { return model_; }
  mjData* data() { return data_; }

 private:
  struct Arm {
    ArmPositionIK ik;
    double upper_len;
    double lower_len;
  };

  Eigen::Vector3d limit_step(const std::string& key, const Eigen::Vector3d& target);
  Eigen::Vector3d limit_step_on_sphere(const std::string& key, const Eigen::Vector3d& center,
                                       double radius, const Eigen::Vector3d& direction);
  void build_arms(const RobotConfig& cfg);  // ctor helper; may throw

  mjModel* model_ = nullptr;
  mjData* data_ = nullptr;
  Eigen::Matrix3d frame_R_;
  double max_target_step_ = 0.0;
  std::map<std::string, std::pair<double, double>> joint_limits_;
  std::map<std::string, Arm> arms_;
  std::map<std::string, Eigen::Vector3d> last_targets_;
};

}  // namespace itu
