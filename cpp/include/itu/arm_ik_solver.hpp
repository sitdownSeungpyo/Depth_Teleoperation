// ArmIkSolver — what ControlPipeline Mode N (numik) needs from the robot model.
// RobotModel (itu_numik, MuJoCo) implements it; itu_app depends only on this
// header, so the app library still builds without ITU_BUILD_NUMIK and tests can
// substitute a fake solver (IK failure / non-finite output paths).
#pragma once

#include "itu/types.hpp"

#include <Eigen/Core>
#include <map>
#include <optional>
#include <string>
#include <utility>

namespace itu {

class ArmIkSolver {
 public:
  virtual ~ArmIkSolver() = default;

  // True when `side` ("right" / "left") is configured.
  virtual bool has_arm(const std::string& side) const = 0;

  // Warm start: set every IK-actuated joint's position to seed[canonical name]
  // (canonical = without a "_joint" suffix), or the model's rest value for
  // joints missing from `seed`, then recompute kinematics. Called once per
  // frame before solve_arm, with the last FILTERED command.
  virtual void set_seed(const JointMap& seed) = 0;

  // Solve one arm from operator torso-frame points (m). Returns
  // {full joint name: angle}, or nullopt if a direction is degenerate.
  virtual std::optional<JointMap> solve_arm(const std::string& side,
                                            const Eigen::Vector3d& op_shoulder,
                                            const Eigen::Vector3d& op_elbow,
                                            const Eigen::Vector3d& op_wrist) = 0;

  // IK joint limits by canonical joint name -> (lo, hi) (robot.joint_limits /
  // model ranges): what the self-collision avoidance keeps in Mode N
  // (TeleopStep._avoid_limits). Default (test fakes): none.
  virtual std::map<std::string, std::pair<double, double>> joint_limits() const { return {}; }
};

}  // namespace itu
