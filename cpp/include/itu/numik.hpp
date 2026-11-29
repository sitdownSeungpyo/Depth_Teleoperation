// Numerical task-space IK (MuJoCo damped least squares). Mirrors core/numik.py.
// Drives an arm's elbow + wrist bodies to target positions via DLS on the actual
// robot model, so Jacobians come from mujoco (no hard-coded kinematics).
#pragma once

#include "itu/types.hpp"

#include <Eigen/Core>
#include <map>
#include <string>
#include <utility>
#include <vector>

struct mjModel_;
struct mjData_;
typedef struct mjModel_ mjModel;
typedef struct mjData_ mjData;

namespace itu {

class ArmPositionIK {
 public:
  // joint_limits (optional): canonical/full joint name -> (lo, hi) in rad,
  // overriding the model's jnt_range.
  ArmPositionIK(const mjModel* model, std::vector<std::string> joint_names,
                const std::string& shoulder_body, const std::string& elbow_body,
                const std::string& wrist_body, double damping = 0.08, int max_iters = 16,
                double pos_tol = 2e-3, double step_clip = 0.35,
                const std::map<std::string, std::pair<double, double>>* joint_limits = nullptr);

  // Body origin position ("shoulder" | "elbow" | "wrist") from data->xpos.
  Eigen::Vector3d body_pos(const mjData* data, const std::string& which) const;

  // Iterate DLS from data->qpos (warm start) toward targets. Mutates data->qpos
  // for the arm joints and returns {joint_name: angle}. Mirrors
  // ArmPositionIK.solve: one deterministic +kStallNudge step when the upper arm
  // is stuck at a stationary point away from its target, and an early stop
  // when no joint moves (closest reachable pose under the limits).
  JointMap solve(mjData* data, const Eigen::Vector3d& elbow_target,
                 const Eigen::Vector3d& wrist_target) const;

  // Outcome of the last solve: "converged" (|e| < pos_tol), "stationary"
  // (closest reachable under the joint limits) or "max_iters"; and its DLS
  // iteration count. Diagnostics only.
  const std::string& last_status() const { return last_status_; }
  int last_iters() const { return last_iters_; }

  static constexpr double kStallGrad = 1e-6;       // STALL_GRAD
  static constexpr double kStallErr = 0.01;        // STALL_ERR (m): nudge only when |e_e| > it
  static constexpr double kStallNudge = 0.1;       // STALL_NUDGE (rad)
  static constexpr double kStationaryStep = 1e-5;  // STATIONARY_STEP (rad)

  // Accessors used by RobotModel (elbow seed + warm-start clamp).
  const std::vector<std::string>& joint_names() const { return joint_names_; }
  const std::vector<int>& qadr() const { return qadr_; }
  const std::vector<double>& lo() const { return lo_; }
  const std::vector<double>& hi() const { return hi_; }

 private:
  const mjModel* model_;
  std::vector<std::string> joint_names_;
  std::vector<int> qadr_;
  std::vector<int> dof_;
  std::vector<double> lo_, hi_;
  int sb_, eb_, wb_;
  double damping_;
  int max_iters_;
  double pos_tol_, step_clip_;
  mutable std::string last_status_ = "converged";
  mutable int last_iters_ = 0;
};

}  // namespace itu
