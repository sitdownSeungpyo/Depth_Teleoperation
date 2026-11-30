#include "itu/mujoco_publisher.hpp"
#include "itu/robot_model.hpp"

#include "golden_common.hpp"

#include <gtest/gtest.h>

#include <chrono>
#include <stdexcept>
#include <string>
#include <thread>

using namespace itu;

namespace {
RobotConfig config_from_json(const golden::json& c) {
  RobotConfig cfg;
  cfg.model_path = golden::repo_path(c["model_path"].get<std::string>());
  const auto& R = c["operator_to_robot_R"];
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) cfg.operator_to_robot_R(i, j) = R[i][j].get<double>();
  const auto& ik = c["ik"];
  cfg.ik.damping = ik["damping"].get<double>();
  cfg.ik.max_iters = ik["max_iters"].get<int>();
  cfg.ik.pos_tol = ik["pos_tol"].get<double>();
  cfg.ik.step_clip = ik["step_clip"].get<double>();
  cfg.ik.max_target_step_m = ik["max_target_step_m"].get<double>();
  for (auto it = c["joint_limits"].begin(); it != c["joint_limits"].end(); ++it)
    cfg.joint_limits[it.key()] = {it.value()[0].get<double>(), it.value()[1].get<double>()};
  for (auto it = c["arms"].begin(); it != c["arms"].end(); ++it) {
    ArmConfig a;
    a.joints = it.value()["joints"].get<std::vector<std::string>>();
    a.shoulder_body = it.value()["shoulder_body"].get<std::string>();
    a.elbow_body = it.value()["elbow_body"].get<std::string>();
    a.wrist_body = it.value()["wrist_body"].get<std::string>();
    cfg.arms[it.key()] = std::move(a);
  }
  return cfg;
}
}  // namespace

// Iterative DLS solved through the same MuJoCo lib version on both sides, so the
// only cross-implementation difference is the 6x6 linear solve (LAPACK gesv vs
// Eigen partialPivLu); 1e-6 comfortably covers that.
constexpr double kTol = 1e-6;

TEST(NumIK, SolveArmSequenceGolden) {
  LOAD_GOLDEN_OR_SKIP("numik.json", data);
  RobotConfig cfg = config_from_json(data["config"]);
  RobotModel rm(cfg);

  // Link lengths measured from the model must match the Python reference.
  for (auto it = data["link_lengths"].begin(); it != data["link_lengths"].end(); ++it) {
    auto ll = rm.link_lengths().at(it.key());
    EXPECT_NEAR(ll.first, it.value()[0].get<double>(), 1e-9) << it.key() << " upper";
    EXPECT_NEAR(ll.second, it.value()[1].get<double>(), 1e-9) << it.key() << " lower";
  }

  // Replay the call sequence in order (warm-start makes order significant).
  int i = 0;
  for (const auto& call : data["calls"]) {
    const std::string side = call["side"].get<std::string>();
    auto sol = rm.solve_arm(side, golden::vec3(call["shoulder"]), golden::vec3(call["elbow"]),
                            golden::vec3(call["wrist"]));
    if (call["expected"].is_null()) {
      EXPECT_FALSE(sol.has_value()) << "call " << i;
    } else {
      ASSERT_TRUE(sol.has_value()) << "call " << i;
      const auto& expected = call["expected"];
      ASSERT_EQ(sol->size(), expected.size()) << "call " << i;
      for (auto it = expected.begin(); it != expected.end(); ++it) {
        ASSERT_TRUE(sol->count(it.key())) << "call " << i << " missing " << it.key();
        EXPECT_NEAR((*sol)[it.key()], it.value().get<double>(), kTol)
            << "call " << i << " joint " << it.key();
      }
      if (call.contains("status"))
        EXPECT_EQ(rm.arm_ik(side)->last_status(), call["status"].get<std::string>()) << "call " << i;
    }
    ++i;
  }
}

TEST(NumIK, EmptyArmJointsThrows) {
  RobotConfig cfg;
  cfg.model_path = "unused-validation-happens-first.xml";
  ArmConfig arm;
  arm.shoulder_body = "s";
  arm.elbow_body = "e";
  arm.wrist_body = "w";
  cfg.arms["right"] = arm;  // joints left empty
  EXPECT_THROW(RobotModel rm(cfg), std::invalid_argument);
}

TEST(NumIK, BadBodyNameThrowsWithoutLeak) {
  LOAD_GOLDEN_OR_SKIP("numik.json", data);
  RobotConfig cfg = config_from_json(data["config"]);
  ASSERT_FALSE(cfg.arms.empty());
  cfg.arms.begin()->second.wrist_body = "no_such_body";
  // ArmPositionIK throws after the model is loaded; the ctor must free it and
  // rethrow (leak itself is not observable here; this pins the error path).
  EXPECT_THROW(RobotModel rm(cfg), std::invalid_argument);
}

// hw-safety re-review #8 F4 (Python test_hw_safety_rr9 test_f4_*): a zero
// link length (elbow body = shoulder body, or wrist = elbow) is refused at init
// (before: accepted; the sphere limiter then divided by it).
TEST(NumIK, Rr9ZeroLengthLinkIsRefused) {
  LOAD_GOLDEN_OR_SKIP("numik.json", data);
  const RobotConfig good = config_from_json(data["config"]);
  ASSERT_FALSE(good.arms.empty());
  EXPECT_NO_THROW(RobotModel rm(good));
  for (const char* which : {"upper arm", "forearm"}) {
    RobotConfig cfg = good;
    ArmConfig& arm = cfg.arms.begin()->second;
    if (std::string(which) == "upper arm")
      arm.elbow_body = arm.shoulder_body;
    else
      arm.wrist_body = arm.elbow_body;
    try {
      RobotModel rm(cfg);
      ADD_FAILURE() << "no throw: " << which;
    } catch (const std::invalid_argument& e) {
      EXPECT_NE(std::string(e.what()).find(std::string(which) + " length"), std::string::npos)
          << e.what();
    }
  }
}

TEST(MuJoCoPublisher, DoubleStartIsIdempotentAndRestartReloads) {
  LOAD_GOLDEN_OR_SKIP("numik.json", data);
  const std::string model_path =
      golden::repo_path(data["config"]["model_path"].get<std::string>());
  MuJoCoPublisher pub(model_path, /*rate_hz=*/100);
  JointCommand c;
  c.timestamp = perf_now_seconds();
  c.positions = {{"__none__", 0.0}};  // no matching actuator; still steps the sim
  pub.set_target(c);

  pub.start();
  EXPECT_EQ(pub.load_count(), 1);
  const auto names = pub.actuator_names();
  EXPECT_FALSE(names.empty());
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  const double t1 = pub.sim_time();
  EXPECT_GT(t1, 0.0);

  pub.start();  // no-op while running: no reload, sim state keeps advancing
  EXPECT_EQ(pub.load_count(), 1);
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  EXPECT_GT(pub.sim_time(), t1);  // a reload would have reset data->time to 0
  pub.stop();

  pub.start();  // restart after stop reloads (old model/data freed first)
  EXPECT_EQ(pub.load_count(), 2);
  EXPECT_EQ(pub.actuator_names(), names);
  EXPECT_FALSE(pub.current_joint_state().empty());
  pub.stop();
}

TEST(MuJoCoPublisher, MissingModelThrows) {
  MuJoCoPublisher pub("definitely/not/a/model.xml");
  EXPECT_THROW(pub.start(), std::runtime_error);
}
