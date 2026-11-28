// ControlPipeline Mode N (numik; mirror of TeleopStep(mode="numik")):
// explicit IK warm start (seed = last FILTERED command), nan_hold before the
// solver, IK failure handling (degenerate arm skipped / none -> retarget_err,
// non-finite output -> nan_hold) with a fake ArmIkSolver (no MuJoCo), and, with
// ITU_HAVE_NUMIK, the same coupling on the real RobotModel. Equivalence with
// the Python reference is ctest e2e.numik.* (run_e2e.py --mode numik).
#include "itu/config.hpp"
#include "itu/control_pipeline.hpp"
#include "itu/replay_source.hpp"
#ifdef ITU_HAVE_NUMIK
#include "itu/robot_model.hpp"

#include <mujoco/mujoco.h>
#endif

#include "log_capture.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <functional>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

using namespace itu;
using Stage = StepResult::Stage;
using itu::test_support::LogCapture;

namespace {

const std::string kRepo = GOLDEN_REPO_ROOT;
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

class SpySafety : public SafetyCalls {
 public:
  void update(const JointCommand& c, double) override {
    calls.push_back("update");
    updates.push_back(c);
  }
  void note_alive() override { calls.push_back("note_alive"); }
  void trigger_estop(const std::string& reason) override {
    calls.push_back("trigger_estop:" + reason);
  }
  std::vector<std::string> calls;
  std::vector<JointCommand> updates;
};

class FakeSolver final : public ArmIkSolver {
 public:
  bool has_arm(const std::string&) const override { return true; }
  void set_seed(const JointMap& s) override { seeds.push_back(s); }
  std::optional<JointMap> solve_arm(const std::string& side, const Eigen::Vector3d&,
                                    const Eigen::Vector3d&, const Eigen::Vector3d&) override {
    sides.push_back(side);
    return answer(side, frame);
  }
  std::function<std::optional<JointMap>(const std::string&, int)> answer;
  int frame = 0;
  std::vector<JointMap> seeds;
  std::vector<std::string> sides;
};

std::vector<SkeletonFrame> frames_of(const std::string& rel) {
  const ReplayData d = load_replay(kRepo + rel);
  std::vector<SkeletonFrame> out;
  for (const auto& it : d.items)
    if (it.kind == ReplayItem::Kind::Frame) out.push_back(it.frame.frame);
  return out;
}

// A moving answer, so the OneEuro filter output differs from the raw IK output.
std::optional<JointMap> moving(const std::string& side, int k) {
  const std::string p = side == "right" ? "r" : "l";
  return JointMap{{p + "_shoulder_pitch_joint", 0.02 * k}, {p + "_elbow_joint", 0.5 + 0.01 * k}};
}

}  // namespace

TEST(ControlPipelineNumik, SeedIsLastFilteredCommandAndNoCalibration) {
  LogCapture logs;
  SpySafety spy;
  FakeSolver ik;
  ik.answer = moving;
  ControlPipeline pipe(ControlPipelineConfig::from_yaml(load_config(kRepo + "/config/default.yaml")),
                       spy, &ik);
  ASSERT_TRUE(pipe.numik());
  pipe.start(0.0);
  const auto frames = frames_of("/tests/fixtures/arm_circle.jsonl");
  ASSERT_GE(frames.size(), 20u);
  JointMap union_filtered;
  bool raw_ne_filtered = false;
  for (int k = 0; k < 20; ++k) {
    SCOPED_TRACE("frame " + std::to_string(k));
    ik.frame = k;
    const StepResult r = pipe.on_frame(frames[k], frames[k].timestamp, std::nullopt);
    ASSERT_EQ(r.stage, Stage::Cmd);  // no calibration stage in Mode N
    ASSERT_EQ(ik.seeds.size(), static_cast<std::size_t>(k + 1));
    EXPECT_EQ(ik.seeds.back(), union_filtered);  // seeded with the previous FILTERED pose
    ASSERT_TRUE(r.raw && r.filtered);
    // canonical names, right then left solve order
    EXPECT_EQ(r.raw->count("r_elbow"), 1u);
    EXPECT_EQ(r.raw->count("l_shoulder_pitch"), 1u);
    for (const auto& [j, v] : r.filtered->positions) {
      union_filtered[j] = v;
      if (std::abs(v - r.raw->at(j)) > 1e-6) raw_ne_filtered = true;
    }
    EXPECT_EQ(pipe.ik_seed(), union_filtered);
    EXPECT_EQ(spy.updates.back().positions, r.filtered->positions);
  }
  EXPECT_TRUE(raw_ne_filtered) << "filter never changed the IK output: coupling test is vacuous";
  EXPECT_EQ(ik.sides.size(), 40u);
  EXPECT_EQ(ik.sides[0], "right");
  EXPECT_EQ(ik.sides[1], "left");
  EXPECT_EQ(spy.calls, std::vector<std::string>(20, "update"));
}

TEST(ControlPipelineNumik, NanKeypointIsNanHoldBeforeTheSolverAndRecovers) {
  LogCapture logs;
  SpySafety spy;
  FakeSolver ik;
  ik.answer = moving;
  ControlPipeline pipe(ControlPipelineConfig::from_yaml(load_config(kRepo + "/config/default.yaml")),
                       spy, &ik);
  pipe.start(0.0);
  const auto frames = frames_of("/tests/fixtures/arm_circle.jsonl");
  for (int k = 0; k < 5; ++k) {
    ik.frame = k;
    ASSERT_EQ(pipe.on_frame(frames[k], frames[k].timestamp, std::nullopt).stage, Stage::Cmd);
  }
  const JointMap held = pipe.ik_seed();
  const JointMap last_filtered = spy.updates.back().positions;
  const std::size_t n_seeds = ik.seeds.size(), n_solves = ik.sides.size();
  spy.calls.clear();

  SkeletonFrame bad = frames[5];
  bad.keypoints["right_wrist"] = Eigen::Vector3d(kNaN, 0.0, 1.0);
  const StepResult r = pipe.on_frame(bad, bad.timestamp, std::nullopt);
  EXPECT_EQ(r.stage, Stage::NanHold);
  EXPECT_FALSE(r.raw);
  EXPECT_FALSE(r.filtered);
  EXPECT_EQ(ik.seeds.size(), n_seeds);    // solver untouched: never sees NaN
  EXPECT_EQ(ik.sides.size(), n_solves);
  EXPECT_EQ(spy.calls, (std::vector<std::string>{"note_alive"}));
  EXPECT_EQ(pipe.ik_seed(), held);
  EXPECT_EQ(logs.count(LogLevel::Warn, "nan_hold"), 1);
  // Not usable: D8 fires 2/30 s after frame 4 with the last filtered pose.
  ASSERT_TRUE(pipe.on_source_timeout(frames[4].timestamp + 0.07));
  EXPECT_EQ(spy.updates.back().positions, last_filtered);

  ik.frame = 6;
  const StepResult ok = pipe.on_frame(frames[6], frames[6].timestamp, std::nullopt);
  ASSERT_EQ(ok.stage, Stage::Cmd);
  EXPECT_EQ(ik.seeds.back(), held);
}

TEST(ControlPipelineNumik, NonFiniteSolverOutputIsNanHold) {
  LogCapture logs;
  SpySafety spy;
  FakeSolver ik;
  ik.answer = [](const std::string& side, int) -> std::optional<JointMap> {
    return JointMap{{side.substr(0, 1) + "_elbow_joint", kNaN}};
  };
  ControlPipeline pipe(ControlPipelineConfig::from_yaml(load_config(kRepo + "/config/default.yaml")),
                       spy, &ik);
  pipe.start(0.0);
  const auto frames = frames_of("/tests/fixtures/arm_circle.jsonl");
  const StepResult r = pipe.on_frame(frames[0], frames[0].timestamp, std::nullopt);
  EXPECT_EQ(r.stage, Stage::NanHold);
  EXPECT_EQ(ik.sides.size(), 2u);
  EXPECT_EQ(spy.calls, (std::vector<std::string>{"note_alive"}));
  EXPECT_TRUE(pipe.ik_seed().empty());
}

TEST(ControlPipelineNumik, DegenerateArmIsSkippedAndNoArmIsRetargetErr) {
  LogCapture logs;
  const auto frames = frames_of("/tests/fixtures/arm_circle.jsonl");
  const auto cfg = ControlPipelineConfig::from_yaml(load_config(kRepo + "/config/default.yaml"));
  {
    SpySafety spy;
    FakeSolver ik;
    ik.answer = [](const std::string& side, int) -> std::optional<JointMap> {
      if (side == "left") return std::nullopt;
      return JointMap{{"r_elbow_joint", 0.5}};
    };
    ControlPipeline pipe(cfg, spy, &ik);
    pipe.start(0.0);
    const StepResult r = pipe.on_frame(frames[0], frames[0].timestamp, std::nullopt);
    ASSERT_EQ(r.stage, Stage::Cmd);
    EXPECT_EQ(*r.raw, (JointMap{{"r_elbow", 0.5}}));
  }
  SpySafety spy;
  FakeSolver ik;
  ik.answer = [](const std::string&, int) -> std::optional<JointMap> { return std::nullopt; };
  ControlPipeline pipe(cfg, spy, &ik);
  pipe.start(0.0);
  const double t = 5.0;
  const StepResult r = pipe.on_frame(frames[0], t, std::nullopt);
  EXPECT_EQ(r.stage, Stage::RetargetErr);
  EXPECT_FALSE(r.filtered);
  EXPECT_EQ(spy.calls, (std::vector<std::string>{"note_alive"}));
  EXPECT_EQ(logs.count(LogLevel::Warn, "no arm solvable"), 1);
  // Usable (D8 timer refreshed at t, like Mode A's retarget_err).
  EXPECT_FALSE(pipe.on_source_timeout(t + 0.05));
  EXPECT_TRUE(pipe.on_source_timeout(t + 0.07));
}

TEST(ControlPipelineNumik, ModeAIsDefault) {
  SpySafety spy;
  ControlPipeline pipe(ControlPipelineConfig::from_yaml(load_config(kRepo + "/config/default.yaml")),
                       spy);
  EXPECT_FALSE(pipe.numik());
}

#ifdef ITU_HAVE_NUMIK
namespace {
// Real RobotModel; records the arm qpos right after set_seed.
class RecordingSolver final : public ArmIkSolver {
 public:
  explicit RecordingSolver(RobotModel& rm) : rm_(rm) {}
  bool has_arm(const std::string& side) const override { return rm_.has_arm(side); }
  void set_seed(const JointMap& s) override {
    rm_.set_seed(s);
    after_seed.push_back(rm_.joint_qpos());
  }
  std::optional<JointMap> solve_arm(const std::string& side, const Eigen::Vector3d& sh,
                                    const Eigen::Vector3d& el, const Eigen::Vector3d& wr) override {
    return rm_.solve_arm(side, sh, el, wr);
  }
  std::vector<JointMap> after_seed;

 private:
  RobotModel& rm_;
};

RobotConfig ubp_robot(const YAML::Node& cfg) {
  RobotConfig rc = robot_config_from_yaml(cfg["robot"]);
  rc.model_path = kRepo + "/" + rc.model_path;  // ./models/... is cwd-relative
  return rc;
}
}  // namespace

TEST(RobotModelSeed, RobotConfigFromYamlAndSetSeed) {
  const YAML::Node cfg = load_config(kRepo + "/config/ubp.yaml");
  const RobotConfig rc = ubp_robot(cfg);
  EXPECT_EQ(rc.arms.size(), 2u);
  EXPECT_EQ(rc.ik.max_iters, 16);
  EXPECT_DOUBLE_EQ(rc.ik.max_target_step_m, 0.08);
  EXPECT_DOUBLE_EQ(rc.operator_to_robot_R(1, 2), -1.0);
  EXPECT_EQ(rc.joint_limits.at("r_elbow"), std::make_pair(0.0, 2.79));
  RobotModel rm(rc);
  ASSERT_TRUE(rm.has_arm("right") && rm.has_arm("left") && !rm.has_arm("middle"));
  rm.set_seed({{"r_elbow", 0.3}, {"l_shoulder_pitch", -0.2}, {"not_a_joint", 9.0}});
  JointMap q = rm.joint_qpos();
  EXPECT_EQ(q.at("r_elbow"), 0.3);
  EXPECT_EQ(q.at("l_shoulder_pitch"), -0.2);
  // joints missing from the seed go back to qpos0 (discarding an earlier solve)
  rm.solve_arm("right", Eigen::Vector3d(0.0, 0.0, 0.0), Eigen::Vector3d(0.1, -0.2, 0.05),
               Eigen::Vector3d(0.2, -0.3, 0.2));
  rm.set_seed({});
  q = rm.joint_qpos();
  for (const char* j : {"r_shoulder_pitch", "r_shoulder_roll", "r_shoulder_yaw", "r_elbow"}) {
    const int jid = mj_name2id(rm.model(), mjOBJ_JOINT, (std::string(j) + "_joint").c_str());
    ASSERT_GE(jid, 0) << j;
    EXPECT_EQ(q.at(j), rm.model()->qpos0[rm.model()->jnt_qposadr[jid]]) << j;
  }

  YAML::Node bad = YAML::Clone(cfg);
  bad.remove("robot");
  EXPECT_THROW(robot_config_from_yaml(bad["robot"]), std::runtime_error);
}

TEST(RobotModelSeed, PipelineWarmStartsFromLastFilteredOnRealModel) {
  LogCapture logs;
  const YAML::Node cfg = load_config(kRepo + "/config/ubp.yaml");
  RobotModel rm(ubp_robot(cfg));
  RecordingSolver ik(rm);
  SpySafety spy;
  ControlPipeline pipe(ControlPipelineConfig::from_yaml(cfg), spy, &ik);
  pipe.start(0.0);
  const auto g = config_gravity_up(cfg);
  const auto frames = frames_of("/tests/fixtures/arm_circle.jsonl");
  std::optional<JointMap> last;
  for (int k = 0; k < 30; ++k) {
    SCOPED_TRACE("frame " + std::to_string(k));
    const StepResult r = pipe.on_frame(frames[k], frames[k].timestamp, g);
    ASSERT_EQ(r.stage, Stage::Cmd);
    ASSERT_TRUE(r.raw && r.filtered);
    EXPECT_EQ(r.raw->size(), 8u);
    for (const auto& [j, v] : *r.raw) EXPECT_TRUE(std::isfinite(v)) << j;
    if (last) {
      for (const auto& [j, v] : *last) EXPECT_EQ(ik.after_seed.back().at(j), v) << j;
    }
    last = r.filtered->positions;
  }
}
#endif
