// ControlPipeline Mode N (numik; mirror of TeleopStep(mode="numik")):
// explicit IK warm start (seed = last FILTERED command), nan_hold before the
// solver, IK failure handling (degenerate arm skipped / none -> retarget_err,
// non-finite output -> nan_hold) with a fake ArmIkSolver (no MuJoCo), and, with
// ITU_HAVE_NUMIK, the same coupling on the real RobotModel. Equivalence with
// the Python reference is ctest e2e.numik.* (run_e2e.py --mode numik).
#include "itu/capture_publisher.hpp"
#include "itu/config.hpp"
#include "itu/control_pipeline.hpp"
#include "itu/lockstep_driver.hpp"
#include "itu/replay_runner.hpp"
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
#include <map>
#include <memory>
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
  void update(const JointCommand& c, double conf, std::optional<bool>) override {
    calls.push_back("update");
    updates.push_back(c);
    confs.push_back(conf);
  }
  void note_alive() override { calls.push_back("note_alive"); }
  void trigger_estop(const std::string& reason) override {
    calls.push_back("trigger_estop:" + reason);
  }
  std::vector<std::string> calls;
  std::vector<JointCommand> updates;
  std::vector<double> confs;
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

TEST(ControlPipelineNumik, DegenerateArmIsSkippedAndNoArmIsUnusableNoArms) {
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
  pipe.start(4.99);
  const double t = 5.0;
  const StepResult r = pipe.on_frame(frames[0], t, std::nullopt);
  EXPECT_EQ(r.stage, Stage::NoArms);
  EXPECT_STREQ(to_string(r.stage), "no_arms");
  EXPECT_FALSE(r.filtered);
  EXPECT_EQ(spy.calls, (std::vector<std::string>{"note_alive"}));
  EXPECT_EQ(logs.count(LogLevel::Warn, "no arm solvable"), 1);
  // NOT usable: the D8 timer still counts from start (4.99), not from t.
  EXPECT_TRUE(pipe.on_source_timeout(4.99 + 0.07));
}

namespace {
SkeletonFrame occluded(const SkeletonFrame& f) {  // torso visible, elbows + wrists gone
  SkeletonFrame o = f;
  for (const char* k : {"left_elbow", "right_elbow", "left_wrist", "right_wrist"}) {
    o.keypoints.erase(k);
    o.confidence.erase(k);
  }
  return o;
}
}  // namespace

// F1: a sustained arm occlusion (torso tracked) must ramp and E-stop via D8.
TEST(ControlPipelineNumik, SustainedArmOcclusionTriggersD8RampAndEstop) {
  LogCapture logs;
  SpySafety spy;
  FakeSolver ik;
  ik.answer = moving;
  const auto cfg = ControlPipelineConfig::from_yaml(load_config(kRepo + "/config/default.yaml"));
  ControlPipeline pipe(cfg, spy, &ik);
  pipe.start(0.0);
  const auto frames = frames_of("/tests/fixtures/arm_circle.jsonl");
  constexpr double dt = 1.0 / 30.0;
  constexpr int n_cmd = 10;
  for (int k = 0; k < n_cmd; ++k) {
    ik.frame = k;
    ASSERT_EQ(pipe.on_frame(frames[k], k * dt, std::nullopt).stage, Stage::Cmd);
    ASSERT_FALSE(pipe.on_source_timeout(k * dt));
  }
  const double t_last = (n_cmd - 1) * dt;
  const std::size_t n_solves = ik.sides.size();
  spy.calls.clear();
  spy.confs.clear();
  std::optional<double> first_lost, estop_at;
  for (int k = n_cmd; k * dt <= t_last + 3.5; ++k) {
    const double t = k * dt;
    const StepResult r =
        pipe.on_frame(occluded(frames[static_cast<std::size_t>(k) % frames.size()]), t, std::nullopt);
    ASSERT_EQ(r.stage, Stage::NoArms) << k;
    const std::size_t before = spy.calls.size();
    if (pipe.on_source_timeout(t) && !first_lost) first_lost = t;
    for (std::size_t c = before; c < spy.calls.size(); ++c)
      if (spy.calls[c] == "trigger_estop:source lost" && !estop_at) estop_at = t;
  }
  EXPECT_EQ(ik.sides.size(), n_solves);  // occluded arms are never solved
  ASSERT_TRUE(first_lost);
  EXPECT_GE(*first_lost - t_last, cfg.source_timeout_s);
  EXPECT_LE(*first_lost - t_last, cfg.source_timeout_s + dt + 1e-9);
  ASSERT_TRUE(estop_at);
  EXPECT_GE(*estop_at - t_last, cfg.source_estop_s);
  EXPECT_LE(*estop_at - t_last, cfg.source_estop_s + dt + 1e-9);
  // Every D8 update is conf 0 (safety runs grace + ramp on it).
  ASSERT_FALSE(spy.confs.empty());
  for (double c : spy.confs) EXPECT_EQ(c, 0.0);
}

// F2: the D8 hold pose is the per-joint union of every filtered command.
TEST(ControlPipelineNumik, OneArmThenLossHoldsBothArms) {
  LogCapture logs;
  SpySafety spy;
  FakeSolver ik;
  ik.answer = [](const std::string& side, int k) -> std::optional<JointMap> {
    if (side == "left" && k >= 10) return std::nullopt;
    return moving(side, k);
  };
  const auto cfg = ControlPipelineConfig::from_yaml(load_config(kRepo + "/config/default.yaml"));
  ControlPipeline pipe(cfg, spy, &ik);
  pipe.start(0.0);
  const auto frames = frames_of("/tests/fixtures/arm_circle.jsonl");
  constexpr double dt = 1.0 / 30.0;
  StepResult r;
  JointMap left_last;
  for (int k = 0; k < 15; ++k) {
    ik.frame = k;
    r = pipe.on_frame(frames[k], k * dt, std::nullopt);
    ASSERT_EQ(r.stage, Stage::Cmd);
    if (k == 9) left_last = r.filtered->positions;
  }
  // last IK result: right arm only; the filter HOLDS the left arm at its last value
  ASSERT_EQ(r.raw->count("l_elbow"), 0u);
  ASSERT_EQ(r.filtered->positions.at("l_elbow"), left_last.at("l_elbow"));
  ASSERT_TRUE(pipe.on_source_timeout(14 * dt + 0.07));
  const JointMap& held = spy.updates.back().positions;
  EXPECT_EQ(spy.confs.back(), 0.0);
  EXPECT_EQ(held.at("r_elbow"), r.filtered->positions.at("r_elbow"));
  EXPECT_EQ(held.at("l_elbow"), left_last.at("l_elbow"));
  EXPECT_EQ(held.at("l_shoulder_pitch"), left_last.at("l_shoulder_pitch"));
  EXPECT_EQ(held.size(), 4u);
}

// F1 + F2 on the real SafetyLayer: left arm drops, then both arms are occluded
// (no_arms) -> ramp (both arms reach safe_pose) -> E-stop at 3 s.
TEST(ControlPipelineNumik, OcclusionAfterOneArmRampsBothArmsToSafePoseThenEstops) {
  LogCapture logs;
  YAML::Node ycfg = load_config(kRepo + "/config/default.yaml");
  // Mode N names its robot by robot.model_path (the self-collision avoidance
  // model, TeleopStep command_model_name: KeyError in Python without it);
  // default.yaml has no robot: section, the fake solver ignores the file.
  ycfg["robot"]["model_path"] = "./models/ubp.xml";
  constexpr double dt = 1.0 / 30.0;
  SafetyConfig scfg = build_safety_config(ycfg, default_loop_dt(ycfg), false, "mock");
  scfg.watchdog_thread = false;
  VirtualClock vclock;
  CapturePublisher pub(vclock.fn());
  SafetyLayer safety(&pub, scfg, nullptr, vclock.fn());
  FakeSolver ik;
  ik.answer = [](const std::string& side, int k) -> std::optional<JointMap> {
    if (side == "left" && k >= 10) return std::nullopt;
    return moving(side, k);
  };
  ControlPipeline pipe(ycfg, safety, dt, &ik);
  const auto frames = frames_of("/tests/fixtures/arm_circle.jsonl");
  safety.start();
  pipe.start(0.0);
  bool ramped = false;
  std::optional<double> estop_at;
  const double t_last = 14 * dt;
  for (int k = 0; k * dt <= t_last + 3.5; ++k) {
    const double t = k * dt;
    vclock.t = t;
    ik.frame = k;
    const SkeletonFrame& f = frames[static_cast<std::size_t>(k) % frames.size()];
    const StepResult r = pipe.on_frame(k < 15 ? f : occluded(f), t, std::nullopt);
    ASSERT_EQ(r.stage, k < 15 ? Stage::Cmd : Stage::NoArms) << k;
    pipe.on_source_timeout(t);
    const auto st = safety.debug_state();
    ramped = ramped || st.ramping;
    if (st.estopped && !estop_at) {
      estop_at = t;
      // Just before the E-stop the ramp (grace 0.5 s + 1.5 s) has reached safe_pose
      // on BOTH arms, although the last cmd held the right arm only.
      const auto hist = pub.history();
      ASSERT_FALSE(hist.empty());
      const JointMap& last = hist.back().command.positions;
      for (const char* j : {"r_shoulder_pitch", "r_elbow", "l_shoulder_pitch", "l_elbow"})
        EXPECT_NEAR(last.at(j), scfg.safe_pose.at(j), 1e-9) << j;
    }
  }
  safety.stop();
  EXPECT_TRUE(ramped);
  ASSERT_TRUE(estop_at);
  EXPECT_GE(*estop_at - t_last, 3.0);
  EXPECT_LE(*estop_at - t_last, 3.0 + dt + 1e-9);
}

// ---- Self-collision avoidance stall episodes -> operator HOLD (TeleopStep.
// _avoid_self_collision; Python test_teleop_step_latches_hold_on_a_persistent_
// avoidance_stall). Stalls are injected through ControlPipelineConfig::avoid_fn
// (Python monkeypatches avoid_arms): a natural STALL_CLEAR (an arm kept exactly
// at its previous command with a clear target) could not be generated.
namespace {

class StallSpy : public SafetyCalls {
 public:
  void update(const JointCommand&, double, std::optional<bool>) override {}
  void note_alive() override {}
  void trigger_estop(const std::string&) override {}
  SafetyLayer::DebugState debug_state() const override {
    SafetyLayer::DebugState d;
    d.ramping = ramping;
    return d;
  }
  JointMap sent_pose() const override {
    ++sent_pose_calls;
    return {{"l_elbow", 0.3}};
  }
  bool deadman_held() override { return held; }
  void latch_hold(const std::string& reason) override { reasons.push_back(reason); }
  std::vector<std::string> reasons;
  bool held = true;
  bool ramping = false;
  mutable int sent_pose_calls = 0;
};

using Stalls = std::map<std::string, std::string>;

struct StallRig {
  StallRig() {
    ik.answer = moving;
    ControlPipelineConfig cfg = ControlPipelineConfig::from_yaml(load_config(kRepo + "/config/default.yaml"));
    cfg.avoid_fn = [this](const JointMap& targets, const JointMap&) { return std::make_pair(targets, stalls); };
    pipe = std::make_unique<ControlPipeline>(cfg, spy, &ik);
    window = pipe->config().source_estop_s;
    dt = pipe->cycle_dt();
    pipe->start(0.0);
    frames = frames_of("/tests/fixtures/arm_circle.jsonl");
  }
  // One commanding frame at t (then t += dt).
  void frame() {
    ik.frame = k;
    const StepResult r = pipe->on_frame(frames[static_cast<std::size_t>(k) % frames.size()], t, std::nullopt);
    ASSERT_EQ(r.stage, Stage::Cmd);
    ++k;
    t += dt;
  }
  StallSpy spy;
  FakeSolver ik;
  std::unique_ptr<ControlPipeline> pipe;
  std::vector<SkeletonFrame> frames;
  Stalls stalls;
  double window = 0.0, dt = 0.0, t = 0.0;
  int k = 0;
};

const Stalls kClear{{"left", kStallClear}};
const Stalls kInside{{"left", kStallInside}};

}  // namespace

TEST(ControlPipelineAvoidStall, ClearStallLatchesHoldAtTheWindowAndResyncs) {
  LogCapture logs;
  StallRig r;
  ASSERT_GT(r.window, 0.0);
  r.stalls = kClear;
  const double t0 = r.t;
  while (r.spy.reasons.empty()) {
    const double now = r.t;
    r.frame();
    if (r.spy.reasons.empty()) {
      EXPECT_LT(now - t0, r.window) << "no HOLD at " << now;
      EXPECT_EQ(r.pipe->avoidance_stalled(), kClear);
    } else {
      EXPECT_GE(now - t0, r.window);  // same arithmetic as the pipeline: exact
      EXPECT_LT(now - t0, r.window + r.dt);
    }
    ASSERT_LT(now - t0, r.window + 2 * r.dt);
  }
  ASSERT_EQ(r.spy.reasons.size(), 1u);
  EXPECT_EQ(r.spy.reasons[0].rfind("self-collision avoidance kept left at its last command for ", 0), 0u)
      << r.spy.reasons[0];
  EXPECT_NE(r.spy.reasons[0].find(" s (target clear, no clear path to it)"), std::string::npos);
  EXPECT_EQ(logs.count(LogLevel::Warn, "operator HOLD"), 1);
  // resync_: the next commanding frame reseeds from the sent pose.
  const int before = r.spy.sent_pose_calls;
  r.stalls = {};
  r.frame();
  EXPECT_EQ(r.spy.sent_pose_calls, before + 1);
  EXPECT_EQ(r.pipe->ik_seed().count("l_elbow"), 1u);
  EXPECT_TRUE(r.pipe->avoidance_stalled().empty());
}

TEST(ControlPipelineAvoidStall, InsideOnlyNeverLatchesButIsShown) {
  LogCapture logs;
  StallRig r;
  r.stalls = kInside;
  while (r.t < 2.0 * r.window) r.frame();
  EXPECT_TRUE(r.spy.reasons.empty());
  EXPECT_EQ(r.pipe->avoidance_stalled(), kInside);
}

TEST(ControlPipelineAvoidStall, ClearInsideFlickerLatchesFromTheFirstClearFrame) {
  LogCapture logs;
  StallRig r;
  r.stalls = kInside;  // inside frames before the first clear one start nothing
  for (int n = 0; n < 10; ++n) r.frame();
  const double t0 = r.t;
  for (int n = 0; r.spy.reasons.empty(); ++n) {
    r.stalls = n % 2 == 0 ? kClear : kInside;
    const double now = r.t;
    r.frame();
    if (r.spy.reasons.empty()) EXPECT_LT(now - t0, r.window);
    else EXPECT_GE(now - t0, r.window);
    ASSERT_LT(now - t0, r.window + 2 * r.dt);
  }
}

TEST(ControlPipelineAvoidStall, AFrameWithoutAStallEndsTheEpisode) {
  LogCapture logs;
  StallRig r;
  r.stalls = kClear;
  while (r.t < r.window - 3 * r.dt) r.frame();
  r.stalls = {};
  r.frame();
  EXPECT_TRUE(r.pipe->avoidance_stalled().empty());
  r.stalls = kClear;
  const double t0 = r.t;  // a new episode
  while (r.spy.reasons.empty()) {
    const double now = r.t;
    r.frame();
    if (r.spy.reasons.empty()) EXPECT_LT(now - t0, r.window);
    else EXPECT_GE(now - t0, r.window);
    ASSERT_LT(now - t0, r.window + 2 * r.dt);
  }
}

TEST(ControlPipelineAvoidStall, PausedOrRampingClearsTheEpisode) {
  for (const bool ramping : {false, true}) {
    SCOPED_TRACE(ramping ? "ramping" : "deadman released");
    LogCapture logs;
    StallRig r;
    r.stalls = kClear;
    while (r.t < r.window - 3 * r.dt) r.frame();
    if (ramping)
      r.spy.ramping = true;
    else
      r.spy.held = false;
    const double t_pause = r.t;
    r.frame();  // cleared at the resync check; this frame's CLEAR stall starts a new one
    r.spy.ramping = false;
    r.spy.held = true;
    while (r.spy.reasons.empty()) {
      const double now = r.t;
      r.frame();
      if (r.spy.reasons.empty()) EXPECT_LT(now - t_pause, r.window);
      else EXPECT_GE(now - t_pause, r.window);
      ASSERT_LT(now - t_pause, r.window + 2 * r.dt);
    }
  }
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
  EXPECT_EQ(rc.ik.max_iters, 32);  // was 16; raised with pos_tol 2 mm -> 0.5 mm
  EXPECT_DOUBLE_EQ(rc.ik.max_target_step_m, 0.08);
  EXPECT_DOUBLE_EQ(rc.operator_to_robot_R(1, 2), -1.0);
  // joint-limit policy: IK limit = filter soft limit 2.79 x 0.9 (was 2.79).
  EXPECT_EQ(rc.joint_limits.at("r_elbow"), std::make_pair(0.0, 2.79 * 0.9));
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

// Mode N publisher guard: config/ubp.yaml pairs the upperbody_sim IK model with
// ubp publishers (pybullet ubp.urdf, mujoco ubp.xml, dynamixel = UBP joints).
// Mode N joint values must never reach a robot other than the IK model.
TEST(NumikPublisherGuard, RefusesPublisherWhoseRobotIsNotTheIkModel) {
  const YAML::Node cfg = load_config(kRepo + "/config/ubp.yaml");
  EXPECT_FALSE(publisher_model_name(cfg, "mock").has_value());
  EXPECT_EQ(*publisher_model_name(cfg, "pybullet"), "ubp");
  EXPECT_EQ(*publisher_model_name(cfg, "mujoco"), "ubp");
  EXPECT_EQ(*publisher_model_name(cfg, "dynamixel"), "ubp");
  EXPECT_NO_THROW(check_numik_publisher(cfg, "mock"));
  for (const char* kind : {"pybullet", "mujoco", "dynamixel", "udp"})
    EXPECT_THROW(check_numik_publisher(cfg, kind), std::runtime_error) << kind;

  YAML::Node sim = YAML::Clone(cfg);
  sim["publisher"]["mujoco"]["model_path"] = "./models/upperbody_sim.xml";
  EXPECT_NO_THROW(check_numik_publisher(sim, "mujoco"));  // IK model == publisher model

  // run_lockstep_replay enforces it whenever an IK solver is given.
  RobotModel rm(ubp_robot(cfg));
  ReplayData data;
  ReplayRunOptions opt;
  opt.ik_solver = &rm;
  opt.publisher_kind = "dynamixel";
  EXPECT_THROW(run_lockstep_replay(cfg, data, opt), std::runtime_error);
}


// hw-safety F5: the Mode A table is pinned to the publisher's robot as well.
TEST(NumikPublisherGuard, ModeAKinematicsMustMatchThePublisherRobot) {
  const YAML::Node cfg = load_config(kRepo + "/config/ubp.yaml");
  for (const char* kind : {"pybullet", "mujoco", "dynamixel", "udp", "mock"})
    EXPECT_NO_THROW(check_publisher_model(cfg, kind, "analytic")) << kind;
  YAML::Node sim = YAML::Clone(cfg);
  sim["retarget"]["robot"]["kinematics"] = "upperbody_sim";
  for (const char* kind : {"pybullet", "mujoco", "dynamixel", "udp"})
    EXPECT_THROW(check_publisher_model(sim, kind, "analytic"), std::runtime_error) << kind;
  EXPECT_NO_THROW(check_publisher_model(sim, "mock", "analytic"));
}
