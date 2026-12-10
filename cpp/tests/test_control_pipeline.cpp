// ControlPipeline (Mode A, mirror of core/teleop_step.py::TeleopStep):
// stage sequence and the exact safety call order (update / note_alive /
// trigger_estop) with a spy, the D8 source-loss rule (§5.5), config parsing,
// and lockstep fixture consequences through run_lockstep_replay. Equivalence
// with the Python reference itself is the ctest e2e.* suite (run_e2e.py).
#include "itu/config.hpp"
#include "itu/control_pipeline.hpp"
#include "itu/replay_runner.hpp"
#include "itu/replay_source.hpp"
#include "itu/udp_publisher.hpp"

#include "log_capture.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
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

YAML::Node default_cfg() { return load_config(kRepo + "/config/default.yaml"); }

class SpySafety : public SafetyCalls {
 public:
  void update(const JointCommand& c, double conf, std::optional<bool> d) override {
    calls.push_back("update");
    updates.push_back(c);
    confs.push_back(conf);
    deadman_samples.push_back(d);
  }
  void note_alive() override { calls.push_back("note_alive"); }
  void trigger_estop(const std::string& reason) override {
    calls.push_back("trigger_estop:" + reason);
  }
  bool update_tracked(const JointCommand& c, double conf, std::optional<bool> d) override {
    update(c, conf, d);
    return tracked;
  }
  SafetyLayer::DebugState debug_state() const override { return state; }
  JointMap sent_pose() const override { return sent; }
  bool deadman_held() override { return deadman; }
  void latch_hold(const std::string& reason) override { holds.push_back(reason); }
  std::optional<std::string> hold_latched() const override { return hold; }
  bool hold_pending(bool) override { return pending; }
  JointMap initial_reference_pose() override {
    ++reference_calls;
    return reference;
  }
  bool require_reference() const override { return require_ref; }
  bool require_ref = false;  // require_reference() as reported (hardware)
  std::vector<std::optional<bool>> deadman_samples;  // per update()
  std::vector<std::string> holds;
  std::optional<std::string> hold;  // HOLD latch as reported
  bool pending = false;             // hold_pending() as reported
  bool tracked = true;              // update_tracked() as reported
  bool deadman = true;              // deadman_held() as reported
  JointMap reference;               // pose feedback (initial_reference_pose)
  int reference_calls = 0;
  void clear() {
    calls.clear();
    updates.clear();
    confs.clear();
  }
  SafetyLayer::DebugState state;
  JointMap sent;
  std::vector<std::string> calls;
  std::vector<JointCommand> updates;
  std::vector<double> confs;
};

std::vector<SkeletonFrame> tpose_frames() {
  const ReplayData d = load_replay(kRepo + "/tests/fixtures/tpose.jsonl");
  std::vector<SkeletonFrame> out;
  for (const auto& it : d.items)
    if (it.kind == ReplayItem::Kind::Frame) out.push_back(it.frame.frame);
  return out;
}

struct Fixture {
  Fixture() : cfg(ControlPipelineConfig::from_yaml(default_cfg())), pipe(cfg, spy) {
    pipe.start(0.0);
  }
  // Runs frames [0, n) of tpose at their own timestamps; returns the last result.
  StepResult run_until_cmd(const std::vector<SkeletonFrame>& frames, std::size_t n = 30) {
    StepResult r;
    for (std::size_t k = 0; k < n; ++k) r = pipe.on_frame(frames[k], frames[k].timestamp, std::nullopt);
    return r;
  }
  ControlPipelineConfig cfg;
  SpySafety spy;
  ControlPipeline pipe;
};

std::vector<std::string> repeat(const std::string& s, std::size_t n) {
  return std::vector<std::string>(n, s);
}

}  // namespace

TEST(ControlPipeline, CalibThenCmdStageSequenceAndSafetyCalls) {
  LogCapture logs;
  Fixture fx;
  const auto frames = tpose_frames();
  ASSERT_GE(frames.size(), 40u);
  ASSERT_EQ(fx.cfg.calibration_frames, 30);
  std::vector<std::string> want = repeat("note_alive", 29);
  for (std::size_t k = 0; k < 40; ++k) {
    const StepResult r = fx.pipe.on_frame(frames[k], frames[k].timestamp, std::nullopt);
    SCOPED_TRACE("frame " + std::to_string(k));
    if (k < 29) {
      EXPECT_EQ(r.stage, Stage::Calib);
      EXPECT_FALSE(r.raw);
      EXPECT_FALSE(r.filtered);
      EXPECT_FALSE(fx.pipe.calibration());
    } else {
      EXPECT_EQ(r.stage, Stage::Cmd);
      ASSERT_TRUE(r.raw);
      ASSERT_TRUE(r.filtered);
      EXPECT_EQ(r.calibration_done, k == 29);
      EXPECT_TRUE(fx.pipe.calibration());
      // update() gets exactly the filter output and this frame's mean confidence.
      ASSERT_FALSE(fx.spy.updates.empty());
      EXPECT_EQ(fx.spy.updates.back().positions, r.filtered->positions);
      EXPECT_EQ(fx.spy.updates.back().timestamp, frames[k].timestamp);
      EXPECT_EQ(fx.spy.updates.back().source_frame_ts, frames[k].timestamp);
      EXPECT_EQ(fx.spy.confs.back(), r.mean_confidence);
      want.push_back("update");
    }
    EXPECT_EQ(r.mean_confidence, numpy_mean_confidence(frames[k]));
  }
  EXPECT_EQ(fx.spy.calls, want);
}

// IPC N2: a new source session resets the smoother and filter references.
// A (long history) and B (calibration only) share the calibration frames; after
// on_new_session both must produce bit-identical output, while C (history, no
// reset) differs, so the comparison discriminates.
TEST(ControlPipeline, NewSessionResetsSmootherAndFilterAndCarriesCalibration) {
  LogCapture logs;
  const ReplayData d = load_replay(kRepo + "/tests/fixtures/arm_circle.jsonl");
  std::vector<SkeletonFrame> fr;
  for (const auto& it : d.items)
    if (it.kind == ReplayItem::Kind::Frame) fr.push_back(it.frame.frame);
  ASSERT_GE(fr.size(), 75u);
  Fixture a, b, c;
  for (std::size_t k = 0; k < 30; ++k)
    for (Fixture* fx : {&a, &b, &c}) fx->pipe.on_frame(fr[k], fr[k].timestamp, std::nullopt);
  for (std::size_t k = 30; k < 60; ++k)
    for (Fixture* fx : {&a, &c}) fx->pipe.on_frame(fr[k], fr[k].timestamp, std::nullopt);
  ASSERT_TRUE(a.pipe.calibration());
  a.pipe.on_new_session(false);
  b.pipe.on_new_session(false);
  EXPECT_TRUE(a.pipe.calibration()) << "calibration is carried over by default";
  EXPECT_EQ(logs.count(LogLevel::Warn, "calibration carried over"), 2);
  bool c_differs = false;
  for (std::size_t k = 60; k < 75; ++k) {
    SCOPED_TRACE("frame " + std::to_string(k));
    const StepResult ra = a.pipe.on_frame(fr[k], fr[k].timestamp, std::nullopt);
    const StepResult rb = b.pipe.on_frame(fr[k], fr[k].timestamp, std::nullopt);
    const StepResult rc = c.pipe.on_frame(fr[k], fr[k].timestamp, std::nullopt);
    ASSERT_EQ(ra.stage, Stage::Cmd);
    ASSERT_EQ(rb.stage, Stage::Cmd);
    ASSERT_EQ(rc.stage, Stage::Cmd);
    EXPECT_EQ(*ra.raw, *rb.raw);
    EXPECT_EQ(ra.filtered->positions, rb.filtered->positions);
    if (ra.filtered->positions != rc.filtered->positions) c_differs = true;
  }
  EXPECT_TRUE(c_differs) << "without the reset the history would show";
}

TEST(ControlPipeline, NewSessionCanRequireRecalibration) {
  LogCapture logs;
  Fixture fx;
  const auto frames = tpose_frames();
  ASSERT_EQ(fx.run_until_cmd(frames, 30).stage, Stage::Cmd);
  fx.pipe.on_new_session(true);
  EXPECT_FALSE(fx.pipe.calibration());
  EXPECT_EQ(logs.count(LogLevel::Warn, "recalibrating"), 1);
  for (std::size_t k = 0; k < 30; ++k) {
    const StepResult r = fx.pipe.on_frame(frames[k], 10.0 + frames[k].timestamp, std::nullopt);
    EXPECT_EQ(r.stage, k < 29 ? Stage::Calib : Stage::Cmd) << k;
  }
  EXPECT_TRUE(fx.pipe.calibration());
}

TEST(ControlPipeline, NoBodyNotesAliveAndIsNotUsable) {
  Fixture fx;
  const StepResult r = fx.pipe.on_frame(std::nullopt, 0.05, std::nullopt);
  EXPECT_EQ(r.stage, Stage::NoBody);
  EXPECT_EQ(r.mean_confidence, 0.0);
  EXPECT_EQ(fx.spy.calls, (std::vector<std::string>{"note_alive"}));
  // last_usable_t stays at start (0.0): timed out at 0.07 >= 2/30.
  const auto lost = fx.pipe.on_source_timeout(0.07);
  ASSERT_TRUE(lost);
  EXPECT_EQ(lost->stage, Stage::SourceLost);
  EXPECT_EQ(fx.spy.calls, (std::vector<std::string>{"note_alive", "note_alive"}));
}

TEST(ControlPipeline, SourceTimeoutBeforeFirstCmdOnlyNotesAliveNeverEstops) {
  Fixture fx;
  EXPECT_FALSE(fx.pipe.on_source_timeout(0.05));  // < 2/30: no call at all
  EXPECT_TRUE(fx.spy.calls.empty());
  ASSERT_TRUE(fx.pipe.on_source_timeout(10.0));
  EXPECT_EQ(fx.spy.calls, (std::vector<std::string>{"note_alive"}));
}

TEST(ControlPipeline, SourceTimeoutAfterCmdUpdatesConfZeroThenEstops) {
  Fixture fx;
  const auto frames = tpose_frames();
  const StepResult last = fx.run_until_cmd(frames);
  ASSERT_EQ(last.stage, Stage::Cmd);
  const double t0 = frames[29].timestamp;
  fx.spy.clear();

  ASSERT_EQ(fx.pipe.next_source_deadline(t0), t0 + fx.cfg.source_timeout_s);
  EXPECT_FALSE(fx.pipe.on_source_timeout(t0 + 0.05));
  EXPECT_TRUE(fx.spy.calls.empty());

  ASSERT_TRUE(fx.pipe.on_source_timeout(t0 + 0.07));
  EXPECT_EQ(fx.spy.calls, (std::vector<std::string>{"update"}));
  EXPECT_EQ(fx.spy.confs.back(), 0.0);
  EXPECT_EQ(fx.spy.updates.back().timestamp, t0 + 0.07);
  EXPECT_EQ(fx.spy.updates.back().positions, last.filtered->positions);
  EXPECT_EQ(fx.spy.updates.back().source_frame_ts, last.filtered->source_frame_ts);
  EXPECT_FALSE(fx.spy.updates.back().velocities);
  ASSERT_EQ(fx.pipe.next_source_deadline(t0 + 0.07), t0 + fx.cfg.source_estop_s);

  fx.spy.clear();
  ASSERT_TRUE(fx.pipe.on_source_timeout(t0 + 3.01));
  EXPECT_EQ(fx.spy.calls, (std::vector<std::string>{"update", "trigger_estop:source lost"}));
  EXPECT_FALSE(fx.pipe.next_source_deadline(t0 + 3.01));
}

TEST(ControlPipeline, AlignErrNotesAliveAndDoesNotRefreshUsable) {
  LogCapture logs;
  Fixture fx;
  const auto frames = tpose_frames();
  fx.run_until_cmd(frames);
  const double t0 = frames[29].timestamp;
  fx.spy.clear();
  SkeletonFrame bad = frames[30];
  bad.timestamp = t0 + 0.03;
  bad.keypoints["head"] = Eigen::Vector3d(kNaN, kNaN, kNaN);
  const StepResult r = fx.pipe.on_frame(bad, bad.timestamp, std::nullopt);
  EXPECT_EQ(r.stage, Stage::AlignErr);
  EXPECT_FALSE(r.raw);
  EXPECT_EQ(r.mean_confidence, numpy_mean_confidence(bad));
  EXPECT_EQ(fx.spy.calls, (std::vector<std::string>{"note_alive"}));
  EXPECT_EQ(logs.count(LogLevel::Warn, "aligner skipped frame"), 1);
  // Usable time is still t0: the D8 rule fires 2/30 s after t0.
  ASSERT_TRUE(fx.pipe.on_source_timeout(t0 + 0.07));
  EXPECT_EQ(fx.spy.calls.back(), "update");
}

TEST(ControlPipeline, NanHoldSkipsFilterKeepsLastFilteredAndRecovers) {
  LogCapture logs;
  Fixture fx;
  const auto frames = tpose_frames();
  const StepResult last = fx.run_until_cmd(frames);
  const double t0 = frames[29].timestamp;
  fx.spy.clear();
  SkeletonFrame nan_wrist = frames[30];
  nan_wrist.keypoints["right_wrist"] = Eigen::Vector3d(kNaN, 0.0, 0.0);  // conf stays high
  const StepResult r = fx.pipe.on_frame(nan_wrist, nan_wrist.timestamp, std::nullopt);
  EXPECT_EQ(r.stage, Stage::NanHold);
  EXPECT_FALSE(r.raw);
  EXPECT_FALSE(r.filtered);
  EXPECT_EQ(fx.spy.calls, (std::vector<std::string>{"note_alive"}));
  EXPECT_EQ(logs.count(LogLevel::Warn, "nan_hold"), 1);

  // Not usable, and last_filtered is the previous cmd's output.
  ASSERT_TRUE(fx.pipe.on_source_timeout(t0 + 0.07));
  EXPECT_EQ(fx.spy.updates.back().positions, last.filtered->positions);

  // The smoother was not poisoned: the next good frame is a finite cmd.
  const StepResult ok = fx.pipe.on_frame(frames[31], frames[31].timestamp, std::nullopt);
  ASSERT_EQ(ok.stage, Stage::Cmd);
  for (const auto& [j, v] : ok.filtered->positions) EXPECT_TRUE(std::isfinite(v)) << j;
}

TEST(ControlPipeline, StageNames) {
  EXPECT_STREQ(to_string(Stage::AlignErr), "align_err");
  EXPECT_STREQ(to_string(Stage::NoBody), "no_body");
  EXPECT_STREQ(to_string(Stage::Calib), "calib");
  EXPECT_STREQ(to_string(Stage::RetargetErr), "retarget_err");
  EXPECT_STREQ(to_string(Stage::Cmd), "cmd");
  EXPECT_STREQ(to_string(Stage::SourceLost), "source_lost");
  EXPECT_STREQ(to_string(Stage::NanHold), "nan_hold");
  EXPECT_STREQ(to_string(Stage::NoArms), "no_arms");
}

TEST(ControlPipeline, NumpyMeanConfidenceIsPairwiseLikeNumpy) {
  // Values where numpy's pairwise sum and a sequential sum differ in the last
  // bit (np.mean -> 0.6463636363636365, sequential -> 0.6463636363636364).
  const double v[] = {0.66, 0.58, 0.83, 0.54, 0.77, 0.68, 0.53, 0.75, 0.52, 0.72, 0.53};
  SkeletonFrame f;
  for (int k = 0; k < 11; ++k) f.confidence["k" + std::string(k < 10 ? "0" : "") + std::to_string(k)] = v[k];
  EXPECT_EQ(numpy_mean_confidence(f), 0.6463636363636365);
  EXPECT_EQ(f.mean_confidence(), 0.6463636363636364);
  EXPECT_EQ(numpy_mean_confidence(SkeletonFrame{}), 0.0);
}

// ------------------------------------------------------------------ config
TEST(ControlPipelineConfig, SourceLossLimitsDefaultsAndValidation) {
  const double cyc = 1.0 / 30.0;
  auto limits = [&](const char* yaml) { return source_loss_limits(YAML::Load(yaml), cyc); };
  EXPECT_EQ(limits("{safety: {source_timeout_s: null, source_estop_s: null}}"),
            std::make_pair(2.0 * cyc, 3.0));
  EXPECT_EQ(limits("{}"), std::make_pair(2.0 * cyc, 3.0));
  EXPECT_EQ(limits("{safety: {source_timeout_s: 0.1, source_estop_s: 0.5}}"),
            std::make_pair(0.1, 0.5));
  EXPECT_EQ(limits("{safety: {source_timeout_s: 0.2, source_estop_s: 0.2}}"),
            std::make_pair(0.2, 0.2));
  for (const char* bad : {"{safety: {source_timeout_s: 0}}", "{safety: {source_timeout_s: -1}}",
                          "{safety: {source_timeout_s: .inf}}", "{safety: {source_timeout_s: .nan}}",
                          "{safety: {source_timeout_s: 0.1, source_estop_s: 0.05}}",
                          "{safety: {source_estop_s: .inf}}", "{safety: {source_estop_s: 0.01}}"}) {
    SCOPED_TRACE(bad);
    EXPECT_THROW(limits(bad), std::invalid_argument);
  }
  EXPECT_THROW(limits("{safety: {source_timeout_s: abc}}"), std::runtime_error);
}

TEST(ControlPipelineConfig, CycleDtIsSlowerOfLoopAndCamera) {
  auto cyc = [](const char* yaml) {
    const YAML::Node n = YAML::Load(yaml);
    return cycle_dt_from_cfg(n, default_loop_dt(n));
  };
  EXPECT_EQ(cyc("{main: {loop_rate_hz: 60}, tracker: {realsense: {fps: 30}}}"), 1.0 / 30.0);
  EXPECT_EQ(cyc("{main: {loop_rate_hz: 60}, tracker: {realsense: {fps: null}}}"), 1.0 / 60.0);
  EXPECT_EQ(cyc("{main: {loop_rate_hz: 60}, tracker: {realsense: {fps: 0}}}"), 1.0 / 60.0);
  EXPECT_EQ(cyc("{main: {loop_rate_hz: 20}, tracker: {realsense: {fps: 30}}}"), 1.0 / 20.0);
  EXPECT_EQ(cyc("{}"), 1.0 / 60.0);
  // Code review #5: 0 Hz -> inf dt would disable the watchdog; reject.
  for (const char* bad : {"{main: {loop_rate_hz: 0}}", "{main: {loop_rate_hz: -30}}",
                          "{main: {loop_rate_hz: .inf}}", "{main: {loop_rate_hz: .nan}}"}) {
    SCOPED_TRACE(bad);
    EXPECT_THROW(cyc(bad), std::invalid_argument);
  }
}

TEST(ControlPipelineConfig, BuildSafetyConfigFromRepoConfig) {
  const YAML::Node cfg = default_cfg();
  const double loop_dt = default_loop_dt(cfg);
  const SafetyConfig c = build_safety_config(cfg, loop_dt, /*with_hotkey=*/false, "mock");
  EXPECT_EQ(c.deadman_key, "space");
  EXPECT_EQ(c.estop_key, "esc");
  EXPECT_EQ(c.confidence_threshold, 0.5);
  EXPECT_EQ(c.loss_grace_period_s, 0.5);
  EXPECT_EQ(c.ramp_to_safe_s, 1.5);
  EXPECT_EQ(c.watchdog_factor, 4);
  EXPECT_EQ(c.cycle_dt_s, 1.0 / 30.0);
  EXPECT_EQ(c.max_output_velocity_rad_s, 3.0);
  EXPECT_EQ(c.safe_pose.size(), 13u);
  EXPECT_EQ(c.safe_pose.at("r_shoulder_pitch"), 1.4);
  EXPECT_TRUE(c.allow_without_deadman);
  EXPECT_FALSE(c.require_reference);
  EXPECT_TRUE(c.watchdog_thread);
  EXPECT_FALSE(build_safety_config(cfg, loop_dt, true, "mock").allow_without_deadman);
  for (const char* sim : {"mock", "mujoco", "pybullet"})
    EXPECT_FALSE(build_safety_config(cfg, loop_dt, false, sim).require_reference) << sim;
  for (const char* hw : {"udp", "dynamixel", "anything"})
    EXPECT_TRUE(build_safety_config(cfg, loop_dt, false, hw).require_reference) << hw;
  EXPECT_THROW(build_safety_config(YAML::Load("{safety: {estop_key: esc}}"), loop_dt, false, "mock"),
               std::runtime_error);
}

TEST(ControlPipelineConfig, FromYamlMirrorsTeleopStepBuilders) {
  const ControlPipelineConfig d = ControlPipelineConfig::from_yaml(default_cfg());
  EXPECT_EQ(d.cycle_dt, 1.0 / 30.0);
  EXPECT_EQ(d.source_timeout_s, 2.0 / 30.0);
  EXPECT_EQ(d.source_estop_s, 3.0);
  EXPECT_EQ(d.hold_after_loss_s, 0.5);
  // default.yaml has no keypoint_smoother: TeleopStep defaults.
  EXPECT_EQ(d.keypoint_smoother.min_cutoff, 0.5);
  EXPECT_EQ(d.keypoint_smoother.beta, 0.005);
  EXPECT_EQ(d.keypoint_smoother.d_cutoff, 1.0);
  EXPECT_EQ(d.one_euro.min_cutoff, 1.0);
  EXPECT_EQ(d.one_euro.beta, 0.05);
  EXPECT_EQ(d.limiter.limits.at("r_elbow").soft_max, 2.79 * 0.9);
  EXPECT_EQ(d.limiter.limits.at("r_elbow").max_velocity, 6.0);
  EXPECT_EQ(d.limiter.velocity_violation_factor, 5.0);
  EXPECT_EQ(d.limiter.max_dt_s, 0.15);
  EXPECT_TRUE(d.output_gain.empty());
  EXPECT_TRUE(d.rest_offsets.empty());
  EXPECT_EQ(d.robot.upper_arm_length, 0.060);
  EXPECT_EQ(d.robot.shoulder_offset[2], 0.090);
  EXPECT_EQ(d.fallback_arm_length, 0.55);
  EXPECT_EQ(d.calibration_frames, 30);
  EXPECT_FALSE(config_gravity_up(default_cfg()));

  const YAML::Node ubp = load_config(kRepo + "/config/ubp.yaml");
  const ControlPipelineConfig u = ControlPipelineConfig::from_yaml(ubp);
  EXPECT_EQ(u.keypoint_smoother.min_cutoff, 1.5);
  EXPECT_EQ(u.keypoint_smoother.beta, 0.03);
  ASSERT_TRUE(u.limiter.max_acceleration);
  EXPECT_EQ(*u.limiter.max_acceleration, 30.0);
  EXPECT_EQ(u.output_gain.at("r_elbow"), 1.0);  // was 3.0 (HMR2-only compensation, retired)
  EXPECT_EQ(u.robot.kinematics, "ubp");
  EXPECT_EQ(u.limiter.velocity_violation_factor, 50.0);
  ASSERT_TRUE(config_gravity_up(ubp));
  EXPECT_EQ(*config_gravity_up(ubp), Eigen::Vector3d(0.0, -1.0, 0.0));

  // Explicit cycle_dt overrides the config-derived one (source timeout follows).
  const ControlPipelineConfig c = ControlPipelineConfig::from_yaml(default_cfg(), 0.05);
  EXPECT_EQ(c.cycle_dt, 0.05);
  EXPECT_EQ(c.source_timeout_s, 0.1);

  YAML::Node broken = default_cfg();
  broken["filter"].remove("one_euro");
  EXPECT_THROW(ControlPipelineConfig::from_yaml(broken), std::runtime_error);
  SpySafety spy;
  ControlPipelineConfig invalid = d;
  invalid.source_estop_s = 0.01;
  EXPECT_THROW(ControlPipeline(invalid, spy), std::invalid_argument);
}

// ------------------------------------------------------------------ records
TEST(ReplayRunner, PyFloatReprMatchesPython) {
  const std::pair<double, const char*> cases[] = {
      {0.1, "0.1"},
      {1e-05, "1e-05"},
      {1.5e-05, "1.5e-05"},
      {0.0001, "0.0001"},
      {1e16, "1e+16"},
      {1e15, "1000000000000000.0"},
      {123.0, "123.0"},
      {0.0, "0.0"},
      {-0.0, "-0.0"},
      {5e-324, "5e-324"},
      {1.7976931348623157e+308, "1.7976931348623157e+308"},
      {12345678901234567.0, "1.2345678901234568e+16"},
      {-2.5e-7, "-2.5e-07"},
      {0.30000000000000004, "0.30000000000000004"},
      {1e22, "1e+22"},
      {9999999999999998.0, "9999999999999998.0"},
      {0.9499999999999997, "0.9499999999999997"},
  };
  for (const auto& [v, want] : cases) EXPECT_EQ(py_float_repr(v), want);
}

TEST(ReplayRunner, RenderRecordSchemaOrderAndNulls) {
  E2ERecord r;
  r.i = 3;
  r.t = 0.5;
  r.stage = "cmd";
  r.mean_conf = 1.0;
  r.raw = JointMap{{"b", 1.0}, {"a", kNaN}};
  r.filtered = JointMap{};
  r.sent = {JointMap{{"a", -0.25}}};
  r.ramping = true;
  r.source_lost = 2;
  EXPECT_EQ(render_record(r),
            R"({"i":3,"t":0.5,"stage":"cmd","mean_conf":1.0,"raw":{"a":null,"b":1.0},)"
            R"("filtered":{},"sent":[{"a":-0.25}],"estopped":false,"ramping":true,"source_lost":2})");
  E2ERecord e;
  e.stage = "event";
  EXPECT_EQ(render_record(e),
            R"({"i":0,"t":0.0,"stage":"event","mean_conf":0.0,"raw":null,"filtered":null,)"
            R"("sent":[],"estopped":false,"ramping":false,"source_lost":0})");
}

namespace {
ReplayRunOptions mock_replay() {
  ReplayRunOptions o;
  o.publisher_kind = "mock";
  return o;
}
std::vector<E2ERecord> run_fixture(const std::string& path, const ReplayRunOptions& opt = mock_replay()) {
  return run_lockstep_replay(default_cfg(), load_replay(path), opt);
}
const E2ERecord& at_t(const std::vector<E2ERecord>& rs, double t, const char* stage) {
  for (const auto& r : rs)
    if (std::abs(r.t - t) < 1e-9 && r.stage == stage) return r;
  throw std::runtime_error("no record at t");
}
}  // namespace

TEST(ReplayRunner, DeterministicAcrossRuns) {
  LogCapture logs;
  const std::string p = std::string(ITU_E2E_TOOLS_DIR) + "/fixtures/nan_frame.jsonl";
  const auto a = run_fixture(p);
  const auto b = run_fixture(p);
  ASSERT_EQ(a.size(), b.size());
  for (std::size_t k = 0; k < a.size(); ++k) EXPECT_EQ(render_record(a[k]), render_record(b[k]));
}

TEST(ReplayRunner, OperatorFixtureEstopHoldResetRefusedResetSlew) {
  LogCapture logs;
  const auto rs = run_fixture(std::string(ITU_E2E_TOOLS_DIR) + "/fixtures/operator.jsonl");
  ASSERT_EQ(rs.size(), 313u);
  // estop press at 5.01 latches; the reset at 6.01 (deadman held) is refused;
  // deadman released at 6.51; the reset at 7.01 clears.
  EXPECT_FALSE(at_t(rs, 3.51, "event").estopped);
  // The scripted estop press latches at the event itself, as live
  // AppRunner::apply_event (re-review #6 item 4; before: on the next frame).
  EXPECT_TRUE(at_t(rs, 5.01, "event").estopped);
  EXPECT_TRUE(rs[static_cast<std::size_t>(&at_t(rs, 5.01, "event") - rs.data()) + 1].estopped);
  EXPECT_TRUE(at_t(rs, 6.01, "event").estopped);
  EXPECT_TRUE(at_t(rs, 6.51, "event").estopped);
  EXPECT_FALSE(at_t(rs, 7.01, "event").estopped);

  // While latched, every send repeats the held pose.
  std::optional<JointMap> held;
  double last_t = 0.0;
  JointMap last_sent;
  bool after_reset = false;
  int checked = 0;
  for (const auto& r : rs) {
    if (r.t > 5.01 && r.t < 7.01) {
      for (const auto& s : r.sent) {
        if (!held) held = s;
        EXPECT_EQ(s, *held) << "t=" << r.t;
      }
    }
    if (after_reset && checked < 15) {
      // Resume through the slew limiter: |step| <= 3.0 rad/s * dt.
      for (const auto& s : r.sent) {
        for (const auto& [j, v] : s)
          EXPECT_LE(std::abs(v - last_sent.at(j)), 3.0 * (r.t - last_t) + 1e-12) << j << " t=" << r.t;
        ++checked;
      }
    }
    if (!r.sent.empty()) {
      last_sent = r.sent.back();
      last_t = r.t;
    }
    if (std::abs(r.t - 7.01) < 1e-9 && r.stage == "event") after_reset = true;
  }
  ASSERT_TRUE(held);
  EXPECT_EQ(checked, 15);
  EXPECT_TRUE(rs.back().estopped);  // final estop at 9.01
}

TEST(ReplayRunner, GapFixtureRampsThenEstopsAtSourceEstop) {
  LogCapture logs;
  const auto rs = run_fixture(std::string(ITU_E2E_TOOLS_DIR) + "/fixtures/gap.jsonl");
  ASSERT_EQ(rs.size(), 152u);
  bool saw_short_loss = false, saw_estop = false;
  for (std::size_t k = 1; k < rs.size(); ++k) {
    if (rs[k - 1].stage != "gap") continue;
    if (rs[k].source_lost > 0 && !rs[k].estopped) saw_short_loss = true;
    if (rs[k].source_lost > 0 && rs[k].estopped) saw_estop = true;
  }
  EXPECT_TRUE(saw_short_loss);
  EXPECT_TRUE(saw_estop);
  EXPECT_TRUE(rs.back().estopped);
}

TEST(ReplayRunner, FrameTimingCollectedPerFrame) {
  LogCapture logs;
  std::vector<double> step_s;
  ReplayRunOptions opt = mock_replay();
  opt.frame_step_seconds = &step_s;
  const auto rs = run_fixture(kRepo + "/tests/fixtures/arm_circle.jsonl", opt);
  EXPECT_EQ(step_s.size(), rs.size());  // arm_circle has frames only
  for (double s : step_s) EXPECT_GE(s, 0.0);
}

// ReplayRunOptions::publisher_kind has no default: a forgotten kind must not
// silently get the sim rules (Python run_reference publisher_kind, required).
TEST(ReplayRunner, RequiresThePublisherKind) {
  EXPECT_TRUE(ReplayRunOptions{}.publisher_kind.empty());
  EXPECT_THROW(run_lockstep_replay(default_cfg(), ReplayData{}, ReplayRunOptions{}), std::invalid_argument);
  EXPECT_NO_THROW(run_lockstep_replay(default_cfg(), ReplayData{}, mock_replay()));
}

// hw-safety F-B: after a D8 ramp / E-stop the filter restarts from the pose
// actually SENT (one normal step from it), not from its pre-interruption state;
// while E-stopped nothing is reseeded (resync on the first frame after reset).
TEST(ControlPipeline, ResyncAfterRampOrEstopReseedsFromSentPose) {
  Fixture fx;
  const auto frames = tpose_frames();
  const StepResult last = fx.run_until_cmd(frames, 32);
  ASSERT_EQ(last.stage, Stage::Cmd);
  JointMap sent = last.filtered->positions;
  sent["r_shoulder_pitch"] += 1.0;  // the robot was ramped elsewhere
  fx.spy.sent = sent;
  fx.spy.state.estopped = true;
  const StepResult during = fx.pipe.on_frame(frames[32], frames[32].timestamp, std::nullopt);
  ASSERT_EQ(during.stage, Stage::Cmd);
  // E-stopped: no reseed yet -> still tracks from the filter's own reference.
  EXPECT_LT(std::abs(during.filtered->positions.at("r_shoulder_pitch") -
                     last.filtered->positions.at("r_shoulder_pitch")),
            0.5);
  fx.spy.state.estopped = false;  // reset
  const StepResult after = fx.pipe.on_frame(frames[33], frames[33].timestamp, std::nullopt);
  ASSERT_EQ(after.stage, Stage::Cmd);
  const double cap = fx.cfg.limiter.limits.at("r_shoulder_pitch").max_velocity * fx.cfg.cycle_dt;
  EXPECT_LE(std::abs(after.filtered->positions.at("r_shoulder_pitch") - sent.at("r_shoulder_pitch")),
            cap + 1e-9);
  EXPECT_GT(std::abs(after.filtered->positions.at("r_shoulder_pitch") -
                     last.filtered->positions.at("r_shoulder_pitch")),
            1.0 - cap - 1e-9);
}

// Review finding C (Python test_hw_safety_rr21 test_c_*): one dropped frame
// (gap = source_timeout_s) must not restart the filter from rest; a timeout
// that changed what was sent (update() not tracking, ramp, HOLD) still resyncs.
// spy.sent is 1 rad off on r_shoulder_pitch: a resync shows as a jump to it.
namespace {
struct GapResult {
  double last;   // r_shoulder_pitch of the last filtered command before the gap
  double after;  // ... of the first frame after it
  double sent;   // ... of the sent pose
  double cap;    // one-cycle filter step
};
GapResult run_gap(Fixture& fx, double gap, const std::function<void()>& during = {}) {
  const auto frames = tpose_frames();
  const StepResult last = fx.run_until_cmd(frames, 32);
  EXPECT_EQ(last.stage, Stage::Cmd);
  JointMap sent = last.filtered->positions;
  sent["r_shoulder_pitch"] += 1.0;
  fx.spy.sent = sent;
  const double now = frames[31].timestamp + gap;
  if (during) during();
  EXPECT_TRUE(fx.pipe.on_source_timeout(now));
  fx.spy.state.ramping = false;
  fx.spy.tracked = true;
  SkeletonFrame f = frames[33];
  f.timestamp = now;
  const StepResult r = fx.pipe.on_frame(f, now, std::nullopt);
  EXPECT_EQ(r.stage, Stage::Cmd);
  return {last.filtered->positions.at("r_shoulder_pitch"), r.filtered->positions.at("r_shoulder_pitch"),
          sent.at("r_shoulder_pitch"),
          fx.cfg.limiter.limits.at("r_shoulder_pitch").max_velocity * fx.cfg.cycle_dt};
}
}  // namespace

TEST(ControlPipeline, ReviewCSingleDroppedFrameDoesNotRestartTheFilter) {
  Fixture fx;
  const GapResult g = run_gap(fx, fx.cfg.source_timeout_s + 1e-4);
  EXPECT_LT(std::abs(g.after - g.last), 0.5);  // before: reseeded to the sent pose (~1 rad)
  EXPECT_TRUE(fx.spy.holds.empty());
}

TEST(ControlPipeline, ReviewCTimeoutResyncsWhenTheSendChanged) {
  {
    SCOPED_TRACE("update() did not track");
    Fixture fx;
    const GapResult g = run_gap(fx, fx.cfg.source_timeout_s + 1e-4, [&] { fx.spy.tracked = false; });
    EXPECT_LE(std::abs(g.after - g.sent), g.cap + 1e-9);
  }
  {
    SCOPED_TRACE("ramping");
    Fixture fx;
    const GapResult g = run_gap(fx, fx.cfg.source_timeout_s + 1e-4, [&] { fx.spy.state.ramping = true; });
    EXPECT_LE(std::abs(g.after - g.sent), g.cap + 1e-9);
  }
  {
    SCOPED_TRACE("HOLD (hold_after_loss_s)");
    Fixture fx;
    const GapResult g = run_gap(fx, fx.cfg.hold_after_loss_s + 0.01);
    EXPECT_LE(std::abs(g.after - g.sent), g.cap + 1e-9);
    EXPECT_FALSE(fx.spy.holds.empty());
  }
}

// Review finding B (Python test_hw_safety_rr21 test_b_*): the first deadman
// press with nothing sent reseeds from the pose feedback; the filter tracked
// the operator (tpose) while the deadman was released through calibration.
TEST(ControlPipeline, ReviewBFirstPressWithNothingSentReseedsFromFeedback) {
  LogCapture logs;
  Fixture fx;
  const auto frames = tpose_frames();
  ASSERT_GE(frames.size(), 61u);
  for (const auto& kv : fx.cfg.limiter.limits) fx.spy.reference[kv.first] = 0.0;  // robot pose
  fx.spy.deadman = false;
  StepResult before;
  for (std::size_t k = 0; k < 60; ++k) before = fx.pipe.on_frame(frames[k], frames[k].timestamp, std::nullopt);
  ASSERT_EQ(before.stage, Stage::Cmd);
  double far = 0.0;
  for (const auto& [j, v] : before.filtered->positions) far = std::max(far, std::abs(v));
  EXPECT_GT(far, 0.5);  // the filter tracks the operator, away from the robot
  fx.spy.deadman = true;  // first press; sent_pose() still empty
  const StepResult press = fx.pipe.on_frame(frames[60], frames[60].timestamp, std::nullopt);
  ASSERT_EQ(press.stage, Stage::Cmd);
  for (const auto& [j, v] : press.filtered->positions)
    EXPECT_LE(std::abs(v), fx.cfg.limiter.limits.at(j).max_velocity * fx.cfg.cycle_dt + 1e-9) << j;
}

TEST(ControlPipeline, ReviewBStartSeedRetriedWhileFeedbackIsEmpty) {
  LogCapture logs;
  Fixture fx;
  const auto frames = tpose_frames();
  for (std::size_t k = 0; k < 10; ++k) {
    if (k == 5)
      for (const auto& kv : fx.cfg.limiter.limits) fx.spy.reference[kv.first] = 0.0;
    fx.pipe.on_frame(frames[k], frames[k].timestamp, std::nullopt);
  }
  // frames 0..4 (empty) and 5 (seeded); before: once, never retried
  EXPECT_EQ(fx.spy.reference_calls, 6);
  EXPECT_EQ(fx.pipe.ik_seed().at("r_shoulder_pitch"), 0.0);
}

// Review R1 (Python test_hw_safety_rr22 test_r1_*): on hardware
// (require_reference) a press with nothing sent and no pose feedback at that
// frame keeps the resync armed and does not command (deadman sample false)
// until feedback is there; then the filter restarts from the robot pose.
TEST(ControlPipeline, ReviewR1PressWithoutFeedbackKeepsTheResyncArmed) {
  LogCapture logs;
  Fixture fx;
  const auto frames = tpose_frames();
  ASSERT_GE(frames.size(), 66u);
  JointMap robot;
  for (const auto& kv : fx.cfg.limiter.limits) robot[kv.first] = 0.0;
  fx.spy.require_ref = true;
  fx.spy.reference = robot;  // seeded at frame 0
  fx.spy.deadman = false;
  for (std::size_t k = 0; k < 60; ++k) fx.pipe.on_frame(frames[k], frames[k].timestamp, std::nullopt);
  fx.spy.deadman = true;     // first press, nothing sent ...
  fx.spy.reference.clear();  // ... and the bus read fails
  for (std::size_t k = 60; k < 65; ++k) {
    SCOPED_TRACE("frame " + std::to_string(k));
    const StepResult r = fx.pipe.on_frame(frames[k], frames[k].timestamp, std::nullopt);
    ASSERT_EQ(r.stage, Stage::Cmd);
    ASSERT_FALSE(fx.spy.deadman_samples.empty());
    EXPECT_EQ(fx.spy.deadman_samples.back(), std::optional<bool>(false));  // before: true
  }
  fx.spy.reference = robot;  // feedback back
  const StepResult r = fx.pipe.on_frame(frames[65], frames[65].timestamp, std::nullopt);
  ASSERT_EQ(r.stage, Stage::Cmd);
  EXPECT_EQ(fx.spy.deadman_samples.back(), std::optional<bool>(true));
  for (const auto& [j, v] : r.filtered->positions)  // before: the operator pose (resync consumed)
    EXPECT_LE(std::abs(v), fx.cfg.limiter.limits.at(j).max_velocity * fx.cfg.cycle_dt + 1e-9) << j;
}

// Review R1, startup variant: the deadman held from the start (no resync
// runs) and no feedback until after the first filtered command: nothing is
// commanded until the start seed succeeds (before: the seed stopped retrying at
// the first filtered command).
TEST(ControlPipeline, ReviewR1DeadmanHeldFromStartWaitsForTheSeed) {
  LogCapture logs;
  Fixture fx;
  const auto frames = tpose_frames();
  ASSERT_GE(frames.size(), 41u);
  fx.spy.require_ref = true;
  for (std::size_t k = 0; k < 40; ++k) {
    const StepResult r = fx.pipe.on_frame(frames[k], frames[k].timestamp, std::nullopt);
    if (r.stage == Stage::Cmd) {
      EXPECT_EQ(fx.spy.deadman_samples.back(), std::optional<bool>(false)) << k;
    }
  }
  ASSERT_FALSE(fx.spy.deadman_samples.empty());  // frames 29..39 were Cmd
  for (const auto& kv : fx.cfg.limiter.limits) fx.spy.reference[kv.first] = 0.0;
  const StepResult r = fx.pipe.on_frame(frames[40], frames[40].timestamp, std::nullopt);
  ASSERT_EQ(r.stage, Stage::Cmd);
  EXPECT_EQ(fx.spy.deadman_samples.back(), std::optional<bool>(true));
  for (const auto& [j, v] : r.filtered->positions)
    EXPECT_LE(std::abs(v), fx.cfg.limiter.limits.at(j).max_velocity * fx.cfg.cycle_dt + 1e-9) << j;
}

TEST(ControlPipeline, ReviewR1SimWithoutReferenceStillRestartsCanonically) {
  Fixture fx;  // spy.require_ref false (sim), no reference
  const auto frames = tpose_frames();
  fx.spy.deadman = false;
  for (std::size_t k = 0; k < 60; ++k) fx.pipe.on_frame(frames[k], frames[k].timestamp, std::nullopt);
  fx.spy.deadman = true;
  fx.pipe.on_frame(frames[60], frames[60].timestamp, std::nullopt);
  EXPECT_EQ(fx.spy.deadman_samples.back(), std::optional<bool>(true));  // commands at once
}

// hw-safety re-review #3 item 1: operator re-acquisition and a source loss
// longer than the timeout latch the SafetyLayer operator HOLD.
TEST(ControlPipeline, OperatorReacquiredAndSourceLossLatchHold) {
  Fixture fx;
  auto frames = tpose_frames();
  const StepResult last = fx.run_until_cmd(frames, 32);
  ASSERT_EQ(last.stage, Stage::Cmd);
  EXPECT_TRUE(fx.spy.holds.empty());
  SkeletonFrame f = frames[32];
  f.operator_reacquired = true;
  fx.pipe.on_frame(f, f.timestamp, std::nullopt);
  ASSERT_EQ(fx.spy.holds.size(), 1u);
  EXPECT_EQ(fx.spy.holds[0], "operator re-acquired");
  // safety.hold_after_loss_s = 0.5: a 0.3 s loss is D8 only, 1.0 s latches.
  ASSERT_TRUE(fx.pipe.on_source_timeout(f.timestamp + 0.3));
  EXPECT_EQ(fx.spy.holds.size(), 1u);
  ASSERT_TRUE(fx.pipe.on_source_timeout(f.timestamp + 1.0));
  ASSERT_EQ(fx.spy.holds.size(), 2u);
  EXPECT_EQ(fx.spy.holds[1], "source lost");
}

// Re-review #4 F1: a resync (deadman press, E-stop reset, HOLD clear) takes
// the decomposition's continuity from the SENT pose (/ output_gain), not the
// canonical solution. F11: re-acquisition recalibrates (no cmd until done).
TEST(ControlPipeline, ResyncContinuityFromSentPoseAndReacquisitionRecalibrates) {
  Fixture fx;
  auto frames = tpose_frames();
  ASSERT_EQ(fx.run_until_cmd(frames, 32).stage, Stage::Cmd);
  JointMap sent = fx.spy.sent;
  sent["r_wrist_yaw"] = 0.7;  // not measured by tpose (no hands): survives as reference
  fx.spy.sent = sent;
  fx.spy.state.estopped = true;
  fx.pipe.on_frame(frames[32], frames[32].timestamp, std::nullopt);
  fx.spy.state.estopped = false;
  fx.pipe.on_frame(frames[33], frames[33].timestamp, std::nullopt);
  // continuity reference = sent pose (/ gain 1), then the frame's raw outputs merged in
  ASSERT_EQ(fx.pipe.continuity_reference().count("r_wrist_yaw"), 1u);
  EXPECT_EQ(fx.pipe.continuity_reference().at("r_wrist_yaw"), 0.7);

  SkeletonFrame f = frames[34];
  f.operator_reacquired = true;
  const StepResult r = fx.pipe.on_frame(f, f.timestamp, std::nullopt);
  EXPECT_EQ(r.stage, Stage::Calib);
  EXPECT_FALSE(fx.pipe.calibration());
  int calib = 0;
  for (std::size_t k = 35; k < frames.size() && k < 35 + 40; ++k) {
    const StepResult rr = fx.pipe.on_frame(frames[k], frames[k].timestamp, std::nullopt);
    if (rr.stage == Stage::Calib) ++calib;
    else break;
  }
  EXPECT_GE(calib, fx.cfg.calibration_frames - 2);
}

// Re-review #4 F7: the speed-up limit is required for non-sim publishers.
TEST(ControlPipeline, AccelerationLimitRequiredForNonSim) {
  YAML::Node cfg = default_cfg();
  const double loop_dt = default_loop_dt(cfg);
  EXPECT_EQ(*build_safety_config(cfg, loop_dt, true, "udp").max_output_acceleration_rad_s2, 30.0);
  cfg["filter"].remove("max_acceleration_rad_s2");
  EXPECT_THROW(build_safety_config(cfg, loop_dt, true, "udp"), std::invalid_argument);
  EXPECT_FALSE(build_safety_config(cfg, loop_dt, false, "mock").max_output_acceleration_rad_s2);
}

// Re-review #5 item 2: the HOLD-clearing deadman press (HOLD still latched,
// hold_pending() false: update() clears it later in the frame) resyncs on THAT
// frame, not one frame late (Python test_hw_safety_rr5 item 2).
TEST(ControlPipeline, Rr5HoldClearingPressResyncsOnThatFrame) {
  Fixture fx;
  const auto frames = tpose_frames();
  const StepResult last = fx.run_until_cmd(frames, 32);
  ASSERT_EQ(last.stage, Stage::Cmd);
  JointMap sent = last.filtered->positions;
  sent["r_shoulder_pitch"] += 1.0;  // the robot was ramped elsewhere (D8 under HOLD)
  fx.spy.sent = sent;
  fx.spy.hold = "source lost";
  fx.spy.pending = true;  // HOLD blocking: no reseed
  const StepResult during = fx.pipe.on_frame(frames[32], frames[32].timestamp, std::nullopt);
  ASSERT_EQ(during.stage, Stage::Cmd);
  EXPECT_LT(std::abs(during.filtered->positions.at("r_shoulder_pitch") -
                     last.filtered->positions.at("r_shoulder_pitch")),
            0.5);
  fx.spy.pending = false;  // the clearing press: still latched until update()
  const StepResult press = fx.pipe.on_frame(frames[33], frames[33].timestamp, std::nullopt);
  ASSERT_EQ(press.stage, Stage::Cmd);
  const double cap = fx.cfg.limiter.limits.at("r_shoulder_pitch").max_velocity * fx.cfg.cycle_dt;
  EXPECT_LE(std::abs(press.filtered->positions.at("r_shoulder_pitch") - sent.at("r_shoulder_pitch")),
            cap + 1e-9);
}

// Re-review #6 item 2: a deadman whose press lands right after the NEXT read
// of it (between the pipeline's resync read and update()'s own read).
class FlipHotkey : public HotkeyBackend {
 public:
  bool is_pressed(const std::string& k) override {
    if (k != "space") return false;
    if (blip) return ++blip_reads == 1;  // only the frame's first read says held
    const bool v = deadman;
    if (flip) {
      flip = false;
      deadman = true;
    }
    return v;
  }
  void start() override {}
  void stop() override {}
  bool deadman = true;
  bool flip = false;
  bool blip = false;  // re-review #7 F3: pipeline sample held, update()'s read released
  int blip_reads = 0;
};

class NullPublisher : public Publisher {
 public:
  void start() override {}
  void stop() override {}
  void set_target(const JointCommand&) override {}
};

struct RealSafetyRig {
  // violation_factor: filter.velocity_violation_factor override (default.yaml: 5).
  // config: repo-relative config file (default config/default.yaml).
  explicit RealSafetyRig(const std::string& fixture,
                         std::optional<double> violation_factor = std::nullopt,
                         const std::string& config = "config/default.yaml")
      : yaml([&] {
          YAML::Node y = load_config(kRepo + "/" + config);
          if (violation_factor) y["filter"]["velocity_violation_factor"] = *violation_factor;
          return y;
        }()),
        scfg([this] {
          SafetyConfig c = build_safety_config(yaml, 1.0 / 60.0, true, "mock");
          c.watchdog_thread = false;
          return c;
        }()),
        safety(&pub, scfg, &hk, [this] { return t; }),
        pipe(yaml, safety, kCycle) {
    for (const auto& it : load_replay(kRepo + "/tests/fixtures/" + fixture).items)
      if (it.kind == ReplayItem::Kind::Frame) frames.push_back(it.frame.frame);
    safety.start();
    pipe.start(0.0);
  }
  ~RealSafetyRig() { safety.stop(); }
  StepResult frame(std::size_t i) {
    t = static_cast<double>(i) * kCycle;
    SkeletonFrame f = frames.at(i);
    f.timestamp = t;
    return pipe.on_frame(f, t, std::nullopt);
  }
  static constexpr double kCycle = 1.0 / 30.0;
  double t = 0.0;
  YAML::Node yaml;
  NullPublisher pub;
  FlipHotkey hk;
  SafetyConfig scfg;
  SafetyLayer safety;
  ControlPipeline pipe;
  std::vector<SkeletonFrame> frames;
};

// arm_circle: the operator keeps moving while the deadman is released, so the
// filter's target drifts from the held (sent) pose. A press between the two
// reads must not command toward that unreseeded target on its frame (Python
// test_hw_safety_rr6 item 2). Violation factor 50 (= config/filter.yaml, ubp.yaml):
// with default.yaml's 5 the now-limited r_shoulder_yaw target (1.17 rad from the
// sent pose after the release) trips the 5x velocity-violation hold for frames
// 60..68 (re-review #8), so nothing would move on frame 61.
TEST(ControlPipeline, Rr6PressBetweenTheTwoDeadmanReadsDoesNotCommandUnreseeded) {
  LogCapture logs;
  RealSafetyRig rig("arm_circle.jsonl", 50.0);
  std::vector<JointMap> sent_after;
  for (std::size_t i = 0; i < 75; ++i) {
    if (i >= 50 && i < 60) rig.hk.deadman = false;
    if (i == 60) rig.hk.flip = true;  // pipeline reads released, update() would read pressed
    const StepResult r = rig.frame(i);
    if (i >= 40) ASSERT_EQ(r.stage, Stage::Cmd) << i;
    sent_after.push_back(rig.safety.sent_pose());
  }
  EXPECT_EQ(sent_after[60], sent_after[59]);  // before: stepped toward the unreseeded target
  bool moved = false;
  for (const auto& [j, v] : sent_after[60])
    if (std::abs(sent_after[61].at(j) - v) > 1e-6) moved = true;
  EXPECT_TRUE(moved);
}

// Re-review #7 F3 (Python test_hw_safety_rr7): the pipeline's sample says held
// (it reseeds), update()'s own read says released (nothing commanded): the next
// commanding frame is reseeded again, so its filter step starts from rest.
// Violation factor 50: see Rr6PressBetweenTheTwoDeadmanReadsDoesNotCommandUnreseeded.
TEST(ControlPipeline, Rr7ReleaseBetweenTheTwoDeadmanReadsReseedsTheNextFrame) {
  LogCapture logs;
  RealSafetyRig rig("arm_circle.jsonl", 50.0);
  std::vector<JointMap> sent, filt;
  for (std::size_t i = 0; i < 70; ++i) {
    rig.hk.deadman = !(i >= 45 && i < 60);
    rig.hk.blip = i == 60;
    rig.hk.blip_reads = 0;
    const StepResult r = rig.frame(i);
    filt.push_back(r.filtered ? r.filtered->positions : JointMap{});
    sent.push_back(rig.safety.sent_pose());
  }
  EXPECT_EQ(sent[60], sent[59]);  // the blip frame commands nothing
  bool moved = false;
  for (const auto& [j, v] : sent[60])
    if (std::abs(sent[61].at(j) - v) > 1e-6) moved = true;
  EXPECT_TRUE(moved);
  // Reseeded at rest: the first filter step is acceleration-limited (30 rad/s^2
  // x one cycle^2 = 0.033 rad; before: 0.10 rad, continuing frame 60's velocity).
  const double dt = RealSafetyRig::kCycle;
  EXPECT_LE(std::abs(filt[61].at("r_shoulder_roll") - sent[60].at("r_shoulder_roll")),
            30.0 * dt * dt + 1e-6);
}

// HOLD variant (tpose): the HOLD-clearing press between the two reads clears
// the HOLD one frame later, on the frame that also resyncs.
TEST(ControlPipeline, Rr6HoldClearingPressBetweenTheTwoReadsWaitsAFrame) {
  LogCapture logs;
  RealSafetyRig rig("tpose.jsonl");
  std::optional<std::size_t> cleared_at;
  for (std::size_t i = 0; i < 70; ++i) {
    if (i == 40) rig.safety.latch_hold("source lost");
    if (i >= 45 && i < 50) rig.hk.deadman = false;
    if (i == 50) rig.hk.flip = true;
    rig.frame(i);
    if (!cleared_at && i >= 40 && !rig.safety.hold_latched()) cleared_at = i;
  }
  ASSERT_TRUE(cleared_at);
  EXPECT_EQ(*cleared_at, 51u);  // before: cleared by update() on the flip frame (50)
}

// Re-review #5 condition 4: the bench low-speed profile loads in C++ too
// (include of ubp.yaml) and passes the hardware safety-config builder.
TEST(ControlPipelineConfig, Rr5BenchFirstTeleopProfile) {
  const YAML::Node cfg = load_config(kRepo + "/config/bench_first_teleop.yaml");
  const double loop_dt = default_loop_dt(cfg);
  const SafetyConfig sc = build_safety_config(cfg, loop_dt, true, "dynamixel");
  EXPECT_EQ(sc.max_output_velocity_rad_s, 1.0);
  EXPECT_EQ(sc.ramp_to_safe_s, 2.0);
  EXPECT_TRUE(sc.require_reference);
  ASSERT_TRUE(sc.max_output_acceleration_rad_s2);
  EXPECT_EQ(*sc.max_output_acceleration_rad_s2, 30.0);
  const auto [timeout, estop] = source_loss_limits(cfg, sc.cycle_dt_s);
  // The D8 ramp ends before E-stop("source lost"): conf-0 updates start at
  // source_timeout_s, the ramp on the first update past the grace (up to one
  // cycle later), then ramp_to_safe_s (re-review #6 item 5).
  EXPECT_LT(timeout + sc.loss_grace_period_s + sc.cycle_dt_s + sc.ramp_to_safe_s, estop);
  EXPECT_EQ(cfg["publisher"]["dynamixel"]["profile_velocity"].as<int>(), 50);
  const SafetyConfig base =
      build_safety_config(load_config(kRepo + "/config/ubp.yaml"), loop_dt, true, "dynamixel");
  EXPECT_EQ(base.max_output_velocity_rad_s, 3.0);  // defaults unchanged
  EXPECT_EQ(base.ramp_to_safe_s, 1.5);
}

// Re-review #8 (Python test_hw_safety_rr8): every shipped config that has
// filter.mechanical_limits lists every commanded joint (default.yaml and
// loose_visibility.yaml had no shoulder_yaw: no limit of any kind), and every
// full config passes the startup guard.
TEST(ControlPipelineConfig, Rr8ShippedConfigsLimitEveryCommandedJoint) {
  const auto& req = required_limit_joints();
  ASSERT_EQ(req.size(), 14u);
  for (const char* j : {"r_shoulder_yaw", "l_shoulder_yaw", "r_wrist_yaw", "neck_yaw"})
    EXPECT_NE(std::find(req.begin(), req.end(), j), req.end()) << j;
  EXPECT_EQ(std::find(req.begin(), req.end(), "torso_yaw"), req.end());
  int checked = 0;
  for (const auto& e : std::filesystem::directory_iterator(kRepo + "/config")) {
    if (e.path().extension() != ".yaml") continue;
    if (e.path().filename() == "talos_gripper.yaml") {  // gripper not ported: refused (R4-5)
      EXPECT_THROW(load_config(e.path()), std::runtime_error);
      continue;
    }
    const YAML::Node cfg = load_config(e.path());
    const YAML::Node mech = cfg["filter"] ? cfg["filter"]["mechanical_limits"] : YAML::Node();
    if (!mech || !mech.IsMap()) continue;
    ++checked;
    for (const auto& j : req) EXPECT_TRUE(mech[j]) << e.path().filename().string() << ": " << j;
    if (cfg["filter"]["one_euro"]) {  // a full config, not an include fragment
      EXPECT_NO_THROW(ControlPipelineConfig::from_yaml(cfg)) << e.path().filename().string();
    }
  }
  EXPECT_GE(checked, 5);  // bench_first_teleop, default, joint_limit, loose_visibility, ubp
}

TEST(ControlPipelineConfig, Rr8MissingCommandedJointLimitRefusesToStart) {
  YAML::Node ubp = load_config(kRepo + "/config/ubp.yaml");
  ubp["filter"]["mechanical_limits"].remove("r_shoulder_yaw");
  try {
    ControlPipelineConfig::from_yaml(ubp);
    ADD_FAILURE() << "no throw";
  } catch (const std::runtime_error& e) {
    EXPECT_NE(std::string(e.what()).find("r_shoulder_yaw"), std::string::npos) << e.what();
  }
  YAML::Node d = default_cfg();
  d["filter"]["mechanical_limits"].remove("l_wrist_pitch");
  d["filter"]["mechanical_limits"].remove("neck_yaw");
  try {
    ControlPipelineConfig::from_yaml(d);
    ADD_FAILURE() << "no throw";
  } catch (const std::runtime_error& e) {
    const std::string w = e.what();
    EXPECT_NE(w.find("l_wrist_pitch"), std::string::npos) << w;
    EXPECT_NE(w.find("neck_yaw"), std::string::npos) << w;
  }
  // torso_yaw is not required (no repo robot model has it; joint_limit.yaml lists none).
  YAML::Node t = default_cfg();
  t["filter"]["mechanical_limits"].remove("torso_yaw");
  EXPECT_NO_THROW(ControlPipelineConfig::from_yaml(t));
}

// arm_circle rr6/rr7 rig: deadman released 45..59, pressed at 60 (reseed from
// the sent pose). Before: r_shoulder_yaw had no limits, so the reseeded filter
// returned the raw target (1.17 rad from the sent pose) and the sent pose
// slewed to -3.63 rad, past the +-3.14 mechanical range.
TEST(ControlPipeline, Rr8ReseedAfterDeadmanPressKeepsShoulderYawLimited) {
  LogCapture logs;
  RealSafetyRig rig("arm_circle.jsonl");
  const double max_v = rig.yaml["filter"]["max_velocity_rad_s"].as<double>();
  const double factor = rig.yaml["filter"]["joint_limits_factor"].as<double>();
  const YAML::Node mech = load_config(kRepo + "/config/ubp.yaml")["filter"]["mechanical_limits"];
  const double lo = mech["r_shoulder_yaw"][0].as<double>() * factor;
  const double hi = mech["r_shoulder_yaw"][1].as<double>() * factor;
  std::vector<JointMap> sent, filt;
  for (std::size_t i = 0; i < 90; ++i) {
    rig.hk.deadman = !(i >= 45 && i < 60);
    const StepResult r = rig.frame(i);
    if (i >= 40) ASSERT_EQ(r.stage, Stage::Cmd) << i;
    filt.push_back(r.filtered ? r.filtered->positions : JointMap{});
    sent.push_back(rig.safety.sent_pose());
  }
  double gap = 0.0;
  for (const auto& [j, v] : sent[59])
    if (filt[60].count(j)) gap = std::max(gap, std::abs(filt[60].at(j) - v));
  EXPECT_LE(gap, max_v * RealSafetyRig::kCycle + 1e-9);  // before: 1.1702 (r_shoulder_yaw)
  for (std::size_t i = 60; i < 90; ++i) {
    EXPECT_GE(sent[i].at("r_shoulder_yaw"), lo - 1e-9) << i;  // before: -3.629
    EXPECT_LE(sent[i].at("r_shoulder_yaw"), hi + 1e-9) << i;
  }
}

// ---- hw-safety re-review #8 minor findings (Python test_hw_safety_rr9) -----

// F1: Mode A computes torso_yaw, config/ubp.yaml does not limit it -> never
// commanded (before: filtered and sent unclamped).
TEST(ControlPipeline, Rr9ModeAUbpNeverCommandsTorsoYaw) {
  LogCapture logs;
  RealSafetyRig rig("arm_circle.jsonl", std::nullopt, "config/ubp.yaml");
  ASSERT_FALSE(rig.yaml["filter"]["mechanical_limits"]["torso_yaw"]);
  int n_cmd = 0;
  for (std::size_t i = 0; i < 90; ++i) {
    const StepResult r = rig.frame(i);
    if (r.stage != Stage::Cmd) continue;
    ++n_cmd;
    ASSERT_TRUE(r.raw && r.filtered);
    EXPECT_TRUE(r.raw->count("torso_yaw")) << i;  // computed ...
    EXPECT_FALSE(r.filtered->positions.count("torso_yaw")) << i;  // ... never commanded
  }
  EXPECT_GT(n_cmd, 30);
  EXPECT_FALSE(rig.safety.sent_pose().count("torso_yaw"));
  EXPECT_TRUE(rig.safety.sent_pose().count("r_shoulder_yaw"));
  EXPECT_EQ(logs.count(LogLevel::Warn, "torso_yaw has no filter limits"), 1);
}

// F2: non-finite / empty mechanical limits and a bad joint_limits_factor
// refuse to start (startup guard: from_yaml and build_safety_config share
// mechanical_limits()); load_config's joint-limit policy refuses non-finite.
TEST(ControlPipelineConfig, Rr9NonFiniteOrEmptyLimitsRefuseToStart) {
  const double inf = std::numeric_limits<double>::infinity();
  for (const std::pair<double, double>& bad :
       {std::pair<double, double>{-inf, inf}, {kNaN, 1.0}, {0.0, kNaN}, {0.5, 0.5}, {1.0, -1.0}}) {
    YAML::Node y = load_config(kRepo + "/config/ubp.yaml");
    YAML::Node pair(YAML::NodeType::Sequence);
    pair.push_back(bad.first);
    pair.push_back(bad.second);
    y["filter"]["mechanical_limits"]["r_elbow"] = pair;
    try {
      ControlPipelineConfig::from_yaml(y);
      ADD_FAILURE() << "no throw " << bad.first << " " << bad.second;
    } catch (const std::runtime_error& e) {
      EXPECT_NE(std::string(e.what()).find("mechanical_limits.r_elbow must be finite with lo < hi"),
                std::string::npos)
          << e.what();
    }
    EXPECT_THROW(build_safety_config(y, 1.0 / 60.0, false, "mock"), std::runtime_error);
  }
  // A YAML file's .inf / .nan parse as numbers and reach the same check.
  for (const char* text : {"filter: {mechanical_limits: {a: [-.inf, .inf]}}",
                           "filter: {mechanical_limits: {a: [0.0, .nan]}}"}) {
    try {
      mechanical_limits(YAML::Load(text));
      ADD_FAILURE() << "no throw " << text;
    } catch (const std::runtime_error& e) {
      EXPECT_NE(std::string(e.what()).find("must be finite with lo < hi"), std::string::npos)
          << e.what();
    }
  }
  EXPECT_EQ(mechanical_limits(YAML::Load("filter: {mechanical_limits: {a: [-1, 2]}}")).at("a"),
            (std::pair<double, double>{-1.0, 2.0}));
  for (double factor : {kNaN, inf, 0.0, -0.9}) {
    YAML::Node d = default_cfg();
    d["filter"]["joint_limits_factor"] = factor;
    EXPECT_THROW(ControlPipelineConfig::from_yaml(d), std::runtime_error) << factor;
  }
  for (const char* sec : {"filter", "robot"}) {
    YAML::Node y = load_config(kRepo + "/config/ubp.yaml");
    YAML::Node pair(YAML::NodeType::Sequence);
    pair.push_back(std::string(sec) == "robot" ? 0.0 : kNaN);
    pair.push_back(std::string(sec) == "robot" ? inf : 2.0);
    y[sec][std::string(sec) == "robot" ? "joint_limits" : "mechanical_limits"]["l_elbow"] = pair;
    EXPECT_THROW(apply_joint_limit_policy(y), std::runtime_error) << sec;
  }
}

// F3: default.yaml (factor 5 x 6 rad/s x one 30 fps frame = 1.0 rad): after a
// reseed with the target 1.2 rad away the joint is held for as long as that
// lasts (rule unchanged), logged once at the start and once at the end.
TEST(ControlPipelineConfig, Rr9DefaultYamlHoldAfterReseedLoggedOnce) {
  LogCapture logs;
  const ControlPipelineConfig c = ControlPipelineConfig::from_yaml(default_cfg());
  FilterAndLimiter fl(c.one_euro, c.limiter);
  constexpr double kCycle = 1.0 / 30.0;
  fl.reseed({{"neck_yaw", 0.0}}, -kCycle);
  for (int i = 0; i < 300; ++i)
    ASSERT_EQ(fl({{"neck_yaw", 1.2}}, i * kCycle, i * kCycle).positions.at("neck_yaw"), 0.0) << i;
  EXPECT_GT(fl({{"neck_yaw", 0.9}}, 300 * kCycle, 300 * kCycle).positions.at("neck_yaw"), 0.0);
  EXPECT_EQ(logs.count(LogLevel::Warn, "velocity violation on neck_yaw, holding"), 1);
  EXPECT_EQ(logs.count(LogLevel::Warn,
                       "velocity violation on neck_yaw ended after 10.00 s (300 samples held)"),
            1);
}

// F6: build_safety_config bounds what is sent by the MECHANICAL limits; every
// shipped safe_pose is inside them; a safe_pose outside refuses to start.
TEST(ControlPipelineConfig, Rr9SafetyPositionLimitsAreTheMechanicalLimits) {
  for (const char* name :
       {"ubp.yaml", "default.yaml", "bench_first_teleop.yaml", "loose_visibility.yaml"}) {
    const YAML::Node cfg = load_config(kRepo + "/config/" + name);
    const SafetyConfig sc = build_safety_config(cfg, 1.0 / 60.0, false, "mock");
    const YAML::Node mech = cfg["filter"]["mechanical_limits"];
    ASSERT_EQ(sc.position_limits.size(), mech.size()) << name;
    for (const auto& kv : mech) {
      const auto& lim = sc.position_limits.at(kv.first.as<std::string>());
      EXPECT_EQ(lim.first, kv.second[0].as<double>()) << name;
      EXPECT_EQ(lim.second, kv.second[1].as<double>()) << name;
    }
    NullPublisher pub;
    EXPECT_NO_THROW(SafetyLayer layer(&pub, sc)) << name;
  }
  YAML::Node cfg = load_config(kRepo + "/config/ubp.yaml");
  cfg["safety"]["safe_pose"]["r_elbow"] = 3.0;  // mechanical r_elbow: [0, 2.79]
  NullPublisher pub;
  try {
    SafetyLayer layer(&pub, build_safety_config(cfg, 1.0 / 60.0, false, "mock"));
    ADD_FAILURE() << "no throw";
  } catch (const std::invalid_argument& e) {
    EXPECT_NE(std::string(e.what()).find("safe_pose.r_elbow"), std::string::npos) << e.what();
  }
}

// ---- hw-safety re-review #9 (tests/test_hw_safety_rr10.py) ----------------

namespace {
YAML::Node lohi(double lo, double hi) {
  YAML::Node p(YAML::NodeType::Sequence);
  p.push_back(lo);
  p.push_back(hi);
  return p;
}

void expect_runtime_error(const std::function<void()>& fn, const std::string& needle) {
  try {
    fn();
    ADD_FAILURE() << "no throw, expected: " << needle;
  } catch (const std::runtime_error& e) {
    EXPECT_NE(std::string(e.what()).find(needle), std::string::npos) << e.what();
  }
}
}  // namespace

// F1: joint_limits_factor must be finite and in (0, 1] at both sites
// (from_yaml = Python build_filter; apply_joint_limit_policy read it unchecked).
TEST(ControlPipelineConfig, Rr10BadLimitsFactorRefusedAtBothSites) {
  for (double factor : {1.1, kNaN, 0.0}) {
    SCOPED_TRACE(factor);
    YAML::Node y = load_config(kRepo + "/config/ubp.yaml");
    y["filter"]["joint_limits_factor"] = factor;
    expect_runtime_error([&] { ControlPipelineConfig::from_yaml(y); },
                         "joint_limits_factor must be finite and in (0, 1]");
    expect_runtime_error([&] { apply_joint_limit_policy(y); },
                         "joint_limits_factor must be finite and in (0, 1]");
  }
  YAML::Node one = load_config(kRepo + "/config/ubp.yaml");
  one["filter"]["joint_limits_factor"] = 1.0;
  apply_joint_limit_policy(one);
  const JointLimits l = ControlPipelineConfig::from_yaml(one).limiter.limits.at("r_elbow");
  EXPECT_EQ(l.soft_min, 0.0);
  EXPECT_EQ(l.soft_max, 2.79);
}

// F1: a range that excludes 0 is intersected with the mechanical range (before:
// elbow [0.05, 2.79] x 0.9 -> soft_min 0.045 < 0.05); the IK limits follow.
TEST(ControlPipelineConfig, Rr10ZeroExcludingRangeStaysInsideMechanicalRange) {
  YAML::Node y = load_config(kRepo + "/config/ubp.yaml");
  ASSERT_EQ(y["filter"]["joint_limits_factor"].as<double>(), 0.9);
  y["filter"]["mechanical_limits"]["r_elbow"] = lohi(0.05, 2.79);
  y["filter"]["mechanical_limits"]["l_wrist_pitch"] = lohi(-1.57, -0.05);
  const auto limits = ControlPipelineConfig::from_yaml(y).limiter.limits;
  EXPECT_EQ(limits.at("r_elbow").soft_min, 0.05);
  EXPECT_EQ(limits.at("r_elbow").soft_max, 2.79 * 0.9);
  EXPECT_EQ(limits.at("l_wrist_pitch").soft_min, -1.57 * 0.9);
  EXPECT_EQ(limits.at("l_wrist_pitch").soft_max, -0.05);
  for (const auto& [joint, lim] : mechanical_limits(y)) {
    EXPECT_LE(lim.first, limits.at(joint).soft_min) << joint;
    EXPECT_LT(limits.at(joint).soft_min, limits.at(joint).soft_max) << joint;
    EXPECT_LE(limits.at(joint).soft_max, lim.second) << joint;
  }
  apply_joint_limit_policy(y);
  EXPECT_EQ(y["robot"]["joint_limits"]["r_elbow"][0].as<double>(), 0.05);
  EXPECT_EQ(y["robot"]["joint_limits"]["r_elbow"][1].as<double>(), 2.79 * 0.9);
  EXPECT_EQ(y["robot"]["joint_limits"]["l_wrist_pitch"][0].as<double>(), -1.57 * 0.9);
  EXPECT_EQ(y["robot"]["joint_limits"]["l_wrist_pitch"][1].as<double>(), -0.05);
}

// F1: x factor past the other bound leaves an empty soft range: refused.
TEST(ControlPipelineConfig, Rr10EmptySoftRangeRefused) {
  for (const auto& [lo, hi] : {std::pair<double, double>{0.05, 0.055}, {-0.055, -0.05}}) {
    SCOPED_TRACE(lo);
    YAML::Node y = load_config(kRepo + "/config/ubp.yaml");
    y["filter"]["mechanical_limits"]["r_elbow"] = lohi(lo, hi);
    expect_runtime_error([&] { ControlPipelineConfig::from_yaml(y); },
                         "filter.mechanical_limits.r_elbow x joint_limits_factor");
    expect_runtime_error([&] { apply_joint_limit_policy(y); }, "empty soft range");
  }
}

// F1: every shipped range has lo <= 0 <= hi with factor <= 1, so the soft
// limits stay exactly mechanical x factor (golden data unchanged).
TEST(ControlPipelineConfig, Rr10ShippedConfigsUnchanged) {
  for (const char* name :
       {"default.yaml", "ubp.yaml", "bench_first_teleop.yaml", "loose_visibility.yaml"}) {
    SCOPED_TRACE(name);
    const YAML::Node y = load_config(kRepo + "/config/" + name);
    const double factor = y["filter"]["joint_limits_factor"].as<double>();
    const auto limits = ControlPipelineConfig::from_yaml(y).limiter.limits;
    for (const auto& [joint, lim] : mechanical_limits(y)) {
      EXPECT_TRUE(lim.first <= 0.0 && 0.0 <= lim.second && factor <= 1.0) << joint;
      EXPECT_EQ(limits.at(joint).soft_min, lim.first * factor) << joint;
      EXPECT_EQ(limits.at(joint).soft_max, lim.second * factor) << joint;
    }
  }
}

// F2: an empty / incomplete position_limits is refused for a non-sim publisher
// (like max_acceleration_rad_s2); sim and mock keep accepting it.
TEST(ControlPipelineConfig, Rr10PositionLimitsRequiredForNonSim) {
  const double loop_dt = 1.0 / 60.0;
  const YAML::Node base = load_config(kRepo + "/config/ubp.yaml");
  const SafetyConfig ok = build_safety_config(base, loop_dt, true, "dynamixel");
  for (const auto& j : required_limit_joints()) EXPECT_TRUE(ok.position_limits.count(j)) << j;

  YAML::Node empty = YAML::Clone(base);
  empty["filter"]["mechanical_limits"] = YAML::Node(YAML::NodeType::Map);
  YAML::Node partial = YAML::Clone(base);
  partial["filter"]["mechanical_limits"].remove("head_pitch");
  for (const char* hw : {"dynamixel", "udp"}) {
    SCOPED_TRACE(hw);
    try {
      build_safety_config(empty, loop_dt, true, hw);
      ADD_FAILURE() << "no throw (empty)";
    } catch (const std::invalid_argument& e) {
      EXPECT_NE(std::string(e.what()).find("position bound is required"), std::string::npos)
          << e.what();
    }
    try {
      build_safety_config(partial, loop_dt, true, hw);
      ADD_FAILURE() << "no throw (partial)";
    } catch (const std::invalid_argument& e) {
      EXPECT_NE(std::string(e.what()).find("no entry for head_pitch"), std::string::npos)
          << e.what();
    }
  }
  for (const char* sim : {"mock", "mujoco", "pybullet"}) {
    SCOPED_TRACE(sim);
    EXPECT_TRUE(build_safety_config(empty, loop_dt, false, sim).position_limits.empty());
    EXPECT_FALSE(
        build_safety_config(partial, loop_dt, false, sim).position_limits.count("head_pitch"));
  }
}

// Review R1 + R2 with the real SafetyLayer (Python test_hw_safety_rr22
// test_r1_press_with_empty_feedback_keeps_the_resync_armed /
// test_r2_pipeline_seed_and_resync_retries_share_one_backoff): require_reference,
// a bus whose reads can fail, reads and sends recorded on the virtual clock.
namespace {
class HiccupPublisher : public Publisher {
 public:
  explicit HiccupPublisher(const double* t) : t_(t) {}
  void start() override {}
  void stop() override {}
  void set_target(const JointCommand& c) override { sent.emplace_back(*t_, c.positions); }
  std::optional<JointMap> joint_state_feedback() override {
    reads.push_back(*t_);
    if (!on) return std::nullopt;
    return pose;
  }
  bool on = true;
  JointMap pose;
  std::vector<double> reads;
  std::vector<std::pair<double, JointMap>> sent;

 private:
  const double* t_;
};

struct HwRig {
  HwRig()
      : yaml(load_config(kRepo + "/config/default.yaml")),
        cfg(ControlPipelineConfig::from_yaml(yaml)),
        scfg([this] {
          SafetyConfig c = build_safety_config(yaml, 1.0 / 60.0, true, "mock");
          c.watchdog_thread = false;
          c.require_reference = true;
          return c;
        }()),
        pub(&t),
        safety(&pub, scfg, &hk, [this] { return t; }),
        pipe(yaml, safety, kCycle) {
    for (const auto& kv : cfg.limiter.limits) pub.pose[kv.first] = 0.0;  // robot pose
    frames = tpose_frames();
    safety.start();
    pipe.start(0.0);
  }
  ~HwRig() { safety.stop(); }
  // Frame i at t = i * kCycle (deadman / bus set by the caller).
  StepResult frame(std::size_t i) {
    t = static_cast<double>(i) * kCycle;
    SkeletonFrame f = frames.at(i);
    f.timestamp = t;
    return pipe.on_frame(f, t, std::nullopt);
  }
  double cap(const std::string& j) const { return cfg.limiter.limits.at(j).max_velocity * kCycle; }
  static constexpr double kCycle = 1.0 / 30.0;
  double t = 0.0;
  YAML::Node yaml;
  ControlPipelineConfig cfg;
  SafetyConfig scfg;
  FlipHotkey hk;
  HiccupPublisher pub;
  SafetyLayer safety;
  ControlPipeline pipe;
  std::vector<SkeletonFrame> frames;
};
}  // namespace

TEST(ControlPipeline, ReviewR1R2RealLayerPressWithBusHiccupReseedsFromTheRobotPose) {
  LogCapture logs;
  HwRig rig;
  ASSERT_GE(rig.frames.size(), 100u);
  rig.hk.deadman = false;  // released through calibration: the filter tracks the operator
  StepResult before;
  for (std::size_t i = 0; i < 60; ++i) before = rig.frame(i);
  ASSERT_EQ(before.stage, Stage::Cmd);
  double far = 0.0;
  for (const auto& [j, v] : before.filtered->positions) far = std::max(far, std::abs(v));
  EXPECT_GT(far, 0.5);
  rig.hk.deadman = true;  // first press with one failed bus read (frames 60, 61)
  std::optional<std::size_t> first_cmd;
  StepResult at_first;
  for (std::size_t i = 60; i < 100; ++i) {
    rig.pub.on = !(i < 62);
    const std::size_t before_sends = rig.pub.sent.size();
    const StepResult r = rig.frame(i);
    if (!first_cmd && rig.pub.sent.size() > before_sends) {
      first_cmd = i;
      at_first = r;
    }
  }
  ASSERT_TRUE(first_cmd.has_value());
  const double t_press = 60 * HwRig::kCycle;
  // the next read is due kFeedbackRetryS after the failed one (R2)
  const double t_first = static_cast<double>(*first_cmd) * HwRig::kCycle;
  EXPECT_GE(t_first, t_press + kFeedbackRetryS);
  EXPECT_LT(t_first, t_press + kFeedbackRetryS + HwRig::kCycle);
  ASSERT_TRUE(at_first.filtered);
  for (const auto& [j, v] : at_first.filtered->positions)  // before: the operator pose
    EXPECT_LE(std::abs(v), rig.cap(j) + 1e-9) << j;
  for (const auto& [j, v] : rig.pub.sent.front().second) EXPECT_LE(std::abs(v), rig.cap(j) + 1e-9) << j;
}

TEST(ControlPipeline, ReviewR2RealLayerSeedAndResyncRetriesShareOneBackoff) {
  LogCapture logs;
  HwRig rig;
  rig.pub.on = false;  // no feedback for 3 s
  const std::size_t start_reads = rig.pub.reads.size();  // SafetyLayer::start()
  for (std::size_t i = 0; i < 90; ++i) {
    rig.hk.deadman = i >= 60;  // start-seed retries, then resync retries
    rig.frame(i);
  }
  const std::vector<double> reads(rig.pub.reads.begin() + static_cast<std::ptrdiff_t>(start_reads),
                                  rig.pub.reads.end());
  EXPECT_LE(reads.size(), 1u + static_cast<std::size_t>(rig.t / kFeedbackRetryS));  // before: >= 1 per frame
  for (std::size_t k = 1; k < reads.size(); ++k)
    EXPECT_GE(reads[k] - reads[k - 1], kFeedbackRetryS - 1e-12) << k;
  EXPECT_TRUE(rig.pub.sent.empty());
}

// Review R7 (Python test_hw_safety_rr22 test_r7_*, test_teleop_step_numik
// test_withheld_frames_do_not_fake_a_deadman_release): on hardware with nothing
// to (re)seed from (no pose feedback yet / in its retry backoff) the pipeline
// withholds the frame. It used to pass a deadman sample of false into update()
// for that, which recorded a release: an operator HOLD then cleared on the next
// frame without the operator ever letting go.
namespace {
class FixedSolver final : public ArmIkSolver {
 public:
  bool has_arm(const std::string&) const override { return true; }
  void set_seed(const JointMap&) override {}
  std::optional<JointMap> solve_arm(const std::string& side, const Eigen::Vector3d&,
                                    const Eigen::Vector3d&, const Eigen::Vector3d&) override {
    const std::string p = side == "right" ? "r" : "l";
    return JointMap{{p + "_shoulder_pitch_joint", 0.4}, {p + "_elbow_joint", 0.8}};
  }
};

// SafetyLayerCalls that also records every command update_tracked() TRACKED
// (SafetyLayer::update returned true), for the F1 source-loss tests.
class RecordingCalls final : public SafetyCalls {
 public:
  explicit RecordingCalls(SafetyLayer& s) : inner_(s) {}
  void update(const JointCommand& c, double conf, std::optional<bool> d) override {
    inner_.update(c, conf, d);
  }
  bool update_tracked(const JointCommand& c, double conf, std::optional<bool> d) override {
    const bool t = inner_.update_tracked(c, conf, d);
    if (t) tracked.push_back(c.positions);
    return t;
  }
  bool update_withheld(const JointCommand& c, double conf, bool d) override {
    ++withheld;
    return inner_.update_withheld(c, conf, d);
  }
  void note_alive() override { inner_.note_alive(); }
  void trigger_estop(const std::string& reason) override { inner_.trigger_estop(reason); }
  SafetyLayer::DebugState debug_state() const override { return inner_.debug_state(); }
  JointMap sent_pose() const override { return inner_.sent_pose(); }
  bool deadman_held() override { return inner_.deadman_held(); }
  void latch_hold(const std::string& reason) override { inner_.latch_hold(reason); }
  std::optional<std::string> hold_latched() const override { return inner_.hold_latched(); }
  bool hold_pending(bool d) override { return inner_.hold_pending(d); }
  JointMap initial_reference_pose() override { return inner_.initial_reference_pose(); }
  bool require_reference() const override { return inner_.require_reference(); }
  std::optional<std::string> self_collision_robot() const override {
    return inner_.self_collision_robot();
  }
  std::vector<JointMap> tracked;  // commands update_tracked() tracked
  int withheld = 0;

 private:
  SafetyLayerCalls inner_;
};

struct HoldRig {
  // reacquire: frame 0 is the first acquisition (HOLD "operator re-acquired").
  // latch_from: the self-collision avoidance hook (avoid_fn: after the resync
  // read hold_pending(), before update()) latches a HOLD on the first frame at
  // or after it, as the stall escalation does.
  HoldRig(bool reacquire, bool numik = false)
      : yaml(load_config(kRepo + "/config/default.yaml")),
        cfg([this] {
          ControlPipelineConfig c = ControlPipelineConfig::from_yaml(yaml, kCycle);
          c.avoid_fn = [this](const JointMap& targets, const JointMap&) {
            if (latch_from && !latched_at && t >= *latch_from - 1e-9) {
              safety.latch_hold("test: latched mid-frame");
              latched_at = t;
            }
            return std::make_pair(targets, std::map<std::string, std::string>{});
          };
          return c;
        }()),
        scfg([this] {
          SafetyConfig c = build_safety_config(yaml, 1.0 / 60.0, true, "mock");
          c.watchdog_thread = false;
          c.require_reference = true;
          return c;
        }()),
        pub(&t),
        safety(&pub, scfg, &hk, [this] { return t; }),
        calls(safety),
        pipe(cfg, calls, numik ? &ik : nullptr) {
    for (const auto& kv : cfg.limiter.limits) pub.pose[kv.first] = 0.0;  // robot pose
    frames = tpose_frames();
    frames.at(0).operator_reacquired = reacquire;
    safety.start();
    pipe.start(0.0);
  }
  ~HoldRig() { safety.stop(); }
  // Frames [0, n): deadman(i) / feedback(i) set the key and the bus per frame.
  void run(std::size_t n, const std::function<bool(std::size_t)>& deadman,
           const std::function<bool(std::size_t)>& feedback) {
    for (std::size_t i = 0; i < n; ++i) {
      t = static_cast<double>(i) * kCycle;
      hk.deadman = deadman(i);
      pub.on = feedback(i);
      SkeletonFrame f = frames.at(i);
      f.timestamp = t;
      const std::size_t sends = pub.sent.size();
      results.push_back(pipe.on_frame(f, t, std::nullopt));
      holds.push_back(safety.hold_latched());
      if (!first_send && pub.sent.size() > sends) first_send = i;
    }
  }
  // Nothing sent before frame k; frame k commands from the robot pose within
  // the per-frame step bound.
  void expect_first_send_at(std::size_t k) const {
    ASSERT_TRUE(first_send.has_value());
    EXPECT_EQ(*first_send, k);
    EXPECT_FALSE(holds.at(k).has_value());
    const StepResult& r = results.at(k);
    ASSERT_EQ(r.stage, Stage::Cmd);
    ASSERT_TRUE(r.filtered);
    for (const auto& [j, v] : r.filtered->positions) EXPECT_LE(std::abs(v), cap(j) + 1e-9) << j;
    ASSERT_FALSE(pub.sent.empty());
    for (const auto& [j, v] : pub.sent.front().second) EXPECT_LE(std::abs(v), cap(j) + 1e-9) << j;
  }
  // Frames [from, to) whose HOLD reason is not `reason`.
  std::vector<std::size_t> not_held(std::size_t from, std::size_t to, const std::string& reason) const {
    std::vector<std::size_t> out;
    for (std::size_t i = from; i < to; ++i)
      if (holds.at(i) != std::optional<std::string>(reason)) out.push_back(i);
    return out;
  }
  double cap(const std::string& j) const { return cfg.limiter.limits.at(j).max_velocity * kCycle; }
  static constexpr double kCycle = 1.0 / 30.0;
  double t = 0.0;
  YAML::Node yaml;
  ControlPipelineConfig cfg;
  SafetyConfig scfg;
  FlipHotkey hk;
  HiccupPublisher pub;
  SafetyLayer safety;
  RecordingCalls calls;
  FixedSolver ik;
  ControlPipeline pipe;
  std::vector<SkeletonFrame> frames;
  std::vector<StepResult> results;
  std::vector<std::optional<std::string>> holds;  // hold_latched() after each frame
  std::optional<std::size_t> first_send;
  std::optional<double> latch_from;
  std::optional<double> latched_at;
};
}  // namespace

TEST(ControlPipeline, ReviewR7DeadmanHeldThroughoutWithoutFeedbackKeepsTheHold) {
  LogCapture logs;
  HoldRig rig(true);
  // held from app start (stuck / weighted key), HOLD latched at frame 0, no pose
  // feedback until the read due at t = 1.5 s; a real release at frames 80-81
  // and a press from frame 82
  rig.run(100, [](std::size_t i) { return !(i >= 80 && i < 82); },
          [](std::size_t i) { return i >= 40; });
  bool withheld_cmd = false;
  for (std::size_t i = 30; i < 45; ++i) withheld_cmd = withheld_cmd || rig.results[i].stage == Stage::Cmd;
  EXPECT_TRUE(withheld_cmd);  // the withheld frames ran update()
  // before: HOLD cleared and commands sent from the seed frame on
  EXPECT_EQ(rig.not_held(0, 82, "operator re-acquired"), std::vector<std::size_t>{});
  rig.expect_first_send_at(82);
  EXPECT_FALSE(rig.safety.debug_state().estopped);  // liveness kept: no watchdog / E-stop
}

TEST(ControlPipeline, ReviewR7RealReleaseWhileWithheldStillCounts) {
  LogCapture logs;
  HoldRig rig(true);
  // released at frames 33-59 (inside the no-feedback window), pressed at frame
  // 60 after the feedback is back: the interlock clears the HOLD
  rig.run(80, [](std::size_t i) { return !(i >= 33 && i < 60); },
          [](std::size_t i) { return i >= 40; });
  EXPECT_EQ(rig.not_held(0, 60, "operator re-acquired"), std::vector<std::size_t>{});
  rig.expect_first_send_at(60);
}

// The other withheld site (resync_after_interruption: nothing sent, no feedback
// at the press), with a HOLD latched by the avoidance stage on that frame (after
// hold_pending() was read).
// Before: the made-up release let the held press clear the HOLD once the
// feedback was back.
TEST(ControlPipeline, ReviewR7HoldLatchedOnAWithheldResyncFrameNeedsARealRelease) {
  LogCapture logs;
  HoldRig rig(false);
  rig.latch_from = 60 * HoldRig::kCycle;
  // seeded at frame 0; released through calibration; feedback lost from frame
  // 55 to 89; pressed at 60 and held to frame 109; released 110-111; press 112
  rig.run(120, [](std::size_t i) { return i >= 60 && !(i >= 110 && i < 112); },
          [](std::size_t i) { return !(i >= 55 && i < 90); });
  ASSERT_TRUE(rig.latched_at.has_value());
  EXPECT_EQ(*rig.latched_at, 60 * HoldRig::kCycle);
  EXPECT_EQ(rig.not_held(60, 112, "test: latched mid-frame"), std::vector<std::size_t>{});
  rig.expect_first_send_at(112);
}

// Mode N: no calibration, so the frames are withheld from frame 0.
TEST(ControlPipeline, ReviewR7NumikWithheldFramesDoNotFakeARelease) {
  LogCapture logs;
  HoldRig rig(true, /*numik=*/true);
  rig.run(50, [](std::size_t i) { return !(i >= 40 && i < 42); },
          [](std::size_t i) { return i >= 10; });
  for (std::size_t i = 0; i < 15; ++i) EXPECT_EQ(rig.results[i].stage, Stage::Cmd) << i;
  // before: HOLD cleared and commands sent from the seed frame (15)
  EXPECT_EQ(rig.not_held(0, 42, "operator re-acquired"), std::vector<std::size_t>{});
  rig.expect_first_send_at(42);
  EXPECT_FALSE(rig.safety.debug_state().estopped);
}

// Source loss must not command a filter state that was never reseeded (Python
// tests/test_source_loss_resync.py). on_source_timeout used to call update(last
// filtered, conf 0) with no withhold, whatever the resync state; last_filtered_
// follows the operator also on withheld frames and while the deadman is
// released, and the loss grace passes the command through. Route 1: hardware,
// nothing sent, the HOLD-clearing press lands on a withheld frame, the tracker
// drops and a feedback read succeeds in the gap -> slewed toward the stale
// operator pose. Route 2: released while the filter tracks the operator, the
// tracker drops, a press in the gap -> tracked the stale pose without a reseed.
namespace {
StepResult loss_frame(HoldRig& rig, std::size_t i, bool deadman, bool feedback) {
  rig.t = static_cast<double>(i) * HoldRig::kCycle;
  rig.hk.deadman = deadman;
  rig.pub.on = feedback;
  SkeletonFrame f = rig.frames.at(i);
  f.timestamp = rig.t;
  return rig.pipe.on_frame(f, rig.t, std::nullopt);
}

// on_source_timeout every cycle from the first timeout after t_last through
// `until` (deadman held, bus as given).
std::size_t loss_timeouts(HoldRig& rig, double t_last, double until, bool feedback) {
  std::size_t n = 0;
  for (int k = 2; t_last + k * HoldRig::kCycle <= until + 1e-9; ++k) {
    rig.t = t_last + k * HoldRig::kCycle + 1e-6;  // past the threshold (float ulp)
    rig.hk.deadman = true;
    rig.pub.on = feedback;
    EXPECT_TRUE(rig.pipe.on_source_timeout(rig.t).has_value());
    ++n;
  }
  return n;
}

double max_dist(const JointMap& a, const JointMap& ref) {
  double d = 0.0;
  for (const auto& [j, v] : a) d = std::max(d, std::abs(v - (ref.count(j) ? ref.at(j) : 0.0)));
  return d;
}
}  // namespace

TEST(ControlPipeline, SourceLossResyncRoute1HoldClearedOnAWithheldFrameSendsNothing) {
  LogCapture logs;
  HoldRig rig(true);  // HOLD latched at frame 0
  // released through calibration and the first cmd frames; the press at frame
  // 35 clears the HOLD on a withheld frame (nothing sent, no feedback)
  StepResult last;
  for (std::size_t i = 0; i < 36; ++i) last = loss_frame(rig, i, i >= 35, false);
  ASSERT_EQ(last.stage, Stage::Cmd);
  ASSERT_TRUE(last.filtered);
  EXPECT_FALSE(rig.safety.hold_latched().has_value());
  EXPECT_TRUE(rig.pub.sent.empty());
  EXPECT_GT(max_dist(last.filtered->positions, rig.pub.pose), 0.5);  // tracked the operator
  // the tracker drops for 1 s (deadman held); the bus answers again
  const double t_last = 35 * HoldRig::kCycle;
  EXPECT_GT(loss_timeouts(rig, t_last, t_last + 1.0, true), 0u);
  // before: slewed from the feedback pose toward the stale operator pose
  EXPECT_TRUE(rig.pub.sent.empty()) << rig.pub.sent.size();
  EXPECT_FALSE(rig.safety.debug_state().estopped);  // liveness kept
}

TEST(ControlPipeline, SourceLossResyncRoute2PressInTheGapDoesNotTrackTheStalePose) {
  LogCapture logs;
  HoldRig rig(false);
  // seeded at frame 0, held from the start: frames 29-31 tracked and sent;
  // released at 32-59 (the filter keeps tracking the operator)
  StepResult last;
  for (std::size_t i = 0; i < 60; ++i) last = loss_frame(rig, i, i < 32, true);
  ASSERT_FALSE(rig.pub.sent.empty());
  ASSERT_TRUE(last.filtered);
  const std::size_t n_sent = rig.pub.sent.size();
  const JointMap held_pose = rig.pub.sent.back().second;
  EXPECT_GT(max_dist(last.filtered->positions, held_pose), 0.3);
  // the tracker drops for 0.3 s (< hold_after_loss_s); the operator presses at once
  const double t_last = 59 * HoldRig::kCycle;
  EXPECT_GT(loss_timeouts(rig, t_last, t_last + 0.3, true), 0u);
  // before: slewed from the held pose toward the stale filtered pose
  for (std::size_t k = n_sent; k < rig.pub.sent.size(); ++k)
    EXPECT_EQ(rig.pub.sent[k].second, held_pose) << k;
  // the next real frame reseeds from the sent pose and commands one step from it
  const StepResult r = loss_frame(rig, 69, true, true);
  ASSERT_EQ(r.stage, Stage::Cmd);
  ASSERT_TRUE(r.filtered);
  for (const auto& [j, v] : r.filtered->positions) EXPECT_LE(std::abs(v - held_pose.at(j)), rig.cap(j) + 1e-9) << j;
  for (const auto& [j, v] : rig.pub.sent.back().second)
    EXPECT_LE(std::abs(v - held_pose.at(j)), rig.cap(j) + 1e-9) << j;
}

// Reviewer test (a): the HOLD-clearing press is itself withheld (nothing sent,
// no feedback): the HOLD clears, nothing is sent until a feedback read
// succeeds, the first command is one step from the robot pose.
TEST(ControlPipeline, SourceLossResyncHoldClearingPressOnAWithheldFrameWaitsForFeedback) {
  LogCapture logs;
  HoldRig rig(true);
  rig.run(80, [](std::size_t i) { return i >= 35; }, [](std::size_t i) { return i >= 40; });
  EXPECT_EQ(rig.results.at(35).stage, Stage::Cmd);
  EXPECT_FALSE(rig.holds.at(35).has_value());  // cleared on the withheld press
  ASSERT_TRUE(rig.first_send.has_value());
  EXPECT_GE(*rig.first_send, 40u);  // nothing before the feedback is back
  rig.expect_first_send_at(*rig.first_send);
}

// Reviewer test (b): deadman held from the start, no feedback, so the cmd
// frames are withheld; the tracker drops and the bus answers in the gap:
// nothing is sent, and the next real frame seeds from the robot pose.
TEST(ControlPipeline, SourceLossResyncTimeoutWhileWithheldSendsNothing) {
  LogCapture logs;
  HoldRig rig(false);
  StepResult last;
  for (std::size_t i = 0; i < 40; ++i) last = loss_frame(rig, i, true, false);
  ASSERT_EQ(last.stage, Stage::Cmd);
  EXPECT_TRUE(rig.pub.sent.empty());
  const double t_last = 39 * HoldRig::kCycle;
  EXPECT_GT(loss_timeouts(rig, t_last, t_last + 0.4, true), 0u);  // < hold_after_loss_s
  EXPECT_TRUE(rig.pub.sent.empty()) << rig.pub.sent.size();  // before: slewed toward the stale pose
  const StepResult r = loss_frame(rig, 52, true, true);
  ASSERT_EQ(r.stage, Stage::Cmd);
  ASSERT_TRUE(r.filtered);
  ASSERT_EQ(rig.pub.sent.size(), 1u);
  EXPECT_EQ(rig.pub.sent.front().first, rig.t);
  for (const auto& [j, v] : r.filtered->positions) EXPECT_LE(std::abs(v), rig.cap(j) + 1e-9) << j;
  for (const auto& [j, v] : rig.pub.sent.front().second) EXPECT_LE(std::abs(v), rig.cap(j) + 1e-9) << j;
}

// Mode N (no calibration: withheld from frame 0): the same timeout rule.
TEST(ControlPipeline, SourceLossResyncNumikTimeoutWhileWithheldSendsNothing) {
  LogCapture logs;
  HoldRig rig(false, /*numik=*/true);
  for (std::size_t i = 0; i < 10; ++i) EXPECT_EQ(loss_frame(rig, i, true, false).stage, Stage::Cmd) << i;
  EXPECT_TRUE(rig.pub.sent.empty());
  const double t_last = 9 * HoldRig::kCycle;
  EXPECT_GT(loss_timeouts(rig, t_last, t_last + 0.4, true), 0u);
  EXPECT_TRUE(rig.pub.sent.empty()) << rig.pub.sent.size();
}

// hw-safety review F1 (Python tests/test_source_loss_resync.py test_f1_*): a
// tracked, sent cmd frame sets loss_commanding_; the frames after it that send
// no tracked command (AlignErr, Calib, RetargetErr, NanHold, NoBody; Mode N
// NoArms), a new session and an operator re-acquisition used to leave it set,
// also across a deadman release -> press, so the next source timeout tracked
// the pre-release / previous-session target once. An interruption seen on any
// of those frames, a new session and a re-acquisition now clear it.
namespace {
// Frames [0, n) held with feedback: seeded at frame 0, the cmd frames tracked
// and sent. Returns the last tracked target.
JointMap tracked_then(HoldRig& rig, std::size_t n) {
  StepResult last;
  for (std::size_t i = 0; i < n; ++i) last = loss_frame(rig, i, true, true);
  EXPECT_EQ(last.stage, Stage::Cmd);
  EXPECT_FALSE(rig.pub.sent.empty());
  EXPECT_FALSE(rig.calls.tracked.empty());
  return last.filtered ? last.filtered->positions : JointMap{};
}
}  // namespace

TEST(ControlPipeline, SourceLossResyncF1AlignErrReleasePressThenLossDoesNotTrackStaleTarget) {
  LogCapture logs;
  HoldRig rig(false);
  const JointMap stale = tracked_then(rig, 40);
  // AlignErr returns before the interruption check: the release at frame 40 and
  // the press at 41 are never seen by the pipeline
  for (std::size_t i : {40u, 41u}) {
    rig.t = static_cast<double>(i) * HoldRig::kCycle;
    rig.hk.deadman = i == 41;
    SkeletonFrame bad = rig.frames.at(i);
    bad.timestamp = rig.t;
    bad.keypoints["head"] = Eigen::Vector3d(kNaN, kNaN, kNaN);
    ASSERT_EQ(rig.pipe.on_frame(bad, rig.t, std::nullopt).stage, Stage::AlignErr) << i;
  }
  rig.calls.tracked.clear();
  rig.calls.withheld = 0;
  EXPECT_GT(loss_timeouts(rig, 39 * HoldRig::kCycle, 39 * HoldRig::kCycle + 0.3, true), 0u);
  // before: the stale pre-release target tracked on every timeout
  EXPECT_TRUE(rig.calls.tracked.empty()) << rig.calls.tracked.size()
                                         << (rig.calls.tracked.empty() ? false : rig.calls.tracked[0] == stale);
  EXPECT_GT(rig.calls.withheld, 0);
}

TEST(ControlPipeline, SourceLossResyncF1NumikNoArmsReleasePressThenLossDoesNotTrackStaleTarget) {
  LogCapture logs;
  HoldRig rig(false, /*numik=*/true);
  const JointMap stale = tracked_then(rig, 10);
  // released at frame 10 (the interruption check sees it), pressed at 11 (it
  // reseeds from the sent pose); both frames have no solvable arm (elbows
  // rejected) -> NoArms
  for (std::size_t i : {10u, 11u}) {
    rig.t = static_cast<double>(i) * HoldRig::kCycle;
    rig.hk.deadman = i == 11;
    rig.pub.on = true;
    SkeletonFrame f = rig.frames.at(i);
    f.timestamp = rig.t;
    f.confidence["right_elbow"] = 0.0;
    f.confidence["left_elbow"] = 0.0;
    ASSERT_EQ(rig.pipe.on_frame(f, rig.t, std::nullopt).stage, Stage::NoArms) << i;
  }
  rig.calls.tracked.clear();
  rig.calls.withheld = 0;
  EXPECT_GT(loss_timeouts(rig, 9 * HoldRig::kCycle, 9 * HoldRig::kCycle + 0.3, true), 0u);
  EXPECT_TRUE(rig.calls.tracked.empty()) << rig.calls.tracked.size()
                                         << (rig.calls.tracked.empty() ? false : rig.calls.tracked[0] == stale);
  EXPECT_GT(rig.calls.withheld, 0);
}

TEST(ControlPipeline, SourceLossResyncF1NewSessionThenLossDoesNotTrackOldSessionTarget) {
  for (const bool recalibrate : {false, true}) {
    SCOPED_TRACE(recalibrate ? "recalibrate (Calib frames)" : "no frame");
    LogCapture logs;
    HoldRig rig(false);
    const JointMap stale = tracked_then(rig, 40);
    rig.pipe.on_new_session(recalibrate);
    double t_last = 39 * HoldRig::kCycle;
    if (recalibrate) {  // the new session's frames calibrate (deadman held)
      for (std::size_t i = 40; i < 45; ++i)
        ASSERT_EQ(loss_frame(rig, i, true, true).stage, Stage::Calib) << i;
      t_last = 44 * HoldRig::kCycle;
    }
    rig.calls.tracked.clear();
    rig.calls.withheld = 0;
    EXPECT_GT(loss_timeouts(rig, t_last, t_last + 0.3, true), 0u);
    // before: the previous session's last target tracked
    EXPECT_TRUE(rig.calls.tracked.empty()) << rig.calls.tracked.size()
                                           << (rig.calls.tracked.empty() ? false : rig.calls.tracked[0] == stale);
    EXPECT_GT(rig.calls.withheld, 0);
  }
}

// Every non-commanding frame path (deadman released on that frame, held again
// for the timeout) and handler, with a spy (no HOLD state): the next timeout is
// a withheld update, not the tracked one. With the deadman held throughout the
// flag stays (D8 ramp of a sustained unusable stream: ControlPipelineNumik
// OcclusionAfterOneArmRampsBothArmsToSafePoseThenEstops).
namespace {
class WithheldSpy final : public SpySafety {
 public:
  bool update_withheld(const JointCommand&, double, bool) override {
    calls.push_back("update_withheld");
    return false;
  }
};
}  // namespace

TEST(ControlPipeline, SourceLossResyncF1EveryNonCommandingPathClearsLossCommanding) {
  LogCapture logs;
  const auto frames = tpose_frames();
  for (const std::string path :
       {"calib", "align_err", "nan_hold", "no_body", "operator_reacquired", "new_session"}) {
    SCOPED_TRACE(path);
    WithheldSpy spy;
    ControlPipeline pipe(ControlPipelineConfig::from_yaml(default_cfg()), spy);
    pipe.start(0.0);
    StepResult r;
    for (std::size_t k = 0; k < 30; ++k) r = pipe.on_frame(frames[k], frames[k].timestamp, std::nullopt);
    ASSERT_EQ(r.stage, Stage::Cmd);
    SkeletonFrame f = frames[30];
    double t = f.timestamp;
    if (path == "operator_reacquired") {
      pipe.on_operator_reacquired();  // AppRunner, flag on a no_body item
      t = frames[29].timestamp;
    } else if (path == "new_session") {
      pipe.on_new_session(false);
      t = frames[29].timestamp;
    } else {
      if (path == "calib") f.operator_reacquired = true;  // recalibrates
      if (path == "align_err") f.keypoints["head"] = Eigen::Vector3d(kNaN, kNaN, kNaN);
      if (path == "nan_hold") f.keypoints["right_wrist"] = Eigen::Vector3d(kNaN, 0.0, 0.0);
      spy.deadman = false;  // released on this frame only
      const StepResult res =
          path == "no_body" ? pipe.on_frame(std::nullopt, t, std::nullopt) : pipe.on_frame(f, t, std::nullopt);
      EXPECT_STREQ(to_string(res.stage), path.c_str());
      spy.deadman = true;  // pressed again before the timeout
    }
    spy.clear();
    ASSERT_TRUE(pipe.on_source_timeout(t + 0.07));
    EXPECT_EQ(spy.calls, (std::vector<std::string>{"update_withheld"}));  // before: {"update"}
  }
}
