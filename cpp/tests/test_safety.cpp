// SafetyLayer semantics (mirrors tests/test_safety.py) + golden replay of the
// scripted scenario produced by tools/golden/gen_golden.py (safety.json).
#include "itu/mock_publisher.hpp"
#include "itu/safety.hpp"

#include "golden_common.hpp"
#include "log_capture.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <functional>
#include <limits>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace itu;
using itu::test_support::LogCapture;

namespace {

class FakeHotkey : public HotkeyBackend {
 public:
  void press(const std::string& k) {
    std::lock_guard<std::mutex> lk(m_);
    held_.insert(k);
  }
  void release(const std::string& k) {
    std::lock_guard<std::mutex> lk(m_);
    held_.erase(k);
  }
  bool is_pressed(const std::string& k) override {
    std::lock_guard<std::mutex> lk(m_);
    return held_.count(k) > 0;
  }
  void start() override {}
  void stop() override {}

 private:
  std::mutex m_;
  std::set<std::string> held_;
};

class RecordingPublisher : public Publisher {
 public:
  explicit RecordingPublisher(std::optional<JointMap> pose = std::nullopt)
      : pose_(std::move(pose)) {}
  void start() override {}
  void stop() override {}
  void set_target(const JointCommand& c) override {
    std::lock_guard<std::mutex> lk(m_);
    sent_.push_back(c.positions);
  }
  void on_estop() override { ++estop_calls; }
  bool faulted() const override { return fault.load(); }
  std::optional<JointMap> joint_state_feedback() override { return pose_; }

  std::vector<JointMap> sent() {
    std::lock_guard<std::mutex> lk(m_);
    return sent_;
  }

  std::atomic<int> estop_calls{0};
  std::atomic<bool> fault{false};

 private:
  std::mutex m_;
  std::vector<JointMap> sent_;
  std::optional<JointMap> pose_;
};

JointCommand cmd(JointMap p, double ts = 0.0) {
  JointCommand c;
  c.timestamp = ts;
  c.source_frame_ts = ts;
  c.positions = std::move(p);
  return c;
}

SafetyConfig base_cfg() {
  SafetyConfig c;
  c.safe_pose = {{"r_shoulder_pitch", 1.4}, {"r_shoulder_roll", 0.1}, {"r_elbow", 0.2}};
  c.watchdog_thread = false;
  return c;
}

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();

bool wait_for(const std::function<bool()>& pred, double timeout_s) {
  const auto t0 = std::chrono::steady_clock::now();
  while (!pred()) {
    if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > timeout_s)
      return false;
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  return true;
}

}  // namespace

// --- A: E-stop holds last sent, hook once, reset gated by deadman -----------

TEST(Safety, EstopHoldsLastSentAndCallsOnEstopOnce) {
  RecordingPublisher pub;
  FakeHotkey hot;
  double t = 0.0;
  auto cfg = base_cfg();
  cfg.max_output_velocity_rad_s = 0.0;
  SafetyLayer s(&pub, cfg, &hot, [&t] { return t; });
  hot.press("space");
  s.update(cmd({{"j", 0.7}}));
  s.trigger_estop("test");
  s.trigger_estop("again");
  EXPECT_EQ(pub.estop_calls.load(), 1);
  for (int i = 0; i < 3; ++i) {
    t += 0.03;
    s.update(cmd({{"j", 2.0}}));
  }
  const auto sent = pub.sent();
  ASSERT_EQ(sent.size(), 4u);
  for (const auto& p : sent) EXPECT_EQ(p.at("j"), 0.7);  // never zero
}

TEST(Safety, EstopHotkeyBeforeAnythingSentSendsNothing) {
  RecordingPublisher pub;
  FakeHotkey hot;
  double t = 0.0;
  SafetyLayer s(&pub, base_cfg(), &hot, [&t] { return t; });
  hot.press("space");
  hot.press("esc");
  s.update(cmd({{"j", 0.7}}));
  EXPECT_TRUE(s.estopped());
  EXPECT_TRUE(pub.sent().empty());
  EXPECT_EQ(pub.estop_calls.load(), 1);
}

TEST(Safety, MockPublisherEstopHoldsNotZero) {
  MockPublisher pub;  // not started: only set_target is exercised
  FakeHotkey hot;
  double t = 0.0;
  SafetyLayer s(&pub, base_cfg(), &hot, [&t] { return t; });
  hot.press("space");
  s.update(cmd({{"r_elbow", 1.0}}));
  hot.press("esc");
  s.update(cmd({{"r_elbow", 0.3}}));
  auto c = pub.interpolate(0.0);
  ASSERT_TRUE(c.has_value());
  EXPECT_EQ(c->positions.at("r_elbow"), 1.0);
  EXPECT_TRUE(s.estopped());
}

TEST(Safety, ResetRefusedWhileDeadmanHeldThenSlewsFromHold) {
  LogCapture cap;
  RecordingPublisher pub;
  FakeHotkey hot;
  double t = 0.0;
  auto cfg = base_cfg();
  cfg.cycle_dt_s = 0.1;
  cfg.max_output_velocity_rad_s = 1.0;
  SafetyLayer s(&pub, cfg, &hot, [&t] { return t; });
  hot.press("space");
  s.update(cmd({{"j", 0.0}}));
  s.trigger_estop();
  EXPECT_FALSE(s.reset_estop());
  EXPECT_TRUE(s.estopped());
  EXPECT_EQ(cap.count(LogLevel::Warn, "E-stop reset refused: release the deadman first"), 1);
  hot.release("space");
  EXPECT_TRUE(s.reset_estop());
  EXPECT_FALSE(s.estopped());
  hot.press("space");
  t += 0.1;
  s.update(cmd({{"j", 1.0}}));
  EXPECT_NEAR(pub.sent().back().at("j"), 0.1, 1e-12);  // 1 rad/s * 0.1 s
  s.trigger_estop();
  EXPECT_EQ(pub.estop_calls.load(), 2);  // new latch -> hook again
}

// C++-only (no Python counterpart): latch reason + reason-gated reset.
TEST(Safety, ResetIfReasonOnlyClearsMatchingLatch) {
  LogCapture cap;
  RecordingPublisher pub;
  FakeHotkey hot;
  double t = 0.0;
  SafetyLayer s(&pub, base_cfg(), &hot, [&t] { return t; });
  EXPECT_EQ(s.estop_reason(), "");
  EXPECT_TRUE(s.reset_estop_if_reason("estop hotkey"));  // not latched: nothing to clear
  s.trigger_estop("watchdog");
  s.trigger_estop("estop hotkey");  // already latched: the first reason stays
  EXPECT_EQ(s.estop_reason(), "watchdog");
  EXPECT_FALSE(s.reset_estop_if_reason("estop hotkey"));
  EXPECT_TRUE(s.estopped());
  EXPECT_EQ(cap.count(LogLevel::Warn, "E-stop reset refused: latched by 'watchdog'"), 1);
  EXPECT_TRUE(s.reset_estop());  // the unrestricted reset still clears it
  EXPECT_EQ(s.estop_reason(), "");
  s.trigger_estop("estop hotkey");
  hot.press("space");
  EXPECT_FALSE(s.reset_estop_if_reason("estop hotkey"));  // deadman gate still applies
  hot.release("space");
  EXPECT_TRUE(s.reset_estop_if_reason("estop hotkey"));
  EXPECT_FALSE(s.estopped());
  EXPECT_EQ(s.estop_reason(), "");
}

// hw-safety re-review #1: "estop hotkey" latched first, then a fault fires
// (trigger_estop returns early): the reason-gated reset must still refuse.
TEST(Safety, ResetIfReasonRefusesWhenAFaultFiredAfterTheHotkeyLatch) {
  LogCapture cap;
  RecordingPublisher pub;
  FakeHotkey hot;
  double t = 0.0;
  SafetyLayer s(&pub, base_cfg(), &hot, [&t] { return t; });
  for (const char* fault : {"watchdog", "source lost", "event overflow", "publisher fault"}) {
    SCOPED_TRACE(fault);
    s.trigger_estop("estop hotkey");
    s.trigger_estop("estop hotkey");  // repeated: listed once
    s.trigger_estop(fault);
    EXPECT_EQ(s.estop_reason(), "estop hotkey");
    EXPECT_EQ(s.estop_reasons(), (std::vector<std::string>{"estop hotkey", fault}));
    EXPECT_FALSE(s.reset_estop_if_reason("estop hotkey"));
    EXPECT_TRUE(s.estopped());
    EXPECT_TRUE(s.reset_estop());  // a real operator's reset still clears it
    EXPECT_TRUE(s.estop_reasons().empty());
  }
  EXPECT_EQ(cap.count(LogLevel::Warn, "E-stop reset refused: latched by 'estop hotkey', '"), 4);
  EXPECT_EQ(cap.count(LogLevel::Warn, ") while latched"), 4);
  EXPECT_EQ(pub.estop_calls.load(), 4);  // on_estop once per latch, not per reason
  s.trigger_estop("estop hotkey");
  EXPECT_TRUE(s.reset_estop_if_reason("estop hotkey"));  // hotkey only: still clears
}

// --- B: fail-closed deadman --------------------------------------------------

TEST(Safety, NoHotkeyFailClosedSendsNothing) {
  LogCapture cap;
  RecordingPublisher pub;
  double t = 0.0;
  SafetyLayer s(&pub, base_cfg(), nullptr, [&t] { return t; });
  s.start();
  EXPECT_EQ(cap.count(LogLevel::Warn, "commands will not flow"), 1);
  for (int i = 0; i < 5; ++i) {
    t += 0.03;
    s.update(cmd({{"j", 0.5}}));
  }
  EXPECT_TRUE(pub.sent().empty());
  s.stop();
}

TEST(Safety, NoHotkeyAllowedFlagFlows) {
  RecordingPublisher pub;
  double t = 0.0;
  auto cfg = base_cfg();
  cfg.allow_without_deadman = true;
  SafetyLayer s(&pub, cfg, nullptr, [&t] { return t; });
  s.start();
  s.update(cmd({{"j", 0.5}}));
  ASSERT_EQ(pub.sent().size(), 1u);
  EXPECT_EQ(pub.sent()[0].at("j"), 0.5);
  s.stop();
}

// --- C: watchdog thread -------------------------------------------------------

TEST(Safety, WatchdogThreadFiresOnStall) {
  RecordingPublisher pub;
  FakeHotkey hot;
  hot.press("space");
  SafetyConfig cfg;  // real clock + thread
  cfg.cycle_dt_s = 0.01;
  cfg.watchdog_factor = 3;
  SafetyLayer s(&pub, cfg, &hot);
  s.start();
  s.update(cmd({{"j", 0.1}}));
  const auto t0 = std::chrono::steady_clock::now();
  const bool fired = wait_for([&] { return s.estopped(); }, 1.0);
  const double elapsed =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  s.stop();
  EXPECT_TRUE(fired);
  EXPECT_LT(elapsed, 0.5);  // budget 0.03 s + one period; generous slack
  EXPECT_EQ(pub.estop_calls.load(), 1);
}

TEST(Safety, WatchdogThreadQuietWhileLoopAlive) {
  RecordingPublisher pub;
  FakeHotkey hot;
  hot.press("space");
  SafetyConfig cfg;
  cfg.cycle_dt_s = 0.05;
  cfg.watchdog_factor = 4;
  SafetyLayer s(&pub, cfg, &hot);
  s.start();
  const auto t0 = std::chrono::steady_clock::now();
  while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < 0.4) {
    s.update(cmd({{"j", 0.1}}));
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  EXPECT_FALSE(s.estopped());
  s.stop();
}

TEST(Safety, WatchdogNotArmedBeforeFirstLiveness) {
  RecordingPublisher pub;
  FakeHotkey hot;
  double t = 0.0;
  auto cfg = base_cfg();
  cfg.cycle_dt_s = 0.01;
  SafetyLayer s(&pub, cfg, &hot, [&t] { return t; });
  s.start();
  t += 5.0;
  s.watchdog_tick();
  EXPECT_FALSE(s.estopped());
  s.note_alive();
  t += 5.0;
  s.watchdog_tick();
  EXPECT_TRUE(s.estopped());
  s.stop();
}

TEST(Safety, NonfiniteCommandDoesNotRefreshLiveness) {
  RecordingPublisher pub;
  FakeHotkey hot;
  double t = 0.0;
  auto cfg = base_cfg();
  cfg.cycle_dt_s = 0.01;
  cfg.watchdog_factor = 3;
  SafetyLayer s(&pub, cfg, &hot, [&t] { return t; });
  hot.press("space");
  s.update(cmd({{"j", 0.0}}));
  for (int i = 0; i < 10; ++i) {
    t += 0.01;
    s.update(cmd({{"j", kNaN}}));
  }
  s.watchdog_tick();
  EXPECT_TRUE(s.estopped());
}

TEST(Safety, WatchdogEstopsOnPublisherFault) {
  LogCapture cap;
  RecordingPublisher pub;
  FakeHotkey hot;
  double t = 0.0;
  SafetyLayer s(&pub, base_cfg(), &hot, [&t] { return t; });
  pub.fault = true;
  s.watchdog_tick();
  EXPECT_TRUE(s.estopped());
  EXPECT_EQ(pub.estop_calls.load(), 1);
  EXPECT_EQ(cap.count(LogLevel::Warn, "E-STOP triggered (publisher fault)"), 1);
}

namespace {
class BrokenMock : public MockPublisher {
 public:
  ~BrokenMock() override { stop_internal(); }

 protected:
  void emit(const JointCommand&) override { throw std::runtime_error("bus gone"); }
};
}  // namespace

TEST(Safety, InterpolatingPublisherFaultTripsWatchdogThread) {
  LogCapture cap;  // before the publisher: outlives its worker thread
  BrokenMock pub;
  FakeHotkey hot;
  hot.press("space");
  SafetyConfig cfg;
  cfg.cycle_dt_s = 0.01;
  SafetyLayer s(&pub, cfg, &hot);
  s.start();
  s.update(cmd({{"j", 0.1}}));
  const bool fired = wait_for(
      [&] {
        s.note_alive();  // loop alive: only the fault can trip it
        return s.estopped();
      },
      1.0);
  s.stop();
  EXPECT_TRUE(pub.faulted());
  EXPECT_TRUE(fired);
}

// --- D: output slew limiter --------------------------------------------------

TEST(Safety, SlewAfterRampRecovery) {
  RecordingPublisher pub;
  FakeHotkey hot;
  double t = 0.0;
  auto cfg = base_cfg();
  cfg.cycle_dt_s = 0.05;
  cfg.loss_grace_period_s = 0.1;
  cfg.ramp_to_safe_s = 0.2;
  cfg.max_output_velocity_rad_s = 1.0;
  SafetyLayer s(&pub, cfg, &hot, [&t] { return t; });
  hot.press("space");
  s.update(cmd({{"r_elbow", 0.2}}), 1.0);
  for (int i = 0; i < 20; ++i) {
    t += 0.05;
    s.update(cmd({{"r_elbow", 1.5}}), 0.0);
  }
  EXPECT_NEAR(pub.sent().back().at("r_elbow"), 0.2, 1e-9);
  t += 0.05;
  s.update(cmd({{"r_elbow", 1.5}}), 1.0);  // recovery wants a 1.3 rad jump
  EXPECT_NEAR(pub.sent().back().at("r_elbow"), 0.25, 1e-9);
}

TEST(Safety, SlewAfterDeadmanRepress) {
  RecordingPublisher pub;
  FakeHotkey hot;
  double t = 0.0;
  auto cfg = base_cfg();
  cfg.cycle_dt_s = 0.05;
  cfg.max_output_velocity_rad_s = 2.0;
  SafetyLayer s(&pub, cfg, &hot, [&t] { return t; });
  hot.press("space");
  s.update(cmd({{"j", 0.0}}));
  hot.release("space");
  for (int i = 0; i < 10; ++i) {
    t += 0.05;
    s.update(cmd({{"j", 3.0}}));
  }
  EXPECT_EQ(pub.sent().back().at("j"), 0.0);
  hot.press("space");
  t += 0.05;
  s.update(cmd({{"j", 3.0}}));
  EXPECT_NEAR(pub.sent().back().at("j"), 0.1, 1e-12);
}

TEST(Safety, SlewDtCappedAfterGap) {
  RecordingPublisher pub;
  FakeHotkey hot;
  double t = 0.0;
  auto cfg = base_cfg();
  cfg.cycle_dt_s = 0.1;
  cfg.watchdog_factor = 3;
  cfg.max_output_velocity_rad_s = 1.0;
  SafetyLayer s(&pub, cfg, &hot, [&t] { return t; });
  hot.press("space");
  s.update(cmd({{"j", 0.0}}));
  t += 10.0;
  s.update(cmd({{"j", 5.0}}));
  EXPECT_NEAR(pub.sent().back().at("j"), 0.3, 1e-12);
}

TEST(Safety, FirstCommandSlewsFromReportedPose) {
  RecordingPublisher pub(JointMap{{"j", 1.0}});
  FakeHotkey hot;
  double t = 0.0;
  auto cfg = base_cfg();
  cfg.cycle_dt_s = 0.1;
  cfg.max_output_velocity_rad_s = 1.0;
  SafetyLayer s(&pub, cfg, &hot, [&t] { return t; });
  hot.press("space");
  s.update(cmd({{"j", -1.0}}));
  EXPECT_NEAR(pub.sent().back().at("j"), 0.9, 1e-12);
}

TEST(Safety, FirstCommandPassthroughWarnsWithoutPose) {
  LogCapture cap;
  RecordingPublisher pub;
  FakeHotkey hot;
  double t = 0.0;
  SafetyLayer s(&pub, base_cfg(), &hot, [&t] { return t; });
  hot.press("space");
  s.update(cmd({{"j", -1.0}}));
  EXPECT_EQ(pub.sent().back().at("j"), -1.0);
  EXPECT_EQ(cap.count(LogLevel::Warn, "passing it without slew limiting"), 1);
}

// --- E: non-finite inputs ----------------------------------------------------

TEST(Safety, NanConfidenceTreatedAsLoss) {
  RecordingPublisher pub;
  FakeHotkey hot;
  double t = 0.0;
  auto cfg = base_cfg();
  cfg.loss_grace_period_s = 0.1;
  cfg.ramp_to_safe_s = 0.5;
  cfg.max_output_velocity_rad_s = 0.0;
  SafetyLayer s(&pub, cfg, &hot, [&t] { return t; });
  hot.press("space");
  for (int i = 0; i < 40; ++i) {
    t += 0.05;
    s.update(cmd({{"r_elbow", 1.0}}), kNaN);
  }
  EXPECT_NEAR(pub.sent().back().at("r_elbow"), 0.2, 1e-9);
}

TEST(Safety, NonfiniteCommandHeldAndLogRateLimited) {
  LogCapture cap;
  RecordingPublisher pub;
  FakeHotkey hot;
  double t = 0.0;
  auto cfg = base_cfg();
  cfg.max_output_velocity_rad_s = 0.0;
  SafetyLayer s(&pub, cfg, &hot, [&t] { return t; });
  hot.press("space");
  s.update(cmd({{"j", 0.4}, {"k", 0.0}}));
  for (double v : {kNaN, kInf, -kInf}) {
    t += 0.03;
    s.update(cmd({{"j", v}, {"k", 1.0}}));
  }
  const auto sent = pub.sent();
  ASSERT_EQ(sent.size(), 4u);
  for (const auto& p : sent) {
    EXPECT_EQ(p.at("j"), 0.4);
    EXPECT_EQ(p.at("k"), 0.0);
  }
  EXPECT_EQ(cap.count(LogLevel::Warn, "non-finite joint command; holding last sent command"), 1);
}

// --- Review round 2 ------------------------------------------------------------

TEST(Safety, ThirtyFpsWithDroppedFramesNoEstop) {
  // Real clock + watchdog thread at the app's settings (33 ms x 4).
  RecordingPublisher pub;
  FakeHotkey hot;
  hot.press("space");
  SafetyConfig cfg;
  cfg.cycle_dt_s = 1.0 / 30.0;
  cfg.watchdog_factor = 4;
  SafetyLayer s(&pub, cfg, &hot);
  s.start();
  for (int i = 0; i < 30; ++i) {
    s.update(cmd({{"j", 0.1}}));
    const double gap = (i % 7 == 6) ? 2.0 / 30.0 : 1.0 / 30.0;  // every 7th dropped
    std::this_thread::sleep_for(std::chrono::duration<double>(gap));
  }
  EXPECT_FALSE(s.estopped());
  s.stop();
}

TEST(Safety, MissingJointHeldAndSlewedOnReappearance) {
  RecordingPublisher pub;
  FakeHotkey hot;
  double t = 0.0;
  auto cfg = base_cfg();
  cfg.cycle_dt_s = 0.05;
  cfg.max_output_velocity_rad_s = 1.0;
  SafetyLayer s(&pub, cfg, &hot, [&t] { return t; });
  hot.press("space");
  s.update(cmd({{"a", 0.0}, {"b", 0.0}}));
  t += 0.05;
  s.update(cmd({{"a", 0.05}}));  // b's IK failed this frame
  auto last = pub.sent().back();
  ASSERT_EQ(last.size(), 2u);
  EXPECT_EQ(last.at("b"), 0.0);  // held at its last value
  t += 0.05;
  s.update(cmd({{"a", 0.05}, {"b", 2.0}}));  // reappears far away
  EXPECT_NEAR(pub.sent().back().at("b"), 0.05, 1e-12);  // slewed, not a jump
}

TEST(Safety, RequireReferenceOmitsJointWithoutReference) {
  LogCapture cap;
  RecordingPublisher pub(JointMap{{"a", 0.5}});
  FakeHotkey hot;
  double t = 0.0;
  auto cfg = base_cfg();
  cfg.cycle_dt_s = 0.1;
  cfg.max_output_velocity_rad_s = 1.0;
  cfg.require_reference = true;
  SafetyLayer s(&pub, cfg, &hot, [&t] { return t; });
  hot.press("space");
  s.update(cmd({{"a", 0.0}, {"b", 1.0}}));
  t += 0.1;
  s.update(cmd({{"a", 0.0}, {"b", 1.0}}));
  const auto sent = pub.sent();
  ASSERT_EQ(sent.size(), 2u);
  EXPECT_EQ(sent[0].count("b"), 0u);
  EXPECT_EQ(sent[1].count("b"), 0u);
  EXPECT_NEAR(sent[0].at("a"), 0.4, 1e-12);
  EXPECT_NEAR(sent[1].at("a"), 0.3, 1e-12);
  EXPECT_EQ(cap.count(LogLevel::Error, "not sending it (require_reference)"), 1);
}

TEST(Safety, RequireReferenceWithoutFeedbackSendsNothing) {
  RecordingPublisher pub;
  FakeHotkey hot;
  double t = 0.0;
  auto cfg = base_cfg();
  cfg.require_reference = true;
  SafetyLayer s(&pub, cfg, &hot, [&t] { return t; });
  hot.press("space");
  s.update(cmd({{"a", 1.0}}));
  EXPECT_TRUE(pub.sent().empty());
}

TEST(Safety, NonfiniteFeedbackIsNoReference) {
  RecordingPublisher pub(JointMap{{"a", kNaN}, {"b", 0.0}});
  FakeHotkey hot;
  double t = 0.0;
  auto cfg = base_cfg();
  cfg.cycle_dt_s = 0.1;
  cfg.max_output_velocity_rad_s = 1.0;
  cfg.require_reference = true;
  SafetyLayer s(&pub, cfg, &hot, [&t] { return t; });
  hot.press("space");
  s.update(cmd({{"a", 1.0}, {"b", 1.0}}));
  const auto sent = pub.sent();
  ASSERT_EQ(sent.size(), 1u);
  ASSERT_EQ(sent[0].size(), 1u);
  EXPECT_NEAR(sent[0].at("b"), 0.1, 1e-12);
}

namespace {
class CountingFeedbackPublisher : public RecordingPublisher {
 public:
  using RecordingPublisher::RecordingPublisher;
  std::optional<JointMap> joint_state_feedback() override {
    ++feedback_calls;
    return pose;
  }
  int feedback_calls = 0;
  std::optional<JointMap> pose;
};
}  // namespace

TEST(Safety, FeedbackReadBackoffWhileReferenceMissing) {
  LogCapture cap;
  CountingFeedbackPublisher pub;
  FakeHotkey hot;
  double t = 0.0;
  auto cfg = base_cfg();
  cfg.require_reference = true;
  SafetyLayer s(&pub, cfg, &hot, [&t] { return t; });
  hot.press("space");
  for (int i = 0; i < 30; ++i) {
    t += 0.05;
    s.update(cmd({{"a", 1.0}}));
  }
  EXPECT_TRUE(pub.sent().empty());
  EXPECT_EQ(pub.feedback_calls, 3);
  EXPECT_EQ(cap.count(LogLevel::Warn, "pose feedback unavailable for a"), 1);
}

// Review R2 (Python test_hw_safety_rr22
// test_r2_initial_reference_pose_reads_at_most_once_per_retry_interval): the
// pipeline retries initial_reference_pose() every aligned frame; the bus is
// read at most once per kFeedbackRetryS after a read that returned nothing.
TEST(Safety, ReviewR2InitialReferencePoseReadsOncePerRetryInterval) {
  LogCapture cap;
  CountingFeedbackPublisher pub;  // no feedback
  FakeHotkey hot;
  double t = 0.0;
  auto cfg = base_cfg();
  cfg.cycle_dt_s = 1.0 / 60.0;
  cfg.require_reference = true;
  SafetyLayer s(&pub, cfg, &hot, [&t] { return t; });
  s.start();
  const int start_reads = pub.feedback_calls;
  for (int i = 0; i < 120; ++i) {  // 2 s at 60 Hz
    t = i / 60.0;
    EXPECT_TRUE(s.initial_reference_pose().empty());
  }
  EXPECT_EQ(pub.feedback_calls - start_reads, 4);  // t = 0, 0.5, 1.0, 1.5 (before: 120)
  EXPECT_EQ(cap.count(LogLevel::Warn, "pose feedback unavailable (filter start reference)"), 1);
  pub.pose = JointMap{{"a", 0.25}};
  t = 2.0;  // due (last failed read at 1.5)
  EXPECT_EQ(s.initial_reference_pose(), (JointMap{{"a", 0.25}}));
  t = 2.0 + 1.0 / 60.0;  // a successful read sets no backoff
  EXPECT_EQ(s.initial_reference_pose(), (JointMap{{"a", 0.25}}));
  s.stop();
}

TEST(Safety, FeedbackBackoffClearedOnceFeedbackCoversJoint) {
  CountingFeedbackPublisher pub;
  FakeHotkey hot;
  double t = 0.0;
  auto cfg = base_cfg();
  cfg.require_reference = true;
  cfg.cycle_dt_s = 0.1;
  cfg.max_output_velocity_rad_s = 1.0;
  SafetyLayer s(&pub, cfg, &hot, [&t] { return t; });
  hot.press("space");
  t += 0.05;
  s.update(cmd({{"a", 1.0}}));
  pub.pose = JointMap{{"a", 0.0}};
  t += 0.05;
  s.update(cmd({{"a", 1.0}}));
  EXPECT_TRUE(pub.sent().empty());
  EXPECT_EQ(pub.feedback_calls, 1);
  t += 0.5;
  s.update(cmd({{"a", 1.0}}));
  EXPECT_EQ(pub.feedback_calls, 2);
  ASSERT_EQ(pub.sent().size(), 1u);
  EXPECT_NEAR(pub.sent()[0].at("a"), 0.1, 1e-12);
}

TEST(Safety, StartLogsWhenRequireReferenceWithoutFeedback) {
  LogCapture cap;
  RecordingPublisher pub;
  FakeHotkey hot;
  double t = 0.0;
  auto cfg = base_cfg();
  cfg.require_reference = true;
  SafetyLayer s(&pub, cfg, &hot, [&t] { return t; });
  s.start();
  s.stop();
  EXPECT_EQ(cap.count(LogLevel::Error, "nothing will move"), 1);
}

TEST(Safety, DefaultsMatchPython) {
  SafetyConfig c;
  EXPECT_EQ(c.max_output_velocity_rad_s, 3.0);
  EXPECT_FALSE(c.require_reference);
  EXPECT_FALSE(c.allow_without_deadman);
  EXPECT_TRUE(c.watchdog_thread);
}

// --- Golden: scripted scenario replayed against the Python reference ---------

namespace {
double dec(const golden::json& v) {
  if (v.is_string()) {
    const auto s = v.get<std::string>();
    if (s == "nan") return kNaN;
    if (s == "inf") return kInf;
    if (s == "-inf") return -kInf;
    throw std::runtime_error("bad encoded number: " + s);
  }
  return v.get<double>();
}
}  // namespace

TEST(Safety, ScenarioGolden) {
  LOAD_GOLDEN_OR_SKIP("safety.json", data);
  ASSERT_FALSE(data["scenarios"].empty());
  for (const auto& sc : data["scenarios"]) {
    const std::string name = sc["name"].get<std::string>();
    const auto& c = sc["config"];
    SafetyConfig cfg;
    cfg.confidence_threshold = c["confidence_threshold"].get<double>();
    cfg.loss_grace_period_s = c["loss_grace_period_s"].get<double>();
    cfg.ramp_to_safe_s = c["ramp_to_safe_s"].get<double>();
    cfg.watchdog_factor = c["watchdog_factor"].get<int>();
    cfg.cycle_dt_s = c["cycle_dt_s"].get<double>();
    cfg.max_output_velocity_rad_s = c["max_output_velocity_rad_s"].get<double>();
    cfg.require_reference = c["require_reference"].get<bool>();
    cfg.allow_without_deadman = c["allow_without_deadman"].get<bool>();
    for (auto it = c["safe_pose"].begin(); it != c["safe_pose"].end(); ++it)
      cfg.safe_pose[it.key()] = it.value().get<double>();
    cfg.watchdog_thread = false;

    std::optional<JointMap> pose;
    if (!sc["pose"].is_null()) {
      JointMap p;
      for (auto it = sc["pose"].begin(); it != sc["pose"].end(); ++it)
        p[it.key()] = dec(it.value());
      pose = p;
    }
    RecordingPublisher pub(pose);
    FakeHotkey hot;
    const bool use_hotkey = sc["hotkey"].get<bool>();
    double t = 0.0;
    SafetyLayer s(&pub, cfg, use_hotkey ? &hot : nullptr, [&t] { return t; });

    std::size_t n_sent = 0;
    const auto& steps = sc["steps"];
    for (std::size_t i = 0; i < steps.size(); ++i) {
      const auto& st = steps[i];
      const std::string ctx = name + " step " + std::to_string(i);
      t = st["t"].get<double>();
      std::vector<bool> resets;
      for (const auto& op : st["ops"]) {
        const auto kind = op[0].get<std::string>();
        if (kind == "press") {
          hot.press(op[1].get<std::string>());
        } else if (kind == "release") {
          hot.release(op[1].get<std::string>());
        } else if (kind == "update") {
          JointMap p;
          for (auto it = op[1].begin(); it != op[1].end(); ++it) p[it.key()] = dec(it.value());
          s.update(cmd(p, t), dec(op[2]));
        } else if (kind == "estop") {
          s.trigger_estop("golden");
        } else if (kind == "reset") {
          resets.push_back(s.reset_estop());
        } else if (kind == "tick") {
          s.watchdog_tick();
        } else {
          FAIL() << ctx << " unknown op " << kind;
        }
      }
      const auto sent = pub.sent();
      const auto& exp_sent = st["sent"];
      ASSERT_EQ(sent.size() - n_sent, exp_sent.size()) << ctx;
      for (std::size_t k = 0; k < exp_sent.size(); ++k) {
        const auto& got = sent[n_sent + k];
        ASSERT_EQ(got.size(), exp_sent[k].size()) << ctx;
        for (auto it = exp_sent[k].begin(); it != exp_sent[k].end(); ++it) {
          ASSERT_TRUE(got.count(it.key())) << ctx << " missing " << it.key();
          EXPECT_NEAR(got.at(it.key()), it.value().get<double>(), 1e-9) << ctx << " " << it.key();
        }
      }
      n_sent = sent.size();
      EXPECT_EQ(s.estopped(), st["estopped"].get<bool>()) << ctx;
      EXPECT_EQ(pub.estop_calls.load(), st["estop_calls"].get<int>()) << ctx;
      ASSERT_EQ(resets.size(), st["resets"].size()) << ctx;
      for (std::size_t k = 0; k < resets.size(); ++k)
        EXPECT_EQ(resets[k], st["resets"][k].get<bool>()) << ctx;
    }
  }
}

// --- hw-safety re-review #3 -------------------------------------------------

// Item 2: the slew stage limits the arm speed-up (0 -> full slew in one cycle
// was ~90 rad/s^2 on every deadman press); braking is not limited.
TEST(Safety, SlewAccelerationLimitsSpeedUpAfterDeadmanPress) {
  RecordingPublisher pub;
  FakeHotkey hot;
  double t = 0.0;
  auto cfg = base_cfg();
  cfg.cycle_dt_s = 1.0 / 30.0;
  cfg.max_output_acceleration_rad_s2 = 30.0;
  SafetyLayer s(&pub, cfg, &hot, [&t] { return t; });
  hot.press("space");
  s.update(cmd({{"r_shoulder_pitch", 0.0}, {"r_elbow", 0.0}}));
  hot.release("space");
  for (int i = 0; i < 5; ++i) {
    t += 1.0 / 30.0;
    s.update(cmd({{"r_shoulder_pitch", -1.5}, {"r_elbow", 0.0}}));  // held: robot stays
  }
  hot.press("space");
  std::vector<double> p;
  for (int i = 0; i < 8; ++i) {
    t += 1.0 / 30.0;
    s.update(cmd({{"r_shoulder_pitch", -1.5}, {"r_elbow", 0.0}}));
    p.push_back(pub.sent().back().at("r_shoulder_pitch"));
  }
  const double dt = 1.0 / 30.0;
  double vprev = 0.0;
  double prevp = 0.0;
  for (double x : p) {
    const double v = (x - prevp) / dt;
    EXPECT_LE(std::abs(v) - std::abs(vprev), 30.0 * dt + 1e-9);
    EXPECT_LE(std::abs(v), 3.0 + 1e-9);
    vprev = v;
    prevp = x;
  }
  EXPECT_NEAR(p[0], -30.0 * dt * dt, 1e-12);  // first step from rest: a dt^2
}

// Item 1: operator HOLD latch — holds the sent pose until a deadman release ->
// press edge (not time, not the input); not enforced without a hotkey.
TEST(Safety, OperatorHoldLatchClearsOnlyOnDeadmanEdge) {
  RecordingPublisher pub;
  FakeHotkey hot;
  double t = 0.0;
  auto cfg = base_cfg();
  cfg.max_output_velocity_rad_s = 0.0;
  SafetyLayer s(&pub, cfg, &hot, [&t] { return t; });
  hot.press("space");
  s.update(cmd({{"j", 0.5}}));
  s.latch_hold("operator re-acquired");
  ASSERT_TRUE(s.hold_latched());
  for (int i = 0; i < 20; ++i) {
    t += 0.1;
    s.update(cmd({{"j", 1.0 + i}}));
  }
  EXPECT_EQ(pub.sent().back().at("j"), 0.5);  // held while pressed: time does not clear it
  hot.release("space");
  s.update(cmd({{"j", 2.0}}));
  EXPECT_EQ(pub.sent().back().at("j"), 0.5);
  hot.press("space");
  s.update(cmd({{"j", 2.0}}));
  EXPECT_FALSE(s.hold_latched());
  EXPECT_EQ(pub.sent().back().at("j"), 2.0);

  RecordingPublisher pub2;
  auto cfg2 = base_cfg();
  cfg2.allow_without_deadman = true;
  SafetyLayer s2(&pub2, cfg2, nullptr, [&t] { return t; });
  s2.latch_hold("operator re-acquired");
  EXPECT_FALSE(s2.hold_latched());  // no hotkey: logged, not enforced
}

// Re-review #4 F6: the operator HOLD does not block the D8 ramp to safe_pose.
// F12: the ramp starts from the SENT pose. F8: the speed-up limit covers wrists.
TEST(Safety, HoldKeepsD8RampFromSentPoseAndWristSpeedUpLimited) {
  RecordingPublisher pub;
  FakeHotkey hot;
  double t = 0.0;
  auto cfg = base_cfg();
  cfg.cycle_dt_s = 1.0 / 30.0;
  cfg.loss_grace_period_s = 0.5;
  cfg.ramp_to_safe_s = 1.5;
  cfg.confidence_threshold = 0.5;
  cfg.max_output_acceleration_rad_s2 = 30.0;
  cfg.safe_pose = {{"r_shoulder_pitch", 0.0}, {"r_wrist_yaw", 0.0}};
  SafetyLayer s(&pub, cfg, &hot, [&t] { return t; });
  hot.press("space");
  for (int k = 0; k < 20; ++k) {
    t = k / 30.0;
    s.update(cmd({{"r_shoulder_pitch", 1.0}, {"r_wrist_yaw", 0.0}}), 1.0);
  }
  const double at_loss = pub.sent().back().at("r_shoulder_pitch");
  s.latch_hold("source lost");
  bool ramped = false;
  for (int k = 20; k < 110; ++k) {  // 3 s of confidence 0 (D8 updates)
    t = k / 30.0;
    s.update(cmd({{"r_shoulder_pitch", 3.0}, {"r_wrist_yaw", 0.0}}), 0.0);
    ramped = ramped || s.debug_state().ramping;
    EXPECT_LE(pub.sent().back().at("r_shoulder_pitch"), at_loss + 1e-9);  // never tracks 3.0
  }
  EXPECT_TRUE(ramped);
  EXPECT_NEAR(pub.sent().back().at("r_shoulder_pitch"), 0.0, 1e-6);  // reached safe_pose
  EXPECT_TRUE(s.hold_latched());

  RecordingPublisher pub2;
  FakeHotkey hot2;
  double t2 = 0.0;
  SafetyLayer s2(&pub2, cfg, &hot2, [&t2] { return t2; });
  hot2.press("space");
  s2.update(cmd({{"r_wrist_yaw", 0.0}}), 1.0);
  t2 = 1.0 / 30.0;
  s2.update(cmd({{"r_wrist_yaw", 1.0}}), 1.0);
  EXPECT_NEAR(pub2.sent().back().at("r_wrist_yaw"), 30.0 / 900.0, 1e-12);  // a dt^2 from rest
}

// ---- hw-safety re-review #5 (Python tests/test_hw_safety_rr5.py) ------------

// Item 1: an ESC held only during update()-free frames (calibration:
// note_alive; or watchdog ticks shorter than a stall) latches the E-stop, and
// later updates do not move the robot.
TEST(Safety, Rr5EstopKeySampledByNoteAliveAndWatchdogTick) {
  for (const bool use_note_alive : {true, false}) {
    RecordingPublisher pub;
    FakeHotkey hot;
    double t = 0.0;
    auto cfg = base_cfg();
    cfg.cycle_dt_s = 1.0 / 30.0;
    cfg.safe_pose = {{"a", 0.0}};
    cfg.max_output_acceleration_rad_s2 = 30.0;
    SafetyLayer s(&pub, cfg, &hot, [&t] { return t; });
    s.start();
    hot.press("space");
    for (int k = 0; k < 5; ++k) {
      t = k / 30.0;
      s.update(cmd({{"a", 0.0}}), 1.0);
    }
    hot.press("esc");
    const int n = use_note_alive ? 9 : 2;  // watchdog: shorter than the 3-cycle stall
    for (int k = 5; k < 5 + n; ++k) {
      t = k / 30.0;
      if (use_note_alive)
        s.note_alive();
      else
        s.watchdog_tick();
    }
    hot.release("esc");
    EXPECT_TRUE(s.estopped()) << use_note_alive;
    EXPECT_EQ(s.estop_reason(), "estop hotkey");
    for (int k = 5 + n; k < 30; ++k) {
      t = k / 30.0;
      s.update(cmd({{"a", 1.0}}), 1.0);
    }
    EXPECT_TRUE(s.estopped());
    EXPECT_EQ(pub.sent().back().at("a"), 0.0);
  }
}

// Item 2 helper: hold_pending() is false exactly on the HOLD-clearing press.
TEST(Safety, Rr5HoldPendingFalseOnTheClearingPress) {
  RecordingPublisher pub;
  FakeHotkey hot;
  double t = 0.0;
  SafetyLayer s(&pub, base_cfg(), &hot, [&t] { return t; });
  hot.press("space");
  s.update(cmd({{"j", 0.5}}));
  EXPECT_FALSE(s.hold_pending());
  s.latch_hold("source lost");
  EXPECT_TRUE(s.hold_pending());  // held, but no release seen yet
  hot.release("space");
  EXPECT_TRUE(s.hold_pending());  // released: not commanding
  s.update(cmd({{"j", 0.5}}));    // update() sees the release
  EXPECT_TRUE(s.hold_pending());
  hot.press("space");
  EXPECT_FALSE(s.hold_pending());  // this press clears it on the next update()
  EXPECT_TRUE(s.hold_latched());
  s.update(cmd({{"j", 0.5}}));
  EXPECT_FALSE(s.hold_latched());
  EXPECT_FALSE(s.hold_pending());
}

// Item 3: startup HOLD + deadman held + low confidence past the grace: the
// HOLD branch ramps from nothing and must not send an empty command.
TEST(Safety, Rr5HoldBranchSendsNothingWhenNothingWasEverSent) {
  RecordingPublisher pub;
  FakeHotkey hot;
  double t = 0.0;
  auto cfg = base_cfg();
  cfg.cycle_dt_s = 1.0 / 30.0;
  cfg.loss_grace_period_s = 0.5;
  cfg.max_output_acceleration_rad_s2 = 30.0;
  SafetyLayer s(&pub, cfg, &hot, [&t] { return t; });
  s.start();
  hot.press("space");
  s.latch_hold("operator re-acquired");
  for (int k = 0; k < 60; ++k) {
    t = k / 30.0;
    s.update(cmd({{"r_shoulder_pitch", 1.0}}), 0.0);
  }
  EXPECT_TRUE(s.debug_state().ramping);
  EXPECT_TRUE(pub.sent().empty());
  EXPECT_TRUE(s.sent_pose().empty());
}

// hw-safety re-review #6 item 2 (Python test_hw_safety_rr6): update() with the
// pipeline's deadman sample commands only if that sample AND its own read say
// held; a press only update() saw neither commands nor clears a HOLD.
TEST(Safety, Rr6UpdateHonoursThePipelineDeadmanSample) {
  RecordingPublisher pub;
  FakeHotkey hot;
  double t = 0.0;
  auto cfg = base_cfg();
  cfg.max_output_acceleration_rad_s2 = 30.0;
  SafetyLayer s(&pub, cfg, &hot, [&t] { return t; });
  hot.press("space");
  s.update(cmd({{"a", 0.0}}), 1.0);
  t = 1.0 / 30.0;
  s.update(cmd({{"a", 1.0}}, t), 1.0, false);  // sample: released
  EXPECT_EQ(pub.sent().back().at("a"), 0.0);
  hot.release("space");
  t = 2.0 / 30.0;
  s.update(cmd({{"a", 1.0}}, t), 1.0, true);  // own read: released
  EXPECT_EQ(pub.sent().back().at("a"), 0.0);
  s.latch_hold("source lost");
  s.update(cmd({{"a", 1.0}}, t), 1.0);  // released: release seen
  hot.press("space");
  EXPECT_TRUE(s.hold_pending(false));
  EXPECT_FALSE(s.hold_pending(true));
  EXPECT_FALSE(s.hold_pending());
  t = 3.0 / 30.0;
  s.update(cmd({{"a", 1.0}}, t), 1.0, false);
  EXPECT_TRUE(s.hold_latched());
  EXPECT_EQ(pub.sent().back().at("a"), 0.0);
  t = 4.0 / 30.0;
  s.update(cmd({{"a", 1.0}}, t), 1.0, true);
  EXPECT_FALSE(s.hold_latched());
  EXPECT_GT(pub.sent().back().at("a"), 0.0);
}

// Re-review #7 F3 (Python test_hw_safety_rr7): update() reports whether it
// tracked the command; the pipeline resyncs when it did not.
TEST(Safety, Rr7UpdateReportsWhetherItTracked) {
  RecordingPublisher pub;
  FakeHotkey hot;
  double t = 0.0;
  auto cfg = base_cfg();
  cfg.max_output_acceleration_rad_s2 = 30.0;
  SafetyLayer s(&pub, cfg, &hot, [&t] { return t; });
  hot.press("space");
  EXPECT_TRUE(s.update(cmd({{"a", 0.0}}), 1.0));
  t = 1.0 / 30.0;
  EXPECT_FALSE(s.update(cmd({{"a", 0.1}}, t), 1.0, false));  // sample: released
  hot.release("space");
  t = 2.0 / 30.0;
  EXPECT_FALSE(s.update(cmd({{"a", 0.1}}, t), 1.0, true));  // own read: released
  hot.press("space");
  t = 3.0 / 30.0;
  EXPECT_FALSE(s.update(cmd({{"a", kNaN}}, t), 1.0));
  t = 4.0 / 30.0;
  EXPECT_TRUE(s.update(cmd({{"a", 0.1}}, t), 1.0, true));
  s.trigger_estop("x");
  t = 5.0 / 30.0;
  EXPECT_FALSE(s.update(cmd({{"a", 0.1}}, t), 1.0));
}

// Re-review #7 F4 (Python test_hw_safety_rr7): a reset is refused while the
// E-stop key is held (the next check would re-latch at once).
TEST(Safety, Rr7ResetRefusedWhileTheEstopKeyIsHeld) {
  RecordingPublisher pub;
  FakeHotkey hot;
  double t = 0.0;
  SafetyLayer s(&pub, base_cfg(), &hot, [&t] { return t; });
  hot.press("esc");
  s.watchdog_tick();
  ASSERT_TRUE(s.estopped());
  EXPECT_FALSE(s.reset_estop());  // before: true, re-latched by the next check
  EXPECT_FALSE(s.reset_estop_pressed_at(1.0));
  EXPECT_TRUE(s.estopped());
  hot.release("esc");
  EXPECT_TRUE(s.reset_estop());
  t = 1.0 / 30.0;
  s.watchdog_tick();
  EXPECT_FALSE(s.estopped());
}

// --- hw-safety re-review #8 F6 (Python test_hw_safety_rr9 test_f6_*) --------
// Every sent target is clamped to position_limits BEFORE the slew stage (no
// jump), a joint without a limit is not sent, the D8 ramp stays in range, and a
// safe_pose outside the limits refuses to start.
namespace {
constexpr double kRr9Cycle = 1.0 / 30.0;

SafetyConfig rr9_cfg() {
  SafetyConfig c;
  c.cycle_dt_s = kRr9Cycle;
  c.watchdog_thread = false;
  c.allow_without_deadman = true;
  c.safe_pose = {{"a", 0.0}, {"b", 0.5}};
  c.max_output_velocity_rad_s = 3.0;
  c.position_limits = {{"a", {-1.0, 1.0}}, {"b", {0.0, 2.0}}};
  return c;
}
}  // namespace

TEST(Safety, Rr9SentTargetsAreClampedWithoutAJump) {
  LogCapture cap;
  RecordingPublisher pub;
  double t = 0.0;
  SafetyLayer s(&pub, rr9_cfg(), nullptr, [&t] { return t; });
  s.start();
  s.update(cmd({{"a", 0.0}, {"b", 0.0}}));
  JointMap prev = pub.sent().back();
  for (int i = 1; i < 40; ++i) {
    t = i * kRr9Cycle;
    s.update(cmd({{"a", 5.0}, {"b", -3.0}}, t));
    const JointMap cur = pub.sent().back();
    for (const char* j : {"a", "b"})
      EXPECT_LE(std::abs(cur.at(j) - prev.at(j)), 3.0 * kRr9Cycle + 1e-12) << i << " " << j;
    prev = cur;
  }
  EXPECT_EQ(prev.at("a"), 1.0);  // before: 5.0
  EXPECT_EQ(prev.at("b"), 0.0);  // before: -3.0
  EXPECT_EQ(cap.count(LogLevel::Error, "position clamp engaged on a"), 1);
  EXPECT_EQ(cap.count(LogLevel::Error, "position clamp engaged on b"), 1);
}

TEST(Safety, Rr9ReferenceOutsideTheRangeSlewsBackIn) {
  RecordingPublisher pub(JointMap{{"a", 1.5}});  // feedback outside the hard range
  double t = 0.0;
  SafetyConfig c = rr9_cfg();
  c.require_reference = true;
  SafetyLayer s(&pub, c, nullptr, [&t] { return t; });
  s.start();
  s.update(cmd({{"a", 1.5}}));
  EXPECT_NEAR(pub.sent().back().at("a"), 1.5 - 3.0 * kRr9Cycle, 1e-12);  // no jump to 1.0
  for (int i = 1; i < 10; ++i) {
    t = i * kRr9Cycle;
    s.update(cmd({{"a", 1.5}}, t));
  }
  EXPECT_EQ(pub.sent().back().at("a"), 1.0);
}

TEST(Safety, Rr9D8RampStaysWithinLimitsAndUnlimitedJointIsNotSent) {
  LogCapture cap;
  RecordingPublisher pub;
  double t = 0.0;
  SafetyLayer s(&pub, rr9_cfg(), nullptr, [&t] { return t; });
  s.start();
  const JointMap target = {{"a", 0.9}, {"b", 1.9}, {"x", 0.3}};
  s.update(cmd(target));
  for (int i = 1; i < 90; ++i) {  // confidence 0: grace 0.5 s, then the ramp to safe_pose
    t = i * kRr9Cycle;
    s.update(cmd(target, t), /*mean_confidence=*/0.0);
    const JointMap p = pub.sent().back();
    EXPECT_TRUE(p.at("a") >= -1.0 && p.at("a") <= 1.0) << i;
    EXPECT_TRUE(p.at("b") >= 0.0 && p.at("b") <= 2.0) << i;
  }
  EXPECT_TRUE(s.debug_state().ramping);
  EXPECT_NEAR(pub.sent().back().at("a"), 0.0, 1e-12);
  EXPECT_NEAR(pub.sent().back().at("b"), 0.5, 1e-12);
  for (const auto& p : pub.sent()) EXPECT_FALSE(p.count("x"));
  EXPECT_EQ(cap.count(LogLevel::Error, "no position limit for x"), 1);
}

TEST(Safety, Rr9SafePoseOutsideTheLimitsRefusesToStart) {
  RecordingPublisher pub;
  for (double bad : {2.5, -0.1, kNaN}) {
    SafetyConfig c = rr9_cfg();
    c.safe_pose["b"] = bad;
    EXPECT_THROW(SafetyLayer layer(&pub, c), std::invalid_argument) << bad;
  }
  for (const std::pair<double, double>& bad :
       {std::pair<double, double>{-kInf, kInf}, {kNaN, 1.0}, {0.5, 0.5}}) {
    SafetyConfig c = rr9_cfg();
    c.position_limits["a"] = bad;
    EXPECT_THROW(SafetyLayer layer(&pub, c), std::invalid_argument);
  }
  EXPECT_NO_THROW(SafetyLayer layer(&pub, rr9_cfg()));
}

// Follow-up (review #9 MINOR): the clamp error is logged once per clamp
// episode, re-armed when the target is back in range, at most once per joint
// per kClampLogIntervalS (Python test_position_clamp_is_logged_once_per_episode
// / test_position_clamp_log_is_rate_limited).
namespace {
void run_clamp_targets(const std::vector<double>& targets, double dt) {
  RecordingPublisher pub;
  double t = 0.0;
  SafetyLayer s(&pub, rr9_cfg(), nullptr, [&t] { return t; });
  s.start();
  for (std::size_t i = 0; i < targets.size(); ++i) {
    t = static_cast<double>(i) * dt;
    s.update(cmd({{"a", targets[i]}, {"b", 0.5}}, t));
  }
}
}  // namespace

TEST(Safety, FollowupPositionClampIsLoggedOncePerEpisode) {
  ASSERT_EQ(kClampLogIntervalS, 1.0);
  LogCapture cap;
  std::vector<double> targets(5, 5.0);
  targets.insert(targets.end(), 40, 0.5);
  targets.insert(targets.end(), 5, 5.0);
  targets.insert(targets.end(), 3, -5.0);
  run_clamp_targets(targets, kRr9Cycle);
  // Two episodes: 5.0 x5; back in range for 40 cycles (the next episode starts
  // at 1.5 s, past kClampLogIntervalS); 5.0 x5 then straight to -5.0 (still
  // clamped: same episode).
  EXPECT_EQ(cap.count(LogLevel::Error, "position clamp engaged on a"), 2);
  EXPECT_EQ(cap.count(LogLevel::Error, "more clamp episode"), 0);
}

TEST(Safety, FollowupPositionClampLogIsRateLimited) {
  // A target chattering across the limit (a new episode every 2 cycles): at
  // most one error per kClampLogIntervalS, the suppressed episodes counted in
  // the next one. dt = 1/16 s (exact): episodes start at 0, 0.125, ... 3.875 s;
  // logged at 0, 1, 2, 3 s, 7 suppressed in between.
  LogCapture cap;
  std::vector<double> targets;
  for (int k = 0; k < 32; ++k) {
    targets.push_back(5.0);
    targets.push_back(0.5);
  }
  run_clamp_targets(targets, 0.0625);
  EXPECT_EQ(cap.count(LogLevel::Error, "position clamp engaged on a"), 4);
  EXPECT_EQ(cap.count(LogLevel::Error, "; 7 more clamp episode(s) since the last report"), 3);
}
