#include "itu/filter.hpp"
#include "itu/log.hpp"
#include "itu/mock_publisher.hpp"
#include "itu/safety.hpp"

#include "log_capture.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

using namespace itu;
using itu::test_support::LogCapture;

TEST(Log, SinkReceivesMessagesAndDefaultRestores) {
  {
    LogCapture cap;
    log_message(LogLevel::Info, "hello");
    log_message(LogLevel::Error, "boom");
    EXPECT_EQ(cap.count(LogLevel::Info, "hello"), 1);
    EXPECT_EQ(cap.count(LogLevel::Error, "boom"), 1);
  }
  // Default sink restored: must not crash.
  log_message(LogLevel::Debug, "after restore");
}

TEST(Log, ThrowingSinkDoesNotPropagate) {
  set_log_sink([](LogLevel, std::string_view) { throw std::runtime_error("sink"); });
  EXPECT_NO_THROW(log_message(LogLevel::Warn, "x"));
  set_log_sink({});
}

TEST(Log, EstopLogsReasonOnce) {
  LogCapture cap;
  MockPublisher pub;  // not started; SafetyLayer only calls set_target here
  double t = 0.0;
  SafetyLayer safety(&pub, SafetyConfig{}, nullptr, [&t] { return t; });
  safety.trigger_estop("unit test");
  safety.trigger_estop("second");  // already estopped: Python logs only on transition
  EXPECT_TRUE(safety.estopped());
  EXPECT_EQ(cap.count(LogLevel::Warn, "E-STOP triggered (unit test)"), 1);
  EXPECT_EQ(cap.count(LogLevel::Warn, "E-STOP triggered"), 1);
}

TEST(Log, WatchdogEstopLogsReason) {
  LogCapture cap;
  MockPublisher pub;
  double t = 0.0;
  SafetyLayer safety(&pub, SafetyConfig{}, nullptr, [&t] { return t; });
  safety.note_alive();  // the stall check is armed by the first liveness refresh
  t = 10.0;
  safety.watchdog_tick();
  EXPECT_EQ(cap.count(LogLevel::Warn, "E-STOP triggered (watchdog)"), 1);
}

TEST(Log, TrackingLossRampLogsOnce) {
  LogCapture cap;
  MockPublisher pub;
  double t = 0.0;
  SafetyConfig cfg;
  cfg.loss_grace_period_s = 0.5;
  cfg.allow_without_deadman = true;  // no hotkey: fail-closed unless opted in
  SafetyLayer safety(&pub, cfg, nullptr, [&t] { return t; });
  JointCommand c;
  c.positions = {{"j", 0.1}};
  for (int i = 0; i < 10; ++i) {
    t = 0.2 * i;
    safety.update(c, /*mean_confidence=*/0.0);
  }
  EXPECT_EQ(cap.count(LogLevel::Warn, "tracking loss > 0.50s; ramping to safe pose"), 1);
}

TEST(Log, FilterNonFiniteAndVelocityViolationWarn) {
  LogCapture cap;
  JointLimiterConfig cfg;
  cfg.limits["j"] = JointLimits{-10.0, 10.0, 1.0};  // max_velocity 1 rad/s
  FilterAndLimiter fl(OneEuroParams{}, cfg);
  fl({{"j", 0.0}}, 0.0, 0.0);
  fl({{"j", std::nan("")}}, 0.1, 0.1);
  EXPECT_EQ(cap.count(LogLevel::Warn, "non-finite joint value, holding last command"), 1);
  fl({{"j", 5.0}}, 0.2, 0.2);  // 5 rad in 0.2 s >> 5x the 1 rad/s limit
  EXPECT_EQ(cap.count(LogLevel::Warn, "velocity violation on j, holding that joint"), 1);
}

TEST(Log, VelocityViolationWarnsOncePerEpisode) {
  LogCapture cap;
  JointLimiterConfig cfg;
  cfg.limits["j"] = JointLimits{-10.0, 10.0, 1.0};
  FilterAndLimiter fl(OneEuroParams{}, cfg);
  const std::string msg = "velocity violation on j, holding that joint";
  fl({{"j", 0.0}}, 0.0, 0.0);
  double t = 0.0;
  auto step = [&](double v) {
    t += 0.1;
    fl({{"j", v}}, t, t);
  };
  for (int i = 0; i < 5; ++i) step(5.0);  // sustained violation
  EXPECT_EQ(cap.count(LogLevel::Warn, msg), 1);
  step(0.0);  // back in limit -> episode ends, re-armed
  step(5.0);  // new episode
  EXPECT_EQ(cap.count(LogLevel::Warn, msg), 2);
}

// hw-safety re-review #8 F3 (Python test_hw_safety_rr9 test_f3_*): one warning
// at the start of a hold episode and one, with its duration, at its end; the
// hold rule itself is unchanged.
TEST(Log, Rr9VelocityViolationHoldLogsStartAndEnd) {
  LogCapture cap;
  JointLimiterConfig cfg;
  cfg.limits["j"] = JointLimits{-10.0, 10.0, 1.0};
  cfg.velocity_violation_factor = 5.0;
  FilterAndLimiter fl(OneEuroParams{1e6, 0.0, 1.0}, cfg);
  fl({{"j", 0.0}}, 0.0, 0.0);
  double t = 0.0;
  for (int i = 0; i < 10; ++i) {
    t += 0.1;
    EXPECT_EQ(fl({{"j", 5.0}}, t, t).positions.at("j"), 0.0) << i;  // held
  }
  t += 0.1;
  fl({{"j", 0.2}}, t, t);  // within the check again -> the episode ends
  t += 0.1;
  fl({{"j", 5.0}}, t, t);  // a new episode
  std::vector<std::string> msgs;
  for (const auto& [lv, m] : cap.entries())
    if (lv == LogLevel::Warn && m.find("velocity violation on j") != std::string::npos)
      msgs.push_back(m);
  const std::vector<std::string> want = {
      "velocity violation on j, holding that joint",
      "velocity violation on j ended after 1.00 s (10 samples held)",
      "velocity violation on j, holding that joint"};
  EXPECT_EQ(msgs, want);
}
