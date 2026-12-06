#include "itu/filter.hpp"

#include "golden_common.hpp"
#include "log_capture.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <map>
#include <string>
#include <utility>

using namespace itu;

TEST(Filter, OneEuroGolden) {
  LOAD_GOLDEN_OR_SKIP("one_euro.json", data);
  const auto& p = data["params"];
  OneEuroParams params{p["min_cutoff"].get<double>(), p["beta"].get<double>(),
                       p["d_cutoff"].get<double>()};
  OneEuroFilter f(params);
  const auto& samples = data["samples"];
  const auto& expected = data["expected"];
  for (std::size_t i = 0; i < samples.size(); ++i) {
    const double y = f.update(samples[i][0].get<double>(), samples[i][1].get<double>());
    EXPECT_NEAR(y, expected[i].get<double>(), 1e-9) << "sample " << i;
  }
}

TEST(Filter, FilterAndLimiterClampsPosition) {
  JointLimiterConfig cfg;
  cfg.limits["j"] = JointLimits{-1.0, 1.0, 100.0};  // wide velocity, tight position
  FilterAndLimiter fl(OneEuroParams{10.0, 0.0, 1.0}, cfg);
  // First call seeds; second pushes way past the soft_max -> clamps to 1.0.
  fl({{"j", 0.0}}, 0.0, 0.0);
  JointCommand cmd = fl({{"j", 5.0}}, 0.1, 0.1);
  EXPECT_LE(cmd.positions["j"], 1.0 + 1e-9);
}

TEST(Filter, FilterAndLimiterHoldsOnNonFinite) {
  JointLimiterConfig cfg;
  cfg.limits["j"] = JointLimits{-10.0, 10.0, 100.0};  // unlimited joints are never output
  FilterAndLimiter fl(OneEuroParams{}, cfg);
  fl({{"j", 0.3}}, 0.0, 0.0);
  JointCommand cmd = fl({{"j", std::nan("")}}, 0.1, 0.1);
  EXPECT_NEAR(cmd.positions["j"], 0.3, 1e-9);  // held previous
}

TEST(Filter, JointDroppingOutKeepsReferenceAndIsClampedOnReturn) {
  JointLimiterConfig cfg;
  cfg.limits["b"] = JointLimits{-10.0, 10.0, 1.0};
  cfg.velocity_violation_factor = 1000.0;
  FilterAndLimiter fl(OneEuroParams{1000.0, 0.0, 1.0}, cfg);  // ~pass-through
  fl({{"a", 0.0}, {"b", 0.0}}, 0.0, 0.0);
  fl({{"a", 0.0}}, 0.1, 0.1);  // b missing this frame
  JointCommand out = fl({{"a", 0.0}, {"b", 1.0}}, 0.2, 0.2);
  // Clamped against b's last output (0.0) over its own dt (0.2 s), capped at
  // max_dt_s = 0.15 s -> 1 rad/s * 0.15 s.
  EXPECT_NEAR(out.positions["b"], 0.15, 1e-9);
}

TEST(Filter, PerJointDtCapKeepsViolationCheckAfterLongGap) {
  JointLimiterConfig cfg;
  cfg.limits["b"] = JointLimits{-10.0, 10.0, 1.0};
  EXPECT_DOUBLE_EQ(cfg.max_dt_s, 0.15);
  FilterAndLimiter fl(OneEuroParams{1000.0, 0.0, 1.0}, cfg);
  fl({{"a", 0.0}, {"b", 0.0}}, 0.0, 0.0);
  for (int i = 1; i < 60; ++i) fl({{"a", 0.0}}, i / 30.0, i / 30.0);  // b gone ~2 s
  JointCommand out = fl({{"a", 0.0}, {"b", 1.0}}, 2.0, 2.0);
  EXPECT_EQ(out.positions["b"], 0.0);  // 0.15 s * 1 rad/s * 5 = 0.75 < 1.0 -> held
}

// Multi-channel OneEuro sequences with varying dt, a repeated and a backward
// timestamp (dt clamps to 1e-6) and a mid-sequence reset().
TEST(Filter, OneEuroSequencesGolden) {
  LOAD_GOLDEN_OR_SKIP("filter.json", data);
  int c = 0;
  for (const auto& ch : data["one_euro"]) {
    const auto& p = ch["params"];
    OneEuroFilter f(OneEuroParams{p[0].get<double>(), p[1].get<double>(), p[2].get<double>()});
    const auto& samples = ch["samples"];
    const auto& expected = ch["expected"];
    for (std::size_t i = 0; i < samples.size(); ++i) {
      if (samples[i].is_string()) {  // "reset"
        f.reset();
        continue;
      }
      const double y = f.update(samples[i][0].get<double>(), samples[i][1].get<double>());
      EXPECT_NEAR(y, expected[i].get<double>(), 1e-9) << "channel " << c << " sample " << i;
    }
    ++c;
  }
}

// KeypointSmoother: rejected (conf < 1e-6 or no confidence entry) keypoints pass
// through and reset their filters.
TEST(Filter, KeypointSmootherGolden) {
  LOAD_GOLDEN_OR_SKIP("filter.json", data);
  const auto& p = data["smoother"]["params"];
  KeypointSmoother sm(OneEuroParams{p[0].get<double>(), p[1].get<double>(), p[2].get<double>()});
  int i = 0;
  for (const auto& fr : data["smoother"]["frames"]) {
    SkeletonFrame frame;
    frame.timestamp = fr["timestamp"].get<double>();
    for (auto it = fr["keypoints"].begin(); it != fr["keypoints"].end(); ++it)
      frame.keypoints[it.key()] = golden::vec3(it.value());
    for (auto it = fr["confidence"].begin(); it != fr["confidence"].end(); ++it)
      frame.confidence[it.key()] = it.value().get<double>();
    SkeletonFrame out = sm.smooth(frame);
    const auto& exp = fr["expected"];
    ASSERT_EQ(out.keypoints.size(), exp.size()) << "frame " << i;
    for (auto it = exp.begin(); it != exp.end(); ++it) {
      ASSERT_TRUE(out.keypoints.count(it.key())) << "frame " << i << " " << it.key();
      EXPECT_NEAR((out.keypoints[it.key()] - golden::vec3(it.value())).norm(), 0.0, 1e-9)
          << "frame " << i << " kp " << it.key();
    }
    ++i;
  }
}

// A non-finite keypoint (even with conf > 0) passes through and resets its
// filter: it never poisons the One-Euro state, so the next finite sample is
// finite and equals what a fresh smoother would output.
TEST(Filter, KeypointSmootherNonFiniteDoesNotPoisonState) {
  const OneEuroParams p{0.5, 0.005, 1.0};
  auto frame = [](double t, Eigen::Vector3d w) {
    SkeletonFrame f;
    f.timestamp = t;
    f.keypoints["right_wrist"] = w;
    f.keypoints["head"] = {0.0, 1.65, 0.0};
    f.confidence["right_wrist"] = 0.9;
    f.confidence["head"] = 0.9;
    return f;
  };
  KeypointSmoother sm(p);
  for (int i = 0; i < 5; ++i) sm.smooth(frame(i / 30.0, {0.4 + 0.01 * i, 1.3, 0.4}));
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const SkeletonFrame bad = sm.smooth(frame(5 / 30.0, {nan, 1.3, 0.4}));
  EXPECT_TRUE(std::isnan(bad.keypoints.at("right_wrist").x()));
  EXPECT_TRUE(bad.keypoints.at("head").allFinite());
  const SkeletonFrame good = sm.smooth(frame(6 / 30.0, {0.46, 1.3, 0.4}));
  ASSERT_TRUE(good.keypoints.at("right_wrist").allFinite());
  KeypointSmoother fresh(p);
  const SkeletonFrame ref = fresh.smooth(frame(6 / 30.0, {0.46, 1.3, 0.4}));
  EXPECT_EQ(good.keypoints.at("right_wrist"), ref.keypoints.at("right_wrist"));
}

// Full FilterAndLimiter pipeline: velocity violations, non-finite samples (NaN
// and ±inf, also on the first frame), joint drop-out / reappear, a long gap (max_dt_s cap),
// ±π unwrap, soft clamps, a joint without limits, and a config built by
// default_limits_from_mechanical.
TEST(Filter, FilterAndLimiterPipelineGolden) {
  LOAD_GOLDEN_OR_SKIP("filter.json", data);
  // The ±inf scenario (gen_golden.py gen_filter, "nonfinite_inf") is present.
  bool has_inf = false;
  for (const auto& sc : data["limiter"]) has_inf = has_inf || sc["name"] == "nonfinite_inf";
  EXPECT_TRUE(has_inf);
  for (const auto& sc : data["limiter"]) {
    const std::string name = sc["name"].get<std::string>();
    const auto& oe = sc["one_euro"];
    JointLimiterConfig cfg;
    if (sc.contains("mechanical")) {
      std::map<std::string, std::pair<double, double>> mech;
      for (auto it = sc["mechanical"]["joints"].begin(); it != sc["mechanical"]["joints"].end();
           ++it)
        mech[it.key()] = {it.value()[0].get<double>(), it.value()[1].get<double>()};
      cfg = default_limits_from_mechanical(mech, sc["mechanical"]["factor"].get<double>(),
                                           sc["mechanical"]["max_velocity"].get<double>());
      const auto& el = sc["expected_limits"];
      ASSERT_EQ(cfg.limits.size(), el.size()) << name;
      for (auto it = el.begin(); it != el.end(); ++it) {
        const auto& l = cfg.limits.at(it.key());
        EXPECT_NEAR(l.soft_min, it.value()[0].get<double>(), 1e-12) << name << " " << it.key();
        EXPECT_NEAR(l.soft_max, it.value()[1].get<double>(), 1e-12) << name << " " << it.key();
        EXPECT_NEAR(l.max_velocity, it.value()[2].get<double>(), 1e-12) << name;
      }
    } else {
      const auto& lj = sc["limiter"];
      for (auto it = lj["limits"].begin(); it != lj["limits"].end(); ++it)
        cfg.limits[it.key()] = JointLimits{it.value()[0].get<double>(),
                                           it.value()[1].get<double>(),
                                           it.value()[2].get<double>()};
      cfg.velocity_violation_factor = lj["velocity_violation_factor"].get<double>();
      cfg.max_dt_s = lj["max_dt_s"].get<double>();
      if (lj.contains("max_acceleration")) cfg.max_acceleration = lj["max_acceleration"].get<double>();
    }
    FilterAndLimiter fl(OneEuroParams{oe[0].get<double>(), oe[1].get<double>(),
                                      oe[2].get<double>()},
                        cfg);
    int i = 0;
    for (const auto& st : sc["steps"]) {
      const std::string ctx = name + " step " + std::to_string(i++);
      JointMap raw;
      for (auto it = st["raw"].begin(); it != st["raw"].end(); ++it)
        raw[it.key()] = golden::num(it.value());
      const double t = st["t"].get<double>();
      JointCommand cmd = fl(raw, t, t - 0.01);
      EXPECT_NEAR(cmd.timestamp, st["timestamp"].get<double>(), 1e-12) << ctx;
      EXPECT_NEAR(cmd.source_frame_ts, st["source_frame_ts"].get<double>(), 1e-12) << ctx;
      const auto& exp = st["positions"];
      ASSERT_EQ(cmd.positions.size(), exp.size()) << ctx;
      for (auto it = exp.begin(); it != exp.end(); ++it) {
        ASSERT_TRUE(cmd.positions.count(it.key())) << ctx << " missing " << it.key();
        EXPECT_NEAR(cmd.positions[it.key()], it.value().get<double>(), 1e-9)
            << ctx << " joint " << it.key();
      }
    }
  }
}

// hw-safety F-A: the coordinated limiter is continuous at a joint limit (elbow
// target +-1e-16 around its 0 limit), and reseed() restarts from a given pose
// with zero velocity (the speed-up limit then ramps the step).
TEST(Filter, CoordinatedLimiterContinuousAtLimitAndReseed) {
  auto make = [] {
    JointLimiterConfig cfg;
    for (const char* j : {"l_shoulder_pitch", "l_shoulder_roll", "l_shoulder_yaw"})
      cfg.limits[j] = JointLimits{-2.8, 2.8, 3.0};
    cfg.limits["l_elbow"] = JointLimits{0.0, 2.5, 3.0};
    cfg.velocity_violation_factor = 50.0;
    cfg.max_acceleration = 30.0;
    return FilterAndLimiter(OneEuroParams{3.0, 0.07, 1.0}, cfg);
  };
  auto run = [&](double elbow) {
    FilterAndLimiter f = make();
    f({{"l_shoulder_pitch", 0.1}, {"l_shoulder_roll", 0.1}, {"l_shoulder_yaw", 0.0}, {"l_elbow", 0.0}},
      0.0, 0.0);
    JointCommand c;
    for (int i = 1; i < 6; ++i)
      c = f({{"l_shoulder_pitch", 0.14}, {"l_shoulder_roll", 0.1}, {"l_shoulder_yaw", 2.2},
             {"l_elbow", elbow}},
            i / 30.0, i / 30.0);
    return c.positions;
  };
  const JointMap a = run(2.7755575615628914e-17), b = run(-8.326672684688674e-17);
  for (const auto& [j, v] : a) EXPECT_NEAR(v, b.at(j), 1e-9) << j;
  EXPECT_GT(a.at("l_shoulder_yaw"), 0.2);  // moved (not frozen by the elbow at its limit)

  FilterAndLimiter f = make();
  f({{"l_shoulder_yaw", 0.0}, {"l_shoulder_pitch", 0.0}, {"l_shoulder_roll", 0.0}, {"l_elbow", 0.0}},
    0.0, 0.0);
  f.reseed({{"l_shoulder_yaw", 1.0}}, 1.0);
  const JointCommand c = f({{"l_shoulder_yaw", 2.0}, {"l_shoulder_pitch", 0.0},
                            {"l_shoulder_roll", 0.0}, {"l_elbow", 0.0}},
                           1.0 + 1.0 / 30.0, 1.0);
  // From rest: step <= a dt^2 = 30 / 900.
  EXPECT_NEAR(c.positions.at("l_shoulder_yaw"), 1.0 + 30.0 / 900.0, 1e-9);
}

// hw-safety re-review #8 F1 (Python test_hw_safety_rr9 test_f1_*): a joint with
// no limits is never output (before: passed unclamped, e.g. Mode A torso_yaw
// with config/ubp.yaml), warned once; a non-finite value of it still holds the
// frame; reseed() ignores it.
TEST(Filter, Rr9JointWithoutLimitsIsDroppedAndWarnedOnce) {
  itu::test_support::LogCapture cap;
  JointLimiterConfig cfg;
  cfg.limits["a"] = JointLimits{-1.0, 1.0, 10.0};
  FilterAndLimiter fl(OneEuroParams{1e6, 0.0, 1.0}, cfg);
  constexpr double kCycle = 1.0 / 30.0;
  for (int i = 0; i < 5; ++i) {
    const JointCommand c = fl({{"a", 0.1 * i}, {"torso_yaw", 3.0}}, i * kCycle, i * kCycle);
    ASSERT_EQ(c.positions.size(), 1u) << i;
    EXPECT_TRUE(c.positions.count("a")) << i;
  }
  // A NaN on the unlimited joint (never output) no longer holds the others
  // (review #9 MINOR): a steps on, velocity-limited.
  const JointCommand moved =
      fl({{"a", 0.9}, {"torso_yaw", std::nan("")}}, 5 * kCycle, 5 * kCycle);
  ASSERT_EQ(moved.positions.size(), 1u);
  EXPECT_NEAR(moved.positions.at("a"), 0.4 + 10.0 * kCycle, 1e-5);
  // A NaN on a limited joint still holds the whole command.
  const JointCommand held = fl({{"a", std::nan("")}, {"torso_yaw", 0.0}}, 6 * kCycle, 6 * kCycle);
  EXPECT_EQ(held.positions, moved.positions);
  EXPECT_EQ(cap.count(LogLevel::Warn, "torso_yaw has no filter limits"), 1);

  FilterAndLimiter f2(OneEuroParams{1e6, 0.0, 1.0}, cfg);
  f2.reseed({{"a", 0.2}, {"torso_yaw", 1.0}}, 0.0);  // e.g. pose feedback with an extra joint
  const JointCommand c = f2({{"a", 0.2}}, kCycle, kCycle);
  EXPECT_EQ(c.positions.size(), 1u);  // before: torso_yaw held at 1.0
}

// Follow-up (review #10 MINOR): default_limits_from_mechanical intersects
// x factor with the mechanical range, as from_yaml (Python
// test_default_limits_from_mechanical_stays_inside_the_mechanical_range).
TEST(Filter, FollowupDefaultLimitsStayInsideTheMechanicalRange) {
  const JointLimiterConfig c = default_limits_from_mechanical(
      {{"elbow", {0.05, 2.0}}, {"neg", {-2.0, -0.5}}, {"mid", {-1.0, 1.0}}}, 0.9, 3.0);
  EXPECT_EQ(c.limits.at("elbow").soft_min, 0.05);  // before: 0.045
  EXPECT_NEAR(c.limits.at("elbow").soft_max, 1.8, 1e-12);
  EXPECT_NEAR(c.limits.at("neg").soft_min, -1.8, 1e-12);
  EXPECT_EQ(c.limits.at("neg").soft_max, -0.5);  // before: -0.45
  EXPECT_NEAR(c.limits.at("mid").soft_min, -0.9, 1e-12);
  EXPECT_NEAR(c.limits.at("mid").soft_max, 0.9, 1e-12);
}
