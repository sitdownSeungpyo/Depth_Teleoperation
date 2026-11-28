#include "itu/filter.hpp"

#include "golden_common.hpp"

#include <gtest/gtest.h>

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
