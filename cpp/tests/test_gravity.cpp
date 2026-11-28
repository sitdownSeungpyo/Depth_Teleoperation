#include "itu/gravity.hpp"

#include "golden_common.hpp"

#include <gtest/gtest.h>

using namespace itu;

TEST(Gravity, EstimatorGolden) {
  LOAD_GOLDEN_OR_SKIP("gravity.json", data);
  const auto& p = data["params"];
  GravityEstimator est(p["lpf_alpha"].get<double>(), p["warmup_frames"].get<int>(),
                       p["norm_tol"].get<double>(), p["axis_sign"].get<double>());
  const auto& samples = data["samples"];
  const auto& expected = data["expected_up"];
  for (std::size_t i = 0; i < samples.size(); ++i) {
    auto up = est.update(golden::vec3(samples[i]));
    if (expected[i].is_null()) {
      EXPECT_FALSE(up.has_value()) << "sample " << i;
    } else {
      ASSERT_TRUE(up.has_value()) << "sample " << i;
      EXPECT_NEAR((*up - golden::vec3(expected[i])).norm(), 0.0, 1e-9) << "sample " << i;
    }
  }
}

TEST(Gravity, TiltDegrees) {
  EXPECT_NEAR(tilt_degrees({0, -1, 0}, {0, -1, 0}), 0.0, 1e-9);
  EXPECT_NEAR(tilt_degrees({1, 0, 0}, {0, -1, 0}), 90.0, 1e-6);
}

// Longer seeded sequences (tilt, shake outliers, a zero sample, axis_sign -1):
// per step the update() result, up(), ready() and stats().
TEST(Gravity, EstimatorSequenceGolden) {
  LOAD_GOLDEN_OR_SKIP("gravity.json", data);
  int s = 0;
  for (const auto& seq : data["sequences"]) {
    const auto& p = seq["params"];
    GravityEstimator est(p["lpf_alpha"].get<double>(), p["warmup_frames"].get<int>(),
                         p["norm_tol"].get<double>(), p["axis_sign"].get<double>());
    int i = 0;
    for (const auto& st : seq["steps"]) {
      const std::string ctx = "seq " + std::to_string(s) + " step " + std::to_string(i++);
      auto res = est.update(golden::vec3(st["accel"]));
      if (st["result"].is_null()) {
        EXPECT_FALSE(res.has_value()) << ctx;
      } else {
        ASSERT_TRUE(res.has_value()) << ctx;
        EXPECT_NEAR((*res - golden::vec3(st["result"])).norm(), 0.0, 1e-9) << ctx;
      }
      auto up = est.up();
      if (st["up"].is_null()) {
        EXPECT_FALSE(up.has_value()) << ctx;
      } else {
        ASSERT_TRUE(up.has_value()) << ctx;
        EXPECT_NEAR((*up - golden::vec3(st["up"])).norm(), 0.0, 1e-9) << ctx;
      }
      EXPECT_EQ(est.ready(), st["ready"].get<bool>()) << ctx;
      EXPECT_EQ(est.stats().first, st["stats"][0].get<int>()) << ctx;
      EXPECT_EQ(est.stats().second, st["stats"][1].get<int>()) << ctx;
    }
    ++s;
  }
}

TEST(Gravity, TiltDegreesGolden) {
  LOAD_GOLDEN_OR_SKIP("gravity.json", data);
  for (const auto& c : data["tilt"])
    EXPECT_NEAR(tilt_degrees(golden::vec3(c["up"]), golden::vec3(c["level_up"])),
                c["expected"].get<double>(), 1e-9);
}
