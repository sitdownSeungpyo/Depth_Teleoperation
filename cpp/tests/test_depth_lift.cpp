#include "itu/depth_lift.hpp"

#include "golden_common.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

using namespace itu;

namespace {
// Build a small depth frame (row-major uint16, raw units).
DepthImageView make_view(std::vector<std::uint16_t>& buf, int w, int h) {
  return DepthImageView{buf.data(), h, w};
}
}  // namespace

TEST(DepthLift, ForegroundDepthPicksNearCluster) {
  const int w = 5, h = 5;
  // Center 3x3 = near body (1000 units, 9 px = 36%), surround = far background
  // (3000, 16 px). The foreground percentile must sit below the near fraction to
  // isolate the body: at p=30 the threshold lands in the near cluster, so the
  // result is the body depth (1.0 m) — whereas a plain median would return the
  // far background (3.0 m). That contrast is exactly what foreground_depth fixes.
  std::vector<std::uint16_t> buf(w * h, 3000);
  for (int y = 1; y <= 3; ++y)
    for (int x = 1; x <= 3; ++x) buf[y * w + x] = 1000;
  DepthImageView view = make_view(buf, w, h);
  const double d = foreground_depth(view, 2, 2, 5, 30.0, 0.001, 4.0);
  EXPECT_NEAR(d, 1.0, 1e-9);  // 1000 * 0.001 m (near cluster, background rejected)
}

TEST(DepthLift, ForegroundDepthZeroWhenAllInvalid) {
  const int w = 3, h = 3;
  std::vector<std::uint16_t> buf(w * h, 0);
  DepthImageView view = make_view(buf, w, h);
  EXPECT_EQ(foreground_depth(view, 1, 1, 3, 40.0, 0.001, 4.0), 0.0);
}

TEST(DepthLift, RobustLifterHoleFillUsesLastValid) {
  RobustDepthLifter lifter(0.001, 4.0, /*window=*/3, 40.0, /*max_jump=*/0.25, /*stale=*/5);
  const int w = 3, h = 3;
  std::vector<std::uint16_t> good(w * h, 1000);
  std::vector<std::uint16_t> hole(w * h, 0);
  DepthImageView gv{good.data(), h, w};
  DepthImageView hv{hole.data(), h, w};

  lifter.begin_frame();
  auto d0 = lifter.lift("wrist", gv, 1, 1);
  ASSERT_TRUE(d0.has_value());
  EXPECT_NEAR(*d0, 1.0, 1e-9);

  lifter.begin_frame();
  auto d1 = lifter.lift("wrist", hv, 1, 1);  // hole -> reuse last valid
  ASSERT_TRUE(d1.has_value());
  EXPECT_NEAR(*d1, 1.0, 1e-9);
}

TEST(DepthLift, TemporalMedianRejectsLoneSpike) {
  TemporalMedianFilter tm(3);
  KeypointMap a{{"w", Eigen::Vector3d(1, 1, 1)}};
  KeypointMap b{{"w", Eigen::Vector3d(1, 1, 1.1)}};
  KeypointMap spike{{"w", Eigen::Vector3d(1, 1, 9.0)}};
  tm(a);
  tm(b);
  KeypointMap out = tm(spike);  // window {1.0, 1.1, 9.0} -> median z = 1.1
  EXPECT_NEAR(out["w"].z(), 1.1, 1e-9);
}

namespace {
std::vector<std::vector<std::uint16_t>> images_from_json(const golden::json& data) {
  std::vector<std::vector<std::uint16_t>> imgs;
  for (const auto& im : data["images"]) {
    std::vector<std::uint16_t> buf;
    buf.reserve(im.size());
    for (const auto& v : im) buf.push_back(static_cast<std::uint16_t>(v.get<int>()));
    imgs.push_back(std::move(buf));
  }
  return imgs;
}

KeypointMap kp_from_json(const golden::json& j) {
  KeypointMap kp;
  for (auto it = j.begin(); it != j.end(); ++it) kp[it.key()] = golden::vec3(it.value());
  return kp;
}

void expect_kp(const KeypointMap& got, const golden::json& exp, const std::string& ctx) {
  ASSERT_EQ(got.size(), exp.size()) << ctx;
  for (auto it = exp.begin(); it != exp.end(); ++it) {
    ASSERT_TRUE(got.count(it.key())) << ctx << " missing " << it.key();
    EXPECT_NEAR((got.at(it.key()) - golden::vec3(it.value())).norm(), 0.0, 1e-9)
        << ctx << " kp " << it.key();
  }
}
}  // namespace

// Seeded synthetic depth frames (near body + far background + holes + beyond-max
// pixels) sampled at random pixels / windows / percentiles, incl. image edges.
TEST(DepthLift, ForegroundDepthGolden) {
  LOAD_GOLDEN_OR_SKIP("depth_lift.json", data);
  auto imgs = images_from_json(data);
  const int h = data["height"].get<int>(), w = data["width"].get<int>();
  const double scale = data["depth_scale"].get<double>();
  int i = 0;
  for (const auto& c : data["foreground"]) {
    DepthImageView view{imgs[c["image"].get<int>()].data(), h, w};
    const double d = foreground_depth(view, c["px"].get<int>(), c["py"].get<int>(),
                                      c["window"].get<int>(), c["percentile"].get<double>(),
                                      scale, c["depth_max_m"].get<double>());
    EXPECT_NEAR(d, c["expected"].get<double>(), 1e-9) << "case " << i;
    ++i;
  }
}

// RobustDepthLifter over a frame sequence: hole fill while fresh, drop when
// stale, lone-spike hold, 1-frame confirmation, per-keypoint skipped frames.
TEST(DepthLift, RobustLifterSequenceGolden) {
  LOAD_GOLDEN_OR_SKIP("depth_lift.json", data);
  auto imgs = images_from_json(data);
  const int h = data["height"].get<int>(), w = data["width"].get<int>();
  const auto& p = data["lifter"]["params"];
  RobustDepthLifter lifter(data["depth_scale"].get<double>(), data["depth_max_m"].get<double>(),
                           p["window"].get<int>(), p["foreground_percentile"].get<double>(),
                           p["max_jump_m"].get<double>(), p["max_stale_frames"].get<int>());
  int fi = 0;
  for (const auto& fr : data["lifter"]["frames"]) {
    lifter.begin_frame();
    DepthImageView view{imgs[fr["image"].get<int>()].data(), h, w};
    for (const auto& l : fr["lifts"]) {
      const std::string name = l[0].get<std::string>();
      const std::string ctx = "frame " + std::to_string(fi) + " " + name;
      auto d = lifter.lift(name, view, l[1].get<int>(), l[2].get<int>());
      const auto& exp = fr["expected"][name];
      if (exp.is_null()) {
        EXPECT_FALSE(d.has_value()) << ctx;
      } else {
        ASSERT_TRUE(d.has_value()) << ctx;
        EXPECT_NEAR(*d, exp.get<double>(), 1e-9) << ctx;
      }
    }
    ++fi;
  }
}

TEST(DepthLift, TemporalMedianSequenceGolden) {
  LOAD_GOLDEN_OR_SKIP("depth_lift.json", data);
  for (const auto& c : data["temporal_median"]) {
    const int window = c["window"].get<int>();
    TemporalMedianFilter tm(window);
    int i = 0;
    for (const auto& fr : c["frames"])
      expect_kp(tm(kp_from_json(fr["input"])), fr["expected"],
                "window " + std::to_string(window) + " frame " + std::to_string(i++));
  }
}

TEST(DepthLift, BoneLengthStabilizerSequenceGolden) {
  LOAD_GOLDEN_OR_SKIP("depth_lift.json", data);
  const auto& p = data["bone_stabilizer"]["params"];
  BoneLengthStabilizer bs(arm_segments(), p["history"].get<int>(), p["ratio_min"].get<double>(),
                          p["ratio_max"].get<double>());
  int i = 0;
  for (const auto& fr : data["bone_stabilizer"]["frames"])
    expect_kp(bs(kp_from_json(fr["input"])), fr["expected"], "frame " + std::to_string(i++));
}

TEST(DepthLift, SegmentConsistencyGateSequenceGolden) {
  LOAD_GOLDEN_OR_SKIP("depth_lift.json", data);
  const auto& p = data["segment_gate"]["params"];
  SegmentConsistencyGate gate(arm_segments(), p["history"].get<int>(),
                              p["ratio_tol"].get<double>(), p["confirm_frames"].get<int>(),
                              p["min_history"].get<int>());
  int i = 0;
  for (const auto& fr : data["segment_gate"]["frames"]) {
    const std::string ctx = "frame " + std::to_string(i++);
    expect_kp(gate(kp_from_json(fr["input"])), fr["expected"], ctx);
    EXPECT_EQ(gate.rejected(), fr["rejected"].get<int>()) << ctx;
  }
}
