// SkeletonAssembler (P5.5): golden parity with the Python post-backend chain
// (assembler.json from cpp/tools/golden/gen_golden.py::gen_assembler, 1e-9) plus
// the kinds / config rules the golden does not exercise.
#include "itu/skeleton_assembler.hpp"

#include "golden_common.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

using namespace itu;

namespace {

std::vector<std::uint16_t> decode_hex_image(const std::string& hex) {
  std::vector<std::uint16_t> out(hex.size() / 4);
  for (std::size_t i = 0; i < out.size(); ++i)
    out[i] = static_cast<std::uint16_t>(std::stoul(hex.substr(4 * i, 4), nullptr, 16));
  return out;
}

void expect_frame(const SkeletonFrame& got, const golden::json& exp, const std::string& where) {
  const auto& ek = exp.at("keypoints");
  const auto& ec = exp.at("confidence");
  ASSERT_EQ(got.keypoints.size(), ek.size()) << where;
  ASSERT_EQ(got.confidence.size(), ec.size()) << where;
  for (const auto& [name, v] : ek.items()) {
    const auto it = got.keypoints.find(name);
    ASSERT_NE(it, got.keypoints.end()) << where << " missing " << name;
    for (int a = 0; a < 3; ++a)
      EXPECT_NEAR(it->second[a], v[a].get<double>(), 1e-9) << where << " " << name << "[" << a << "]";
    const auto ci = got.confidence.find(name);
    ASSERT_NE(ci, got.confidence.end()) << where << " missing conf " << name;
    EXPECT_NEAR(ci->second, ec.at(name).get<double>(), 1e-9) << where << " conf " << name;
  }
}

KeypointFrame kf_3d(BodyKind kind) {
  KeypointFrame kf;
  kf.body_kind = kind;
  kf.capture_ts = 12.5;
  kf.body = {{"left_shoulder", {-0.2, -0.3, 1.0}}, {"right_shoulder", {0.2, -0.3, 1.2}},
             {"left_hip", {-0.1, 0.2, 1.1}},       {"right_hip", {0.1, 0.2, 1.1}},
             {"left_wrist", {-0.4, 0.1, 0.9}},     {"right_wrist", {0.0, 0.0, 0.0}}};
  kf.body_conf = {{"left_shoulder", 0.9}, {"right_shoulder", 0.8}, {"left_hip", 0.7},
                  {"right_hip", 0.95},    {"left_wrist", 0.6},     {"right_wrist", 0.0}};
  return kf;
}

}  // namespace

TEST(Assembler, MedianDepth3x3MatchesPython) {
  LOAD_GOLDEN_OR_SKIP("assembler.json", g);
  const int h = g.at("height").get<int>(), w = g.at("width").get<int>();
  std::vector<std::uint16_t> img = decode_hex_image(g.at("median_image").get<std::string>());
  ASSERT_EQ(img.size(), static_cast<std::size_t>(w * h));
  const DepthImageView view{img.data(), h, w};
  for (const auto& c : g.at("median")) {
    const int px = c.at("px").get<int>(), py = c.at("py").get<int>();
    EXPECT_EQ(median_depth_3x3(view, px, py), c.at("expected").get<double>()) << px << "," << py;
  }
  EXPECT_THROW(median_depth_3x3(view, -1, 0), std::out_of_range);
  EXPECT_THROW(median_depth_3x3(view, w, 0), std::out_of_range);
}

// RTMPoseBodyBackend.detect (gating, banker's rounding, robust lift / legacy 3x3,
// temporal median, segment gate, bone stabilizer, neck/torso) +
// RealSenseTracker._inject_hand_keypoints, frame by frame (stateful).
TEST(Assembler, Pixel2DLiftAndHandMergeMatchPython) {
  LOAD_GOLDEN_OR_SKIP("assembler.json", g);
  const int h = g.at("height").get<int>(), w = g.at("width").get<int>();
  const auto& K = g.at("intrinsics");
  const PinholeIntrinsics k{K.at("fx").get<double>(), K.at("fy").get<double>(),
                            K.at("cx").get<double>(), K.at("cy").get<double>()};
  std::vector<std::optional<std::vector<std::uint16_t>>> images;
  for (const auto& im : g.at("images")) {
    if (im.is_null()) images.emplace_back(std::nullopt);
    else images.emplace_back(decode_hex_image(im.get<std::string>()));
  }
  const double min_vis = g.at("min_visibility").get<double>();
  const double dmax = g.at("depth_max_m").get<double>();
  ASSERT_EQ(g.at("cases").size(), 3u);
  for (const auto& c : g.at("cases")) {
    const std::string name = c.at("name").get<std::string>();
    // The Python dict, as YAML (JSON is YAML), through the config parser.
    const YAML::Node dl = YAML::Load(c.at("depth_lift").dump());
    SkeletonAssembler asm_(AssemblerConfig::rtmpose(dl, min_vis, dmax));
    asm_.set_deprojector(pinhole_deprojector(k), g.at("depth_scale").get<double>());
    if (name == "legacy_3x3") {
      EXPECT_FALSE(asm_.config().robust_lift);
      EXPECT_FALSE(asm_.config().temporal_median);
    }
    if (name == "rtmpose_custom") {
      EXPECT_EQ(asm_.config().temporal_median_window, 4);
      EXPECT_EQ(asm_.config().gate_min_history, 4);
      EXPECT_EQ(asm_.config().lift_window, 5);
    }
    int i = 0;
    for (const auto& f : c.at("frames")) {
      KeypointFrame kf;
      kf.body_kind = BodyKind::Pixel2D;
      kf.capture_ts = 0.033 * i;
      kf.image_w = w;
      kf.image_h = h;
      for (const auto& [n, uv] : f.at("body").items())
        kf.body[n] = Eigen::Vector3d(uv[0].get<double>(), uv[1].get<double>(), 0.0);
      for (const auto& [n, s] : f.at("score").items()) kf.body_conf[n] = s.get<double>();
      for (const auto& hd : f.at("hands")) {
        HandObservation ho;
        ho.side = hd.at("side").get<std::string>() == "left" ? HandSide::Left : HandSide::Right;
        ho.confidence = hd.at("confidence").get<double>();
        for (const auto& [idx, v] : hd.at("landmarks").items())
          ho.landmarks[std::stoi(idx)] = golden::vec3(v);
        kf.hands.push_back(std::move(ho));
      }
      std::optional<DepthImageView> depth;
      if (!f.at("depth").is_null()) {
        auto& img = *images.at(f.at("depth").get<std::size_t>());
        depth = DepthImageView{img.data(), h, w};
      }
      const SkeletonFrame out = asm_.assemble(kf, depth);
      EXPECT_EQ(out.timestamp, kf.capture_ts);
      expect_frame(out, f.at("expected"), name + " frame " + std::to_string(i));
      if (::testing::Test::HasFatalFailure()) return;
      ++i;
    }
  }
}

TEST(Assembler, World3DHipSynthesizesNeckTorsoAndMergesHands) {
  KeypointFrame kf = kf_3d(BodyKind::World3DHip);
  kf.body["neck"] = {9.0, 9.0, 9.0};  // must not be sent (§4.5): ignored, re-synthesised
  kf.body["torso"] = {9.0, 9.0, 9.0};
  HandObservation lh;
  lh.side = HandSide::Left;
  lh.confidence = 0.77;
  lh.landmarks = {{0, {0.0, 0.0, 0.0}}, {5, {0.01, 0.02, 0.03}}, {8, {1.0, 1.0, 1.0}}};
  HandObservation rh;  // right body wrist is (0,0,0): skipped
  rh.side = HandSide::Right;
  rh.confidence = 0.9;
  rh.landmarks = {{0, {0.0, 0.0, 0.0}}};
  kf.hands = {lh, rh};
  SkeletonAssembler a;
  const SkeletonFrame f = a.assemble(kf, std::nullopt);
  EXPECT_EQ(f.timestamp, 12.5);
  const Eigen::Vector3d neck(0.0, -0.3, 1.1);
  EXPECT_TRUE(f.keypoints.at("neck").isApprox(neck, 1e-15));
  EXPECT_EQ(f.confidence.at("neck"), 0.8);
  const Eigen::Vector3d torso = 0.5 * (neck + Eigen::Vector3d(0.0, 0.2, 1.1));
  EXPECT_TRUE(f.keypoints.at("torso").isApprox(torso, 1e-15));
  EXPECT_EQ(f.confidence.at("torso"), 0.7);
  EXPECT_TRUE(f.keypoints.at("left_hand_wrist").isApprox(Eigen::Vector3d(-0.4, 0.1, 0.9)));
  EXPECT_TRUE(
      f.keypoints.at("left_hand_index_mcp").isApprox(Eigen::Vector3d(-0.39, 0.12, 0.93)));
  EXPECT_EQ(f.confidence.at("left_hand_index_mcp"), 0.77);
  EXPECT_EQ(f.keypoints.count("left_hand_index_tip"), 0u);
  EXPECT_EQ(f.keypoints.count("right_hand_wrist"), 0u);
  EXPECT_EQ(f.keypoints.size(), 10u);  // 6 body + neck + torso + 2 left hand
}

// C++-only divergence: a non-finite body wrist (NaN after IPC sanitising, conf
// 0) never anchors a hand (Python would merge NaN keys with the hand's conf).
TEST(Assembler, HandNotMergedOntoNonFiniteWrist) {
  KeypointFrame kf = kf_3d(BodyKind::Camera3DModel);
  kf.body["left_wrist"] = Eigen::Vector3d::Constant(std::numeric_limits<double>::quiet_NaN());
  kf.body_conf["left_wrist"] = 0.0;
  HandObservation lh;
  lh.side = HandSide::Left;
  lh.confidence = 0.9;
  lh.landmarks = {{0, {0.0, 0.0, 0.0}}, {5, {0.01, 0.0, 0.0}}};
  kf.hands = {lh};
  SkeletonAssembler a;
  const SkeletonFrame f = a.assemble(kf, std::nullopt);
  EXPECT_EQ(f.keypoints.count("left_hand_wrist"), 0u);
  EXPECT_EQ(f.keypoints.count("left_hand_index_mcp"), 0u);
  EXPECT_EQ(f.confidence.at("left_wrist"), 0.0);
}

TEST(Assembler, Camera3DModelKeepsModelNeckAndAddsTorso) {
  KeypointFrame kf = kf_3d(BodyKind::Camera3DModel);
  kf.body["neck"] = {0.05, -0.35, 1.05};  // SMPL joint 12: a model output
  kf.body_conf["neck"] = 1.0;
  kf.body["torso"] = {9.0, 9.0, 9.0};     // never trusted: recomputed
  SkeletonAssembler a;
  const SkeletonFrame f = a.assemble(kf, std::nullopt);
  EXPECT_EQ(f.keypoints.at("neck"), Eigen::Vector3d(0.05, -0.35, 1.05));
  const Eigen::Vector3d torso =
      0.5 * (Eigen::Vector3d(0.05, -0.35, 1.05) + Eigen::Vector3d(0.0, 0.2, 1.1));
  EXPECT_TRUE(f.keypoints.at("torso").isApprox(torso, 1e-15));
  EXPECT_EQ(f.confidence.at("torso"), 0.7);
  // Without a model neck it is synthesised from the shoulders.
  kf.body.erase("neck");
  const SkeletonFrame g = a.assemble(kf, std::nullopt);
  EXPECT_TRUE(g.keypoints.at("neck").isApprox(Eigen::Vector3d(0.0, -0.3, 1.1), 1e-15));
}

TEST(Assembler, Pixel2DRejectsWithoutDepthOrDeprojectorAndChecksSize) {
  KeypointFrame kf;
  kf.body_kind = BodyKind::Pixel2D;
  kf.image_w = 4;
  kf.image_h = 3;
  kf.body = {{"head", {1.2, 1.0, 0.0}},
             {"left_wrist", {std::numeric_limits<double>::quiet_NaN(), 1.0, 0.0}}};
  kf.body_conf = {{"head", 0.9}, {"left_wrist", 0.9}};
  std::vector<std::uint16_t> buf(12, 1000);
  const DepthImageView d{buf.data(), 3, 4};
  SkeletonAssembler a(AssemblerConfig::mediapipe());
  // No deprojector: rejected (Python _deproject None).
  SkeletonFrame f = a.assemble(kf, d);
  EXPECT_EQ(f.confidence.at("head"), 0.0);
  EXPECT_EQ(f.keypoints.at("head"), Eigen::Vector3d::Zero());
  a.set_deprojector(pinhole_deprojector({100.0, 100.0, 2.0, 1.5}), 0.001);
  f = a.assemble(kf, d);
  EXPECT_EQ(f.confidence.at("head"), 0.9);
  // Sub-pixel deprojection: the ray goes through (1.2, 1.0), depth is sampled at
  // the rounded pixel (was (-0.01, ...) from the rounded u = 1).
  EXPECT_TRUE(f.keypoints.at("head").isApprox(Eigen::Vector3d(-0.008, -0.005, 1.0), 1e-15));
  EXPECT_EQ(f.confidence.at("left_wrist"), 0.0);  // NaN pixel: rejected, never cast
  f = a.assemble(kf, std::nullopt);
  EXPECT_EQ(f.confidence.at("head"), 0.0);
  kf.image_w = 5;
  EXPECT_THROW(a.assemble(kf, d), std::invalid_argument);
}

TEST(Assembler, ConfigFromYamlFollowsPythonRules) {
  YAML::Node cfg = YAML::Load(
      "tracker:\n  realsense:\n    body_backend: RTMPose\n    depth_max_m: 3.5\n"
      "    depth_lift:\n      enabled: null\n      temporal_median: null\n"
      "      segment_gate: {enabled: false}\n      bone_history: 12.9\n"
      "  pose:\n    min_visibility: 0.4\n");
  AssemblerConfig c = AssemblerConfig::from_yaml(cfg);
  EXPECT_EQ(c.min_visibility, 0.4);
  EXPECT_EQ(c.depth_max_m, 3.5);
  EXPECT_FALSE(c.robust_lift);      // present-but-null -> falsy (cfg.get -> None)
  EXPECT_TRUE(c.temporal_median);   // `cfg.get(...) or {}` -> defaults
  EXPECT_FALSE(c.segment_gate);
  EXPECT_TRUE(c.bone_stabilize);
  EXPECT_EQ(c.bone_history, 12);    // int() truncates
  // The backend that actually produced the keypoints wins (HELLO body_backend).
  c = AssemblerConfig::from_yaml(cfg, "mediapipe");
  EXPECT_FALSE(c.robust_lift || c.temporal_median || c.segment_gate || c.bone_stabilize);
  // Default config (no body_backend key): MediaPipe, legacy path.
  c = AssemblerConfig::from_yaml(YAML::Load("tracker: {realsense: {}}"));
  EXPECT_FALSE(c.robust_lift);
  EXPECT_EQ(c.min_visibility, 0.5);
}
