#include "itu/skeleton_assembler.hpp"

#include "itu/pyround.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace itu {

namespace {

// tracker/hand_backend.py::HAND_LANDMARK_TO_SUFFIX
const char* hand_suffix(int idx) {
  switch (idx) {
    case 0: return "hand_wrist";
    case 5: return "hand_index_mcp";
    case 9: return "hand_middle_mcp";
    case 17: return "hand_pinky_mcp";
    default: return nullptr;
  }
}

// Python truthiness of cfg.get(key, default) on a YAML map node.
bool py_truthy(const YAML::Node& map, const char* key, bool def) {
  if (!map || !map.IsMap()) return def;
  const YAML::Node v = map[key];
  if (!v) return def;
  if (v.IsNull()) return false;
  if (v.IsScalar()) {
    bool b = false;
    if (YAML::convert<bool>::decode(v, b)) return b;
    double d = 0.0;
    if (YAML::convert<double>::decode(v, d)) return d != 0.0;
    return !v.Scalar().empty();
  }
  return v.size() > 0;  // a sequence / map: non-empty is truthy
}

double get_num(const YAML::Node& map, const char* key, double def) {
  if (!map || !map.IsMap()) return def;
  const YAML::Node v = map[key];
  if (!v) return def;
  return v.as<double>();  // Python float(None) raises too: a null is a config error
}

int get_int(const YAML::Node& map, const char* key, int def) {
  return static_cast<int>(get_num(map, key, def));  // int(x) truncates toward zero
}

// `cfg.get(key, {}) or {}`
YAML::Node sub_map(const YAML::Node& map, const char* key) {
  if (!map || !map.IsMap()) return YAML::Node();
  const YAML::Node v = map[key];
  return (v && v.IsMap()) ? v : YAML::Node();
}

bool has(const KeypointMap& kp, const char* name) { return kp.find(name) != kp.end(); }

double conf_or_zero(const ConfidenceMap& c, const std::string& name) {
  const auto it = c.find(name);
  return it == c.end() ? 0.0 : it->second;
}

}  // namespace

double median_depth_3x3(const DepthImageView& depth, int px, int py) {
  const int h = depth.height, w = depth.width;
  if (px < 0 || px >= w || py < 0 || py >= h)
    throw std::out_of_range("median_depth_3x3: pixel outside the image");
  const int x0 = std::max(0, px - 1), x1 = std::min(w, px + 2);
  const int y0 = std::max(0, py - 1), y1 = std::min(h, py + 2);
  std::vector<std::uint16_t> valid;
  valid.reserve(9);
  for (int y = y0; y < y1; ++y)
    for (int x = x0; x < x1; ++x)
      if (const std::uint16_t v = depth.at(y, x); v > 0) valid.push_back(v);
  if (valid.empty()) return 0.0;
  std::sort(valid.begin(), valid.end());
  const std::size_t n = valid.size();
  if (n % 2 == 1) return static_cast<double>(valid[n / 2]);
  // np.median: mean of the two middle values (float64 accumulator; exact here).
  return (static_cast<double>(valid[n / 2 - 1]) + static_cast<double>(valid[n / 2])) / 2.0;
}

Deprojector pinhole_deprojector(const PinholeIntrinsics& k) {
  return [k](double px, double py, double d) {
    return Eigen::Vector3d((px - k.cx) / k.fx * d, (py - k.cy) / k.fy * d, d);
  };
}

AssemblerConfig AssemblerConfig::rtmpose(const YAML::Node& dl, double min_visibility,
                                         double depth_max_m) {
  AssemblerConfig c;
  c.min_visibility = min_visibility;
  c.depth_max_m = depth_max_m;
  const YAML::Node d = (dl && dl.IsMap()) ? dl : YAML::Node();
  const YAML::Node tm = sub_map(d, "temporal_median");
  c.temporal_median = py_truthy(tm, "enabled", true);
  c.temporal_median_window = get_int(tm, "window", 3);
  const YAML::Node sg = sub_map(d, "segment_gate");
  c.segment_gate = py_truthy(sg, "enabled", true);
  c.gate_history = get_int(sg, "history", 60);
  c.gate_ratio_tol = get_num(sg, "ratio_tol", 0.35);
  c.gate_confirm_frames = get_int(sg, "confirm_frames", 3);
  c.gate_min_history = get_int(sg, "min_history", 8);
  c.bone_stabilize = py_truthy(d, "bone_stabilize", true);
  c.bone_history = get_int(d, "bone_history", 60);
  c.bone_ratio_min = get_num(d, "bone_ratio_min", 0.5);
  c.bone_ratio_max = get_num(d, "bone_ratio_max", 2.0);
  c.robust_lift = py_truthy(d, "enabled", true);
  c.lift_window = get_int(d, "window", 7);
  c.foreground_percentile = get_num(d, "foreground_percentile", 40.0);
  c.max_jump_m = get_num(d, "max_jump_m", 0.25);
  c.max_stale_frames = get_int(d, "max_stale_frames", 5);
  return c;
}

AssemblerConfig AssemblerConfig::mediapipe(double min_visibility, double depth_max_m) {
  AssemblerConfig c;
  c.min_visibility = min_visibility;
  c.depth_max_m = depth_max_m;
  c.robust_lift = c.temporal_median = c.segment_gate = c.bone_stabilize = false;
  return c;
}

AssemblerConfig AssemblerConfig::from_yaml(const YAML::Node& cfg, const std::string& body_backend) {
  const YAML::Node tracker = cfg ? cfg["tracker"] : YAML::Node();
  const YAML::Node rs = sub_map(tracker, "realsense");
  const YAML::Node pose = sub_map(tracker, "pose");
  const double min_vis = get_num(pose, "min_visibility", 0.5);
  const double dmax = get_num(rs, "depth_max_m", 4.0);
  std::string backend = body_backend;
  if (backend.empty()) {
    const YAML::Node b = rs ? rs["body_backend"] : YAML::Node();
    backend = (b && b.IsScalar() && !b.Scalar().empty()) ? b.Scalar() : "mediapipe";
    std::transform(backend.begin(), backend.end(), backend.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
  }
  if (backend == "rtmpose") return rtmpose(rs ? rs["depth_lift"] : YAML::Node(), min_vis, dmax);
  return mediapipe(min_vis, dmax);
}

SkeletonAssembler::SkeletonAssembler(AssemblerConfig cfg) : cfg_(std::move(cfg)) { reset(); }
SkeletonAssembler::~SkeletonAssembler() = default;
SkeletonAssembler::SkeletonAssembler(SkeletonAssembler&&) noexcept = default;
SkeletonAssembler& SkeletonAssembler::operator=(SkeletonAssembler&&) noexcept = default;

void SkeletonAssembler::set_deprojector(Deprojector deproject, double depth_scale) {
  deproject_ = std::move(deproject);
  depth_scale_ = depth_scale;
  lifter_.reset();
  if (cfg_.robust_lift)
    lifter_ = std::make_unique<RobustDepthLifter>(depth_scale_, cfg_.depth_max_m, cfg_.lift_window,
                                                  cfg_.foreground_percentile, cfg_.max_jump_m,
                                                  cfg_.max_stale_frames);
}

void SkeletonAssembler::reset() {
  tmedian_.reset();
  gate_.reset();
  stabilizer_.reset();
  if (cfg_.temporal_median)
    tmedian_ = std::make_unique<TemporalMedianFilter>(cfg_.temporal_median_window);
  if (cfg_.segment_gate)
    gate_ = std::make_unique<SegmentConsistencyGate>(arm_segments(), cfg_.gate_history,
                                                     cfg_.gate_ratio_tol, cfg_.gate_confirm_frames,
                                                     cfg_.gate_min_history);
  if (cfg_.bone_stabilize)
    stabilizer_ = std::make_unique<BoneLengthStabilizer>(arm_segments(), cfg_.bone_history,
                                                         cfg_.bone_ratio_min, cfg_.bone_ratio_max);
  if (deproject_) set_deprojector(deproject_, depth_scale_);  // fresh lifter
}

void SkeletonAssembler::lift_pixel2d(const KeypointFrame& kf,
                                     const std::optional<DepthImageView>& depth, KeypointMap& kp,
                                     ConfidenceMap& conf) {
  const int w = kf.image_w, h = kf.image_h;
  if (depth && (depth->width != w || depth->height != h))
    throw std::invalid_argument("SkeletonAssembler: depth size != sent frame size");
  if (lifter_) lifter_->begin_frame();
  for (const auto& [name, uv] : kf.body) {
    if (name == "neck" || name == "torso") continue;  // synthetic, re-added below (§4.5)
    const double score = conf_or_zero(kf.body_conf, name);
    auto reject = [&, n = &name] {
      kp[*n] = Eigen::Vector3d::Zero();
      conf[*n] = 0.0;
    };
    if (score < cfg_.min_visibility || !depth || !deproject_) {
      reject();
      continue;
    }
    const double rx = detail::py_round(uv.x()), ry = detail::py_round(uv.y());
    // !(in range) also rejects NaN (Python would raise on int(round(nan))).
    if (!(rx >= 0.0 && rx < w && ry >= 0.0 && ry < h)) {
      reject();
      continue;
    }
    const int px = static_cast<int>(rx), py = static_cast<int>(ry);
    std::optional<double> depth_m;
    if (lifter_) {
      depth_m = lifter_->lift(name, *depth, px, py);
    } else {
      const double d = median_depth_3x3(*depth, px, py) * depth_scale_;
      if (0.0 < d && d <= cfg_.depth_max_m) depth_m = d;
    }
    if (!depth_m) {
      reject();
      continue;
    }
    // Depth sampled at the rounded pixel, ray through the sub-pixel keypoint
    // (as RTMPoseBodyBackend.lift).
    kp[name] = deproject_(uv.x(), uv.y(), *depth_m);
    conf[name] = score;
  }
  if (tmedian_) kp = (*tmedian_)(kp);
  if (gate_) kp = (*gate_)(kp);
  if (stabilizer_) kp = (*stabilizer_)(kp);
}

SkeletonFrame SkeletonAssembler::assemble(const KeypointFrame& kf,
                                          const std::optional<DepthImageView>& depth) {
  SkeletonFrame out;
  out.timestamp = kf.capture_ts;
  KeypointMap& kp = out.keypoints;
  ConfidenceMap& conf = out.confidence;
  const bool model_neck = kf.body_kind == BodyKind::Camera3DModel;
  if (kf.body_kind == BodyKind::Pixel2D) {
    lift_pixel2d(kf, depth, kp, conf);
  } else {
    for (const auto& [name, p] : kf.body) {
      if (name == "torso" || (name == "neck" && !model_neck)) continue;
      kp[name] = p;
      conf[name] = conf_or_zero(kf.body_conf, name);
    }
  }

  // Synthetic landmarks (body_backend.py / rtmpose_body_backend.py lift; HMR2
  // keeps its model neck and only adds the torso).
  if (!(model_neck && has(kp, "neck")) && has(kp, "left_shoulder") && has(kp, "right_shoulder")) {
    kp["neck"] = 0.5 * (kp["left_shoulder"] + kp["right_shoulder"]);
    conf["neck"] = std::min(conf_or_zero(conf, "left_shoulder"), conf_or_zero(conf, "right_shoulder"));
  }
  if (has(kp, "left_hip") && has(kp, "right_hip") && has(kp, "neck")) {
    const Eigen::Vector3d mid_hip = 0.5 * (kp["left_hip"] + kp["right_hip"]);
    kp["torso"] = 0.5 * (kp["neck"] + mid_hip);
    conf["torso"] = std::min({conf_or_zero(conf, "neck"), conf_or_zero(conf, "left_hip"),
                              conf_or_zero(conf, "right_hip")});
  }

  // Hand merge onto the body wrist (realsense_tracker.py::_inject_hand_keypoints).
  for (const HandObservation& hand : kf.hands) {
    const std::string side = to_string(hand.side);
    const auto wit = kp.find(side + "_wrist");
    if (wit == kp.end()) continue;
    const Eigen::Vector3d wrist = wit->second;  // copy: the map grows below
    // Body wrist rejected ((0,0,0), Python's rule) or non-finite (sanitised NaN at
    // the IPC boundary): never anchor on it. The non-finite case is a C++-only
    // divergence — Python would merge NaN keypoints carrying the hand's confidence,
    // which inflates mean_confidence.
    if (!wrist.allFinite() || wrist.norm() < 1e-6) continue;
    for (const auto& [idx, rel] : hand.landmarks) {
      const char* suffix = hand_suffix(idx);
      if (suffix == nullptr) continue;
      const std::string key = side + "_" + suffix;
      kp[key] = wrist + rel;
      conf[key] = hand.confidence;
    }
  }
  return out;
}

}  // namespace itu
