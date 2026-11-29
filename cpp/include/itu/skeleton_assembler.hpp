// SkeletonAssembler — KeypointFrame (+ aligned depth) -> camera-frame
// SkeletonFrame (APP_LOOP_AND_IPC.md D2, §5.2, §5.3; P5.5). The C++ port of
// what Python does after the backend's 2D/3D inference:
//
//   Pixel2D     RTMPoseBodyBackend.lift (tracker/rtmpose_body_backend.py) when
//               the config enables the robust depth lift — per keypoint: score <
//               min_visibility, no depth / deprojector, or round(u,v) (Python
//               banker's rounding) outside the image -> [0,0,0] / conf 0; else
//               depth = RobustDepthLifter (or, lift disabled, the legacy
//               median_depth_3x3 * depth_scale within (0, depth_max_m]) ->
//               deproject(u, v, depth) — the sub-pixel keypoint, depth sampled
//               at the rounded pixel — / conf = score; then
//               TemporalMedianFilter -> SegmentConsistencyGate ->
//               BoneLengthStabilizer (each when enabled). With everything
//               disabled this is MediaPipeBodyBackend's non-world path
//               (tracker/body_backend.py: 3x3 median, no temporal filters)
//               except that body_backend.py still deprojects the rounded pixel.
//   World3DHip  MediaPipe world landmarks: copied (the sidecar's lift already
//               applied the visibility gating).
//   Camera3DModel  HMR2: copied; its neck is a model joint and is kept.
//   then        synthetic neck = mid-shoulders, conf = min (not for
//               Camera3DModel); torso = mid(neck, mid-hip), conf = min(neck,
//               hips) (HMR2 sets 1.0 = min of its all-1.0 confidences); any
//               neck/torso the sidecar sent anyway is ignored (§4.5);
//               hand merge (tracker/realsense_tracker.py::_inject_hand_keypoints):
//               per hand in order, skipped when `{side}_wrist` is absent,
//               ||wrist|| < 1e-6, or (C++-only) the wrist is non-finite; `{side}_{suffix}` = wrist + rel, conf = hand
//               confidence, for landmarks 0/5/9/17 only.
//
// Stateful (RobustDepthLifter + the temporal filters): one instance per sidecar
// session, frames in order — a respawned sidecar is a fresh Python backend, so
// call reset() (or rebuild) on a new session. Not thread-safe.
// Pinned to the Python code by test_assembler (golden assembler.json, 1e-9).
#pragma once

#include "itu/depth_lift.hpp"
#include "itu/keypoint_frame.hpp"
#include "itu/types.hpp"

#include <yaml-cpp/yaml.h>

#include <Eigen/Core>

#include <functional>
#include <memory>
#include <optional>
#include <string>

namespace itu {

// tracker/body_backend.py::_median_depth_3x3 (same as
// tracker/realsense_tracker.py::median_depth_3x3): median of the non-zero raw
// depth values in the 3x3 window around (px, py), clipped to the image; 0.0 when
// none. Raw units (the caller applies depth_scale). Even counts average the two
// middle values (np.median). (px, py) must lie inside the image (every Python
// caller bound-checks first); throws std::out_of_range otherwise.
double median_depth_3x3(const DepthImageView& depth, int px, int py);

// (px, py) pixel + depth (m) -> camera-frame point (m). Python's DepthDeprojector
// (RealSenseTracker injects rs2_deproject_pixel_to_point); the device layer
// injects the real one.
using Deprojector = std::function<Eigen::Vector3d(double px, double py, double depth_m)>;

struct PinholeIntrinsics {
  double fx = 0.0, fy = 0.0, cx = 0.0, cy = 0.0;
};

// Undistorted pinhole, the rs2_deproject_pixel_to_point formula for
// RS2_DISTORTION_NONE in double precision: ((px-cx)/fx*d, (py-cy)/fy*d, d).
// KNOWN DIVERGENCE: lens distortion is ignored, so for a stream whose
// intrinsics carry a distortion model this differs from Python's
// rs2_deproject_pixel_to_point; the device layer must inject the real
// deprojector (this one is for tests / undistorted streams).
Deprojector pinhole_deprojector(const PinholeIntrinsics& k);

struct AssemblerConfig {
  double min_visibility = 0.5;  // tracker.pose.min_visibility
  double depth_max_m = 4.0;     // tracker.realsense.depth_max_m
  // tracker.realsense.depth_lift (RTMPose; defaults = RTMPoseBodyBackend's).
  bool robust_lift = true;      // depth_lift.enabled
  int lift_window = 7;
  double foreground_percentile = 40.0;
  double max_jump_m = 0.25;
  int max_stale_frames = 5;
  bool temporal_median = true;  // depth_lift.temporal_median.enabled
  int temporal_median_window = 3;
  bool segment_gate = true;     // depth_lift.segment_gate.enabled
  int gate_history = 60;
  double gate_ratio_tol = 0.35;
  int gate_confirm_frames = 3;
  int gate_min_history = 8;
  bool bone_stabilize = true;   // depth_lift.bone_stabilize
  int bone_history = 60;
  double bone_ratio_min = 0.5;
  double bone_ratio_max = 2.0;

  // RTMPoseBodyBackend(min_visibility, depth_max_m, depth_lift=<node>): Python
  // dict semantics — absent/null node = {}; a present key with value null is
  // falsy (`cfg.get("enabled", True)` -> None); ints truncate (int(x)).
  static AssemblerConfig rtmpose(const YAML::Node& depth_lift, double min_visibility = 0.5,
                                 double depth_max_m = 4.0);
  // MediaPipeBodyBackend's non-world path: legacy 3x3 median, no temporal filters.
  static AssemblerConfig mediapipe(double min_visibility = 0.5, double depth_max_m = 4.0);
  // From the app config: min_visibility (tracker.pose), depth_max_m and
  // depth_lift (tracker.realsense). body_backend = the backend that produced
  // the pixel2d keypoints ("rtmpose" -> rtmpose(), anything else -> mediapipe());
  // empty = tracker.realsense.body_backend (default "mediapipe", as app/main.py).
  static AssemblerConfig from_yaml(const YAML::Node& cfg, const std::string& body_backend = "");
};

class SkeletonAssembler {
 public:
  explicit SkeletonAssembler(AssemblerConfig cfg = {});
  ~SkeletonAssembler();
  SkeletonAssembler(SkeletonAssembler&&) noexcept;
  SkeletonAssembler& operator=(SkeletonAssembler&&) noexcept;

  // RTMPoseBodyBackend.set_deprojector: also (re)creates the RobustDepthLifter
  // when the robust lift is enabled. Without a deprojector every Pixel2D
  // keypoint is rejected (as Python with _deproject None).
  void set_deprojector(Deprojector deproject, double depth_scale);
  // Fresh temporal state (lifter, temporal median, gate, stabilizer); keeps the
  // config and deprojector.
  void reset();

  // depth: the depth image aligned to the sent frame (Pixel2D only; ignored
  // otherwise). Pixel2D with depth requires depth dims == (image_w, image_h)
  // (std::invalid_argument otherwise). nullopt depth -> every Pixel2D keypoint
  // [0,0,0] / conf 0 (Python detect(depth_image=None)); the temporal filters
  // still run on them, in order.
  SkeletonFrame assemble(const KeypointFrame& kf, const std::optional<DepthImageView>& depth);

  const AssemblerConfig& config() const { return cfg_; }
  bool has_deprojector() const { return static_cast<bool>(deproject_); }

 private:
  void lift_pixel2d(const KeypointFrame& kf, const std::optional<DepthImageView>& depth,
                    KeypointMap& kp, ConfidenceMap& conf);

  AssemblerConfig cfg_;
  Deprojector deproject_;
  double depth_scale_ = 0.001;
  std::unique_ptr<RobustDepthLifter> lifter_;
  std::unique_ptr<TemporalMedianFilter> tmedian_;
  std::unique_ptr<SegmentConsistencyGate> gate_;
  std::unique_ptr<BoneLengthStabilizer> stabilizer_;
};

}  // namespace itu
