// KeypointFrame — the backend-native observation a sidecar RESULT carries
// (APP_LOOP_AND_IPC.md D1, §4.5, §5.2), after validation at the IPC trust
// boundary. SkeletonAssembler (skeleton_assembler.hpp) turns it into the
// camera-frame SkeletonFrame the control pipeline consumes.
#pragma once

#include "itu/types.hpp"

#include <Eigen/Core>

#include <array>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace itu {

// Wire values 1..3 match the RESULT "kind" strings below.
enum class BodyKind : std::uint8_t {
  Pixel2D = 1,       // RTMPose / MediaPipe without world landmarks: subpixel pixels + raw score
  World3DHip = 2,    // MediaPipe pose_world_landmarks: hip-centred metres, already gated
  Camera3DModel = 3  // HMR2: camera-frame metres; neck is a model joint (SMPL 12)
};

inline const char* to_string(BodyKind k) {
  switch (k) {
    case BodyKind::Pixel2D: return "pixel2d";
    case BodyKind::World3DHip: return "world3d_hip";
    case BodyKind::Camera3DModel: return "camera3d_model";
  }
  return "?";
}

inline std::optional<BodyKind> body_kind_from_string(const std::string& s) {
  if (s == "pixel2d") return BodyKind::Pixel2D;
  if (s == "world3d_hip") return BodyKind::World3DHip;
  if (s == "camera3d_model") return BodyKind::Camera3DModel;
  return std::nullopt;
}

enum class HandSide : std::uint8_t { Left = 0, Right = 1 };

inline const char* to_string(HandSide s) { return s == HandSide::Left ? "left" : "right"; }

// One detected hand (tracker/hand_backend.py::HandDetection): landmarks keyed by
// MediaPipe hand index (0 wrist, 5 index MCP, 9 middle MCP, 17 pinky MCP; others
// are ignored by the assembler), as wrist-relative metric vectors in
// image-aligned axes (+x right, +y down, +z away from the camera).
struct HandObservation {
  HandSide side = HandSide::Left;
  std::map<int, Eigen::Vector3d> landmarks;
  double confidence = 0.0;
};

struct KeypointFrame {
  std::uint64_t frame_id = 0;
  double capture_ts = 0.0;  // our capture time of frame_id (-> SkeletonFrame::timestamp)
  BodyKind body_kind = BodyKind::Camera3DModel;
  // Canonical names (no synthetic neck/torso, §4.5; the assembler ignores them
  // except a Camera3DModel neck). Pixel2D: (u, v, 0) subpixel pixels of the
  // frame that was sent; the other kinds: metres.
  KeypointMap body;
  ConfidenceMap body_conf;  // Pixel2D: raw model score (gated by the assembler)
  int image_w = 0, image_h = 0;  // Pixel2D: size of the frame that was sent
  // Image-normalised [0, 1] wrist positions (index = HandSide), informational
  // (the sidecar already used them to crop the hands).
  std::array<std::optional<Eigen::Vector2d>, 2> wrist_image_xy;
  std::vector<HandObservation> hands;  // in RESULT order
  // RESULT body.operator_reacquired (minor 1; absent -> false).
  bool operator_reacquired = false;
};

}  // namespace itu
