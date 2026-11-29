// FrameSource — where the control loop gets observations and operator events
// (APP_LOOP_AND_IPC.md §5.2). P4 carries camera-frame SkeletonFrames only.
#pragma once

#include "itu/types.hpp"

#include <Eigen/Core>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace itu {

enum class SourceState { Connecting, Loading, Ready, Lost, Stopped };

struct FrameItem {
  std::uint64_t frame_id = 0;
  SkeletonFrame frame;                        // P4: already camera-frame 3D (replay v0/v1)
  std::optional<Eigen::Vector3d> gravity_up;  // IMU estimate if recorded
  bool no_body = false;                       // P5: RESULT status no_body/error -> unusable
};

// LatestSlot hook: operator_reacquired is sticky — a replaced, untaken item's
// flag is carried into its replacement (re-review #4 F2).
inline void slot_merge(FrameItem& newer, const FrameItem& older) {
  newer.frame.operator_reacquired = newer.frame.operator_reacquired || older.frame.operator_reacquired;
}

// key: "deadman" | "estop" | "reset". t: seconds on the item time base (replay:
// rebased by the first frame's timestamp).
struct OperatorEvent {
  std::string key;
  bool pressed = false;
  double t = 0.0;
};

class FrameSource {
 public:
  virtual ~FrameSource() = default;
  virtual void start() = 0;  // may spawn threads (IPC, device, realtime replay)
  virtual void stop() = 0;   // idempotent; unblocks next_frame()
  // Latest frame (drop-oldest slot). Blocks up to timeout_s; nullopt on timeout
  // or after stop().
  virtual std::optional<FrameItem> next_frame(double timeout_s) = 0;
  // Operator events: separate LOSSLESS FIFO (never dropped, order kept).
  // Non-blocking drain.
  virtual std::vector<OperatorEvent> drain_events() = 0;
  virtual SourceState state() const = 0;
  virtual std::uint64_t session_id() const { return 0; }  // changes per sidecar session
  virtual bool lockstep() const { return false; }  // true: deterministic replay mode
  // Session-based sources (IPC, §4.8): called from a source thread, at once,
  // when a session is lost (crash, hang, protocol error, fatal ERROR).
  // AppRunner wires it to trigger_estop("sidecar session lost: <reason>"). Set
  // before start(); must outlive the source's threads.
  virtual void set_session_loss_handler(std::function<void(const std::string&)>) {}
  // Operator reset while state() == Lost: start a new session (§4.9). Must not
  // block (the control thread calls it); no-op for sources without sessions.
  virtual void request_respawn() {}
};

}  // namespace itu
