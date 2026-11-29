// IpcFrameSource — FrameSource backed by the Python sidecar over IPC v1
// (APP_LOOP_AND_IPC.md §4.2, §4.6-§4.9; P5.2). The C++ app is the server:
//
//   listen(127.0.0.1:0) -> spawn `<sidecar_cmd> --host 127.0.0.1 --port N` with a
//   fresh 128-bit token in env ITU_SIDECAR_TOKEN (Windows: CreateProcess into a
//   Job object with KILL_ON_JOB_CLOSE, so the sidecar — and the real interpreter
//   behind a venv python.exe launcher — dies with us) -> accept loop: every
//   connection must send a valid HELLO (token compared in constant time, major
//   == 1); a bad one gets HELLO_ACK{accepted:false} and is closed, and accepting
//   continues until a valid one arrives or the READY deadline expires -> HELLO_ACK
//   -> Loading (heartbeats informational only) -> READY -> Ready: FRAME/RESULT
//   with credits, HEARTBEAT both ways, 1 s heartbeat watchdog.
//
// States (state(); session_id() changes on every new session, starting at 1):
//   Connecting  spawned, waiting for a valid HELLO
//   Loading     HELLO_ACK sent, waiting for READY
//   Ready       READY received; frames flow
//   Lost        session over: crash (EOF / process exit), hang (no HEARTBEAT for
//               heartbeat_timeout_s after READY -> killed), protocol error, fatal
//               ERROR, unsolicited BYE, send failure, or no READY before the
//               deadline. Stays Lost until request_respawn() (operator reset).
//   Stopped     stop() was called, or the HELLO of OUR spawned sidecar (its pid
//               is the spawned process or inside its job) was rejected (bad
//               token / major: a config bug, no respawn). A stray client's bad
//               HELLO is only counted; without a valid HELLO the session then
//               ends Lost at the READY deadline as usual.
//
// Session loss (every Lost except "no READY before the deadline" with nothing
// commanded) calls the session-loss handler (AppRunner: trigger_estop("sidecar
// session lost: <reason>")) from the supervisor thread, at once, before the
// process is killed; state() becomes Lost at the same moment (the process
// cleanup — kill the job, bounded waits — runs afterwards on the supervisor
// thread, so a Lost source may still have a dying sidecar for a moment). A
// request_respawn() during that cleanup is queued and the new session is
// spawned only after the old process is gone. There is no automatic respawn
// (§4.9).
//
// Pending (not yet authenticated) connections: at most 8; when full, the oldest
// one that has sent nothing yet is evicted (else the oldest). Listen backlog 64.
//
// Credits (§4.7): a FRAME is sent only while in_flight < max_in_flight. Any
// RESULT (dropped included) releases every in-flight frame_id <= its frame_id;
// session end clears them. Results are delivered (LatestSlot, drop-oldest) only
// when frame_id > the last delivered one and the age (now - our own capture time
// of that frame_id) <= max_result_age_s; older ones are counted (stale) and
// discarded. A RESULT for a frame_id never sent in this session is a protocol
// error.
//
// RESULT -> FrameItem (P5.5): ok -> KeypointFrame (result_to_keypoint_frame,
//   sanitised at this trust boundary, see below; timestamp = our capture time)
//   -> SkeletonAssembler (one per session, built at HELLO from
//   AssemblerConfig::from_yaml(assembler_cfg, HELLO body_backend), so a
//   respawned sidecar starts with fresh lift/filter state like a fresh Python
//   backend) -> SkeletonFrame: synthetic neck/torso, hands merged onto the body
//   wrist; pixel2d additionally depth-lifted.
//   pixel2d needs the depth image of that frame_id (submit_frame(..., depth))
//   and a deprojector (IpcSourceConfig::deproject). There is no device layer
//   yet (P6): without either the frame is no_body (stats no_depth, logged <= 1/s).
//   Sanitising (each kind logged <= 1/s): a 3D keypoint with a non-finite
//   coordinate, or a finite one with |x|,|y|,|z| > max_keypoint_abs_m
//   (coordinates -> NaN), gets confidence 0; a pixel2d keypoint with a
//   non-finite u/v gets confidence 0; a non-finite confidence -> 0; a finite one
//   is clamped to [0, 1] (so one absurd value cannot mask zeroed keypoints in
//   mean_confidence; NOTE: RTMPose scores can exceed 1, Python keeps them — a
//   deliberate divergence of the bridge, not of the assembler); a hand with a
//   non-finite landmark, a landmark with |component| > max_hand_rel_m
//   (wrist-relative), a non-finite confidence or an unknown side is dropped (its confidence clamped to [0, 1] otherwise).
//   no_body, error -> no_body (error logged <= 1/s). dropped -> credit only.
//
// Threads: supervisor (spawn, accept, rx, heartbeat tx, watchdog, process
// supervision; one session at a time), tx (FRAME sends, waits for frame +
// credit), optional synthetic capture (capture_fps > 0: gray w x h RGB8 frames,
// there is no camera yet). stop(): BYE -> wait for the sidecar's BYE (<=
// drain_s) -> close -> wait for the process (<= exit_wait_s) -> terminate the
// Job -> join every thread. The destructor calls stop().
#pragma once

#include "itu/event_fifo.hpp"
#include "itu/frame_source.hpp"
#include "itu/latest_slot.hpp"
#include "itu/skeleton_assembler.hpp"

#include <nlohmann/json.hpp>
#include <yaml-cpp/yaml.h>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace itu {

struct IpcSourceConfig {
  // Command line the sidecar is started with; " --host 127.0.0.1 --port N" is
  // appended. Windows: CreateProcess command-line syntax (quote paths with
  // spaces). POSIX: run through /bin/sh -c.
  std::string sidecar_cmd;
  std::string working_dir;  // empty: inherit ours
  double ready_timeout_s = 60.0;     // spawn -> READY (§4.6)
  double heartbeat_timeout_s = 1.0;  // after READY only
  int heartbeat_ms = 200;            // both directions
  int max_in_flight = 2;
  double max_result_age_s = 0.100;   // config ipc.max_result_age_s (provisional)
  double hello_timeout_s = 5.0;      // per pending connection, capped by the READY deadline
  double drain_s = 0.5;              // after our BYE, wait this long for the sidecar's BYE
  // Refuse (HELLO_ACK accepted:false, config error, no respawn) a sidecar whose
  // protocol minor is < 1: it cannot report operator re-acquisition. Set for
  // non-sim publishers (re-review #4 F3; itu_replay / AppRunner).
  bool require_operator_reacquired = false;
  double exit_wait_s = 2.0;          // then wait for the process to exit, then terminate
  double send_timeout_s = 0.5;       // a blocked send (peer not reading) -> session loss
  int image_w = 640, image_h = 480;  // HELLO_ACK image + synthetic capture size
  double capture_fps = 0.0;          // > 0: built-in synthetic capture thread
  // A finite keypoint coordinate beyond this (camera frame, metres) is treated
  // as non-finite (confidence 0). Config ipc.max_keypoint_abs_m.
  double max_keypoint_abs_m = 10.0;
  // A wrist-relative hand landmark longer than this (any |component|, metres) ->
  // that hand is dropped. Config ipc.max_hand_rel_m.
  double max_hand_rel_m = 0.3;
  // SkeletonAssembler config source: the full app config (tracker.pose /
  // tracker.realsense, AssemblerConfig::from_yaml); null = built-in defaults.
  YAML::Node assembler_cfg;
  // pixel2d depth lift: pixel + depth -> camera-frame point, and the raw depth
  // unit. Set by the device layer (P6: the RealSense intrinsics); empty = no
  // pixel2d support (frames become no_body).
  Deprojector deproject;
  double depth_scale = 0.001;
};

// Depth image aligned to a submitted color frame (row-major, raw units).
struct DepthImage {
  int width = 0, height = 0;
  std::vector<std::uint16_t> data;
  DepthImageView view() const { return DepthImageView{data.data(), height, width}; }
};

// What camera3d_body_to_frame changed (counts per keypoint).
struct BodySanitizeStats {
  std::uint64_t nonfinite = 0;     // non-finite coordinate or confidence -> conf 0
  std::uint64_t out_of_range = 0;  // finite coordinate beyond max_abs_m -> NaN, conf 0
  std::uint64_t conf_clamped = 0;  // finite confidence outside [0, 1] -> clamped
  std::uint64_t dropped_hands = 0; // result_to_keypoint_frame: hands dropped
  std::string first_nonfinite, first_out_of_range, first_conf_clamped;  // names, for logs
};

// RESULT body (kind camera3d_model, already schema-checked) -> out.keypoints /
// out.confidence, sanitised as described in the file comment. Throws what
// nlohmann::json throws for a malformed body (the caller treats that as a
// protocol error).
BodySanitizeStats camera3d_body_to_frame(const nlohmann::json& body, double max_abs_m,
                                         SkeletonFrame& out);

// RESULT with status "ok" (schema-checked) -> out.body_kind / body / body_conf /
// wrist_image_xy / hands, sanitised as described in the file comment (3D
// kinds via camera3d_body_to_frame). frame_id / capture_ts / image size are the
// caller's. Throws std::invalid_argument for an unknown body kind and what
// nlohmann::json throws for a malformed payload (callers: protocol error).
BodySanitizeStats result_to_keypoint_frame(const nlohmann::json& result, double max_abs_m,
                                           KeypointFrame& out, double max_hand_rel_m = 0.3);

// Defaults above, overridden by config keys ipc.{ready_timeout_s,
// heartbeat_timeout_s, heartbeat_ms, max_in_flight, max_result_age_s,
// max_keypoint_abs_m, max_hand_rel_m} and
// camera.{color_resolution, fps} (capture_fps = camera.fps). Throws
// std::invalid_argument on non-positive / non-finite values.
IpcSourceConfig ipc_source_config_from_yaml(const YAML::Node& cfg);

struct IpcStats {
  std::uint64_t sessions = 0;
  std::uint64_t frames_submitted = 0;
  std::uint64_t drop_tx = 0;          // a newer frame replaced an unsent one
  std::uint64_t frames_sent = 0;
  std::uint64_t results = 0;          // every RESULT (dropped included)
  std::uint64_t results_ok = 0, results_no_body = 0, results_error = 0, results_dropped = 0;
  std::uint64_t delivered = 0;        // FrameItems put into the slot
  std::uint64_t stale = 0;            // ipc.stale: older than max_result_age_s
  std::uint64_t late = 0;             // frame_id <= last delivered (no reordering)
  std::uint64_t nonfinite_keypoints = 0;
  std::uint64_t out_of_range_keypoints = 0;  // |coord| > max_keypoint_abs_m
  std::uint64_t clamped_confidences = 0;     // confidence outside [0, 1]
  std::uint64_t unsupported_kind = 0;  // assembler refused the frame (e.g. size mismatch)
  std::uint64_t no_depth = 0;         // pixel2d without depth / deprojector -> no_body
  std::uint64_t dropped_hands = 0;    // hands dropped by the sanitiser
  std::uint64_t rejected_hellos = 0;  // bad token / major / malformed HELLO
  std::uint64_t heartbeats_rx = 0;
  std::size_t in_flight = 0;
  std::size_t max_in_flight_seen = 0;
  std::string last_loss_reason;
};

class IpcFrameSource : public FrameSource {
 public:
  explicit IpcFrameSource(IpcSourceConfig cfg, std::function<void()> on_event_overflow = {});
  ~IpcFrameSource() override;
  IpcFrameSource(const IpcFrameSource&) = delete;
  IpcFrameSource& operator=(const IpcFrameSource&) = delete;

  // Starts the threads and the first session (spawn failures etc. end that
  // session as Lost with a logged reason). Throws std::invalid_argument for an
  // empty sidecar_cmd, std::runtime_error when Winsock cannot start.
  void start() override;
  void stop() override;   // idempotent
  std::optional<FrameItem> next_frame(double timeout_s) override;
  std::vector<OperatorEvent> drain_events() override;
  SourceState state() const override { return state_.load(); }
  std::uint64_t session_id() const override { return session_id_.load(); }
  void set_session_loss_handler(std::function<void(const std::string&)> handler) override;
  void request_respawn() override;

  // Capture side (camera thread; synthetic capture uses it too): queue the newest
  // RGB8 frame (drop-oldest). The frame_id is assigned here (increasing across
  // sessions). false after stop().
  // depth: the depth image aligned to this frame (device layer, P6), needed for
  // pixel2d results; kept for the 8 most recent sent frames.
  bool submit_frame(int w, int h, std::vector<std::uint8_t> rgb, std::size_t stride = 0,
                    std::shared_ptr<const DepthImage> depth = nullptr);
  // Operator events (hotkey thread; tests). Lossless; overflow -> on_event_overflow.
  bool push_event(OperatorEvent e) { return events_.push(std::move(e)); }

  IpcStats stats() const;
  // Blocks until state() == s or timeout_s; true when reached.
  bool wait_state(SourceState s, double timeout_s) const;
  // Last spawned process id and the pid the sidecar reported in HELLO (the
  // real interpreter behind a launcher). 0 = none yet. Kept after the session.
  std::uint32_t sidecar_pid() const { return spawn_pid_.load(); }
  std::uint32_t hello_pid() const { return hello_pid_.load(); }
  int port() const { return port_.load(); }  // current listen port; 0 when not listening
  const IpcSourceConfig& config() const { return cfg_; }

 private:
  struct OutFrame {
    std::uint64_t frame_id = 0;
    double capture_t = 0.0;
    int w = 0, h = 0;
    std::size_t stride = 0;
    std::vector<std::uint8_t> pixels;
    std::shared_ptr<const DepthImage> depth;
  };
  struct SentFrame {
    std::uint64_t frame_id = 0;
    double capture_t = 0.0;
    int w = 0, h = 0;
    std::shared_ptr<const DepthImage> depth;  // released after kDepthKeep newer sends
  };
  struct Session;  // sockets + process of one session (ipc_frame_source.cpp)

  void supervisor_main();
  void run_session();
  void tx_main();
  void capture_main();
  void set_state(SourceState s);
  void lose(const std::string& reason, bool estop);  // supervisor thread only
  bool is_stopping() const;

  IpcSourceConfig cfg_;
  std::atomic<SourceState> state_{SourceState::Connecting};
  std::atomic<std::uint64_t> session_id_{0};
  std::atomic<std::uint32_t> spawn_pid_{0}, hello_pid_{0};
  std::atomic<int> port_{0};

  LatestSlot<FrameItem> slot_;
  EventFifo<OperatorEvent> events_;

  // Guards everything below (tx/rx shared session state) and the cvs.
  mutable std::mutex mtx_;
  mutable std::condition_variable state_cv_;  // state changes, respawn, stop
  std::condition_variable tx_cv_;             // frame queued, credit released, session change
  bool stopping_ = false, started_ = false, stopped_ = false, wsa_ = false;
  bool respawn_requested_ = false;
  std::function<void(const std::string&)> loss_handler_;
  std::optional<OutFrame> pending_;           // newest unsent frame
  std::uint64_t next_frame_id_ = 1;
  // Session state (reset per session).
  std::shared_ptr<Session> session_;          // non-null while a connection is up
  bool session_ready_ = false;
  std::map<std::uint64_t, double> in_flight_; // frame_id -> capture time
  std::deque<SentFrame> sent_log_;            // recent sends (late results, depth lookup)
  std::uint64_t last_sent_id_ = 0, last_delivered_id_ = 0;
  // Supervisor thread only: published (Lost / Stopped) once the process is gone.
  bool lost_pending_ = false, config_failed_ = false;
  std::atomic<bool> cleanup_pending_{false};  // Lost published, process cleanup running
  bool tx_failed_ = false;
  std::string tx_error_;
  IpcStats stats_;

  std::thread supervisor_, tx_, capture_;
};

}  // namespace itu
