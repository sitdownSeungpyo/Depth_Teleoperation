// ReplaySource — reads app/record.py JSONL (v0) and its v1 superset
// (APP_LOOP_AND_IPC.md §2). Reader rules (must match cpp/tools/e2e/replay_io.py):
//   * v0: no header, every line is a SkeletonFrame.
//   * v1: optional header on the first non-blank line ({"itu_replay": 1, ...});
//     itu_replay must be an integer >= 1, > 1 is unsupported, kind (if present)
//     must be "skeleton3d". Bad header -> ReplayError.
//   * frame lines may carry frame_id and gravity_up; event lines carry
//     {"event": "deadman"|"estop"|"reset", "pressed": bool, "t": s} or
//     {"event": "gap", "t": s, "duration_s": s}. Unknown keys are ignored,
//     unknown event names are skipped and counted.
//   * null coordinate -> NaN, null confidence -> 0.0, null gravity component -> NaN.
//   * frame timestamp not strictly increasing -> frame rejected, counted.
//   * default frame_id = 0-based index among frame lines (any JSON object line
//     that is neither header nor event, rejected frames included).
//   * malformed line -> skipped, counted, warned once per 100.
//   * event t is on the raw frame-timestamp base; every item is rebased by the
//     first accepted frame's timestamp. Merge: time order, events (and gaps)
//     before frames on equal time, otherwise file order.
//   * event/gap time window: t < first frame - 60 s, or t (gap: t + duration_s)
//     > last frame + 60 s -> malformed (counted, dropped). C++-only so far; the
//     Python reader must follow (APP_LOOP_AND_IPC.md §2.2).
#pragma once

#include "itu/event_fifo.hpp"
#include "itu/frame_source.hpp"
#include "itu/latest_slot.hpp"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iosfwd>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace itu {

class ReplayError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

struct ReplayHeader {
  int version = 0;  // 0 = no header (v0)
  std::string kind = "skeleton3d";
  std::string source;
  std::string body_backend;
  std::string hand_backend;
  std::optional<double> fps;
};

// Event / gap times must lie within the accepted frames' time range +- this.
inline constexpr double kReplayEventWindowS = 60.0;
// Realtime pacing: item offsets are clamped to this before duration_cast
// (a conversion guard only; ~116 days).
inline constexpr double kMaxPaceOffsetS = 1.0e7;

struct ReplayStats {
  std::size_t data_lines = 0;  // non-blank lines excluding the header
  std::size_t frames = 0;      // accepted frames
  std::size_t events = 0;      // accepted deadman/estop/reset events
  std::size_t gaps = 0;
  std::size_t malformed = 0;
  std::size_t nonmonotonic = 0;   // replay.nonmonotonic
  std::size_t ignored_events = 0; // unknown event names (forward compatibility)
  // §6: more than 1 % of the data lines malformed -> the app exits 2 at the end.
  bool malformed_exceeds_limit() const { return malformed * 100 > data_lines; }
};

struct ReplayItem {
  enum class Kind { Frame, Event, Gap };
  Kind kind = Kind::Frame;
  double raw_t = 0.0;  // timestamp / t as written in the file
  double t = 0.0;      // raw_t - first_ts (the §3.3 t_item)
  FrameItem frame;     // Kind::Frame: frame.timestamp == t (rebased)
  OperatorEvent event; // Kind::Event: event.t == t
  double gap_duration_s = 0.0;  // Kind::Gap
};

struct ReplayData {
  ReplayHeader header;
  double first_ts = 0.0;
  std::vector<ReplayItem> items;  // merged, in schedule order
  ReplayStats stats;
};

// Throws ReplayError on a bad header or when no frame is accepted.
ReplayData parse_replay(std::istream& in);
// Throws ReplayError when the file cannot be opened (or as parse_replay).
ReplayData load_replay(const std::string& path);

class ReplaySource : public FrameSource {
 public:
  // Lockstep: no threads, no clock, no waiting. drain_events() returns the
  //   events merged before the next unconsumed frame (gaps are skipped), and
  //   next_frame() returns that frame. Calling them in the control-loop order
  //   (drain, then frame) therefore keeps the merged order. If next_frame()
  //   walks past undrained events, they are kept for the next drain_events().
  //   The exact §3.3 tick schedule is LockstepDriver's job (it iterates items()).
  // Realtime: start() runs a pacing thread that releases every item at
  //   start + item.t (wall clock): frames into a LatestSlot (drop-oldest),
  //   events into a lossless EventFifo (overflow -> on_event_overflow).
  //   loop=true (realtime only; soak runs): after the last item the file is
  //   replayed again, every item shifted by k * loop_period() (frame
  //   timestamps and event t included, so time keeps increasing); the source
  //   then never reaches Stopped on its own.
  enum class Pacing { Lockstep, Realtime };

  explicit ReplaySource(ReplayData data, Pacing pacing = Pacing::Lockstep,
                        std::function<void()> on_event_overflow = {}, bool loop = false);
  ~ReplaySource() override;
  ReplaySource(const ReplaySource&) = delete;
  ReplaySource& operator=(const ReplaySource&) = delete;

  void start() override;
  void stop() override;
  std::optional<FrameItem> next_frame(double timeout_s) override;
  std::vector<OperatorEvent> drain_events() override;
  SourceState state() const override { return state_.load(); }
  bool lockstep() const override { return pacing_ == Pacing::Lockstep; }

  const ReplayData& data() const { return data_; }
  const std::vector<ReplayItem>& items() const { return data_.items; }
  // Realtime loop period: end of the last item (gap end included) + one frame
  // period (1 / header fps, else the mean frame spacing, else 1/30 s).
  double loop_period() const;
  // Realtime only: frames replaced in the slot before the consumer took them.
  std::uint64_t frames_dropped() const { return slot_.dropped(); }

 private:
  void pace_loop();

  ReplayData data_;
  Pacing pacing_;
  bool loop_ = false;
  std::atomic<SourceState> state_{SourceState::Connecting};

  // Lockstep cursor (consumer thread only).
  std::size_t cursor_ = 0;
  std::vector<OperatorEvent> pending_events_;

  // Realtime.
  LatestSlot<FrameItem> slot_;
  EventFifo<OperatorEvent> fifo_;
  std::mutex pace_mtx_;
  std::condition_variable pace_cv_;
  bool pace_stop_ = false;
  std::thread pace_thread_;
};

}  // namespace itu
