// LockstepDriver + VirtualClock — the normative deterministic tick schedule of
// APP_LOOP_AND_IPC.md §3.3 (cpp/tools/e2e/replay_io.py::lockstep_schedule is
// the Python twin; both are pinned by schedule_vectors.json):
//
//   next_tick = cycle_dt
//   for item in items (merged order):
//     while next_tick <= item.t:                  # (A) ticks first on ties
//       vclock = next_tick; safety.watchdog_tick(); step.on_source_timeout(vclock)
//       next_tick += cycle_dt
//     vclock = item.t                             # (B) the item itself
//     event: hotkey.apply(e); reset press edge -> safety.reset_estop();
//            estop press -> safety.trigger_estop("estop hotkey") (as AppRunner)
//     gap:   nothing (its silence is covered by (A) of the next item)
//     frame: vclock = item.t + proc_delay; step.on_frame(frame @ item.t, now=vclock)
//            safety.watchdog_tick()               # mirrors app/main.py:465
//     on_item_done(i, item)                       # one record per item
//
// The SafetyLayer must be built with watchdog_thread=false and
// clock = vclock.fn(); the step (ControlPipeline, P4.4) owns its safety calls.
#pragma once

#include "itu/replay_source.hpp"
#include "itu/safety.hpp"
#include "itu/scripted_hotkey.hpp"

#include <cstddef>
#include <functional>
#include <string>
#include <vector>

namespace itu {

class VirtualClock {
 public:
  double t = 0.0;
  double now() const { return t; }
  // Callable for SafetyLayer / CapturePublisher. The clock must outlive it.
  std::function<double()> fn() {
    return [this] { return t; };
  }
};

// What the driver steps (ControlPipeline adapter in P4.4; a spy in tests).
class LockstepStep {
 public:
  virtual ~LockstepStep() = default;
  // item.frame.timestamp == t_item (rebased); now == t_item + proc_delay.
  virtual void on_frame(const FrameItem& item, double now) = 0;
  // §5.5 D8 rule; a no-op if not timed out.
  virtual void on_source_timeout(double now) = 0;
};

struct LockstepConfig {
  double cycle_dt = 1.0 / 30.0;  // max(1/loop_rate_hz, 1/fps); must be finite and > 0
  double proc_delay = 0.0;       // --proc-delay; must be finite and >= 0
};

// One driver action, in call order (for tests / --dump-stages).
struct LockstepCall {
  enum class Kind { WatchdogTick, SourceTimeout, Event, ResetEstop, Frame, ItemDone };
  Kind kind = Kind::WatchdogTick;
  double t = 0.0;            // vclock at the call
  std::size_t index = 0;     // item index (Event/ResetEstop/Frame/ItemDone)
  std::string key;           // Event
  bool pressed = false;      // Event
  bool result = false;       // ResetEstop: reset_estop() return value
  double t_item = 0.0;       // Frame: frame timestamp passed to on_frame
};

const char* to_string(LockstepCall::Kind k);

class LockstepDriver {
 public:
  using ItemDone = std::function<void(std::size_t index, const ReplayItem& item)>;
  using Trace = std::function<void(const LockstepCall& call)>;

  // hotkey may be null: events are then traced; no reset, but an estop press
  // still latches (as AppRunner::apply_event).
  // Throws std::invalid_argument on a bad cycle_dt / proc_delay.
  LockstepDriver(VirtualClock& clock, SafetyLayer& safety, LockstepStep& step,
                 ScriptedHotkey* hotkey, LockstepConfig config);

  // Runs the whole schedule over items (already merged, e.g. ReplaySource::items()).
  void run(const std::vector<ReplayItem>& items, const ItemDone& on_item_done = {});

  void set_trace(Trace trace) { trace_ = std::move(trace); }
  double next_tick() const { return next_tick_; }

 private:
  void emit(const LockstepCall& c) const {
    if (trace_) trace_(c);
  }

  VirtualClock& clock_;
  SafetyLayer& safety_;
  LockstepStep& step_;
  ScriptedHotkey* hotkey_;
  LockstepConfig cfg_;
  double next_tick_;
  Trace trace_;
};

}  // namespace itu
