#include "itu/lockstep_driver.hpp"

#include <cmath>
#include <stdexcept>

namespace itu {

const char* to_string(LockstepCall::Kind k) {
  switch (k) {
    case LockstepCall::Kind::WatchdogTick: return "watchdog_tick";
    case LockstepCall::Kind::SourceTimeout: return "on_source_timeout";
    case LockstepCall::Kind::Event: return "event";
    case LockstepCall::Kind::ResetEstop: return "reset_estop";
    case LockstepCall::Kind::Frame: return "on_frame";
    case LockstepCall::Kind::ItemDone: return "item_done";
  }
  return "?";
}

LockstepDriver::LockstepDriver(VirtualClock& clock, SafetyLayer& safety, LockstepStep& step,
                               ScriptedHotkey* hotkey, LockstepConfig config)
    : clock_(clock), safety_(safety), step_(step), hotkey_(hotkey), cfg_(config),
      next_tick_(config.cycle_dt) {
  if (!std::isfinite(cfg_.cycle_dt) || cfg_.cycle_dt <= 0.0)
    throw std::invalid_argument("LockstepDriver: cycle_dt must be finite and > 0");
  if (!std::isfinite(cfg_.proc_delay) || cfg_.proc_delay < 0.0)
    throw std::invalid_argument("LockstepDriver: proc_delay must be finite and >= 0");
}

void LockstepDriver::run(const std::vector<ReplayItem>& items, const ItemDone& on_item_done) {
  for (std::size_t i = 0; i < items.size(); ++i) {
    const ReplayItem& item = items[i];
    const double t_item = item.t;

    // (A) every tick at or before t_item: watchdog first, then the D8 rule.
    while (next_tick_ <= t_item) {
      clock_.t = next_tick_;
      safety_.watchdog_tick();
      emit({LockstepCall::Kind::WatchdogTick, clock_.t});
      step_.on_source_timeout(clock_.t);
      emit({LockstepCall::Kind::SourceTimeout, clock_.t});
      next_tick_ += cfg_.cycle_dt;
    }

    // (B) the item itself.
    clock_.t = t_item;
    switch (item.kind) {
      case ReplayItem::Kind::Event: {
        LockstepCall ev{LockstepCall::Kind::Event, clock_.t, i};
        ev.key = item.event.key;
        ev.pressed = item.event.pressed;
        emit(ev);
        if (hotkey_ != nullptr && hotkey_->apply(item.event)) {
          LockstepCall rc{LockstepCall::Kind::ResetEstop, clock_.t, i};
          rc.result = safety_.reset_estop();
          emit(rc);
        }
        // Latched at the press itself, as live AppRunner::apply_event does
        // (re-review #6 item 4): a reset edge before the next safety sample
        // cannot drop it.
        if (item.event.key == "estop" && item.event.pressed) safety_.trigger_estop("estop hotkey");
        break;
      }
      case ReplayItem::Kind::Gap:
        break;
      case ReplayItem::Kind::Frame: {
        clock_.t = t_item + cfg_.proc_delay;
        FrameItem f = item.frame;
        f.frame.timestamp = t_item;
        step_.on_frame(f, clock_.t);
        LockstepCall fc{LockstepCall::Kind::Frame, clock_.t, i};
        fc.t_item = t_item;
        emit(fc);
        safety_.watchdog_tick();
        emit({LockstepCall::Kind::WatchdogTick, clock_.t});
        break;
      }
    }
    if (on_item_done) on_item_done(i, item);
    emit({LockstepCall::Kind::ItemDone, clock_.t, i});
  }
}

}  // namespace itu
