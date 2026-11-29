// ScriptedHotkey — HotkeyBackend driven by replay operator events instead of a
// keyboard (APP_LOOP_AND_IPC.md §3.2/§3.3). is_pressed() answers with the state
// of the events applied so far; the LockstepDriver applies them at their
// virtual time, so this equals "state given by the events up to vclock.t".
#pragma once

#include "itu/frame_source.hpp"
#include "itu/safety.hpp"

#include <map>
#include <mutex>
#include <string>
#include <utility>

namespace itu {

class ScriptedHotkey : public HotkeyBackend {
 public:
  // deadman_key / estop_key: the SafetyConfig key names SafetyLayer asks for.
  explicit ScriptedHotkey(std::string deadman_key = "space", std::string estop_key = "esc")
      : deadman_key_(std::move(deadman_key)), estop_key_(std::move(estop_key)) {}

  // Applies one event ("deadman" | "estop" | "reset"; other keys are ignored).
  // Returns true on a reset PRESS edge (released -> pressed): the caller then
  // calls SafetyLayer::reset_estop().
  bool apply(const OperatorEvent& e) {
    std::lock_guard<std::mutex> lk(m_);
    if (e.key != "deadman" && e.key != "estop" && e.key != "reset") return false;
    bool& st = held_[e.key];
    if (e.key == "estop" && e.pressed && !st) estop_edge_ = true;
    const bool edge = e.key == "reset" && e.pressed && !st;
    if (edge) estop_edge_ = false;  // the reset answers any earlier estop press
    st = e.pressed;
    return edge;
  }

  // State of an event key ("deadman" | "estop" | "reset").
  bool held(const std::string& event_key) const {
    std::lock_guard<std::mutex> lk(m_);
    const auto it = held_.find(event_key);
    return it != held_.end() && it->second;
  }

  // estop: the level, or a press edge not read yet (read once, like
  // Win32HotkeyBackend): a press + release between two safety samples still
  // latches (hw-safety re-review #5 item 1; Python ScriptedHotkey.consume_press).
  bool is_pressed(const std::string& key) override {
    if (key == deadman_key_) return held("deadman");
    if (key == estop_key_) {
      bool edge;
      {
        std::lock_guard<std::mutex> lk(m_);
        edge = estop_edge_;
        estop_edge_ = false;
      }
      return edge || held("estop");
    }
    return false;
  }
  void start() override {}
  void stop() override {}

 private:
  std::string deadman_key_;
  std::string estop_key_;
  mutable std::mutex m_;
  std::map<std::string, bool> held_;
  bool estop_edge_ = false;  // guarded by m_
};

}  // namespace itu
