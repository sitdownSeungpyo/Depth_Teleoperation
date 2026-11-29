// Abstract publisher interface (concrete mock/udp/mujoco/dynamixel come later).
// Mirrors the Publisher Protocol in publisher/base.py.
#pragma once

#include "itu/types.hpp"

#include <optional>

namespace itu {

class Publisher {
 public:
  virtual ~Publisher() = default;
  virtual void start() = 0;
  virtual void stop() = 0;
  virtual void set_target(const JointCommand& command) = 0;

  // Optional hooks used by SafetyLayer (Python: looked up with getattr).

  // Called once per E-stop latch transition, outside the SafetyLayer lock, from
  // whichever thread latched (main loop or watchdog). A hardware driver may use
  // it to signal the stop. Deliberately, no driver disables torque here: on
  // position servos, holding torque at the last commanded pose is safer than
  // going limp (a raised arm would drop under gravity). Must not throw for
  // control flow; exceptions are logged and swallowed by SafetyLayer.
  // Threading: may be called from any thread (control, safety watchdog, IPC
  // supervisor, the Win32 hotkey poll thread) and, during shutdown, concurrently
  // with or AFTER stop() (SafetyLayer::stop stops the publisher before the
  // hotkey; an estop key edge in between still latches). Implementations must
  // tolerate that (no use of torn-down resources, no throw).
  virtual void on_estop() {}

  // True when the publisher can no longer send commands (e.g. its worker thread
  // died). SafetyLayer's watchdog latches E-stop("publisher fault") on it.
  virtual bool faulted() const { return false; }

  // Current measured robot joint positions, if the backend can report them
  // (Python: `current_joint_state()`; an empty dict there == nullopt here).
  // Slew reference for joints never sent yet; non-finite values are ignored.
  virtual std::optional<JointMap> joint_state_feedback() { return std::nullopt; }
};

}  // namespace itu
