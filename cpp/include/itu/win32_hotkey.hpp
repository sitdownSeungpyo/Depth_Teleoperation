// Win32HotkeyBackend — HUMAN operator keyboard input (deadman / estop / reset)
// for the threaded app (APP_LOOP_AND_IPC.md §5.4 "Hotkey" row; HANDOFF.md §8.10).
//
// A polling thread (default 200 Hz) reads three keys through an INJECTED
// key-state function (production: GetAsyncKeyState; tests: a fake, so no test
// ever reads or touches the real keyboard) and publishes the result in atomics
// that SafetyLayer reads from its own thread (is_pressed() takes no lock, so it
// is safe under SafetyLayer's mutex).
//
// Semantics (Python core/safety.py PynputHotkey + app/main.py _poll_reset_key):
//   * deadman = level: held while the key is down. It counts only after it was
//     seen RELEASED at least once since start() (a key held or stuck at start
//     must be released and pressed again; C++-only, Python has no such arming).
//   * estop   = press edge -> the estop handler ("estop hotkey") is called at
//     once from the poll thread (SafetyLayer::trigger_estop, latched). The level
//     is also reported by is_pressed(estop_key), and an edge is kept "unread"
//     until is_pressed(estop_key) sees it, so a tap shorter than one control
//     cycle still latches through SafetyLayer::update even without a handler.
//   * reset   = press edge -> take_reset_edge() returns true once; AppRunner then
//     calls SafetyLayer::reset_estop() (human: may clear ANY latch, refused while
//     the deadman is held) and requests a respawn when the source is Lost. A
//     reset held at start() is not an edge (release first).
//
// Focus (FocusFn): when it returns false, deadman and reset read RELEASED
// (fail-closed: alt-tab away drops the deadman). The ESTOP key is read
// regardless of focus (fail-safe direction: an E-stop is never ignored).
// Production: win32_console_focus(require_foreground) — require_foreground
// (default) = GetForegroundWindow() is this process's console window (or the
// window owning it, e.g. a Windows Terminal tab); itu_replay --hotkey-any-window
// passes false (keys count in any window).
//
// Fail-closed:
//   * the key-state / focus function throws -> permanent fault: deadman reads
//     released, estop reads pressed, the handler is called with
//     "hotkey error: <what>", the poll thread exits. No reset can clear it in
//     practice (the reset key is read by the dead thread): restart the app.
//   * no completed poll for > stale_s (thread stalled, starved or blocked) ->
//     deadman reads released, estop reads pressed, health_fault() returns
//     "hotkey stalled". AppRunner checks health_fault() on every control
//     wake-up and latches E-stop with that reason (operator-resettable once
//     polling is fresh again). If the control thread is dead too, the
//     SafetyLayer watchdog thread latches E-stop("watchdog").
//
// Lifetime: the estop handler is called from the poll thread between start()
// and stop(); whatever it uses must outlive stop(). stop() joins the thread and
// is idempotent; the destructor calls it. stop() blocks while a key-state call
// is blocked (GetAsyncKeyState does not block).
#pragma once

#include "itu/safety.hpp"

#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <thread>

namespace itu {

// Key name -> Windows virtual-key code. Names are pynput's (Python
// PynputHotkey: Key.<name> or a single character), case-insensitive:
//   "a".."z", "0".."9", "space", "esc", "enter", "tab", "backspace",
//   "shift" "shift_l" "shift_r", "ctrl" "ctrl_l" "ctrl_r", "alt" "alt_l" "alt_r",
//   "f1".."f12", "up" "down" "left" "right", "home" "end" "page_up" "page_down",
//   "insert" "delete".
// Anything else throws std::invalid_argument (the message lists the names).
int hotkey_vk_from_name(const std::string& name);

struct Win32HotkeyConfig {
  std::string deadman_key = "space";  // safety.deadman.key
  std::string estop_key = "esc";      // safety.estop_key
  std::string reset_key = "r";        // safety.reset_key
  double poll_hz = 200.0;             // safety.hotkey_poll_hz, [20, 1000]
  double stale_s = 0.1;               // safety.hotkey_stale_s, >= 3 poll periods, <= 5 s
  // false: no thread; the caller drives poll_once() (tests, AppConfig::manual_step).
  bool poll_thread = true;
};

class Win32HotkeyBackend : public HotkeyBackend {
 public:
  using KeyStateFn = std::function<bool(int vk)>;  // true = key down now
  using FocusFn = std::function<bool()>;           // false = deadman/reset ignored

  // Validates the config (key names, the three keys pairwise distinct and not
  // overlapping — e.g. "shift" vs "shift_l" —, poll_hz, stale_s) and throws
  // std::invalid_argument on any error. key_state must be set; focus empty =
  // always focused. clock: seconds, monotonic; empty = steady_clock.
  Win32HotkeyBackend(Win32HotkeyConfig cfg, KeyStateFn key_state, FocusFn focus = {},
                     std::function<double()> clock = {});
  ~Win32HotkeyBackend() override;
  Win32HotkeyBackend(const Win32HotkeyBackend&) = delete;
  Win32HotkeyBackend& operator=(const Win32HotkeyBackend&) = delete;

  // Called from the poll thread on an estop press edge ("estop hotkey") and on a
  // fault ("hotkey error: ..."). Set before start().
  void set_estop_handler(std::function<void(const std::string& reason)> h);

  // HotkeyBackend. key = a SafetyConfig key name (deadman / estop); anything
  // else -> false. Lock-free.
  bool is_pressed(const std::string& key) override;
  void start() override;  // idempotent while running
  void stop() override;   // joins the poll thread; idempotent

  // true once per reset press edge since the last call.
  bool take_reset_edge() { return reset_edge_.exchange(false); }
  // "hotkey error: ..." (permanent) / "hotkey stalled" / nullopt when healthy
  // (also nullopt before start() and after stop()).
  std::optional<std::string> health_fault() const;

  // One poll (the thread's body). false after a fault. Public for tests with
  // poll_thread = false; never call it concurrently with the poll thread.
  bool poll_once();

  const Win32HotkeyConfig& config() const { return cfg_; }

 private:
  bool stale(double now) const;
  void fail(const std::string& reason);
  void call_handler(const std::string& reason);
  void poll_loop();

  Win32HotkeyConfig cfg_;
  KeyStateFn key_state_;
  FocusFn focus_;
  std::function<double()> clock_;
  int deadman_vk_ = 0, estop_vk_ = 0, reset_vk_ = 0;
  std::string deadman_name_, estop_name_;  // lower-case, for is_pressed()

  std::function<void(const std::string&)> handler_;

  // Published state (written by the poll thread / start, read anywhere).
  std::atomic<bool> started_{false};
  std::atomic<bool> faulted_{false};
  std::atomic<bool> deadman_{false};
  std::atomic<bool> estop_held_{false};
  std::atomic<bool> estop_edge_unread_{false};
  std::atomic<bool> reset_edge_{false};
  std::atomic<double> last_poll_{0.0};
  mutable std::mutex fault_mtx_;
  std::string fault_reason_;  // guarded by fault_mtx_

  // Poll-thread-only edge state.
  bool prev_estop_ = false, prev_reset_ = true, deadman_armed_ = false;
  bool unarmed_logged_ = false, focus_lost_logged_ = false;

  std::mutex thr_mtx_;
  std::condition_variable thr_cv_;
  bool thr_stop_ = false;
  std::thread thread_;
};

#ifdef _WIN32
// (GetAsyncKeyState(vk) & 0x8000) != 0.
Win32HotkeyBackend::KeyStateFn win32_key_state();
// require_foreground false -> always true. true -> GetForegroundWindow() equals
// GetConsoleWindow() or its root owner / owner window (Windows Terminal hosts
// the console in a hidden pseudo-window owned by the terminal window); no
// console window -> false.
Win32HotkeyBackend::FocusFn win32_console_focus(bool require_foreground);
#endif

}  // namespace itu
