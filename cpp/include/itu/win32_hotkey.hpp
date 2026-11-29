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
//   * deadman = level: held while the key is down (and focused). It counts only
//     after a physical RELEASE was seen while focused; losing focus disarms it.
//     So a key held or stuck at start, held while unfocused, or held across a
//     focus change must be released and pressed again in focus (C++-only,
//     Python has no such arming).
//   * estop   = press edge -> the estop handler ("estop hotkey") is called at
//     once from the poll thread (SafetyLayer::trigger_estop, latched). The level
//     is also reported by is_pressed(estop_key), and an edge is kept "unread"
//     until is_pressed(estop_key) sees it, so a tap shorter than one control
//     cycle still latches through SafetyLayer::update even without a handler.
//   * reset   = a RAW key transition released -> pressed observed while focused
//     (prev is tracked on the raw key: regaining focus with the key held, or a
//     reset held at start(), is not an edge). take_reset_edge() returns the
//     edge's poll time once; AppRunner discards edges older than 2 control
//     cycles or older than the current latch, else calls
//     SafetyLayer::reset_estop() (human: may clear ANY latch, refused while the
//     deadman is held) and requests a respawn when the source is Lost.
//
// Focus (FocusFn): when it returns false, deadman and reset read RELEASED
// (fail-closed: alt-tab away drops the deadman). The ESTOP key is read
// regardless of OUR focus, i.e. also while another normal desktop window has
// the focus. It is NOT seen when the input desktop is not ours: secure desktop
// (UAC prompt, Ctrl+Alt+Del, lock screen) or, per Windows UIPI, an elevated
// foreground window when this process is not elevated. GetAsyncKeyState then
// reads every key as up — estop is missed, but the deadman reads released too
// (fail-closed: SafetyLayer holds; no motion without a deadman).
// Production: win32_console_focus(require_foreground) — require_foreground
// (default) = GetForegroundWindow() is this process's console window (or the
// window owning it); itu_replay --hotkey-any-window (sim publishers only)
// passes false: deadman/reset then count whatever normal window has the focus.
// Input injected by software (SendInput, AutoHotkey, remote tools) is
// indistinguishable from a physical key here; a WH_KEYBOARD_LL hook (which sees
// LLKHF_INJECTED) is the future option if that matters. Remote-control tools
// (TeamViewer, AnyDesk, VNC, RDP shadowing) inject exactly such input and are
// NOT detected (only a Remote Desktop session is, via remote_session): they
// must not be installed on the robot PC.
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
  // Non-empty (AppRunner sets it for non-sim publishers): called on EVERY poll;
  // true -> permanent fault "hotkey error: remote session" (E-stop latched,
  // deadman released). A Remote Desktop session started after launch must not
  // keep driving the robot. An exception from it is a fault too.
  std::function<bool()> remote_session;
};

// A reset press edge: released_at = the previous poll (the last time the key
// was seen released), pressed_at = the poll that saw it pressed.
struct ResetEdge {
  double released_at = 0.0;
  double pressed_at = 0.0;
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
  // The latest reset press edge, once per edge since the last call; nullopt
  // when none. AppRunner uses pressed_at for the age check and released_at for
  // the "pressed before the latch" check (an E-stop latched anywhere inside the
  // poll window that saw the press — e.g. an estop + reset in the same poll —
  // refuses the reset).
  std::optional<ResetEdge> take_reset_edge() {
    if (!reset_edge_.exchange(false)) return std::nullopt;
    return ResetEdge{reset_released_t_.load(), reset_pressed_t_.load()};
  }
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
  std::atomic<double> reset_released_t_{0.0};  // both stored before reset_edge_
  std::atomic<double> reset_pressed_t_{0.0};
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
// GetConsoleWindow(), or (exact = false only) its root owner / owner window;
// no console window -> false. AppRunner passes exact = true for non-sim
// publishers (the console must be a top-level conhost window anyway).
Win32HotkeyBackend::FocusFn win32_console_focus(bool require_foreground, bool exact = false);
// true only for a classic conhost console window: GetConsoleWindow() non-null,
// visible (IsWindowVisible), not owned by another window (GW_OWNER null), a
// top-level window (GetAncestor(GA_PARENT) == GetDesktopWindow()) and of window
// class "ConsoleWindowClass". A ConPTY pseudo console (Windows Terminal,
// VS Code, ssh, ...) is refused: its window is a hidden, owned stand-in, and the
// terminal's tabs/panes share one top-level window, so "our console has the
// focus" cannot be established. Required for non-sim publishers (AppRunner).
bool win32_console_is_conhost();
// GetSystemMetrics(SM_REMOTESESSION) != 0 (Remote Desktop session): refused for
// non-sim publishers (keys may come from a remote machine over a lossy link).
bool win32_remote_session();
#endif

}  // namespace itu
