// StopSignal — the app's stop request from Ctrl+C / console events / signals
// (APP_LOOP_AND_IPC.md §5.4, §5.6).
//
// Ctrl+C / Ctrl+Break / SIGINT / SIGTERM: only request() (an atomic store; no
// other work in the handler). AppRunner::run polls flag().
//
// Windows console close / logoff / shutdown (CTRL_CLOSE_EVENT,
// CTRL_LOGOFF_EVENT, CTRL_SHUTDOWN_EVENT): Windows terminates the process as
// soon as the handler returns (and after ~5 s regardless), so the handler
// requests the stop and then BLOCKS, bounded by kConsoleCloseWaitS (4 s), until
// the main thread calls mark_shutdown_done() after the ordered shutdown (runner
// destroyed, every thread joined). Console handlers run on their own thread
// (not a signal context), so waiting on a condition variable there is fine.
// Note: Windows delivers LOGOFF / SHUTDOWN to a console process only in some
// session types (not to processes that loaded user32/gdi32 interactively);
// they are handled the same way when they do arrive.
#pragma once

#include <atomic>
#include <condition_variable>
#include <mutex>

namespace itu {

inline constexpr double kConsoleCloseWaitS = 4.0;

class StopSignal {
 public:
  // Async-signal-safe (lock-free atomic store only).
  void request() { requested_.store(true); }
  bool requested() const { return requested_.load(); }
  const std::atomic<bool>& flag() const { return requested_; }

  // Main thread, after the ordered shutdown has completed.
  void mark_shutdown_done();
  bool shutdown_done() const;
  // request(), then wait up to timeout_s for mark_shutdown_done(). true when
  // the shutdown completed in time. NOT for POSIX signal handlers.
  bool request_and_wait(double timeout_s);

 private:
  std::atomic<bool> requested_{false};
  mutable std::mutex m_;
  std::condition_variable cv_;
  bool done_ = false;
};
static_assert(std::atomic<bool>::is_always_lock_free, "signal handlers need a lock-free flag");

#ifdef _WIN32
// Console control logic, testable without a console. type = CTRL_*_EVENT.
// C / BREAK: request(), return true. CLOSE / LOGOFF / SHUTDOWN:
// request_and_wait(wait_s), return true. Anything else: false (default handling).
bool handle_console_ctrl(unsigned long type, StopSignal& s, double wait_s = kConsoleCloseWaitS);
#endif

}  // namespace itu
