#include "itu/stop_signal.hpp"

#include <algorithm>
#include <chrono>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace itu {

void StopSignal::mark_shutdown_done() {
  {
    std::lock_guard<std::mutex> lk(m_);
    done_ = true;
  }
  cv_.notify_all();
}

bool StopSignal::shutdown_done() const {
  std::lock_guard<std::mutex> lk(m_);
  return done_;
}

bool StopSignal::request_and_wait(double timeout_s) {
  request();
  std::unique_lock<std::mutex> lk(m_);
  return cv_.wait_for(lk, std::chrono::duration<double>(std::max(timeout_s, 0.0)),
                      [this] { return done_; });
}

#ifdef _WIN32
bool handle_console_ctrl(unsigned long type, StopSignal& s, double wait_s) {
  switch (type) {
    case CTRL_C_EVENT:
    case CTRL_BREAK_EVENT:
      s.request();
      return true;
    case CTRL_CLOSE_EVENT:
    case CTRL_LOGOFF_EVENT:
    case CTRL_SHUTDOWN_EVENT:
      s.request_and_wait(wait_s);  // returning lets Windows terminate the process
      return true;
    default:
      return false;
  }
}
#endif

}  // namespace itu
