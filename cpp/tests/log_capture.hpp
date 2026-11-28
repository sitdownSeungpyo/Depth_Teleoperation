// Test helper: capture itu log messages for the lifetime of the object.
// The sink captures `this`: declare LogCapture BEFORE any publisher (or other
// thread owner) in a test so it is destroyed AFTER their threads are joined
// (see the lifetime note on itu::set_log_sink).
#pragma once

#include "itu/log.hpp"

#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace itu::test_support {

class LogCapture {
 public:
  LogCapture() {
    set_log_sink([this](LogLevel level, std::string_view msg) {
      std::lock_guard<std::mutex> lk(mtx_);
      entries_.emplace_back(level, std::string(msg));
    });
  }
  ~LogCapture() { set_log_sink({}); }
  LogCapture(const LogCapture&) = delete;
  LogCapture& operator=(const LogCapture&) = delete;

  std::vector<std::pair<LogLevel, std::string>> entries() const {
    std::lock_guard<std::mutex> lk(mtx_);
    return entries_;
  }

  // Number of entries at `level` whose text contains `needle`.
  int count(LogLevel level, const std::string& needle) const {
    std::lock_guard<std::mutex> lk(mtx_);
    int n = 0;
    for (const auto& [lv, msg] : entries_)
      if (lv == level && msg.find(needle) != std::string::npos) ++n;
    return n;
  }

 private:
  mutable std::mutex mtx_;
  std::vector<std::pair<LogLevel, std::string>> entries_;
};

}  // namespace itu::test_support
