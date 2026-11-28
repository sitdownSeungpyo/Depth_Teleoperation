#include "itu/log.hpp"

#include <cstdio>
#include <memory>
#include <mutex>
#include <utility>

namespace itu {

namespace {
const char* level_name(LogLevel level) {
  switch (level) {
    case LogLevel::Debug: return "DEBUG";
    case LogLevel::Info: return "INFO";
    case LogLevel::Warn: return "WARNING";
    case LogLevel::Error: return "ERROR";
  }
  return "?";
}

void default_sink(LogLevel level, std::string_view message) {
  if (level != LogLevel::Warn && level != LogLevel::Error) return;
  std::fprintf(stderr, "[%s] %.*s\n", level_name(level), static_cast<int>(message.size()),
               message.data());
}

std::mutex& sink_mutex() {
  static std::mutex m;
  return m;
}

std::shared_ptr<const LogSink>& sink_slot() {
  static std::shared_ptr<const LogSink> s = std::make_shared<const LogSink>(&default_sink);
  return s;
}
}  // namespace

void set_log_sink(LogSink sink) {
  auto next = std::make_shared<const LogSink>(sink ? std::move(sink) : LogSink(&default_sink));
  std::lock_guard<std::mutex> lk(sink_mutex());
  sink_slot() = std::move(next);
}

void log_message(LogLevel level, std::string_view message) {
  std::shared_ptr<const LogSink> sink;
  {
    std::lock_guard<std::mutex> lk(sink_mutex());
    sink = sink_slot();
  }
  try {
    (*sink)(level, message);
  } catch (...) {
    // A faulty sink must not propagate into the caller's thread.
  }
}

}  // namespace itu
