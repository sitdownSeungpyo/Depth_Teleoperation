// Minimal logging hook — mirrors the Python `logging.getLogger(__name__).warning`
// calls in core/ and publisher/. A single process-wide sink; the default writes
// Warn/Error to stderr. Thread-safe: set_log_sink and log may race freely.
#pragma once

#include <functional>
#include <string_view>

namespace itu {

enum class LogLevel { Debug, Info, Warn, Error };

using LogSink = std::function<void(LogLevel, std::string_view)>;

// Replace the global sink. An empty function restores the default stderr sink.
//
// Lifetime: log_message() copies the current sink (a shared_ptr) before calling
// it, outside the lock. A sink that has just been replaced may therefore still
// be invoked, concurrently or shortly after set_log_sink() returns, by threads
// that copied it earlier. Anything a sink captures (e.g. `this`) must outlive
// every thread that might be logging — stop worker threads (publishers, etc.)
// before destroying a sink's captured state.
//
// Sinks may be called from any thread, including publisher worker threads, and
// must be thread-safe themselves; keep them fast (they run in control paths).
void set_log_sink(LogSink sink);

// Emit a message through the current sink. Never throws (sink exceptions are
// swallowed so logging cannot take down a control/publisher thread).
void log_message(LogLevel level, std::string_view message);

}  // namespace itu
