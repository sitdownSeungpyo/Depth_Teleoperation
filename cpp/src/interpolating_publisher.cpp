#include "itu/interpolating_publisher.hpp"

#include <algorithm>
#include <chrono>
#include <exception>
#include <string>
#include <utility>

#include "itu/log.hpp"

#ifdef _WIN32
#define NOMINMAX  // keep windows.h from defining min/max macros (breaks std::max)
#include <windows.h>
#pragma comment(lib, "winmm.lib")
#endif

namespace itu {

double perf_now_seconds() {
  using namespace std::chrono;
  return duration<double>(steady_clock::now().time_since_epoch()).count();
}

namespace {
// a at u <= 0, b at u >= 1 (exactly), linear in between. (Python: _blend)
double blend(double a, double b, double u) {
  if (u <= 0.0) return a;
  if (u >= 1.0) return b;
  return a * (1.0 - u) + b * u;
}
}  // namespace

InterpolatingPublisherBase::InterpolatingPublisherBase(int rate_hz)
    : dt_(1.0 / rate_hz), rate_hz_(rate_hz), clock_([] { return perf_now_seconds(); }) {}

void InterpolatingPublisherBase::set_clock(std::function<double()> clock) {
  clock_ = clock ? std::move(clock) : std::function<double()>([] { return perf_now_seconds(); });
}

InterpolatingPublisherBase::~InterpolatingPublisherBase() { stop_internal(); }

void InterpolatingPublisherBase::start() {
  if (running_) return;
#ifdef _WIN32
  // Best-effort 1 ms scheduler tick for tighter sleeps; balanced by
  // timeEndPeriod(1) in stop_internal() (also reached from the destructor).
  if (!timer_period_) timer_period_ = timeBeginPeriod(1) == TIMERR_NOERROR;
#endif
  stop_ = false;
  faulted_ = false;
  // A new session never continues the previous one's ramp (the robot may have
  // moved meanwhile): its first tick emits the current target exactly.
  ramp_valid_ = false;
  try {
    thread_ = std::thread(&InterpolatingPublisherBase::loop, this);
  } catch (...) {
    release_timer_period();
    throw;
  }
  running_ = true;
}

void InterpolatingPublisherBase::release_timer_period() {
#ifdef _WIN32
  if (timer_period_) timeEndPeriod(1);
#endif
  timer_period_ = false;
}

void InterpolatingPublisherBase::stop_internal() {
  stop_ = true;
  if (thread_.joinable()) thread_.join();
  running_ = false;
  release_timer_period();
}

void InterpolatingPublisherBase::stop() { stop_internal(); }

void InterpolatingPublisherBase::set_target(const JointCommand& command) {
  const double arrival = clock_();
  std::lock_guard<std::mutex> lk(mtx_);
  // Re-arm the stale warning only for a NEW setpoint: SafetyLayer's hold
  // re-sends the same command (same timestamp and positions) every cycle, which
  // must not log "input is stale" ~30x/s. (Python publisher/base.py re-arms on
  // every set_target and does log on every hold; C++-only divergence, log-only.)
  const bool same = next_.has_value() && next_->timestamp == command.timestamp &&
                    next_->positions == command.positions;
  if (!next_.has_value()) {
    prev_ = command;
  } else {
    prev_ = next_;
  }
  next_ = command;
  next_arrival_ = arrival;
  ++seq_;
  if (!same) stale_warned_ = false;
}

std::optional<JointCommand> InterpolatingPublisherBase::current() {
  std::lock_guard<std::mutex> lk(mtx_);
  return latest_emit_;
}

std::optional<JointCommand> InterpolatingPublisherBase::interpolate(double now) {
  bool fresh = false, stale_warned = false;
  double nxt_ts = 0.0, prev_ts = 0.0, nxt_sft = 0.0, arrival = 0.0;
  std::uint64_t seq = 0;
  JointMap new_to;
  {
    std::lock_guard<std::mutex> lk(mtx_);
    if (!next_.has_value()) return std::nullopt;
    nxt_ts = next_->timestamp;
    nxt_sft = next_->source_frame_ts;
    prev_ts = prev_.has_value() ? prev_->timestamp : nxt_ts;
    seq = seq_;
    arrival = next_arrival_;
    stale_warned = stale_warned_;
    fresh = !ramp_valid_ || seq != ramp_seq_;
    if (fresh) new_to = next_->positions;  // copied only per new target
  }

  if (fresh) {
    // New target: ramp from the value last emitted (no jump), over one
    // setpoint period, starting at its arrival.
    JointMap from;  // empty when nothing was emitted yet: the target exactly
    if (ramp_valid_) {
      for (const auto& [joint, to] : ramp_to_) {
        const auto it = ramp_from_.find(joint);
        from[joint] = blend(it != ramp_from_.end() ? it->second : to, to, ramp_u_);
      }
    }
    ramp_from_ = std::move(from);
    ramp_to_ = std::move(new_to);
    ramp_valid_ = true;
    ramp_seq_ = seq;
    ramp_u_ = 0.0;
    ramp_t0_ = arrival;
    const double span = nxt_ts - prev_ts;
    // Not (0 < span <= threshold), NaN included: no ramp. Covers a re-sent
    // target (span 0: SafetyLayer hold / E-stop, immediate).
    ramp_dur_ = (span > 0.0 && span <= kStaleInputThresholdS) ? span : 0.0;
  }

  double u = 1.0;
  if (now - nxt_ts > kStaleInputThresholdS) {
    if (!stale_warned) {
      log_message(LogLevel::Warn,
                  "publisher input is stale (>" +
                      std::to_string(static_cast<int>(kStaleInputThresholdS * 1000)) +
                      "ms), holding last value");
      std::lock_guard<std::mutex> lk(mtx_);
      stale_warned_ = true;
    }
  } else if (ramp_dur_ > 0.0) {
    u = (now - ramp_t0_) / ramp_dur_;
    // Within [last u, 1]: a clock that steps back or a NaN `now` holds the last
    // emitted value (never moves back toward the ramp start).
    if (!(u >= ramp_u_)) {
      u = ramp_u_;
    } else if (!(u < 1.0)) {
      u = 1.0;
    }
  }
  ramp_u_ = u;

  // Joints only in the target are carried unchanged; joints no longer in it
  // are dropped.
  JointCommand c;
  c.timestamp = now;
  c.source_frame_ts = nxt_sft;
  for (const auto& [joint, to] : ramp_to_) {
    const auto it = ramp_from_.find(joint);
    c.positions[joint] = blend(it != ramp_from_.end() ? it->second : to, to, u);
  }
  return c;
}

void InterpolatingPublisherBase::loop() {
  using namespace std::chrono;
  auto next_tick = steady_clock::now();
  const auto dt = duration_cast<steady_clock::duration>(duration<double>(dt_));
  while (!stop_.load()) {
    const double now = clock_();
    auto cmd = interpolate(now);
    if (cmd.has_value()) {
      // Python: an exception in _emit ends the worker thread (reported by
      // threading.excepthook) and no further commands are sent. Mirror that,
      // but report through the log hook instead of std::terminate. current()
      // keeps returning the last successfully emitted command.
      try {
        emit(*cmd);
      } catch (const std::exception& e) {
        faulted_ = true;
        log_message(LogLevel::Error,
                    std::string("publisher emit failed, stopping worker: ") + e.what());
        return;
      } catch (...) {
        faulted_ = true;
        log_message(LogLevel::Error, "publisher emit failed (unknown exception), stopping worker");
        return;
      }
      std::lock_guard<std::mutex> lk(mtx_);
      latest_emit_ = cmd;
    }
    next_tick += dt;
    const auto now_tp = steady_clock::now();
    if (next_tick > now_tp) {
      std::this_thread::sleep_until(next_tick);
    } else {
      next_tick = now_tp;  // behind schedule; reset baseline
    }
  }
}

}  // namespace itu
