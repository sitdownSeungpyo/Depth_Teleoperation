// Interpolating publisher base — fixed-rate worker thread that ramps linearly
// from the value it last emitted to the newest setpoint. The ramp starts when
// the setpoint ARRIVES (set_target, on the publisher clock) and lasts one
// setpoint period (next.timestamp - prev.timestamp): the output stays between
// the last emitted value and the newest target and reaches the target one
// period after it arrived (normal motion lags up to one period). No ramp (the
// target exactly, on the next tick) for the first target after start(), a
// re-sent current target (SafetyLayer hold / E-stop: no added latency), a
// period <= 0, non-finite or above kStaleInputThresholdS, and a stale target.
// Mirrors publisher/base.py.
#pragma once

#include "itu/publisher.hpp"
#include "itu/types.hpp"

#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <thread>

namespace itu {

inline constexpr double kStaleInputThresholdS = 0.2;

// Monotonic seconds (matches Python time.perf_counter semantics for the loop).
double perf_now_seconds();

class InterpolatingPublisherBase : public Publisher {
 public:
  explicit InterpolatingPublisherBase(int rate_hz = 100);
  ~InterpolatingPublisherBase() override;

  void start() override;
  void stop() override;
  void set_target(const JointCommand& command) override;

  std::optional<JointCommand> current();
  int rate_hz() const { return rate_hz_; }

  // True once emit() has thrown and the worker thread has exited (no further
  // commands are sent). Stays true after stop() so callers can inspect it; the
  // next successful start() clears it. To recover: stop(), then start().
  bool faulted() const override { return faulted_.load(); }

  // Clock for set_target() arrival times and the worker's `now` (default
  // perf_now_seconds; an empty function restores it). Call before start():
  // not synchronised with a running worker. Tests inject a fake clock.
  void set_clock(std::function<double()> clock);

  // Output at time `now` (seconds, the publisher clock). Advances the ramp
  // state, so only the worker calls it while running. Public so it can be
  // tested without the worker thread.
  std::optional<JointCommand> interpolate(double now);

 protected:
  // Subclasses send the interpolated command elsewhere (UDP, mock log, sim).
  virtual void emit(const JointCommand& command) = 0;

  // Join the worker thread without virtual dispatch — safe to call from dtors.
  void stop_internal();

  // True between start() and stop() (also after a worker that hit an emit
  // error has exited but has not yet been joined by stop(); see faulted()).
  bool running() const { return running_.load(); }

 private:
  void loop();
  void release_timer_period();  // timeEndPeriod(1) iff start() raised it

  double dt_;
  int rate_hz_;
  std::mutex mtx_;
  std::optional<JointCommand> prev_;
  std::optional<JointCommand> next_;
  std::optional<JointCommand> latest_emit_;
  bool stale_warned_ = false;
  double next_arrival_ = 0.0;  // clock_() at the set_target of next_ (mtx_)
  std::uint64_t seq_ = 0;      // bumped by every set_target (mtx_)
  std::function<double()> clock_;
  // Ramp state: touched only by interpolate() (the worker, or a test while the
  // worker is not running) and by start() before the worker exists.
  bool ramp_valid_ = false;  // false: nothing emitted yet -> the target exactly
  std::uint64_t ramp_seq_ = 0;
  JointMap ramp_from_;
  JointMap ramp_to_;
  double ramp_t0_ = 0.0;
  double ramp_dur_ = 0.0;
  double ramp_u_ = 1.0;  // u of the last emitted value
  std::atomic<bool> stop_{false};
  std::thread thread_;
  std::atomic<bool> running_{false};
  std::atomic<bool> faulted_{false};
  bool timer_period_ = false;  // Windows: timeBeginPeriod(1) held (start/stop thread)
};

}  // namespace itu
