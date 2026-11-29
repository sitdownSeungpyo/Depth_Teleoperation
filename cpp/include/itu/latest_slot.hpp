// LatestSlot<T> — single-value, drop-oldest hand-off between threads
// (APP_LOOP_AND_IPC.md §4.7 / §5.4). Frames cross threads only through this:
// a new put() replaces a value nobody took yet (counted as dropped), so a slow
// consumer always sees the newest frame and the producer never blocks.
#pragma once

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <optional>
#include <utility>

namespace itu {

// Called on put() when v replaces an untaken value: lets T keep sticky state
// of the dropped one (FrameItem ORs operator_reacquired, frame_source.hpp).
template <class T>
void slot_merge(T& /*newer*/, const T& /*older*/) {}

template <class T>
class LatestSlot {
 public:
  // Stores v. If an untaken value was there, it is replaced (dropped++).
  // Ignored after stop() (returns false).
  bool put(T v) {
    {
      std::lock_guard<std::mutex> lk(m_);
      if (stopped_) return false;
      if (value_.has_value()) {
        ++dropped_;
        slot_merge(v, *value_);
      }
      value_ = std::move(v);
      ++puts_;
    }
    cv_.notify_one();
    return true;
  }

  // Waits up to timeout_s for a value and takes it. nullopt on timeout or once
  // stop() was called (stop wakes every waiter immediately).
  std::optional<T> take(double timeout_s) {
    std::unique_lock<std::mutex> lk(m_);
    const auto timeout = std::chrono::duration<double>(timeout_s > 0.0 ? timeout_s : 0.0);
    cv_.wait_for(lk, timeout, [this] { return stopped_ || value_.has_value(); });
    return take_locked();
  }

  std::optional<T> try_take() {
    std::lock_guard<std::mutex> lk(m_);
    return take_locked();
  }

  // Idempotent. Unblocks all take() waiters; later puts are ignored.
  void stop() {
    {
      std::lock_guard<std::mutex> lk(m_);
      stopped_ = true;
    }
    cv_.notify_all();
  }

  bool stopped() const {
    std::lock_guard<std::mutex> lk(m_);
    return stopped_;
  }
  std::uint64_t puts() const {
    std::lock_guard<std::mutex> lk(m_);
    return puts_;
  }
  std::uint64_t dropped() const {
    std::lock_guard<std::mutex> lk(m_);
    return dropped_;
  }
  std::uint64_t taken() const {
    std::lock_guard<std::mutex> lk(m_);
    return taken_;
  }

 private:
  std::optional<T> take_locked() {
    if (stopped_ || !value_.has_value()) return std::nullopt;
    std::optional<T> out = std::move(value_);
    value_.reset();
    ++taken_;
    return out;
  }

  mutable std::mutex m_;
  std::condition_variable cv_;
  std::optional<T> value_;
  bool stopped_ = false;
  std::uint64_t puts_ = 0;
  std::uint64_t dropped_ = 0;
  std::uint64_t taken_ = 0;
};

}  // namespace itu
