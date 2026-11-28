// EventFifo<T> — lossless, bounded FIFO for operator events (deadman / estop /
// reset edges), APP_LOOP_AND_IPC.md §5.4. Unlike LatestSlot it never drops a
// queued event: a reset or estop edge must not be lost. When full, the NEW
// event is refused and on_overflow fires (the app wires it to
// SafetyLayer::trigger_estop("event overflow")), so an overflow fails closed.
#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <iterator>
#include <mutex>
#include <utility>
#include <vector>

namespace itu {

inline constexpr std::size_t kEventFifoCapacity = 256;

template <class T>
class EventFifo {
 public:
  // on_overflow is called outside the FIFO lock, from the pushing thread,
  // once per refused event. It must not push into this FIFO.
  explicit EventFifo(std::function<void()> on_overflow = {},
                     std::size_t capacity = kEventFifoCapacity)
      : on_overflow_(std::move(on_overflow)), capacity_(capacity > 0 ? capacity : 1) {}

  // true when queued. false when full: nothing already queued is dropped, the
  // overflow latch is set and on_overflow runs.
  bool push(T v) {
    {
      std::lock_guard<std::mutex> lk(m_);
      if (q_.size() < capacity_) {
        q_.push_back(std::move(v));
        return true;
      }
      ++overflows_;
      overflowed_ = true;
    }
    if (on_overflow_) on_overflow_();
    return false;
  }

  // Non-blocking: removes and returns every queued event, oldest first.
  std::vector<T> drain() {
    std::lock_guard<std::mutex> lk(m_);
    std::vector<T> out(std::make_move_iterator(q_.begin()), std::make_move_iterator(q_.end()));
    q_.clear();
    return out;
  }

  std::size_t size() const {
    std::lock_guard<std::mutex> lk(m_);
    return q_.size();
  }
  std::size_t capacity() const { return capacity_; }
  // Latched: stays true once any push was refused (draining does not clear it).
  bool overflowed() const {
    std::lock_guard<std::mutex> lk(m_);
    return overflowed_;
  }
  std::uint64_t overflow_count() const {
    std::lock_guard<std::mutex> lk(m_);
    return overflows_;
  }

 private:
  mutable std::mutex m_;
  std::deque<T> q_;
  std::function<void()> on_overflow_;
  std::size_t capacity_;
  bool overflowed_ = false;
  std::uint64_t overflows_ = 0;
};

}  // namespace itu
