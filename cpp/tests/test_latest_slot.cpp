// LatestSlot<T>: drop-oldest single slot, counters, stop() unblocks waiters.
#include "itu/latest_slot.hpp"
#include "itu/frame_source.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <chrono>
#include <thread>

using itu::LatestSlot;

TEST(LatestSlot, TakeReturnsValueThenEmpty) {
  LatestSlot<int> s;
  EXPECT_FALSE(s.try_take().has_value());
  EXPECT_TRUE(s.put(7));
  auto v = s.try_take();
  ASSERT_TRUE(v.has_value());
  EXPECT_EQ(*v, 7);
  EXPECT_FALSE(s.try_take().has_value());
  EXPECT_EQ(s.puts(), 1u);
  EXPECT_EQ(s.taken(), 1u);
  EXPECT_EQ(s.dropped(), 0u);
}

TEST(LatestSlot, NewValueReplacesUntakenOneAndCountsDrop) {
  LatestSlot<int> s;
  s.put(1);
  s.put(2);
  s.put(3);
  EXPECT_EQ(s.dropped(), 2u);
  auto v = s.take(0.0);
  ASSERT_TRUE(v.has_value());
  EXPECT_EQ(*v, 3);  // newest wins
  s.put(4);          // slot was empty: not a drop
  EXPECT_EQ(s.dropped(), 2u);
  EXPECT_EQ(s.puts(), 4u);
  EXPECT_EQ(s.taken(), 1u);
}

TEST(LatestSlot, TakeTimesOutWithNullopt) {
  LatestSlot<int> s;
  const auto t0 = std::chrono::steady_clock::now();
  EXPECT_FALSE(s.take(0.02).has_value());
  EXPECT_GE(std::chrono::steady_clock::now() - t0, std::chrono::milliseconds(15));
}

TEST(LatestSlot, TakeWakesOnPutFromAnotherThread) {
  LatestSlot<int> s;
  std::thread producer([&] {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    s.put(42);
  });
  auto v = s.take(5.0);
  producer.join();
  ASSERT_TRUE(v.has_value());
  EXPECT_EQ(*v, 42);
}

TEST(LatestSlot, StopUnblocksWaitersAndRejectsPuts) {
  LatestSlot<int> s;
  std::atomic<int> returned{0};
  std::atomic<int> got_value{0};
  std::thread a([&] {
    if (s.take(10.0).has_value()) ++got_value;
    ++returned;
  });
  std::thread b([&] {
    if (s.take(10.0).has_value()) ++got_value;
    ++returned;
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  const auto t0 = std::chrono::steady_clock::now();
  s.stop();
  a.join();
  b.join();
  EXPECT_LT(std::chrono::steady_clock::now() - t0, std::chrono::seconds(2));
  EXPECT_EQ(returned.load(), 2);
  EXPECT_EQ(got_value.load(), 0);
  EXPECT_TRUE(s.stopped());
  EXPECT_FALSE(s.put(1));
  EXPECT_FALSE(s.take(0.0).has_value());
  s.stop();  // idempotent
}

TEST(LatestSlot, FloodProducerAccountsForEveryPut) {
  LatestSlot<int> s;
  constexpr int kN = 5000;
  std::atomic<bool> done{false};
  int last = -1;
  bool increasing = true;
  std::thread producer([&] {
    for (int i = 0; i < kN; ++i) s.put(i);
    done = true;
  });
  for (;;) {
    auto v = s.take(0.001);
    if (!v) {
      if (done.load()) break;  // anything put before done is drained below
      continue;
    }
    if (*v <= last) increasing = false;
    last = *v;
  }
  producer.join();
  while (auto v = s.try_take()) {
    if (*v <= last) increasing = false;
    last = *v;
  }
  EXPECT_TRUE(increasing);  // drop-oldest never reorders
  EXPECT_EQ(s.puts(), static_cast<std::uint64_t>(kN));
  EXPECT_EQ(s.taken() + s.dropped(), s.puts());
}

// hw-safety re-review #4 F2: operator_reacquired is sticky across a replaced,
// untaken frame.
TEST(LatestSlot, FrameItemOperatorReacquiredIsSticky) {
  itu::LatestSlot<itu::FrameItem> slot;
  itu::FrameItem a, b;
  a.frame.operator_reacquired = true;
  slot.put(a);
  slot.put(b);  // replaces a before anyone took it
  const auto got = slot.try_take();
  ASSERT_TRUE(got);
  EXPECT_TRUE(got->frame.operator_reacquired);
  slot.put(itu::FrameItem{});
  EXPECT_FALSE(slot.try_take()->frame.operator_reacquired);  // consumed, not sticky forever
}
