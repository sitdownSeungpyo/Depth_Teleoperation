// EventFifo<T>: lossless order, bounded at 256, overflow -> callback that
// latches E-stop (wired to a real SafetyLayer here).
#include "itu/capture_publisher.hpp"
#include "itu/event_fifo.hpp"
#include "itu/frame_source.hpp"
#include "itu/safety.hpp"

#include "log_capture.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <thread>
#include <vector>

using namespace itu;

TEST(EventFifo, DefaultCapacityIs256) {
  EventFifo<int> f;
  EXPECT_EQ(f.capacity(), 256u);
  EXPECT_EQ(kEventFifoCapacity, 256u);
}

TEST(EventFifo, KeepsEveryEventInOrder) {
  EventFifo<OperatorEvent> f;
  for (int i = 0; i < 256; ++i)
    ASSERT_TRUE(f.push(OperatorEvent{i % 2 ? "deadman" : "reset", i % 3 == 0, i * 0.01}));
  EXPECT_EQ(f.size(), 256u);
  const auto out = f.drain();
  ASSERT_EQ(out.size(), 256u);
  for (int i = 0; i < 256; ++i) {
    EXPECT_EQ(out[static_cast<std::size_t>(i)].key, i % 2 ? "deadman" : "reset");
    EXPECT_EQ(out[static_cast<std::size_t>(i)].pressed, i % 3 == 0);
    EXPECT_DOUBLE_EQ(out[static_cast<std::size_t>(i)].t, i * 0.01);
  }
  EXPECT_EQ(f.size(), 0u);
  EXPECT_TRUE(f.drain().empty());
  EXPECT_FALSE(f.overflowed());
}

TEST(EventFifo, OverflowRefusesNewEventKeepsQueuedAndCallsBack) {
  int calls = 0;
  EventFifo<int> f([&] { ++calls; }, 4);
  for (int i = 0; i < 4; ++i) ASSERT_TRUE(f.push(i));
  EXPECT_FALSE(f.push(99));
  EXPECT_FALSE(f.push(100));
  EXPECT_EQ(calls, 2);
  EXPECT_TRUE(f.overflowed());
  EXPECT_EQ(f.overflow_count(), 2u);
  const auto out = f.drain();
  EXPECT_EQ(out, (std::vector<int>{0, 1, 2, 3}));  // nothing queued was dropped
  EXPECT_TRUE(f.push(5));                           // room again after drain
  EXPECT_TRUE(f.overflowed());                      // latch survives the drain
}

TEST(EventFifo, OverflowLatchesSafetyEstop) {
  test_support::LogCapture logs;
  double now = 0.0;
  CapturePublisher pub([&] { return now; });
  SafetyConfig cfg;
  cfg.watchdog_thread = false;
  cfg.allow_without_deadman = true;
  SafetyLayer safety(&pub, cfg, nullptr, [&] { return now; });
  EventFifo<OperatorEvent> f([&] { safety.trigger_estop("event overflow"); });
  for (std::size_t i = 0; i < f.capacity(); ++i) ASSERT_TRUE(f.push({"deadman", true, 0.0}));
  EXPECT_FALSE(safety.estopped());
  EXPECT_FALSE(f.push({"reset", true, 0.0}));
  EXPECT_TRUE(safety.estopped());
  EXPECT_EQ(pub.estop_calls(), 1);
  EXPECT_GE(logs.count(LogLevel::Error, "event overflow") + logs.count(LogLevel::Warn, "event overflow"), 1);
}

TEST(EventFifo, ConcurrentProducersLoseNothing) {
  EventFifo<int> f({}, 100000);
  constexpr int kPerThread = 2000;
  std::vector<std::thread> producers;
  for (int p = 0; p < 4; ++p)
    producers.emplace_back([&f, p] {
      for (int i = 0; i < kPerThread; ++i) f.push(p * kPerThread + i);
    });
  std::vector<int> got;
  std::atomic<bool> stop{false};
  std::thread consumer([&] {
    while (!stop.load()) {
      auto d = f.drain();
      got.insert(got.end(), d.begin(), d.end());
    }
  });
  for (auto& t : producers) t.join();
  stop = true;
  consumer.join();
  auto rest = f.drain();
  got.insert(got.end(), rest.begin(), rest.end());
  ASSERT_EQ(got.size(), static_cast<std::size_t>(4 * kPerThread));
  // Per-producer order is kept.
  std::vector<int> last(4, -1);
  for (int v : got) {
    const int p = v / kPerThread;
    EXPECT_GT(v, last[static_cast<std::size_t>(p)]);
    last[static_cast<std::size_t>(p)] = v;
  }
}
