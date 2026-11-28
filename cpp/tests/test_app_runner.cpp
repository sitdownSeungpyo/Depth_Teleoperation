// AppRunner — threaded app loop, shutdown order and timing (APP_LOOP_AND_IPC.md
// §5.4, §5.6, §7 P4.5). These tests run on the wall clock. Windows: AppRunner
// raises the timer resolution to 1 ms (timeBeginPeriod) while running, so the
// bounds below are a few ms of scheduling slack on top of the design limits,
// not multiples of the default 15.6 ms tick.
#include "itu/app_runner.hpp"
#include "itu/config.hpp"
#include "itu/event_fifo.hpp"
#include "itu/interpolating_publisher.hpp"
#include "itu/latest_slot.hpp"
#include "itu/mock_publisher.hpp"
#include "itu/replay_source.hpp"
#include "itu/stop_signal.hpp"

#include "log_capture.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <tlhelp32.h>
#endif

namespace {

using itu::AppConfig;
using itu::AppHooks;
using itu::AppRunner;
using itu::LogLevel;
using itu::StepResult;
using itu::StopReason;
using itu::test_support::LogCapture;
using Clock = std::chrono::steady_clock;

const std::string kRepo = GOLDEN_REPO_ROOT;

YAML::Node default_cfg() { return itu::load_config(kRepo + "/config/default.yaml"); }

itu::ReplayData arm_circle(std::size_t max_lines = 0) {
  if (max_lines == 0) return itu::load_replay(kRepo + "/tests/fixtures/arm_circle.jsonl");
  std::ifstream f(kRepo + "/tests/fixtures/arm_circle.jsonl", std::ios::binary);
  std::stringstream ss;
  std::string line;
  for (std::size_t i = 0; i < max_lines && std::getline(f, line); ++i) ss << line << '\n';
  return itu::parse_replay(ss);
}

double seconds_since(Clock::time_point t0) {
  return std::chrono::duration<double>(Clock::now() - t0).count();
}

// MockPublisher that records when (perf_now_seconds) the E-stop latched.
class EstopTimingPublisher : public itu::MockPublisher {
 public:
  EstopTimingPublisher() : itu::MockPublisher(100, 1000) {}
  void on_estop() override {
    std::lock_guard<std::mutex> lk(m_);
    if (!estop_t_) estop_t_ = itu::perf_now_seconds();
  }
  std::optional<double> estop_t() const {
    std::lock_guard<std::mutex> lk(m_);
    return estop_t_;
  }

 private:
  mutable std::mutex m_;
  std::optional<double> estop_t_;
};

class FailingStartPublisher : public itu::MockPublisher {
 public:
  void start() override { throw std::runtime_error("publisher start failed (injected)"); }
};

std::unique_ptr<AppRunner> make_replay_runner(std::unique_ptr<itu::Publisher> pub, bool loop = true,
                                              AppHooks hooks = {},
                                              itu::ReplayData data = arm_circle()) {
  AppConfig ac;
  ac.cfg = default_cfg();
  ac.publisher_kind = "mock";
  ac.with_hotkey = false;  // allow_without_deadman: commands flow (sim/CI)
  return std::make_unique<AppRunner>(
      std::move(ac), std::move(pub),
      [&](std::function<void()> on_overflow) {
        return std::make_unique<itu::ReplaySource>(
            std::move(data), itu::ReplaySource::Pacing::Realtime, std::move(on_overflow), loop);
      },
      std::move(hooks));
}

int estop_logs(const LogCapture& log) { return log.count(LogLevel::Warn, "E-STOP triggered"); }

#ifdef _WIN32
int process_thread_count() {
  const DWORD pid = GetCurrentProcessId();
  HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
  if (snap == INVALID_HANDLE_VALUE) return -1;
  THREADENTRY32 te{};
  te.dwSize = sizeof(te);
  int n = 0;
  if (Thread32First(snap, &te)) {
    do {
      if (te.th32OwnerProcessID == pid) ++n;
    } while (Thread32Next(snap, &te));
  }
  CloseHandle(snap);
  return n;
}
#endif

}  // namespace

TEST(AppRunner, RealtimeSoakShortRunsCleanly) {
  LogCapture log;
  auto runner = make_replay_runner(std::make_unique<itu::MockPublisher>(100, 1000));
  const itu::AppRunResult r = runner->run(nullptr, 3.0);
  EXPECT_EQ(r.reason, StopReason::Duration);
  EXPECT_FALSE(r.estopped);
  EXPECT_EQ(estop_logs(log), 0);
  // 30 fps for 3 s; calibration takes the first 30 frames (1 s).
  EXPECT_GE(r.stats.frames, 80u);
  EXPECT_GE(r.stats.cmds, 40u);
  EXPECT_EQ(r.stats.source_timeouts, 0u);
  EXPECT_EQ(log.count(LogLevel::Warn, "tracking loss"), 0);
}

TEST(AppRunner, EndOfReplayStopsTheRunner) {
  LogCapture log;
  // header-less v0: 45 frames = 1.5 s at 30 fps.
  auto runner = make_replay_runner(std::make_unique<itu::MockPublisher>(100, 1000), /*loop=*/false,
                                   {}, arm_circle(45));
  const auto t0 = Clock::now();
  const itu::AppRunResult r = runner->run(nullptr, 10.0);
  const double took = seconds_since(t0);
  EXPECT_EQ(r.reason, StopReason::EndOfSource);
  EXPECT_EQ(r.stats.frames, 45u);
  EXPECT_LT(took, 2.5);
  EXPECT_FALSE(r.estopped);
  EXPECT_EQ(estop_logs(log), 0);
}

// §7 P4.5: stop at a random time x20 -> clean, no watchdog / D8 E-stop logged
// during shutdown, stop() done in <= 1 s.
TEST(AppRunner, StopAtRandomTimeIsClean) {
  const unsigned seed = std::random_device{}();
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> when(0.02, 1.5);
  for (int k = 0; k < 20; ++k) {
    const double t_stop = when(rng);
    SCOPED_TRACE("seed " + std::to_string(seed) + " run " + std::to_string(k) + " stop at " +
                 std::to_string(t_stop) + " s");
    LogCapture log;
    auto runner = make_replay_runner(std::make_unique<itu::MockPublisher>(100, 1000));
    runner->start();
    std::this_thread::sleep_for(std::chrono::duration<double>(t_stop));
    const auto t0 = Clock::now();
    runner->request_stop();
    runner->stop();
    const double stop_s = seconds_since(t0);
    EXPECT_LE(stop_s, 1.0);
    EXPECT_LE(stop_s, runner->cycle_dt() + 0.1);  // control join <= cycle_dt (+ joins)
    EXPECT_EQ(runner->stop_reason(), StopReason::Requested);
    EXPECT_FALSE(runner->safety().estopped());
    EXPECT_EQ(estop_logs(log), 0);
    EXPECT_EQ(log.count(LogLevel::Warn, "tracking loss"), 0);
    EXPECT_EQ(runner->source().state(), itu::SourceState::Stopped);
    runner.reset();
  }
}

// test_app_shutdown: an exception thrown mid-run in the control thread ->
// E-stop("control error: ..."), clean ordered shutdown, no std::terminate.
TEST(AppRunner, ControlThreadExceptionLatchesEstopAndShutsDownCleanly) {
  LogCapture log;
  int frames = 0;
  AppHooks hooks;
  hooks.after_frame = [&frames](const StepResult&) {
    if (++frames == 40) throw std::runtime_error("injected failure");
  };
  auto runner = make_replay_runner(std::make_unique<itu::MockPublisher>(100, 1000), true, hooks);
  const auto t0 = Clock::now();
  const itu::AppRunResult r = runner->run(nullptr, 10.0);
  EXPECT_LT(seconds_since(t0), 3.0);  // 40 frames at 30 fps, then shutdown
  EXPECT_EQ(r.reason, StopReason::ControlError);
  EXPECT_EQ(r.error, "injected failure");
  EXPECT_TRUE(r.estopped);
  EXPECT_EQ(log.count(LogLevel::Warn, "E-STOP triggered (control error: injected failure)"), 1);
  EXPECT_EQ(log.count(LogLevel::Error, "control loop failed: injected failure"), 1);
  EXPECT_EQ(estop_logs(log), 1);  // no second (watchdog) E-stop logged
  EXPECT_EQ(runner->source().state(), itu::SourceState::Stopped);
  EXPECT_EQ(r.stats.frames, 40u);
}

TEST(AppRunner, DestructorWithoutStopJoinsEveryThread) {
#ifdef _WIN32
  const int before = process_thread_count();
#endif
  {
    LogCapture log;
    auto runner = make_replay_runner(std::make_unique<itu::MockPublisher>(100, 1000));
    runner->start();
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    const auto t0 = Clock::now();
    runner.reset();  // no stop(): the destructor must stop + join, not terminate
    EXPECT_LE(seconds_since(t0), 1.0);
    EXPECT_EQ(estop_logs(log), 0);
  }
#ifdef _WIN32
  // No thread leak: back to the baseline (OS worker threads may take a moment
  // to retire; allow 1 s).
  int after = process_thread_count();
  for (int i = 0; i < 100 && after > before; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    after = process_thread_count();
  }
  EXPECT_LE(after, before);
#endif
}

TEST(AppRunner, FailedStartUnwindsWhatWasStarted) {
  LogCapture log;
  auto runner = make_replay_runner(std::make_unique<FailingStartPublisher>());
  EXPECT_THROW(runner->start(), std::runtime_error);
  // The source was started before safety; it must be stopped again.
  EXPECT_EQ(runner->source().state(), itu::SourceState::Stopped);
  runner->stop();  // idempotent no-op
  runner.reset();
}

// §7 P4.5: a control thread stalled 200 ms -> E-stop("watchdog") within
// cycle_dt * watchdog_factor (133 ms with default.yaml) + 1 watchdog tick.
TEST(AppRunner, StalledControlThreadTripsWatchdog) {
  LogCapture log;
  auto pub = std::make_unique<EstopTimingPublisher>();
  EstopTimingPublisher* p = pub.get();
  std::atomic<double> stall_t{0.0};
  int cmds = 0;
  bool stalled = false;
  AppHooks hooks;
  hooks.after_frame = [&](const StepResult& res) {
    if (res.stage != StepResult::Stage::Cmd || stalled || ++cmds < 5) return;
    stalled = true;
    stall_t = itu::perf_now_seconds();  // the last safety.update() was just before
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
  };
  auto runner = make_replay_runner(std::move(pub), true, hooks);
  const YAML::Node cfg = default_cfg();
  const double cycle_dt = runner->cycle_dt();
  const double limit = cycle_dt * cfg["safety"]["watchdog_factor"].as<int>();
  ASSERT_NEAR(limit, 4.0 / 30.0, 1e-12);
  runner->start();
  ASSERT_TRUE([&] {
    for (int i = 0; i < 400 && !p->estop_t(); ++i)
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    return p->estop_t().has_value();
  }());
  runner->request_stop();
  runner->stop();
  ASSERT_TRUE(stalled);
  const double latency = *p->estop_t() - stall_t.load();
  RecordProperty("watchdog_latency_ms", std::to_string(latency * 1e3));
  EXPECT_GE(latency, limit - 0.002);
  // limit + one watchdog period + 15 ms scheduling slack.
  EXPECT_LE(latency, limit + cycle_dt + 0.015);
  EXPECT_EQ(log.count(LogLevel::Warn, "E-STOP triggered (watchdog)"), 1);
  EXPECT_EQ(estop_logs(log), 1);
}

namespace {

// Test source: frames as fast as the producer can sleep (~2 kHz) into a
// LatestSlot, and `events_total` operator events at 1 kHz into an EventFifo.
class FloodSource : public itu::FrameSource {
 public:
  FloodSource(std::vector<itu::FrameItem> frames, int events_total,
              std::function<void()> on_overflow)
      : frames_(std::move(frames)), events_total_(events_total), fifo_(std::move(on_overflow)) {}
  ~FloodSource() override { stop(); }

  void start() override {
    state_ = itu::SourceState::Ready;
    thread_ = std::thread([this] { produce(); });
  }
  void stop() override {
    stop_ = true;
    if (thread_.joinable()) thread_.join();
    slot_.stop();
    state_ = itu::SourceState::Stopped;
  }
  std::optional<itu::FrameItem> next_frame(double timeout_s) override {
    return slot_.take(timeout_s);
  }
  std::vector<itu::OperatorEvent> drain_events() override { return fifo_.drain(); }
  itu::SourceState state() const override { return state_.load(); }

  int events_pushed() const { return pushed_.load(); }
  std::uint64_t frames_put() const { return slot_.puts(); }
  std::uint64_t overflows() const { return fifo_.overflow_count(); }
  bool events_done() const { return pushed_.load() == events_total_; }

 private:
  void produce() {
    const auto t0 = Clock::now();
    std::uint64_t n = 0;
    while (!stop_) {
      const double t = seconds_since(t0);
      itu::FrameItem f = frames_[n % frames_.size()];
      f.frame.timestamp = static_cast<double>(n) * 5e-4;  // strictly increasing
      f.frame_id = n++;
      slot_.put(std::move(f));
      // 1 kHz events: catch up to t * 1000 (lossless; never skipped).
      while (pushed_.load() < events_total_ && pushed_.load() < static_cast<int>(t * 1000.0)) {
        const int i = pushed_.load();
        fifo_.push({"reset", i % 2 == 0, static_cast<double>(i)});  // t = sequence number
        ++pushed_;
      }
      std::this_thread::sleep_for(std::chrono::microseconds(500));
    }
  }

  std::vector<itu::FrameItem> frames_;
  int events_total_;
  itu::LatestSlot<itu::FrameItem> slot_;
  itu::EventFifo<itu::OperatorEvent> fifo_;
  std::atomic<bool> stop_{false};
  std::atomic<int> pushed_{0};
  std::atomic<itu::SourceState> state_{itu::SourceState::Connecting};
  std::thread thread_;
};

std::vector<itu::FrameItem> arm_circle_frames() {
  std::vector<itu::FrameItem> out;
  for (const auto& it : arm_circle().items)
    if (it.kind == itu::ReplayItem::Kind::Frame) out.push_back(it.frame);
  return out;
}

}  // namespace

// §7 P4.5: events injected at 1 kHz during a frame flood -> none lost, in order.
TEST(AppRunner, EventsAt1kHzDuringFrameFloodAreNotLost) {
  LogCapture log;
  constexpr int kEvents = 2000;
  std::vector<double> seen;  // written by the control thread only, read after stop()
  AppHooks hooks;
  hooks.after_event = [&seen](const itu::OperatorEvent& e) { seen.push_back(e.t); };
  FloodSource* src = nullptr;
  AppConfig ac;
  ac.cfg = default_cfg();
  ac.with_hotkey = true;  // events drive a ScriptedHotkey (reset edges -> reset_estop)
  auto runner = std::make_unique<AppRunner>(
      std::move(ac), std::make_unique<itu::MockPublisher>(100, 1000),
      [&](std::function<void()> on_overflow) {
        auto s = std::make_unique<FloodSource>(arm_circle_frames(), kEvents, std::move(on_overflow));
        src = s.get();
        return s;
      },
      hooks);
  runner->start();
  for (int i = 0; i < 500 && !src->events_done(); ++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  ASSERT_TRUE(src->events_done());
  // Let the control thread drain the tail (it drains at every wake-up, <= cycle_dt).
  for (int i = 0; i < 100 && runner->stats().events < static_cast<std::uint64_t>(kEvents); ++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  runner->request_stop();
  runner->stop();
  const itu::AppStats st = runner->stats();
  EXPECT_EQ(st.events, static_cast<std::uint64_t>(kEvents));
  EXPECT_EQ(src->overflows(), 0u);
  ASSERT_EQ(seen.size(), static_cast<std::size_t>(kEvents));
  for (int i = 0; i < kEvents; ++i) ASSERT_EQ(seen[static_cast<std::size_t>(i)], i) << "order";
  EXPECT_GE(src->frames_put(), 1000u);  // it was a flood (>= 0.5 kHz for 2 s)
  EXPECT_GE(st.frames, 50u);
  EXPECT_FALSE(runner->safety().estopped());
  EXPECT_EQ(estop_logs(log), 0);
}

TEST(AppRunner, EventFifoOverflowLatchesEstop) {
  LogCapture log;
  // More events at t = 0 than the FIFO holds. They sort before the t = 0 frame,
  // so the pacing thread pushes all of them before the control thread's first
  // wake-up (it waits for that frame): the real FIFO overflows.
  std::ifstream f(kRepo + "/tests/fixtures/arm_circle.jsonl", std::ios::binary);
  std::stringstream ss;
  std::string line;
  for (int i = 0; i < 10 && std::getline(f, line); ++i) ss << line << '\n';
  for (std::size_t i = 0; i < itu::kEventFifoCapacity + 10; ++i)
    ss << R"({"event": "deadman", "pressed": )" << (i % 2 == 0 ? "true" : "false")
       << R"(, "t": 0.0})" << '\n';
  itu::ReplayData data = itu::parse_replay(ss);
  AppConfig ac;
  ac.cfg = default_cfg();
  ac.with_hotkey = true;
  auto runner = std::make_unique<AppRunner>(
      std::move(ac), std::make_unique<itu::MockPublisher>(100, 1000),
      [&](std::function<void()> on_overflow) {
        return std::make_unique<itu::ReplaySource>(std::move(data),
                                                   itu::ReplaySource::Pacing::Realtime,
                                                   std::move(on_overflow));
      });
  const itu::AppRunResult r = runner->run(nullptr, 5.0);
  EXPECT_TRUE(r.estopped);
  EXPECT_EQ(runner->safety().estop_reason(), "event overflow");
  EXPECT_EQ(log.count(LogLevel::Warn, "E-STOP triggered (event overflow)"), 1);
}

// Code review #1: an estop event after the last frame is applied before the
// run ends at EOF (lockstep parity).
TEST(AppRunner, TrailingEstopAfterLastFrameIsLatchedAtEndOfSource) {
  LogCapture log;
  std::ifstream f(kRepo + "/tests/fixtures/arm_circle.jsonl", std::ios::binary);
  std::stringstream ss;
  std::string line;
  for (int i = 0; i < 15 && std::getline(f, line); ++i) ss << line << '\n';
  ss << R"({"event": "estop", "pressed": true, "t": 0.6})" << '\n';  // last frame t = 14/30
  itu::ReplayData data = itu::parse_replay(ss);
  ASSERT_EQ(data.items.back().kind, itu::ReplayItem::Kind::Event);
  AppConfig ac;
  ac.cfg = default_cfg();
  ac.with_hotkey = true;
  AppRunner runner(std::move(ac), std::make_unique<itu::MockPublisher>(100, 1000),
                   [&](std::function<void()> on_overflow) {
                     return std::make_unique<itu::ReplaySource>(
                         std::move(data), itu::ReplaySource::Pacing::Realtime,
                         std::move(on_overflow), false);
                   });
  const itu::AppRunResult r = runner.run(nullptr, 5.0);
  EXPECT_EQ(r.reason, StopReason::EndOfSource);
  EXPECT_EQ(r.stats.events, 1u);
  EXPECT_TRUE(r.estopped);
  EXPECT_EQ(runner.safety().estop_reason(), "estop hotkey");
}

// Code review #4: stop() from the control thread throws at once, even while
// another thread is inside stop() (holding the lifecycle mutex, joining).
TEST(AppRunner, StopFromControlThreadThrowsWhileMainIsStopping) {
  std::atomic<bool> in_hook{false}, main_stopping{false}, threw{false};
  AppRunner* self = nullptr;
  AppHooks hooks;
  hooks.after_frame = [&](const StepResult&) {
    if (in_hook.exchange(true)) return;
    const auto t0 = Clock::now();
    while (!main_stopping.load() && seconds_since(t0) < 2.0) std::this_thread::yield();
    std::this_thread::sleep_for(std::chrono::milliseconds(50));  // main is in stop() now
    try {
      self->stop();
    } catch (const std::logic_error&) {
      threw = true;
    }
  };
  auto runner = make_replay_runner(std::make_unique<itu::MockPublisher>(100, 1000), true, hooks);
  self = runner.get();
  runner->start();
  ASSERT_TRUE([&] {
    const auto t0 = Clock::now();
    while (!in_hook.load() && seconds_since(t0) < 3.0) std::this_thread::yield();
    return in_hook.load();
  }());
  main_stopping = true;
  const auto t0 = Clock::now();
  runner->stop();
  EXPECT_LT(seconds_since(t0), 2.0) << "no deadlock";
  EXPECT_TRUE(threw.load());
}

// hw-safety re-review #3: the control thread's id is cleared when it exits.
TEST(AppRunner, StopAfterTheControlThreadEndedNeverThrows) {
  auto runner = make_replay_runner(std::make_unique<itu::MockPublisher>(100, 1000), false, {},
                                   arm_circle(10));
  runner->start();
  ASSERT_TRUE(runner->wait_finished(5.0));  // EOF: control thread returned
  EXPECT_NO_THROW(runner->stop());
}

// hw-safety re-review #2: no slew limiter -> refused for non-sim publishers.
TEST(AppRunner, NonSimPublisherRejectsDisabledSlewLimiter) {
  auto make = [](const std::string& kind, double v) {
    AppConfig ac;
    ac.cfg = default_cfg();
    ac.cfg["safety"]["max_output_velocity_rad_s"] = v;
    ac.publisher_kind = kind;
    return std::make_unique<AppRunner>(std::move(ac), std::make_unique<itu::MockPublisher>(),
                                       [](std::function<void()> on_overflow) {
                                         return std::make_unique<itu::ReplaySource>(
                                             arm_circle(), itu::ReplaySource::Pacing::Realtime,
                                             std::move(on_overflow));
                                       });
  };
  for (double v : {0.0, -1.0, std::numeric_limits<double>::quiet_NaN()}) {
    SCOPED_TRACE(v);
    EXPECT_THROW(make("udp", v), std::invalid_argument);
  }
  LogCapture log;
  EXPECT_NO_THROW(make("mock", 0.0));  // sim keeps it, loudly
  EXPECT_EQ(log.count(LogLevel::Warn, "output slew limiter DISABLED"), 1);
  EXPECT_NO_THROW(make("udp", 3.0));
}

TEST(AppRunner, RejectsZeroLoopRate) {
  AppConfig ac;
  ac.cfg = default_cfg();
  ac.cfg["main"]["loop_rate_hz"] = 0;
  EXPECT_THROW(AppRunner(std::move(ac), std::make_unique<itu::MockPublisher>(),
                         [](std::function<void()> on_overflow) {
                           return std::make_unique<itu::ReplaySource>(
                               arm_circle(), itu::ReplaySource::Pacing::Realtime,
                               std::move(on_overflow));
                         }),
               std::invalid_argument);
}

TEST(AppRunner, RejectsLockstepSource) {
  AppConfig ac;
  ac.cfg = default_cfg();
  EXPECT_THROW(AppRunner(std::move(ac), std::make_unique<itu::MockPublisher>(),
                         [](std::function<void()>) {
                           return std::make_unique<itu::ReplaySource>(arm_circle());
                         }),
               std::invalid_argument);
}

TEST(ReplaySourceLoop, RealtimeLoopShiftsTimeAndKeepsRunning) {
  itu::ReplaySource src(arm_circle(3), itu::ReplaySource::Pacing::Realtime, {}, /*loop=*/true);
  const double period = src.loop_period();
  // 3 frames at t = 0, 1/30, 2/30 (v0, no fps) -> period = 2/30 + 1/30.
  EXPECT_NEAR(period, 3.0 / 30.0, 1e-12);
  src.start();
  std::vector<double> ts;
  const auto t0 = Clock::now();
  while (ts.size() < 7 && seconds_since(t0) < 2.0)
    if (auto f = src.next_frame(0.2)) ts.push_back(f->frame.timestamp);
  src.stop();
  ASSERT_EQ(ts.size(), 7u);
  for (std::size_t i = 1; i < ts.size(); ++i) EXPECT_GT(ts[i], ts[i - 1]);
  EXPECT_NEAR(ts[3], period, 1e-12);
  EXPECT_NEAR(ts[6], 2.0 * period, 1e-12);
}

// ---- Deadman default by publisher kind -------------------------------------

namespace {

// Mock that reports zero pose feedback for every safe_pose joint, so a
// require_reference (non-sim) safety config can send.
class FeedbackMockPublisher : public itu::MockPublisher {
 public:
  explicit FeedbackMockPublisher(itu::JointMap fb) : itu::MockPublisher(100, 1000), fb_(std::move(fb)) {}
  std::optional<itu::JointMap> joint_state_feedback() override { return fb_; }

 private:
  itu::JointMap fb_;
};

struct DeadmanRun {
  bool deadman_required = false;
  std::size_t emitted = 0;
  std::uint64_t cmds = 0;
  int no_deadman_override_warnings = 0;
};

DeadmanRun run_kind(const std::string& kind, bool allow_no_deadman) {
  LogCapture log;
  const YAML::Node cfg = default_cfg();
  itu::JointMap fb;
  for (const auto& kv : cfg["safety"]["safe_pose"]) fb[kv.first.as<std::string>()] = 0.0;
  auto pub = std::make_unique<FeedbackMockPublisher>(fb);
  FeedbackMockPublisher* p = pub.get();
  AppConfig ac;
  ac.cfg = cfg;
  ac.publisher_kind = kind;
  ac.with_hotkey = false;  // arm_circle has no operator events
  ac.allow_no_deadman = allow_no_deadman;
  AppRunner runner(std::move(ac), std::move(pub), [](std::function<void()> on_overflow) {
    return std::make_unique<itu::ReplaySource>(arm_circle(), itu::ReplaySource::Pacing::Realtime,
                                               std::move(on_overflow), true);
  });
  DeadmanRun out;
  out.deadman_required = runner.deadman_required();
  const itu::AppRunResult r = runner.run(nullptr, 2.0);  // calibration 1 s, then cmds
  out.emitted = p->history().size();
  out.cmds = r.stats.cmds;
  out.no_deadman_override_warnings =
      log.count(LogLevel::Warn, "--allow-no-deadman: commands flow to NON-SIM publisher");
  EXPECT_FALSE(r.estopped);
  EXPECT_EQ(estop_logs(log), 0);
  return out;
}

}  // namespace

TEST(AppRunnerDeadman, NonSimPublisherWithoutFlagKeepsDeadmanRequired) {
  EXPECT_FALSE(itu::is_sim_publisher("udp"));
  EXPECT_FALSE(itu::is_sim_publisher("dynamixel"));
  const DeadmanRun r = run_kind("udp", /*allow_no_deadman=*/false);
  EXPECT_TRUE(r.deadman_required);
  EXPECT_GT(r.cmds, 10u);      // the pipeline produced commands ...
  EXPECT_EQ(r.emitted, 0u);    // ... but nothing reached the publisher (deadman not held)
  EXPECT_EQ(r.no_deadman_override_warnings, 0);
}

TEST(AppRunnerDeadman, NonSimPublisherWithExplicitFlagFlowsWithLoudWarning) {
  const DeadmanRun r = run_kind("udp", /*allow_no_deadman=*/true);
  EXPECT_FALSE(r.deadman_required);
  EXPECT_GT(r.cmds, 10u);
  EXPECT_GT(r.emitted, 0u);
  EXPECT_EQ(r.no_deadman_override_warnings, 1);
}

TEST(AppRunnerDeadman, SimPublisherKeepsImplicitAllow) {
  EXPECT_TRUE(itu::is_sim_publisher("mock"));
  EXPECT_TRUE(itu::is_sim_publisher("mujoco"));
  const DeadmanRun r = run_kind("mock", /*allow_no_deadman=*/false);
  EXPECT_FALSE(r.deadman_required);
  EXPECT_GT(r.emitted, 0u);
  EXPECT_EQ(r.no_deadman_override_warnings, 0);
}

// ---- Scripted operator events vs publisher kind ----------------------------

namespace {

struct ScriptedRun {
  std::size_t emitted = 0;
  std::uint64_t events = 0;
  std::uint64_t rejected = 0;
  bool estopped = false;
  std::string estop_reason;
  int rejected_warnings = 0;
  int opt_in_warnings = 0;
  int fault_reset_refusals = 0;
  int deadman_reset_refusals = 0;
};

// The first 45 arm_circle frames (1.5 s at 30 fps, no --loop) plus `events`
// (JSONL event lines; the parser orders them by t). pre_latch: E-stop reason
// latched before start() (non-empty).
ScriptedRun run_scripted(const std::string& kind, bool allow_scripted,
                         const std::vector<std::string>& events,
                         const std::string& pre_latch = {}) {
  LogCapture log;
  std::ifstream f(kRepo + "/tests/fixtures/arm_circle.jsonl", std::ios::binary);
  std::stringstream ss;
  std::string line;
  for (int i = 0; i < 45 && std::getline(f, line); ++i) ss << line << '\n';
  for (const auto& e : events) ss << e << '\n';
  itu::ReplayData data = itu::parse_replay(ss);

  const YAML::Node cfg = default_cfg();
  itu::JointMap fb;
  for (const auto& kv : cfg["safety"]["safe_pose"]) fb[kv.first.as<std::string>()] = 0.0;
  auto pub = std::make_unique<FeedbackMockPublisher>(fb);
  FeedbackMockPublisher* p = pub.get();
  AppConfig ac;
  ac.cfg = cfg;
  ac.publisher_kind = kind;
  ac.with_hotkey = true;  // the replay has operator events (itu_replay's rule)
  ac.allow_scripted_operator = allow_scripted;
  AppRunner runner(std::move(ac), std::move(pub), [&](std::function<void()> on_overflow) {
    return std::make_unique<itu::ReplaySource>(std::move(data), itu::ReplaySource::Pacing::Realtime,
                                               std::move(on_overflow), false);
  });
  if (!pre_latch.empty()) runner.safety().trigger_estop(pre_latch);
  const itu::AppRunResult r = runner.run(nullptr, 10.0);
  EXPECT_EQ(r.reason, StopReason::EndOfSource);
  ScriptedRun out;
  out.emitted = p->history().size();
  out.events = r.stats.events;
  out.rejected = r.stats.rejected_events;
  out.estopped = r.estopped;
  out.estop_reason = runner.safety().estop_reason();
  out.rejected_warnings = log.count(LogLevel::Warn, "scripted operator events rejected");
  out.opt_in_warnings = log.count(LogLevel::Warn, "--allow-scripted-operator: SCRIPTED");
  out.fault_reset_refusals = log.count(LogLevel::Warn, "E-stop reset refused: latched by");
  out.deadman_reset_refusals =
      log.count(LogLevel::Warn, "E-stop reset refused: release the deadman first");
  return out;
}

const std::string kDeadmanDown = R"({"event": "deadman", "pressed": true, "t": 0.0})";
const std::string kResetDown = R"({"event": "reset", "pressed": true, "t": 0.5})";
const std::string kResetUp = R"({"event": "reset", "pressed": false, "t": 0.6})";

}  // namespace

TEST(AppRunnerScripted, NonSimRejectsScriptedDeadmanAndResetWithoutOptIn) {
  const ScriptedRun r = run_scripted("udp", false, {kDeadmanDown, kResetDown, kResetUp},
                                     "estop hotkey");
  EXPECT_EQ(r.events, 3u);
  EXPECT_EQ(r.rejected, 3u);
  EXPECT_EQ(r.rejected_warnings, 1);  // warned once, counted every time
  EXPECT_EQ(r.emitted, 0u);           // the file never held the deadman
  EXPECT_TRUE(r.estopped);            // and its reset did not clear the latch
  EXPECT_EQ(r.opt_in_warnings, 0);
}

// Without a pre-latch: a deadman that WAS applied would make commands reach the
// publisher (emitted > 0, cf. the opt-in test), and a reset applied while it is
// held would log "release the deadman first". Neither may happen.
TEST(AppRunnerScripted, NonSimRejectedDeadmanReallyIsNotApplied) {
  const ScriptedRun r = run_scripted("udp", false, {kDeadmanDown, kResetDown, kResetUp});
  EXPECT_EQ(r.rejected, 3u);
  EXPECT_EQ(r.emitted, 0u);
  EXPECT_FALSE(r.estopped);
  EXPECT_EQ(r.deadman_reset_refusals, 0);
  EXPECT_EQ(r.fault_reset_refusals, 0);
}

TEST(AppRunnerScripted, NonSimScriptedEstopIsAlwaysHonoured) {
  const ScriptedRun r =
      run_scripted("udp", false, {R"({"event": "estop", "pressed": true, "t": 0.3})"});
  EXPECT_EQ(r.rejected, 0u);
  EXPECT_TRUE(r.estopped);
  EXPECT_EQ(r.estop_reason, "estop hotkey");
}

TEST(AppRunnerScripted, NonSimOptInAppliesScriptedDeadmanWithLoudWarning) {
  const ScriptedRun r = run_scripted("udp", true, {kDeadmanDown});
  EXPECT_EQ(r.rejected, 0u);
  EXPECT_EQ(r.opt_in_warnings, 1);
  EXPECT_GT(r.emitted, 0u);
  EXPECT_FALSE(r.estopped);
}

TEST(AppRunnerScripted, NonSimOptInScriptedResetCannotClearFaultLatch) {
  for (const char* fault : {"watchdog", "sidecar session lost: eof", "control error: x"}) {
    const ScriptedRun r = run_scripted("udp", true, {kResetDown, kResetUp}, fault);
    EXPECT_TRUE(r.estopped) << fault;
    EXPECT_EQ(r.estop_reason, fault);
    EXPECT_EQ(r.fault_reset_refusals, 1) << fault;
  }
}

// hw-safety re-review #1, through AppRunner: scripted estop latches "estop
// hotkey", then a fault fires while latched, then the scripted reset comes.
TEST(AppRunnerScripted, NonSimOptInScriptedResetCannotClearAFaultAfterAHotkeyLatch) {
  for (const char* fault : {"watchdog", "sidecar session lost: eof", "event overflow"}) {
    LogCapture log;
    std::ifstream f(kRepo + "/tests/fixtures/arm_circle.jsonl", std::ios::binary);
    std::stringstream ss;
    std::string line;
    for (int i = 0; i < 45 && std::getline(f, line); ++i) ss << line << '\n';
    ss << R"({"event": "estop", "pressed": true, "t": 0.2})" << '\n'
       << R"({"event": "estop", "pressed": false, "t": 0.3})" << '\n'
       << kResetDown << '\n'   // t = 0.5
       << kResetUp << '\n';
    itu::ReplayData data = itu::parse_replay(ss);
    const YAML::Node cfg = default_cfg();
    itu::JointMap fb;
    for (const auto& kv : cfg["safety"]["safe_pose"]) fb[kv.first.as<std::string>()] = 0.0;
    AppConfig ac;
    ac.cfg = cfg;
    ac.publisher_kind = "udp";
    ac.with_hotkey = true;
    ac.allow_scripted_operator = true;
    std::atomic<bool> faulted{false};
    AppHooks hooks;
    AppRunner* self = nullptr;
    // The fault fires right after the scripted estop was applied (t = 0.2),
    // i.e. while latched and before the reset at t = 0.5.
    hooks.after_event = [&](const itu::OperatorEvent& e) {
      if (e.key == "estop" && e.pressed && !faulted.exchange(true)) self->safety().trigger_estop(fault);
    };
    AppRunner runner(
        std::move(ac), std::make_unique<FeedbackMockPublisher>(fb),
        [&](std::function<void()> on_overflow) {
          return std::make_unique<itu::ReplaySource>(std::move(data),
                                                     itu::ReplaySource::Pacing::Realtime,
                                                     std::move(on_overflow), false);
        },
        hooks);
    self = &runner;
    const itu::AppRunResult r = runner.run(nullptr, 10.0);
    SCOPED_TRACE(fault);
    EXPECT_TRUE(faulted.load());
    EXPECT_TRUE(r.estopped) << "a fault after the hotkey latch needs a real operator";
    EXPECT_EQ(runner.safety().estop_reasons(), (std::vector<std::string>{"estop hotkey", fault}));
    EXPECT_EQ(log.count(LogLevel::Warn, "E-stop reset refused: latched by 'estop hotkey', '"), 1);
  }
}

TEST(AppRunnerScripted, NonSimOptInScriptedResetClearsEstopHotkeyLatch) {
  const ScriptedRun r = run_scripted("udp", true, {kResetDown, kResetUp}, "estop hotkey");
  EXPECT_FALSE(r.estopped);
  EXPECT_EQ(r.fault_reset_refusals, 0);
}

TEST(AppRunnerScripted, SimScriptedResetStillClearsAnyLatch) {
  const ScriptedRun r = run_scripted("mock", false, {kResetDown, kResetUp}, "watchdog");
  EXPECT_EQ(r.rejected, 0u);
  EXPECT_FALSE(r.estopped);  // E2E parity with app/main.py (sim only)
  EXPECT_EQ(r.fault_reset_refusals, 0);
}

// ---- StopSignal / console control handler logic ----------------------------

TEST(StopSignal, RequestSetsTheFlag) {
  itu::StopSignal s;
  EXPECT_FALSE(s.flag().load());
  s.request();
  EXPECT_TRUE(s.requested());
  EXPECT_TRUE(s.flag().load());
}

TEST(StopSignal, WaitReturnsWhenShutdownIsMarkedDone) {
  itu::StopSignal s;
  std::thread main_thread([&s] {
    while (!s.requested()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    std::this_thread::sleep_for(std::chrono::milliseconds(100));  // "ordered shutdown"
    s.mark_shutdown_done();
  });
  const auto t0 = Clock::now();
  EXPECT_TRUE(s.request_and_wait(itu::kConsoleCloseWaitS));
  const double waited = seconds_since(t0);
  main_thread.join();
  EXPECT_GE(waited, 0.09);
  EXPECT_LT(waited, 1.0);
}

TEST(StopSignal, WaitIsBounded) {
  itu::StopSignal s;
  const auto t0 = Clock::now();
  EXPECT_FALSE(s.request_and_wait(0.2));
  const double waited = seconds_since(t0);
  EXPECT_TRUE(s.requested());
  EXPECT_GE(waited, 0.19);
  EXPECT_LT(waited, 1.0);
}

TEST(StopSignal, AlreadyDoneReturnsImmediately) {
  itu::StopSignal s;
  s.mark_shutdown_done();
  const auto t0 = Clock::now();
  EXPECT_TRUE(s.request_and_wait(itu::kConsoleCloseWaitS));
  EXPECT_LT(seconds_since(t0), 0.05);
}

#ifdef _WIN32
TEST(StopSignal, ConsoleCtrlCAndBreakOnlySetTheFlag) {
  for (const DWORD type : {static_cast<DWORD>(CTRL_C_EVENT), static_cast<DWORD>(CTRL_BREAK_EVENT)}) {
    itu::StopSignal s;  // never marked done: a wait would take the full timeout
    const auto t0 = Clock::now();
    EXPECT_TRUE(itu::handle_console_ctrl(type, s, 2.0));
    EXPECT_LT(seconds_since(t0), 0.05);
    EXPECT_TRUE(s.requested());
  }
}

TEST(StopSignal, ConsoleCloseLogoffShutdownWaitForTheOrderedShutdown) {
  for (const DWORD type : {static_cast<DWORD>(CTRL_CLOSE_EVENT), static_cast<DWORD>(CTRL_LOGOFF_EVENT),
                           static_cast<DWORD>(CTRL_SHUTDOWN_EVENT)}) {
    itu::StopSignal s;
    std::atomic<bool> done_marked{false};
    std::thread main_thread([&] {
      while (!s.requested()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
      std::this_thread::sleep_for(std::chrono::milliseconds(150));
      done_marked = true;
      s.mark_shutdown_done();
    });
    const auto t0 = Clock::now();
    EXPECT_TRUE(itu::handle_console_ctrl(type, s));
    const double waited = seconds_since(t0);
    EXPECT_TRUE(done_marked.load());  // the handler did not return before shutdown finished
    main_thread.join();
    EXPECT_GE(waited, 0.14);
    EXPECT_LT(waited, 1.0);
  }
  // Bounded: with no shutdown-done mark the handler still returns.
  itu::StopSignal s;
  const auto t0 = Clock::now();
  EXPECT_TRUE(itu::handle_console_ctrl(CTRL_CLOSE_EVENT, s, 0.2));
  EXPECT_GE(seconds_since(t0), 0.19);
  EXPECT_LT(seconds_since(t0), 1.0);
}

TEST(StopSignal, OtherConsoleEventsAreNotHandled) {
  itu::StopSignal s;
  EXPECT_FALSE(itu::handle_console_ctrl(0xFFu, s, 0.1));
  EXPECT_FALSE(s.requested());
}
#endif
