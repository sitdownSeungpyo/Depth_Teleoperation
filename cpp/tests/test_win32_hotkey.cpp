// Win32HotkeyBackend (human operator keyboard) and its AppRunner wiring
// (HANDOFF.md §8.10). Every test injects a FAKE key-state function: no test
// reads (or writes) the real keyboard, and nothing here sends key presses.
#include "itu/app_runner.hpp"
#include "itu/capture_publisher.hpp"
#include "itu/config.hpp"
#include "itu/lockstep_driver.hpp"  // VirtualClock
#include "itu/mock_publisher.hpp"
#include "itu/replay_source.hpp"
#include "itu/win32_hotkey.hpp"

#include "log_capture.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using itu::AppConfig;
using itu::AppRunner;
using itu::FrameItem;
using itu::HotkeyKind;
using itu::LogLevel;
using itu::OperatorEvent;
using itu::SkeletonFrame;
using itu::SourceState;
using itu::Win32HotkeyBackend;
using itu::Win32HotkeyConfig;
using itu::test_support::LogCapture;
using Clock = std::chrono::steady_clock;

const std::string kRepo = GOLDEN_REPO_ROOT;
constexpr int kSpace = 0x20, kEsc = 0x1B, kR = 0x52;

// Fake keyboard: thread-safe key set; can throw or block inside a read.
struct FakeKeys {
  std::mutex m;
  std::condition_variable cv;
  std::set<int> down;
  bool focused = true;
  bool throw_now = false;
  bool block = false;
  std::atomic<int> reads{0};

  void set(int vk, bool d) {
    std::lock_guard<std::mutex> lk(m);
    if (d) down.insert(vk);
    else down.erase(vk);
  }
  void set_block(bool b) {
    {
      std::lock_guard<std::mutex> lk(m);
      block = b;
    }
    cv.notify_all();
  }
  bool read(int vk) {
    std::unique_lock<std::mutex> lk(m);
    ++reads;
    cv.wait(lk, [this] { return !block; });
    if (throw_now) throw std::runtime_error("boom");
    return down.count(vk) != 0;
  }
  bool focus() {
    std::lock_guard<std::mutex> lk(m);
    return focused;
  }
};

// The REAL non-sim environment checks pass (classic top-level conhost console,
// no RDP). Under ctest this is usually false -> acceptance tests skip; refusal
// tests run everywhere (the hooks can only add a refusal).
bool real_env_accepts_fwd() {
#ifdef _WIN32
  return itu::win32_console_is_conhost() && !itu::win32_remote_session();
#else
  return false;
#endif
}

Win32HotkeyBackend::KeyStateFn key_fn(const std::shared_ptr<FakeKeys>& k) {
  return [k](int vk) { return k->read(vk); };
}

// Waits (wall clock) until pred() or timeout_s; returns pred().
bool wait_for(const std::function<bool()>& pred, double timeout_s) {
  const auto t0 = Clock::now();
  while (!pred()) {
    if (std::chrono::duration<double>(Clock::now() - t0).count() > timeout_s) return pred();
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  return true;
}

// Manual-poll backend on a virtual clock.
struct Manual {
  double t = 0.0;
  std::shared_ptr<FakeKeys> keys = std::make_shared<FakeKeys>();
  std::vector<std::string> handled;
  std::unique_ptr<Win32HotkeyBackend> hk;
  explicit Manual(Win32HotkeyConfig cfg = {}) {
    cfg.poll_thread = false;
    auto k = keys;
    hk = std::make_unique<Win32HotkeyBackend>(
        cfg, key_fn(keys), [k] { return k->focus(); }, [this] { return t; });
    hk->set_estop_handler([this](const std::string& r) { handled.push_back(r); });
    hk->start();
  }
  bool poll(double dt = 0.005) {
    t += dt;
    return hk->poll_once();
  }
};

}  // namespace

// ---- key mapping ----

TEST(Win32HotkeyKeys, MapsPynputNamesCaseInsensitively) {
  EXPECT_EQ(itu::hotkey_vk_from_name("space"), 0x20);
  EXPECT_EQ(itu::hotkey_vk_from_name("esc"), 0x1B);
  EXPECT_EQ(itu::hotkey_vk_from_name("ESC"), 0x1B);
  EXPECT_EQ(itu::hotkey_vk_from_name("r"), 'R');
  EXPECT_EQ(itu::hotkey_vk_from_name("R"), 'R');
  EXPECT_EQ(itu::hotkey_vk_from_name("5"), '5');
  EXPECT_EQ(itu::hotkey_vk_from_name("enter"), 0x0D);
  EXPECT_EQ(itu::hotkey_vk_from_name("f1"), 0x70);
  EXPECT_EQ(itu::hotkey_vk_from_name("F12"), 0x7B);
  EXPECT_EQ(itu::hotkey_vk_from_name("shift_l"), 0xA0);
  EXPECT_EQ(itu::hotkey_vk_from_name("ctrl_r"), 0xA3);
  EXPECT_EQ(itu::hotkey_vk_from_name("page_up"), 0x21);
  EXPECT_EQ(itu::hotkey_vk_from_name("delete"), 0x2E);
}

TEST(Win32HotkeyKeys, UnknownNamesThrow) {
  for (const char* n : {"", "foo", "f0", "f01", "f13", "ab", "!", "spacebar", "escape"})
    EXPECT_THROW(itu::hotkey_vk_from_name(n), std::invalid_argument) << "'" << n << "'";
}

TEST(Win32HotkeyKeys, BadConfigThrows) {
  auto keys = std::make_shared<FakeKeys>();
  auto make = [&](Win32HotkeyConfig c) { Win32HotkeyBackend b(c, key_fn(keys)); };
  Win32HotkeyConfig ok;
  EXPECT_NO_THROW(make(ok));
  Win32HotkeyConfig c = ok;
  c.reset_key = "SPACE";  // == deadman
  EXPECT_THROW(make(c), std::invalid_argument);
  c = ok;
  c.estop_key = "space";
  EXPECT_THROW(make(c), std::invalid_argument);
  c = ok;
  c.deadman_key = "shift";
  c.reset_key = "shift_l";  // overlaps the generic modifier
  EXPECT_THROW(make(c), std::invalid_argument);
  c = ok;
  c.deadman_key = "shift_l";
  c.reset_key = "shift_r";  // distinct physical keys: fine
  EXPECT_NO_THROW(make(c));
  c = ok;
  c.reset_key = "bogus";
  EXPECT_THROW(make(c), std::invalid_argument);
  for (const double hz : {10.0, 2000.0, std::nan("")}) {
    c = ok;
    c.poll_hz = hz;
    EXPECT_THROW(make(c), std::invalid_argument) << hz;
  }
  for (const double s : {0.001, 10.0, std::nan("")}) {
    c = ok;
    c.stale_s = s;
    EXPECT_THROW(make(c), std::invalid_argument) << s;
  }
  EXPECT_THROW(Win32HotkeyBackend(ok, {}), std::invalid_argument);  // no key-state function
}

// ---- semantics (manual polls, virtual clock) ----

TEST(Win32Hotkey, DeadmanIsLevelAndMustBeReleasedOnceAfterStart) {
  LogCapture log;
  Manual m;
  m.keys->set(kSpace, true);  // held at start: not counted
  m.poll();
  EXPECT_FALSE(m.hk->is_pressed("space"));
  EXPECT_EQ(log.count(LogLevel::Warn, "deadman key held without a release seen in focus"), 1);
  m.keys->set(kSpace, false);
  m.poll();
  EXPECT_FALSE(m.hk->is_pressed("space"));
  m.keys->set(kSpace, true);
  m.poll();
  EXPECT_TRUE(m.hk->is_pressed("space"));
  EXPECT_TRUE(m.hk->is_pressed("SPACE"));  // SafetyConfig names compare case-insensitively
  m.poll();
  EXPECT_TRUE(m.hk->is_pressed("space"));  // level: still held
  m.keys->set(kSpace, false);
  m.poll();
  EXPECT_FALSE(m.hk->is_pressed("space"));
  EXPECT_FALSE(m.hk->is_pressed("q"));  // not a mapped key
  EXPECT_TRUE(m.handled.empty());
}

TEST(Win32Hotkey, EstopPressEdgeCallsHandlerOnceAndATapIsNotLost) {
  Manual m;
  m.poll();
  m.keys->set(kEsc, true);
  m.poll();
  m.poll();  // still held: no second edge
  ASSERT_EQ(m.handled.size(), 1u);
  EXPECT_EQ(m.handled[0], "estop hotkey");
  EXPECT_TRUE(m.hk->is_pressed("esc"));
  m.keys->set(kEsc, false);
  m.poll();
  EXPECT_FALSE(m.hk->is_pressed("esc"));
  // A tap between two SafetyLayer reads: pressed and released before anyone
  // looked -> the next is_pressed(estop) still reports it (once).
  m.keys->set(kEsc, true);
  m.poll();
  m.keys->set(kEsc, false);
  m.poll();
  EXPECT_EQ(m.handled.size(), 2u);
  EXPECT_TRUE(m.hk->is_pressed("esc"));
  EXPECT_FALSE(m.hk->is_pressed("esc"));
}

TEST(Win32Hotkey, EstopHeldAtStartLatches) {
  Manual m;
  m.keys->set(kEsc, true);
  m.poll();
  ASSERT_EQ(m.handled.size(), 1u);
}

TEST(Win32Hotkey, ResetIsAPressEdgeAndAResetHeldAtStartIsNot) {
  Manual m;
  m.keys->set(kR, true);
  m.poll();
  EXPECT_FALSE(m.hk->take_reset_edge().has_value());
  m.keys->set(kR, false);
  m.poll();
  EXPECT_FALSE(m.hk->take_reset_edge().has_value());
  m.keys->set(kR, true);
  m.poll();
  m.poll();
  EXPECT_TRUE(m.hk->take_reset_edge().has_value());
  EXPECT_FALSE(m.hk->take_reset_edge().has_value());  // once per edge
}

TEST(Win32Hotkey, NoFocusReleasesDeadmanAndResetButNotEstop) {
  LogCapture log;
  Manual m;
  m.poll();
  m.keys->set(kSpace, true);
  m.poll();
  ASSERT_TRUE(m.hk->is_pressed("space"));
  {
    std::lock_guard<std::mutex> lk(m.keys->m);
    m.keys->focused = false;
  }
  m.keys->set(kR, true);
  m.poll();
  EXPECT_FALSE(m.hk->is_pressed("space"));
  EXPECT_FALSE(m.hk->take_reset_edge().has_value());
  m.keys->set(kEsc, true);
  m.poll();
  EXPECT_EQ(m.handled.size(), 1u);  // estop counts in any window
  EXPECT_TRUE(m.hk->is_pressed("esc"));
  EXPECT_EQ(log.count(LogLevel::Warn, "not in the foreground"), 1);
}

TEST(Win32Hotkey, StalePollingFailsClosedAndRecovers) {
  Manual m;  // stale_s 0.1
  m.poll();
  m.keys->set(kSpace, true);
  m.poll();
  ASSERT_TRUE(m.hk->is_pressed("space"));
  EXPECT_FALSE(m.hk->health_fault());
  m.t += 0.30;  // no poll for 0.3 s
  EXPECT_FALSE(m.hk->is_pressed("space"));
  EXPECT_TRUE(m.hk->is_pressed("esc"));
  ASSERT_TRUE(m.hk->health_fault());
  EXPECT_EQ(*m.hk->health_fault(), "hotkey stalled");
  m.poll();  // fresh again
  EXPECT_FALSE(m.hk->health_fault());
  EXPECT_TRUE(m.hk->is_pressed("space"));
}

TEST(Win32Hotkey, KeyReadExceptionIsAPermanentFault) {
  LogCapture log;
  Manual m;
  m.poll();
  m.keys->set(kSpace, true);
  m.poll();
  m.keys->throw_now = true;
  EXPECT_FALSE(m.poll());
  ASSERT_EQ(m.handled.size(), 1u);
  EXPECT_EQ(m.handled[0], "hotkey error: boom");
  EXPECT_FALSE(m.hk->is_pressed("space"));
  EXPECT_TRUE(m.hk->is_pressed("esc"));
  ASSERT_TRUE(m.hk->health_fault());
  EXPECT_EQ(*m.hk->health_fault(), "hotkey error: boom");
  m.keys->throw_now = false;
  EXPECT_FALSE(m.poll());  // stays faulted
  EXPECT_FALSE(m.hk->is_pressed("space"));
  EXPECT_EQ(log.count(LogLevel::Error, "hotkey error: boom"), 1);
}

// ---- poll thread (wall clock; fake keys) ----

TEST(Win32HotkeyThread, PollsAndStopJoins) {
  auto keys = std::make_shared<FakeKeys>();
  Win32HotkeyBackend hk(Win32HotkeyConfig{}, key_fn(keys));
  hk.start();
  ASSERT_TRUE(wait_for([&] { return keys->reads.load() > 3; }, 1.0));  // armed (released)
  keys->set(kSpace, true);
  EXPECT_TRUE(wait_for([&] { return hk.is_pressed("space"); }, 1.0));
  keys->set(kSpace, false);
  EXPECT_TRUE(wait_for([&] { return !hk.is_pressed("space"); }, 1.0));
  hk.stop();
  const int reads = keys->reads.load();
  std::this_thread::sleep_for(std::chrono::milliseconds(30));
  EXPECT_EQ(keys->reads.load(), reads);  // joined: no more polls
  EXPECT_FALSE(hk.is_pressed("space"));
  EXPECT_FALSE(hk.health_fault());
  hk.stop();  // idempotent
}

TEST(Win32HotkeyThread, DestructorWithoutStopJoins) {
  auto keys = std::make_shared<FakeKeys>();
  {
    Win32HotkeyBackend hk(Win32HotkeyConfig{}, key_fn(keys));
    hk.start();
    ASSERT_TRUE(wait_for([&] { return keys->reads.load() > 3; }, 1.0));
  }  // ~Win32HotkeyBackend joins (a joinable std::thread would std::terminate)
  const int reads = keys->reads.load();
  std::this_thread::sleep_for(std::chrono::milliseconds(30));
  EXPECT_EQ(keys->reads.load(), reads);
}

TEST(Win32HotkeyThread, StalledThreadFailsClosed) {
  auto keys = std::make_shared<FakeKeys>();
  Win32HotkeyConfig cfg;
  cfg.stale_s = 0.05;
  Win32HotkeyBackend hk(cfg, key_fn(keys));
  hk.start();
  ASSERT_TRUE(wait_for([&] { return keys->reads.load() > 3; }, 1.0));
  keys->set(kSpace, true);
  ASSERT_TRUE(wait_for([&] { return hk.is_pressed("space"); }, 1.0));
  keys->set_block(true);  // the poll thread blocks inside the next key read
  const auto t0 = Clock::now();
  EXPECT_TRUE(wait_for([&] { return !hk.is_pressed("space"); }, 1.0));
  EXPECT_LT(std::chrono::duration<double>(Clock::now() - t0).count(), 0.05 + 0.1);
  ASSERT_TRUE(hk.health_fault());
  EXPECT_EQ(*hk.health_fault(), "hotkey stalled");
  EXPECT_TRUE(hk.is_pressed("esc"));
  keys->set_block(false);
  EXPECT_TRUE(wait_for([&] { return !hk.health_fault() && hk.is_pressed("space"); }, 1.0));
  hk.stop();
}

TEST(Win32HotkeyThread, ExceptionEndsThePollThreadFailClosed) {
  auto keys = std::make_shared<FakeKeys>();
  Win32HotkeyBackend hk(Win32HotkeyConfig{}, key_fn(keys));
  std::mutex m;
  std::vector<std::string> reasons;
  hk.set_estop_handler([&](const std::string& r) {
    std::lock_guard<std::mutex> lk(m);
    reasons.push_back(r);
  });
  hk.start();
  ASSERT_TRUE(wait_for([&] { return keys->reads.load() > 3; }, 1.0));
  {
    std::lock_guard<std::mutex> lk(keys->m);
    keys->throw_now = true;
  }
  ASSERT_TRUE(wait_for([&] { return hk.health_fault().has_value(); }, 1.0));
  EXPECT_EQ(*hk.health_fault(), "hotkey error: boom");
  EXPECT_FALSE(hk.is_pressed("space"));
  EXPECT_TRUE(hk.is_pressed("esc"));
  {
    std::lock_guard<std::mutex> lk(m);
    ASSERT_EQ(reasons.size(), 1u);
    EXPECT_EQ(reasons[0], "hotkey error: boom");
  }
  const int reads = keys->reads.load();
  std::this_thread::sleep_for(std::chrono::milliseconds(30));
  EXPECT_EQ(keys->reads.load(), reads);  // the thread ended
  hk.stop();
}

// ---- AppRunner wiring (manual_step, virtual clock) ----

namespace {

std::vector<SkeletonFrame> arm_circle_frames() {
  const itu::ReplayData d = itu::load_replay(kRepo + "/tests/fixtures/arm_circle.jsonl");
  std::vector<SkeletonFrame> out;
  for (const auto& it : d.items)
    if (it.kind == itu::ReplayItem::Kind::Frame) out.push_back(it.frame.frame);
  return out;
}

// 30 fps frames on a VirtualClock (looped), scripted events, Lost + respawn.
class ClockedSource : public itu::FrameSource {
 public:
  ClockedSource(itu::VirtualClock& clk, std::vector<SkeletonFrame> frames,
                std::vector<OperatorEvent> events)
      : clk_(clk), frames_(std::move(frames)), events_(std::move(events)) {}
  void start() override {}
  void stop() override {}
  std::optional<FrameItem> next_frame(double timeout_s) override {
    const double deadline = clk_.t + timeout_s;
    while (static_cast<double>(k_) / 30.0 <= deadline) {
      clk_.t = std::max(clk_.t, static_cast<double>(k_) / 30.0);
      FrameItem item;
      item.frame_id = k_;
      item.frame = frames_[(k_ - 1) % frames_.size()];
      item.frame.timestamp = clk_.t;
      ++k_;
      if (state_ != SourceState::Ready) continue;  // lost: no frames
      return item;
    }
    clk_.t = deadline;
    return std::nullopt;
  }
  std::vector<OperatorEvent> drain_events() override {
    std::vector<OperatorEvent> out;
    while (ev_ < events_.size() && events_[ev_].t <= clk_.t) out.push_back(events_[ev_++]);
    return out;
  }
  SourceState state() const override { return state_; }
  std::uint64_t session_id() const override { return session_; }
  void request_respawn() override {
    ++respawns;
    if (state_ != SourceState::Lost) return;
    state_ = SourceState::Ready;
    ++session_;
  }
  void lose() { state_ = SourceState::Lost; }
  int respawns = 0;

 private:
  itu::VirtualClock& clk_;
  std::vector<SkeletonFrame> frames_;
  std::vector<OperatorEvent> events_;
  std::size_t ev_ = 0;
  std::uint64_t k_ = 1;
  std::uint64_t session_ = 1;
  SourceState state_ = SourceState::Ready;
};

struct HumanHarness {
  LogCapture log;  // first: outlives every thread owner below
  itu::VirtualClock clk;
  std::shared_ptr<FakeKeys> keys = std::make_shared<FakeKeys>();
  itu::CapturePublisher* pub = nullptr;
  ClockedSource* src = nullptr;
  std::unique_ptr<AppRunner> runner;

  explicit HumanHarness(std::vector<OperatorEvent> events = {},
                        const std::function<void(YAML::Node&)>& tweak = {}) {
    AppConfig ac;
    ac.cfg = itu::load_config(kRepo + "/config/default.yaml");
    if (tweak) tweak(ac.cfg);
    ac.publisher_kind = "mock";
    ac.hotkey = HotkeyKind::Win32;
    ac.hotkey_key_state = key_fn(keys);
    ac.manual_step = true;
    ac.clock = clk.fn();
    auto p = std::make_unique<itu::CapturePublisher>(clk.fn());
    pub = p.get();
    runner = std::make_unique<AppRunner>(std::move(ac), std::move(p),
                                         [&](std::function<void()>) {
                                           auto s = std::make_unique<ClockedSource>(
                                               clk, arm_circle_frames(), std::move(events));
                                           src = s.get();
                                           return s;
                                         });
    runner->start();
  }
  ~HumanHarness() { runner->stop(); }

  // One poll (what the poll thread would do) + one control wake-up + a
  // watchdog tick, until t_end. poll=false: the hotkey thread "stalls".
  void run_until(double t_end, bool poll = true) {
    while (clk.t < t_end) {
      if (poll) runner->human_hotkey()->poll_once();
      ASSERT_TRUE(runner->step());
      runner->safety().watchdog_tick();
    }
  }
  bool estopped() { return runner->safety().estopped(); }
  // Press and release a key (each held for 0.1 s).
  void tap(int vk) {
    keys->set(vk, true);
    run_until(clk.t + 0.1);
    keys->set(vk, false);
    run_until(clk.t + 0.1);
  }
};

}  // namespace

TEST(AppRunnerHuman, DeadmanLevelGatesCommands) {
  HumanHarness h;
  ASSERT_TRUE(h.runner->deadman_required());
  h.run_until(1.5);
  EXPECT_EQ(h.pub->size(), 0u) << "nothing may be sent without the deadman";
  h.keys->set(kSpace, true);
  h.run_until(2.5);
  const std::size_t sent = h.pub->size();
  EXPECT_GT(sent, 20u);
  h.keys->set(kSpace, false);
  h.run_until(2.6);
  const auto hist = h.pub->history();
  ASSERT_FALSE(hist.empty());
  const auto held = hist.back().command.positions;
  h.run_until(3.5);
  for (const auto& c : h.pub->history())
    if (c.t >= 2.6) EXPECT_EQ(c.command.positions, held) << c.t;  // hold, no motion
  EXPECT_FALSE(h.estopped());
}

TEST(AppRunnerHuman, EstopKeyLatchesAndResetIsRefusedWhileDeadmanHeld) {
  HumanHarness h;
  h.run_until(0.2);
  h.keys->set(kSpace, true);
  h.run_until(1.5);
  h.tap(kEsc);
  ASSERT_TRUE(h.estopped());
  EXPECT_EQ(h.runner->safety().estop_reason(), "estop hotkey");
  h.tap(kR);  // deadman still held
  EXPECT_TRUE(h.estopped());
  EXPECT_EQ(h.log.count(LogLevel::Warn, "E-stop reset refused: release the deadman first"), 1);
  EXPECT_EQ(h.log.count(LogLevel::Warn, "E-stop reset refused (r): release the deadman"), 1);
  h.keys->set(kSpace, false);
  h.run_until(h.clk.t + 0.1);
  h.tap(kR);
  EXPECT_FALSE(h.estopped());
  EXPECT_EQ(h.log.count(LogLevel::Warn, "E-stop reset by operator (r)"), 1);
}

// A human reset clears FAULT latches too (a scripted reset on a non-sim
// publisher cannot, AppRunnerScripted.*), and respawns a lost source.
TEST(AppRunnerHuman, HumanResetClearsAFaultLatchAndRespawnsALostSource) {
  HumanHarness h;
  h.run_until(0.5);
  h.src->lose();
  h.runner->safety().trigger_estop("sidecar session lost: EOF");
  h.runner->safety().trigger_estop("source lost");
  h.run_until(1.0);
  ASSERT_TRUE(h.estopped());
  h.tap(kR);
  EXPECT_FALSE(h.estopped());
  EXPECT_EQ(h.src->respawns, 1);
  EXPECT_EQ(h.src->state(), SourceState::Ready);
}

TEST(AppRunnerHuman, StalledHotkeyLatchesEstopAndIsResettableAfterRecovery) {
  HumanHarness h;
  h.run_until(0.2);
  h.keys->set(kSpace, true);
  h.run_until(1.5);
  ASSERT_FALSE(h.estopped());
  const double t_stall = h.clk.t;
  h.run_until(t_stall + 0.4, /*poll=*/false);  // > stale_s (0.1 s) without a poll
  ASSERT_TRUE(h.estopped());
  EXPECT_EQ(h.runner->safety().estop_reason(), "hotkey stalled");
  EXPECT_FALSE(h.runner->human_hotkey()->is_pressed("space"));
  // Nothing moved after the stall became visible (deadman read released).
  const auto hist = h.pub->history();
  ASSERT_FALSE(hist.empty());
  for (const auto& c : hist)
    if (c.t > t_stall + 0.1 + 1.0 / 30.0) EXPECT_EQ(c.command.positions, hist.back().command.positions);
  // Polling resumes: release the deadman, reset -> cleared.
  h.keys->set(kSpace, false);
  h.run_until(h.clk.t + 0.1);
  h.tap(kR);
  EXPECT_FALSE(h.estopped());
}

TEST(AppRunnerHuman, KeyReadErrorLatchesEstopThatTheKeyboardCannotReset) {
  HumanHarness h;
  h.run_until(0.2);
  h.keys->throw_now = true;
  h.run_until(0.5);
  ASSERT_TRUE(h.estopped());
  EXPECT_EQ(h.runner->safety().estop_reason(), "hotkey error: boom");
  h.keys->throw_now = false;
  h.tap(kR);
  EXPECT_TRUE(h.estopped());
  EXPECT_FALSE(h.runner->human_hotkey()->is_pressed("space"));
}

TEST(AppRunnerHuman, ScriptedDeadmanAndResetAreIgnoredScriptedEstopIsApplied) {
  HumanHarness h({{"deadman", true, 0.1}, {"reset", true, 1.0}, {"reset", false, 1.05},
                  {"estop", true, 2.0}});
  h.run_until(2.5);
  EXPECT_EQ(h.runner->stats().rejected_events, 3u);
  EXPECT_EQ(h.pub->size(), 0u);  // a file never holds the human's deadman
  EXPECT_TRUE(h.estopped());
  EXPECT_EQ(h.log.count(LogLevel::Warn, "scripted deadman/reset events ignored"), 1);
}

TEST(AppRunnerHuman, FakeKeyStateIsRefusedForNonSimPublishers) {
  itu::VirtualClock clk;
  AppConfig ac;
  ac.cfg = itu::load_config(kRepo + "/config/default.yaml");
  ac.publisher_kind = "udp";
  ac.hotkey = HotkeyKind::Win32;
  ac.hotkey_key_state = [](int) { return false; };
  EXPECT_THROW(AppRunner(std::move(ac), std::make_unique<itu::CapturePublisher>(clk.fn()),
                         [&](std::function<void()>) {
                           return std::make_unique<ClockedSource>(clk, arm_circle_frames(),
                                                                  std::vector<OperatorEvent>{});
                         }),
               std::invalid_argument);
}

// Non-sim publisher + Win32: the human deadman satisfies the requirement (no
// --allow-no-deadman). Construction only — never started, so no key is read.
TEST(AppRunnerHuman, Win32SatisfiesTheNonSimDeadmanRequirement) {
  LogCapture log;
  itu::VirtualClock clk;
  AppConfig ac;
  ac.cfg = itu::load_config(kRepo + "/config/default.yaml");
  ac.publisher_kind = "udp";
  ac.hotkey = HotkeyKind::Win32;
  ac.hotkey_console_is_conhost = [] { return true; };
  ac.hotkey_remote_session = [] { return false; };
  auto factory = [&](std::function<void()>) {
    return std::make_unique<ClockedSource>(clk, arm_circle_frames(), std::vector<OperatorEvent>{});
  };
#ifdef _WIN32
  if (!real_env_accepts_fwd()) GTEST_SKIP() << "needs a real top-level conhost console (no RDP)";
  AppRunner r(std::move(ac), std::make_unique<itu::CapturePublisher>(), factory);
  EXPECT_TRUE(r.deadman_required());
  ASSERT_NE(r.human_hotkey(), nullptr);
  EXPECT_EQ(log.count(LogLevel::Warn, "deadman required for publisher"), 0);
  EXPECT_EQ(log.count(LogLevel::Warn, "human operator keyboard"), 1);
#else
  EXPECT_THROW(AppRunner(std::move(ac), std::make_unique<itu::CapturePublisher>(), factory),
               std::invalid_argument);
#endif
}

TEST(AppRunnerHuman, BadKeyNamesThrowInvalidArgument) {
  for (const char* key : {"not_a_key", "space"}) {  // unknown / == deadman
    itu::VirtualClock clk;
    AppConfig ac;
    ac.cfg = itu::load_config(kRepo + "/config/default.yaml");
    ac.cfg["safety"]["reset_key"] = key;
    ac.publisher_kind = "mock";
    ac.hotkey = HotkeyKind::Win32;
    ac.hotkey_key_state = [](int) { return false; };
    EXPECT_THROW(AppRunner(std::move(ac), std::make_unique<itu::CapturePublisher>(clk.fn()),
                           [&](std::function<void()>) {
                             return std::make_unique<ClockedSource>(
                                 clk, arm_circle_frames(), std::vector<OperatorEvent>{});
                           }),
                 std::invalid_argument)
        << key;
  }
}

// ---- AppRunner wiring, real threads (wall clock; fake keys) ----

namespace {
std::unique_ptr<AppRunner> make_threaded(std::unique_ptr<itu::Publisher> pub,
                                         const std::shared_ptr<FakeKeys>& keys) {
  AppConfig ac;
  ac.cfg = itu::load_config(kRepo + "/config/default.yaml");
  ac.publisher_kind = "mock";
  ac.hotkey = HotkeyKind::Win32;
  ac.hotkey_key_state = key_fn(keys);
  return std::make_unique<AppRunner>(
      std::move(ac), std::move(pub), [&](std::function<void()> on_overflow) {
        return std::make_unique<itu::ReplaySource>(
            itu::load_replay(kRepo + "/tests/fixtures/arm_circle.jsonl"),
            itu::ReplaySource::Pacing::Realtime, std::move(on_overflow), /*loop=*/true);
      });
}

class FailingStartPublisher : public itu::MockPublisher {
 public:
  void start() override { throw std::runtime_error("publisher start failed (injected)"); }
};
}  // namespace

TEST(AppRunnerHumanThreaded, EstopKeyFromThePollThreadAndOrderedShutdown) {
  LogCapture log;
  auto keys = std::make_shared<FakeKeys>();
  auto runner = make_threaded(std::make_unique<itu::MockPublisher>(100, 1000), keys);
  runner->start();
  ASSERT_TRUE(wait_for([&] { return keys->reads.load() > 3; }, 1.0));
  keys->set(kSpace, true);
  ASSERT_TRUE(wait_for([&] { return runner->stats().cmds > 10; }, 3.0));
  EXPECT_FALSE(runner->safety().estopped());
  keys->set(kEsc, true);
  const auto t0 = Clock::now();
  ASSERT_TRUE(wait_for([&] { return runner->safety().estopped(); }, 1.0));
  // Poll period 5 ms (+ scheduling): well inside one control cycle.
  EXPECT_LT(std::chrono::duration<double>(Clock::now() - t0).count(), 0.1);
  EXPECT_EQ(runner->safety().estop_reason(), "estop hotkey");
  runner->stop();
  const int reads = keys->reads.load();
  std::this_thread::sleep_for(std::chrono::milliseconds(30));
  EXPECT_EQ(keys->reads.load(), reads);  // poll thread joined by stop()
  EXPECT_FALSE(runner->human_hotkey()->health_fault());
  runner.reset();
}

TEST(AppRunnerHumanThreaded, DestructorWithoutStopJoinsThePollThread) {
  LogCapture log;
  auto keys = std::make_shared<FakeKeys>();
  {
    auto runner = make_threaded(std::make_unique<itu::MockPublisher>(100, 1000), keys);
    runner->start();
    ASSERT_TRUE(wait_for([&] { return keys->reads.load() > 3; }, 1.0));
  }
  const int reads = keys->reads.load();
  std::this_thread::sleep_for(std::chrono::milliseconds(30));
  EXPECT_EQ(keys->reads.load(), reads);
}

TEST(AppRunnerHumanThreaded, FailedStartStopsThePollThread) {
  LogCapture log;
  auto keys = std::make_shared<FakeKeys>();
  auto runner = make_threaded(std::make_unique<FailingStartPublisher>(), keys);
  EXPECT_THROW(runner->start(), std::runtime_error);
  const int reads = keys->reads.load();
  std::this_thread::sleep_for(std::chrono::milliseconds(30));
  EXPECT_EQ(keys->reads.load(), reads);
  EXPECT_FALSE(runner->human_hotkey()->health_fault());  // stopped, not running
  runner.reset();
}

// ---- hardware-safety gate fixes (F1, F2, F3, F4, F5, F6) ----

namespace {
void set_focus(FakeKeys& k, bool f) {
  std::lock_guard<std::mutex> lk(k.m);
  k.focused = f;
}
}  // namespace

// F1: a deadman held across a focus change must be released and pressed again.
TEST(Win32HotkeyGate, DeadmanHeldAcrossFocusRegainIsNotHeldUntilRePressed) {
  Manual m;
  m.poll();  // released, focused: armed
  m.keys->set(kSpace, true);
  m.poll();
  ASSERT_TRUE(m.hk->is_pressed("space"));
  set_focus(*m.keys, false);
  m.poll();
  EXPECT_FALSE(m.hk->is_pressed("space"));
  set_focus(*m.keys, true);  // focus back, key still physically held
  m.poll();
  m.poll();
  EXPECT_FALSE(m.hk->is_pressed("space"));
  m.keys->set(kSpace, false);
  m.poll();
  m.keys->set(kSpace, true);
  m.poll();
  EXPECT_TRUE(m.hk->is_pressed("space"));
}

// F1: a release seen while UNFOCUSED does not arm it.
TEST(Win32HotkeyGate, UnfocusedAtStartThenFocusedWhileHeldIsNotHeld) {
  Manual m;
  set_focus(*m.keys, false);
  m.poll();  // released but unfocused: not armed
  m.keys->set(kSpace, true);
  m.poll();
  set_focus(*m.keys, true);
  m.poll();
  EXPECT_FALSE(m.hk->is_pressed("space"));
  m.keys->set(kSpace, false);
  m.poll();
  m.keys->set(kSpace, true);
  m.poll();
  EXPECT_TRUE(m.hk->is_pressed("space"));
}

// F2: the reset edge is a raw key transition observed while focused.
TEST(Win32HotkeyGate, FocusRegainWithResetHeldIsNotAnEdge) {
  Manual m;
  m.poll();
  set_focus(*m.keys, false);
  m.keys->set(kR, true);  // pressed while unfocused
  m.poll();
  set_focus(*m.keys, true);
  m.poll();  // focus back, still held: no edge
  m.poll();
  EXPECT_FALSE(m.hk->take_reset_edge().has_value());
  m.keys->set(kR, false);
  m.poll();
  m.keys->set(kR, true);
  m.poll();
  const auto edge = m.hk->take_reset_edge();
  ASSERT_TRUE(edge.has_value());
  EXPECT_DOUBLE_EQ(edge->pressed_at, m.t);           // the poll that saw it pressed
  EXPECT_DOUBLE_EQ(edge->released_at, m.t - 0.005);  // N3: the previous poll (released)
}

// F6: a reset edge older than 2 control cycles is discarded.
TEST(AppRunnerHumanGate, StaleResetEdgeIsDiscarded) {
  HumanHarness h({}, [](YAML::Node& c) { c["safety"]["hotkey_stale_s"] = 0.5; });  // sim
  h.run_until(0.5);
  h.runner->safety().trigger_estop("manual");
  h.run_until(1.0);
  h.keys->set(kR, true);
  h.runner->human_hotkey()->poll_once();  // edge at t
  h.clk.t += 0.1;                         // > 2 * cycle_dt (66.7 ms) before the control wake-up
  ASSERT_TRUE(h.runner->step());
  EXPECT_TRUE(h.estopped());
  EXPECT_EQ(h.log.count(LogLevel::Warn, "edge ignored: stale"), 1);
  h.keys->set(kR, false);
  h.run_until(h.clk.t + 0.1);
  h.tap(kR);  // a fresh edge works
  EXPECT_FALSE(h.estopped());
}

// F6: a reset edge pressed before the current latch is discarded.
TEST(AppRunnerHumanGate, ResetEdgeOlderThanTheLatchIsDiscarded) {
  HumanHarness h;
  h.run_until(0.5);
  h.keys->set(kR, true);
  h.runner->human_hotkey()->poll_once();  // edge at t (not latched yet)
  h.clk.t += 0.005;
  h.runner->safety().trigger_estop("source lost");  // latched after the edge
  ASSERT_TRUE(h.runner->step());
  EXPECT_TRUE(h.estopped());
  EXPECT_EQ(h.log.count(LogLevel::Warn, "reset was pressed before this E-stop latched"), 1);
  h.keys->set(kR, false);
  h.run_until(h.clk.t + 0.1);
  h.tap(kR);
  EXPECT_FALSE(h.estopped());
}

TEST(SafetyLatchTime, EstopLatchedAtIsTheFirstTriggerAndClearedByReset) {
  itu::VirtualClock clk;
  itu::CapturePublisher pub(clk.fn());
  itu::SafetyConfig sc;
  sc.watchdog_thread = false;
  sc.allow_without_deadman = false;
  itu::SafetyLayer s(&pub, sc, nullptr, clk.fn());
  EXPECT_FALSE(s.estop_latched_at().has_value());
  clk.t = 1.0;
  s.trigger_estop("a");
  clk.t = 2.0;
  s.trigger_estop("b");
  ASSERT_TRUE(s.estop_latched_at().has_value());
  EXPECT_DOUBLE_EQ(*s.estop_latched_at(), 1.0);
  EXPECT_FALSE(s.reset_estop_pressed_at(0.5));  // pressed before the latch at 1.0
  EXPECT_TRUE(s.estopped());
  EXPECT_TRUE(s.reset_estop_pressed_at(1.0));  // at/after the latch: cleared
  EXPECT_FALSE(s.estop_latched_at().has_value());
  EXPECT_TRUE(s.reset_estop_pressed_at(0.0));  // not latched: nothing to clear
}

namespace {
struct NonSimOpts {
  bool conhost = true;
  bool remote = false;
  bool any_window = false;
  std::optional<double> stale_s;
  std::string kind = "udp";
};
// Construction only (never started: no key is ever read).
void make_nonsim(const NonSimOpts& o) {
  itu::VirtualClock clk;
  AppConfig ac;
  ac.cfg = itu::load_config(kRepo + "/config/default.yaml");
  if (o.stale_s) ac.cfg["safety"]["hotkey_stale_s"] = *o.stale_s;
  ac.publisher_kind = o.kind;
  ac.hotkey = HotkeyKind::Win32;
  ac.hotkey_any_window = o.any_window;
  ac.hotkey_console_is_conhost = [c = o.conhost] { return c; };
  ac.hotkey_remote_session = [r = o.remote] { return r; };
  if (o.kind == "mock") ac.hotkey_key_state = [](int) { return false; };
  AppRunner r(std::move(ac), std::make_unique<itu::CapturePublisher>(clk.fn()),
              [&](std::function<void()>) {
                return std::make_unique<ClockedSource>(clk, arm_circle_frames(),
                                                       std::vector<OperatorEvent>{});
              });
}
}  // namespace


// N2: the hooks only ADD a refusal; the real checks always count.
TEST(AppRunnerHumanGate, EnvRefusalCombinatorHooksOnlyAddRefusal) {
  const std::function<bool()> none;
  const std::function<bool()> yes = [] { return true; };
  const std::function<bool()> no = [] { return false; };
  EXPECT_FALSE(itu::nonsim_hotkey_env_refusal(false, true, none, none));
  EXPECT_FALSE(itu::nonsim_hotkey_env_refusal(false, true, no, yes));
  // Real check refuses -> refused whatever the hook says.
  EXPECT_TRUE(itu::nonsim_hotkey_env_refusal(true, true, no, yes));
  EXPECT_TRUE(itu::nonsim_hotkey_env_refusal(false, false, no, yes));
  EXPECT_TRUE(itu::nonsim_hotkey_env_refusal(true, false, none, none));
  // Hook refuses -> refused even though the real check passes.
  EXPECT_TRUE(itu::nonsim_hotkey_env_refusal(false, true, yes, none));
  EXPECT_TRUE(itu::nonsim_hotkey_env_refusal(false, true, none, no));
  const auto remote = itu::nonsim_hotkey_env_refusal(true, true, none, none);
  ASSERT_TRUE(remote);
  EXPECT_NE(remote->find("Remote Desktop"), std::string::npos);
  const auto con = itu::nonsim_hotkey_env_refusal(false, false, none, none);
  ASSERT_TRUE(con);
  EXPECT_NE(con->find("conhost"), std::string::npos);
}

#ifdef _WIN32
TEST(AppRunnerHumanGate, NonSimAcceptsAConhostConsole) {
  if (!real_env_accepts_fwd()) GTEST_SKIP() << "this console is not a top-level conhost window (or RDP)";
  EXPECT_NO_THROW(make_nonsim({}));
}

// F3: Windows Terminal / ConPTY cannot tell tabs apart -> refused for non-sim.
TEST(AppRunnerHumanGate, NonSimRefusesANonConhostConsole) {
  NonSimOpts o;
  o.conhost = false;
  EXPECT_THROW(make_nonsim(o), std::invalid_argument);
  o.kind = "mock";  // sim keeps the old behaviour
  EXPECT_NO_THROW(make_nonsim(o));
}

// F3: --hotkey-any-window is sim-only.
TEST(AppRunnerHumanGate, NonSimRefusesAnyWindow) {
  NonSimOpts o;
  o.any_window = true;
  EXPECT_THROW(make_nonsim(o), std::invalid_argument);
  o.kind = "mock";
  EXPECT_NO_THROW(make_nonsim(o));
}

// F4: stale_s <= min(0.25, cycle_dt * watchdog_factor) = 0.133 s (default.yaml).
TEST(AppRunnerHumanGate, NonSimCapsTheStaleTimeout) {
  NonSimOpts o;
  for (const double s : {0.2, 0.3, 1.0}) {
    o.stale_s = s;
    EXPECT_THROW(make_nonsim(o), std::invalid_argument) << s;
  }
  o.kind = "mock";
  o.stale_s = 1.0;
  EXPECT_NO_THROW(make_nonsim(o));
  if (!real_env_accepts_fwd()) GTEST_SKIP() << "acceptance of 0.12 s needs a real conhost console";
  o.kind = "udp";
  o.stale_s = 0.12;
  EXPECT_NO_THROW(make_nonsim(o));
}

// F5: Remote Desktop session refused for non-sim.
TEST(AppRunnerHumanGate, NonSimRefusesARemoteSession) {
  NonSimOpts o;
  o.remote = true;
  EXPECT_THROW(make_nonsim(o), std::invalid_argument);
  o.kind = "mock";
  EXPECT_NO_THROW(make_nonsim(o));
}
#endif

// N1: the remote-session check runs on every poll; true -> permanent fault.
TEST(Win32HotkeyGate, RemoteSessionDuringTheRunIsAPermanentFault) {
  std::atomic<bool> remote{false};
  Win32HotkeyConfig cfg;
  cfg.remote_session = [&remote] { return remote.load(); };
  Manual m(cfg);
  m.poll();
  m.keys->set(kSpace, true);
  m.poll();
  ASSERT_TRUE(m.hk->is_pressed("space"));
  remote = true;
  EXPECT_FALSE(m.poll());
  ASSERT_EQ(m.handled.size(), 1u);
  EXPECT_EQ(m.handled[0], "hotkey error: remote session");
  EXPECT_FALSE(m.hk->is_pressed("space"));
  EXPECT_TRUE(m.hk->is_pressed("esc"));
  remote = false;
  EXPECT_FALSE(m.poll());  // permanent
  ASSERT_TRUE(m.hk->health_fault());
  EXPECT_EQ(*m.hk->health_fault(), "hotkey error: remote session");
}

// N1: a throwing remote-session check is a fault too.
TEST(Win32HotkeyGate, ThrowingRemoteSessionCheckIsAFault) {
  Win32HotkeyConfig cfg;
  cfg.remote_session = []() -> bool { throw std::runtime_error("wts"); };
  Manual m(cfg);
  EXPECT_FALSE(m.poll());
  ASSERT_EQ(m.handled.size(), 1u);
  EXPECT_EQ(m.handled[0], "hotkey error: wts");
}

// N3: estop and reset pressed in the same poll -> the reset is refused (its
// released_at, the previous poll, is before the latch).
TEST(AppRunnerHumanGate, EstopAndResetInTheSamePollRefusesTheReset) {
  HumanHarness h;
  h.run_until(0.5);
  h.keys->set(kEsc, true);
  h.keys->set(kR, true);
  h.run_until(h.clk.t + 0.1);
  EXPECT_TRUE(h.estopped());
  EXPECT_EQ(h.runner->safety().estop_reason(), "estop hotkey");
  EXPECT_EQ(h.log.count(LogLevel::Warn, "reset was pressed before this E-stop latched"), 1);
  h.keys->set(kEsc, false);
  h.keys->set(kR, false);
  h.run_until(h.clk.t + 0.1);
  h.tap(kR);  // a press after the latch clears it
  EXPECT_FALSE(h.estopped());
}

// N4: AppRunner, its hotkey and SafetyLayer share one clock.
TEST(AppRunnerHumanGate, SafetyLayerUsesTheRunnerClock) {
  HumanHarness h;
  h.run_until(0.5);
  h.runner->safety().trigger_estop("manual");
  ASSERT_TRUE(h.runner->safety().estop_latched_at());
  EXPECT_DOUBLE_EQ(*h.runner->safety().estop_latched_at(), h.clk.t);
}
