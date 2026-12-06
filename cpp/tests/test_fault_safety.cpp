// P5.3 — sidecar faults -> safety, in lockstep on a virtual clock
// (APP_LOOP_AND_IPC.md §4.8, §4.9, §4.13, §5.5, §7 row P5.3).
//
// The real AppRunner control loop (AppConfig::manual_step: step() = one control
// wake-up, the same code the control thread runs) + ControlPipeline +
// SafetyLayer + a CapturePublisher, driven by SimIpcSource: a FrameSource that
// plays an IPC timeline on a VirtualClock instead of spawning a sidecar —
// 30 fps captures, RESULT arrival = capture + latency(capture), the
// IpcFrameSource staleness rule (arrival - capture > max_result_age_s ->
// discarded), session loss (handler -> E-stop, state Lost), operator-driven
// respawn (request_respawn -> READY after a delay, session_id + 1) and
// scripted operator events. Every assertion is on the CapturePublisher history
// (what the robot would have received) or on SafetyLayer state sampled after
// each wake-up. No threads, no processes, no wall clock: fully deterministic.
#include "itu/app_runner.hpp"
#include "itu/capture_publisher.hpp"
#include "itu/config.hpp"
#include "itu/control_pipeline.hpp"
#include "itu/lockstep_driver.hpp"  // VirtualClock
#include "itu/replay_source.hpp"

#include "log_capture.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using itu::AppConfig;
using itu::AppHooks;
using itu::AppRunner;
using itu::CapturedCommand;
using itu::FrameItem;
using itu::JointMap;
using itu::LogLevel;
using itu::OperatorEvent;
using itu::SkeletonFrame;
using itu::SourceState;
using itu::StepResult;
using itu::test_support::LogCapture;

constexpr double kInf = std::numeric_limits<double>::infinity();
const std::string kRepo = GOLDEN_REPO_ROOT;

std::vector<SkeletonFrame> arm_circle_frames() {
  const itu::ReplayData d = itu::load_replay(kRepo + "/tests/fixtures/arm_circle.jsonl");
  std::vector<SkeletonFrame> out;
  for (const auto& it : d.items)
    if (it.kind == itu::ReplayItem::Kind::Frame) out.push_back(it.frame.frame);
  return out;
}

// Simulated IPC timeline (see the file comment). Capture k (k = 1, 2, ...) is at
// k / fps; its RESULT arrives at capture + latency(capture) (kept monotonic).
class SimIpcSource : public itu::FrameSource {
 public:
  struct Config {
    double fps = 30.0;
    double max_result_age_s = 0.100;  // IpcSourceConfig default
    std::function<double(double capture_t)> latency = [](double) { return 0.020; };
    double lose_at = kInf;            // session loss (crash) time
    std::string loss_reason = "EOF (sidecar process exited)";
    double ready_delay_s = 0.3;       // request_respawn -> READY of the new session
    std::vector<OperatorEvent> events;  // sorted by t
  };

  SimIpcSource(itu::VirtualClock& clk, std::vector<SkeletonFrame> frames, Config cfg)
      : clk_(clk), frames_(std::move(frames)), cfg_(std::move(cfg)) {}

  void start() override {}
  void stop() override {}

  std::optional<FrameItem> next_frame(double timeout_s) override {
    const double deadline = clk_.t + timeout_s;
    for (;;) {
      const double t_frame = arrival(k_);
      const double t = std::min({t_frame, cfg_.lose_at, ready_at_});
      if (t > deadline) break;
      clk_.t = std::max(clk_.t, t);
      if (t == cfg_.lose_at) {  // crash: handler first (E-stop), then Lost (§4.13)
        cfg_.lose_at = kInf;
        if (handler_) handler_(cfg_.loss_reason);
        state_ = SourceState::Lost;
        continue;
      }
      if (t == ready_at_) {
        ready_at_ = kInf;
        ++session_;
        state_ = SourceState::Ready;
        ready_since_ = clk_.t;
        continue;
      }
      const double capture = capture_t(k_);
      last_arrival_ = t_frame;
      FrameItem item;
      item.frame_id = k_;
      item.frame = frames_[(k_ - 1) % frames_.size()];
      item.frame.timestamp = capture;
      ++k_;
      if (state_ != SourceState::Ready || capture < ready_since_) {
        ++undelivered;  // no session (or captured before READY): never answered
        continue;
      }
      if (t_frame - capture > cfg_.max_result_age_s) {
        ++stale;  // IpcFrameSource: older than max_result_age_s -> discarded
        continue;
      }
      ++delivered;
      return item;
    }
    clk_.t = deadline;
    return std::nullopt;
  }

  std::vector<OperatorEvent> drain_events() override {
    std::vector<OperatorEvent> out;
    while (ev_ < cfg_.events.size() && cfg_.events[ev_].t <= clk_.t) out.push_back(cfg_.events[ev_++]);
    return out;
  }
  SourceState state() const override { return state_; }
  std::uint64_t session_id() const override { return session_; }
  void set_session_loss_handler(std::function<void(const std::string&)> h) override {
    handler_ = std::move(h);
  }
  void request_respawn() override {
    ++respawn_requests;
    if (state_ != SourceState::Lost) return;  // IpcFrameSource: only a Lost session respawns
    state_ = SourceState::Connecting;
    ready_at_ = clk_.t + cfg_.ready_delay_s;
  }

  int respawn_requests = 0;
  int delivered = 0, stale = 0, undelivered = 0;

 private:
  double capture_t(std::uint64_t k) const { return static_cast<double>(k) / cfg_.fps; }
  double arrival(std::uint64_t k) const {
    const double c = capture_t(k);
    return std::max(c + cfg_.latency(c), last_arrival_);
  }

  itu::VirtualClock& clk_;
  std::vector<SkeletonFrame> frames_;
  Config cfg_;
  std::uint64_t k_ = 1;
  double last_arrival_ = 0.0;
  std::size_t ev_ = 0;
  SourceState state_ = SourceState::Ready;
  std::uint64_t session_ = 1;
  double ready_at_ = kInf;
  double ready_since_ = 0.0;
  std::function<void(const std::string&)> handler_;
};

// CapturePublisher that also records the clock time of the first on_estop().
class EstopTimePublisher : public itu::CapturePublisher {
 public:
  explicit EstopTimePublisher(std::function<double()> clock)
      : itu::CapturePublisher(clock), clock_(std::move(clock)) {}
  void on_estop() override {
    if (!estop_t) estop_t = clock_();
    itu::CapturePublisher::on_estop();
  }
  std::optional<double> estop_t;

 private:
  std::function<double()> clock_;
};

struct Sample {
  double t = 0.0;
  bool estopped = false;
  bool ramping = false;
  std::optional<double> loss_started_at;
  SourceState state = SourceState::Ready;
  std::uint64_t session = 0;
};

struct FrameRecord {
  double t = 0.0;
  StepResult res;
};

struct Harness {
  itu::VirtualClock clk;
  EstopTimePublisher* pub = nullptr;
  SimIpcSource* src = nullptr;
  std::unique_ptr<AppRunner> runner;
  std::vector<Sample> samples;
  std::vector<FrameRecord> frames;
  double cycle_dt = 0.0, source_timeout_s = 0.0, source_estop_s = 0.0;
  itu::SafetyConfig scfg;

  Harness(SimIpcSource::Config sc, bool with_hotkey) {
    AppConfig ac;
    ac.cfg = itu::load_config(kRepo + "/config/default.yaml");
    ac.publisher_kind = "mock";
    ac.with_hotkey = with_hotkey;
    ac.clock = clk.fn();
    ac.manual_step = true;
    const double loop_dt = itu::default_loop_dt(ac.cfg);
    cycle_dt = itu::cycle_dt_from_cfg(ac.cfg, loop_dt);
    std::tie(source_timeout_s, source_estop_s) = itu::source_loss_limits(ac.cfg, cycle_dt);
    scfg = itu::build_safety_config(ac.cfg, loop_dt, with_hotkey, "mock");
    AppHooks hooks;
    hooks.after_frame = [this](const StepResult& r) { frames.push_back({clk.t, r}); };
    auto p = std::make_unique<EstopTimePublisher>(clk.fn());
    pub = p.get();
    runner = std::make_unique<AppRunner>(
        std::move(ac), std::move(p),
        [&](std::function<void()>) {
          auto s = std::make_unique<SimIpcSource>(clk, arm_circle_frames(), std::move(sc));
          src = s.get();
          return s;
        },
        std::move(hooks));
    runner->start();
  }
  ~Harness() { runner->stop(); }

  // Control wake-ups (+ the watchdog tick the safety thread would run) until t_end.
  void run_until(double t_end) {
    while (clk.t < t_end) {
      ASSERT_TRUE(runner->step());
      runner->safety().watchdog_tick();
      const auto ds = runner->safety().debug_state();
      samples.push_back({clk.t, ds.estopped, ds.ramping, ds.loss_started_at, src->state(),
                         src->session_id()});
    }
  }

  std::vector<CapturedCommand> history() const { return pub->history(); }
  double v() const { return scfg.max_output_velocity_rad_s; }
  double dt_cap() const { return scfg.cycle_dt_s * scfg.watchdog_factor; }

  // Last Cmd frame at or before t (nullopt if none).
  std::optional<FrameRecord> last_cmd_before(double t) const {
    std::optional<FrameRecord> r;
    for (const auto& f : frames)
      if (f.t <= t && f.res.stage == StepResult::Stage::Cmd) r = f;
    return r;
  }
  const Sample* first_sample(const std::function<bool(const Sample&)>& pred) const {
    for (const auto& s : samples)
      if (pred(s)) return &s;
    return nullptr;
  }
};

double max_abs_diff(const JointMap& a, const JointMap& b) {
  double m = 0.0;
  for (const auto& [j, x] : a)
    if (const auto it = b.find(j); it != b.end()) m = std::max(m, std::abs(x - it->second));
  return m;
}

// The limiter law, over consecutive set_target calls: |dq| <= v * min(dt, cap).
// Returns the number of pairs where it was binding (|dq| within 1e-9 of the bound
// and the bound > 0).
int expect_slew_bounded(const std::vector<CapturedCommand>& h, double v, double cap) {
  int binding = 0;
  for (std::size_t i = 1; i < h.size(); ++i) {
    const double dt = std::min(std::max(h[i].t - h[i - 1].t, 0.0), cap);
    const double bound = v * dt;
    for (const auto& [j, q] : h[i].command.positions) {
      const auto it = h[i - 1].command.positions.find(j);
      if (it == h[i - 1].command.positions.end()) continue;
      const double d = std::abs(q - it->second);
      EXPECT_LE(d, bound + 1e-9) << "joint " << j << " at t=" << h[i].t << " (dt=" << dt << ")";
      if (bound > 0.0 && d >= bound - 1e-9) ++binding;
    }
  }
  return binding;
}

}  // namespace

// (a) Slow sidecar: from capture t_s on, every RESULT arrives 250 ms after its
// capture -> stale -> no usable frame. conf-0 updates from t + 66.7 ms (t = the
// last usable frame), ramp from 0.5 s after the first conf-0 update, E-stop
// ("source lost") at t + 3.0 s; output held during grace, then ramps to
// safe_pose, then frozen by the E-stop; slew-limited throughout.
TEST(FaultSafety, StaleResultsRampThenEstop) {
  SimIpcSource::Config sc;
  sc.latency = [](double c) { return c < 3.0 ? 0.020 : 0.250; };
  Harness h(sc, /*with_hotkey=*/false);  // mock: no deadman (sim/CI)
  h.run_until(7.0);

  const auto last = h.last_cmd_before(kInf);
  ASSERT_TRUE(last);
  const double t = last->t;  // last usable frame
  EXPECT_NEAR(t, 89.0 / 30.0 + 0.020, 1e-9);  // capture 89/30 < 3.0 < 90/30
  EXPECT_GT(h.src->stale, 100);
  for (const auto& f : h.frames) EXPECT_LE(f.t, t) << "a stale result was delivered";

  // conf-0 from t + source_timeout_s (the wake-up lands on the D8 deadline).
  const Sample* l = h.first_sample([](const Sample& s) { return s.loss_started_at.has_value(); });
  ASSERT_NE(l, nullptr);
  const double t_conf0 = *l->loss_started_at;
  EXPECT_NEAR(h.source_timeout_s, 2.0 / 30.0, 1e-12);
  EXPECT_GE(t_conf0 - t, h.source_timeout_s - 1e-9);
  EXPECT_LE(t_conf0 - t, h.source_timeout_s + 1e-6);

  // Ramp from 0.5 s (grace) after the first conf-0 update (+ <= one wake-up).
  const Sample* r = h.first_sample([](const Sample& s) { return s.ramping; });
  ASSERT_NE(r, nullptr);
  EXPECT_GE(r->t - t_conf0, h.scfg.loss_grace_period_s - 1e-9);
  EXPECT_LE(r->t - t_conf0, h.scfg.loss_grace_period_s + h.cycle_dt + 1e-9);

  // E-stop at t + 3.0 s ("source lost" only).
  ASSERT_TRUE(h.pub->estop_t);
  EXPECT_GE(*h.pub->estop_t - t, h.source_estop_s - 1e-9);
  EXPECT_LE(*h.pub->estop_t - t, h.source_estop_s + 1e-6);
  EXPECT_EQ(h.runner->safety().estop_reasons(), std::vector<std::string>{"source lost"});
  for (const auto& s : h.samples) EXPECT_EQ(s.estopped, s.t >= *h.pub->estop_t) << s.t;

  const auto hist = h.history();
  const JointMap held = last->res.filtered->positions;
  JointMap at_estop;
  double prev_to_held = kInf, prev_to_safe = kInf;
  for (const auto& c : hist) {
    const JointMap& q = c.command.positions;
    if (c.t <= t) continue;
    if (c.t < r->t) {  // grace: converges on (never moves away from) the held pose
      const double d = max_abs_diff(q, held);
      EXPECT_LE(d, prev_to_held + 1e-12) << c.t;
      prev_to_held = d;
    } else if (c.t < *h.pub->estop_t) {  // ramp: monotonically towards safe_pose
      const double d = max_abs_diff(q, h.scfg.safe_pose);
      EXPECT_LE(d, prev_to_safe + 1e-12) << c.t;
      prev_to_safe = d;
      at_estop = q;
    } else {  // E-stopped: frozen
      EXPECT_EQ(q, at_estop) << c.t;
    }
  }
  EXPECT_LE(prev_to_held, 1e-12);  // reached the held pose before the ramp
  EXPECT_LE(prev_to_safe, 1e-9);   // ramp (1.5 s) completed before the E-stop
  expect_slew_bounded(hist, h.v(), h.dt_cap());
}

// (a) Recovery before 3 s: results become fresh again 1.5 s after they went
// stale (ramp active) -> automatic resume, no E-stop; the return from the ramp
// pose to the tracked pose starts from the sent pose and is slew-limited.
TEST(FaultSafety, StaleRecoveryBeforeEstopResumesSlewLimited) {
  SimIpcSource::Config sc;
  sc.latency = [](double c) { return (c >= 3.0 && c < 4.5) ? 0.250 : 0.020; };
  Harness h(sc, /*with_hotkey=*/false);
  h.run_until(9.0);

  EXPECT_FALSE(h.pub->estop_t);
  EXPECT_FALSE(h.runner->safety().estopped());
  const Sample* r = h.first_sample([](const Sample& s) { return s.ramping; });
  ASSERT_NE(r, nullptr);
  EXPECT_LT(r->t, 4.5);
  EXPECT_FALSE(h.samples.back().ramping);
  EXPECT_FALSE(h.samples.back().loss_started_at.has_value());

  // First usable frame after the stale window.
  const FrameRecord* rec = nullptr;
  for (const auto& f : h.frames)
    if (f.t > r->t && f.res.stage == StepResult::Stage::Cmd) {
      rec = &f;
      break;
    }
  ASSERT_NE(rec, nullptr);
  // Fresh again from capture 4.5 s on, but RESULTs arrive in order: the first
  // fresh one waits behind the backlog of 250 ms-late ones.
  EXPECT_GE(rec->t, 4.5);
  EXPECT_LT(rec->t, 4.5 + 0.250 + 2.0 / 30.0);
  EXPECT_LT(rec->t, 3.0 + h.source_estop_s);  // before the D8 E-stop would fire

  const auto hist = h.history();
  JointMap before;  // last pose sent before the recovery frame
  for (const auto& c : hist)
    if (c.t < rec->t) before = c.command.positions;
  ASSERT_FALSE(before.empty());
  // hw-safety F-B: after the D8 ramp the filter is reseeded from the pose
  // actually sent, so the recovery frame's command starts there (within one
  // velocity step) instead of jumping toward the tracked target; the return is
  // velocity/acceleration limited and every sent step stays slew-bounded.
  // Joints with filter limits (default.yaml has none for shoulder yaw / torso:
  // those pass the filter unclamped and are bounded by the safety slew only).
  JointMap limited;
  for (const auto& [j, x] : rec->res.filtered->positions)
    if (itu::ControlPipelineConfig::from_yaml(itu::load_config(kRepo + "/config/default.yaml"))
            .limiter.limits.count(j))
      limited[j] = x;
  EXPECT_LE(max_abs_diff(limited, before), h.v() * h.dt_cap());
  expect_slew_bounded(hist, h.v(), h.dt_cap());
  // ... and output converges back onto the tracked command.
  const auto lastc = h.last_cmd_before(kInf);
  ASSERT_TRUE(lastc);
  EXPECT_LE(max_abs_diff(hist.back().command.positions, lastc->res.filtered->positions), 1e-9);
}

// (b) Crash (session loss) at t -> E-stop at t (+ <= 1 tick). Reset with the
// deadman held -> refused (the reset edge still requests the respawn, §4.13:
// the new session comes up E-stopped). Release, reset -> cleared. After the new
// session's READY, frames flow but nothing moves until the deadman is pressed
// again; the new session resets smoother/filter and the output resumes
// slew-bounded from the held pose.
TEST(FaultSafety, CrashEstopsAtOnceResetRespawnNeedsDeadman) {
  LogCapture log;
  SimIpcSource::Config sc;
  const double t_crash = 3.0;
  sc.lose_at = t_crash;
  sc.events = {{"deadman", true, 0.2},  {"reset", true, 3.3},  {"reset", false, 3.35},
               {"deadman", false, 3.8}, {"reset", true, 4.0},  {"reset", false, 4.05},
               {"deadman", true, 5.5}};
  Harness h(sc, /*with_hotkey=*/true);  // deadman required (ScriptedHotkey)
  h.run_until(8.0);

  // E-stop at the crash, from the session-loss handler.
  ASSERT_TRUE(h.pub->estop_t);
  EXPECT_GE(*h.pub->estop_t, t_crash);
  EXPECT_LE(*h.pub->estop_t - t_crash, h.cycle_dt);
  const auto before_crash = h.last_cmd_before(t_crash);
  ASSERT_TRUE(before_crash);

  auto sample_at = [&](double t) {
    const Sample* s = h.first_sample([t](const Sample& x) { return x.t >= t; });
    EXPECT_NE(s, nullptr);
    return s ? *s : Sample{};
  };
  // Reset at 3.3 with the deadman held: refused, but the respawn was requested.
  const Sample s1 = sample_at(3.3);
  EXPECT_TRUE(s1.estopped);
  EXPECT_EQ(s1.state, SourceState::Connecting);
  EXPECT_EQ(log.count(LogLevel::Warn, "E-stop reset refused: release the deadman first"), 1);
  // New session READY (still E-stopped).
  const Sample s2 = sample_at(3.75);
  EXPECT_TRUE(s2.estopped);
  EXPECT_EQ(s2.state, SourceState::Ready);
  EXPECT_EQ(s2.session, 2u);
  // Release, reset at 4.0 -> cleared; no second respawn (the session is Ready).
  const Sample s3 = sample_at(4.0);
  EXPECT_FALSE(s3.estopped);
  EXPECT_EQ(h.src->respawn_requests, 1);
  EXPECT_FALSE(h.runner->safety().estopped());
  EXPECT_EQ(log.count(LogLevel::Warn, "new source session: smoother/filter reset"), 1);

  // Frames of session 2 produce commands from ~READY on ...
  int cmds_new_session = 0;
  for (const auto& f : h.frames)
    if (f.t > 3.6 && f.t < 5.5 && f.res.stage == StepResult::Stage::Cmd) ++cmds_new_session;
  EXPECT_GT(cmds_new_session, 40);

  // ... but nothing moves from the crash until the deadman is pressed again.
  const auto hist = h.history();
  JointMap held;
  for (const auto& c : hist)
    if (c.t < *h.pub->estop_t) held = c.command.positions;
  ASSERT_FALSE(held.empty());
  std::optional<CapturedCommand> first_after_press;
  bool moved_after_press = false;
  for (const auto& c : hist) {
    if (c.t >= *h.pub->estop_t && c.t < 5.5) EXPECT_EQ(c.command.positions, held) << c.t;
    if (c.t >= 5.5) {
      if (!first_after_press) first_after_press = c;
      if (max_abs_diff(c.command.positions, held) > 1e-6) moved_after_press = true;
    }
  }
  ASSERT_TRUE(first_after_press);
  EXPECT_TRUE(moved_after_press);
  // Resume is slew-bounded from the held pose (and the limiter binds: the new
  // session's target is far from where the robot was held).
  EXPECT_LE(max_abs_diff(first_after_press->command.positions, held), h.v() * h.dt_cap() + 1e-9);
  const int binding = expect_slew_bounded(hist, h.v(), h.dt_cap());
  EXPECT_GT(binding, 0);
  EXPECT_TRUE(h.samples.back().state == SourceState::Ready);
  EXPECT_FALSE(h.samples.back().estopped);
}

// The test hooks are refused for any non-sim publisher.
TEST(FaultSafety, TestHooksRefusedForNonSimPublisher) {
  itu::VirtualClock clk;
  auto factory = [&](std::function<void()>) {
    return std::make_unique<SimIpcSource>(clk, arm_circle_frames(), SimIpcSource::Config{});
  };
  for (const bool manual : {true, false}) {
    AppConfig ac;
    ac.cfg = itu::load_config(kRepo + "/config/default.yaml");
    ac.publisher_kind = "udp";
    ac.manual_step = manual;
    if (!manual) ac.clock = clk.fn();
    EXPECT_THROW(AppRunner(std::move(ac), std::make_unique<itu::CapturePublisher>(clk.fn()), factory),
                 std::invalid_argument)
        << "manual_step=" << manual;
  }
}

// AppRunner::step() is only for manual_step runners.
TEST(FaultSafety, StepRequiresManualMode) {
  AppConfig ac;
  ac.cfg = itu::load_config(kRepo + "/config/default.yaml");
  ac.publisher_kind = "mock";
  itu::VirtualClock clk;
  AppRunner r(std::move(ac), std::make_unique<itu::CapturePublisher>(clk.fn()),
              [&](std::function<void()>) {
                return std::make_unique<SimIpcSource>(clk, arm_circle_frames(),
                                                      SimIpcSource::Config{});
              });
  EXPECT_THROW(r.step(), std::logic_error);
}
