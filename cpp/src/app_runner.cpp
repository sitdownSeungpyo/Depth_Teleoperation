#include "itu/app_runner.hpp"

#include "itu/interpolating_publisher.hpp"  // perf_now_seconds
#include "itu/log.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <utility>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>  // timeBeginPeriod / timeEndPeriod (winmm, linked by itu_publisher)
#endif

namespace itu {

const char* to_string(StopReason r) {
  switch (r) {
    case StopReason::NotStopped: return "not_stopped";
    case StopReason::Requested: return "requested";
    case StopReason::Duration: return "duration";
    case StopReason::EndOfSource: return "end_of_source";
    case StopReason::ControlError: return "control_error";
  }
  return "?";
}

std::string safety_status_suffix(const SafetyLayer::Status& st,
                                 const std::map<std::string, std::string>& stalled) {
  std::vector<std::string> parts;
  if (st.arm_refused)
    parts.push_back("ARM REFUSED: " + *st.arm_refused);
  else if (st.estopped)
    parts.push_back("E-STOP: " + (st.estop_reason && !st.estop_reason->empty() ? *st.estop_reason
                                                                                : std::string("?")));
  if (st.hold_latched && !st.hold_latched->empty()) parts.push_back("HOLD: " + *st.hold_latched);
  if (!st.collision_held.empty()) {
    std::string g;
    for (const auto& x : st.collision_held) g += (g.empty() ? "" : ",") + x;
    parts.push_back("self-collision held: " + g);
  }
  if (!stalled.empty()) {
    std::string a;
    for (const auto& [arm, kind] : stalled) a += (a.empty() ? "" : ", ") + arm + " (" + kind + ")";
    parts.push_back("avoidance stalled: " + a);
  }
  std::string out;
  for (const auto& p : parts) out += " | " + p;
  return out;
}

std::optional<std::string> nonsim_hotkey_env_refusal(bool real_remote, bool real_conhost,
                                                     const std::function<bool()>& hook_remote,
                                                     const std::function<bool()>& hook_conhost) {
  if (real_remote || (hook_remote && hook_remote()))
    return std::string("Remote Desktop session (run it at the robot's PC)");
  if (!real_conhost || (hook_conhost && !hook_conhost()))
    return std::string(
        "the console is not a classic top-level conhost window (Windows Terminal / ConPTY / no "
        "console), so console focus cannot be established; start it in conhost, e.g. "
        "`conhost.exe itu_replay.exe ...`");
  return std::nullopt;
}

namespace {
double optional_double(const YAML::Node& s, const char* key, double dflt) {
  if (!s || !s.IsMap()) return dflt;
  const YAML::Node n = s[key];
  if (!n || n.IsNull()) return dflt;
  try {
    return n.as<double>();
  } catch (const YAML::Exception&) {
    throw std::invalid_argument(std::string("safety.") + key + " must be a number");
  }
}
}  // namespace

std::unique_ptr<Win32HotkeyBackend> AppRunner::make_human_hotkey(const SafetyConfig& scfg) {
  Win32HotkeyConfig hc;
  hc.deadman_key = scfg.deadman_key;
  hc.estop_key = scfg.estop_key;
  const YAML::Node s = config_.cfg["safety"];
  if (s && s.IsMap() && s["reset_key"] && !s["reset_key"].IsNull()) {
    try {
      hc.reset_key = s["reset_key"].as<std::string>();
    } catch (const YAML::Exception&) {
      throw std::invalid_argument("safety.reset_key must be a key name");
    }
  }
  hc.poll_hz = optional_double(s, "hotkey_poll_hz", hc.poll_hz);
  hc.stale_s = optional_double(s, "hotkey_stale_s", hc.stale_s);
  hc.poll_thread = !config_.manual_step;
  Win32HotkeyBackend::KeyStateFn keys = config_.hotkey_key_state;
  Win32HotkeyBackend::FocusFn focus = config_.hotkey_focus;
  if (!keys) {
#ifdef _WIN32
    keys = win32_key_state();
    // Non-sim: the foreground window must be the console window itself.
    if (!focus) focus = win32_console_focus(!config_.hotkey_any_window, /*exact=*/!sim_);
#else
    throw std::invalid_argument("AppRunner: the Win32 hotkey backend is only available on Windows");
#endif
  }
  if (!sim_) {
    // Hardware-safety gate for real publishers (see AppConfig).
    const std::string pub = "publisher '" + config_.publisher_kind + "' (not a sim)";
    if (config_.hotkey_any_window)
      throw std::invalid_argument("--hotkey-any-window is refused for " + pub +
                                  ": deadman/reset must count only in this console");
    const double cap = std::min(0.25, scfg.cycle_dt_s * scfg.watchdog_factor);
    if (!(hc.stale_s <= cap)) {
      char msg[192];
      std::snprintf(msg, sizeof(msg), "safety.hotkey_stale_s = %.3f s is above %.3f s "
                    "(min(0.25, cycle_dt * watchdog_factor))", hc.stale_s, cap);
      throw std::invalid_argument(std::string(msg) + " for " + pub);
    }
    bool real_remote = true, real_conhost = false;  // off Windows: no real check -> refuse
#ifdef _WIN32
    real_remote = win32_remote_session();
    real_conhost = win32_console_is_conhost();
#endif
    if (const std::optional<std::string> why =
            nonsim_hotkey_env_refusal(real_remote, real_conhost, config_.hotkey_remote_session,
                                      config_.hotkey_console_is_conhost))
      throw std::invalid_argument("--hotkey win32 is refused for " + pub + ": " + *why);
    // Re-checked on every poll: a Remote Desktop session started later latches
    // E-stop("hotkey error: remote session"). The hook can only add a refusal.
    hc.remote_session = [hook = config_.hotkey_remote_session] {
      bool remote = hook && hook();
#ifdef _WIN32
      remote = remote || win32_remote_session();
#else
      remote = true;
#endif
      return remote;
    };
  }
  return std::make_unique<Win32HotkeyBackend>(std::move(hc), std::move(keys), std::move(focus),
                                              clock_);
}

AppRunner::AppRunner(AppConfig config, std::unique_ptr<Publisher> publisher,
                     const SourceFactory& source, AppHooks hooks)
    : config_(std::move(config)), hooks_(std::move(hooks)), publisher_(std::move(publisher)) {
  clock_ = config_.clock ? config_.clock : std::function<double()>([] { return perf_now_seconds(); });
  if (!publisher_) throw std::invalid_argument("AppRunner: publisher is null");
  if (!source) throw std::invalid_argument("AppRunner: source factory is empty");
  if (config_.publisher_kind.empty())
    throw std::invalid_argument("AppRunner: AppConfig::publisher_kind is required (mock, mujoco, "
                                "pybullet, udp, dynamixel, ...)");
  // Test hooks (no watchdog thread / virtual clock) must never drive real hardware.
  if ((config_.manual_step || config_.clock) && !is_sim_publisher(config_.publisher_kind))
    throw std::invalid_argument("AppRunner: manual_step / clock are test hooks, sim publishers "
                                "only (publisher '" + config_.publisher_kind + "')");
  // Live runner is Mode A: its joint table must be the publisher's robot
  // (hardware kinds are pinned to ubp). Throws std::runtime_error.
  check_publisher_model(config_.cfg, config_.publisher_kind, "analytic");
  const double loop_dt = default_loop_dt(config_.cfg);
  const double cycle_dt = cycle_dt_from_cfg(config_.cfg, loop_dt);
  const bool sim = is_sim_publisher(config_.publisher_kind);
  sim_ = sim;
  if (const YAML::Node m = config_.cfg["main"]; m && m.IsMap()) {
    if (const YAML::Node e = m["latency_log_every"]; e && !e.IsNull()) {
      try {
        log_every_ = e.as<int>();
      } catch (const YAML::Exception&) {
        throw std::invalid_argument("main.latency_log_every must be an integer");
      }
      if (log_every_ <= 0) throw std::invalid_argument("main.latency_log_every must be > 0");
    }
  }
  // Python parity (re-review #4 F9): neither override exists for a non-sim
  // publisher — a file or nothing never stands in for a human deadman there.
  if (!sim && (config_.allow_no_deadman || config_.allow_scripted_operator))
    throw std::invalid_argument("AppRunner: --allow-no-deadman / --allow-scripted-operator are "
                                "sim publishers only (publisher '" + config_.publisher_kind + "')");
  scripted_operator_ok_ = sim || config_.allow_scripted_operator;
  const bool human = config_.hotkey == HotkeyKind::Win32;
  // A fake key state is a script, not a human: never on real hardware.
  if ((config_.hotkey_key_state || config_.hotkey_focus) && !sim)
    throw std::invalid_argument("AppRunner: hotkey_key_state / hotkey_focus are test hooks, sim "
                                "publishers only (publisher '" + config_.publisher_kind + "')");
  bool with_hotkey = config_.with_hotkey || human;
  if (!with_hotkey && !sim && !config_.allow_no_deadman) {
    // Fail closed: a non-sim publisher never runs without a deadman by default.
    with_hotkey = true;
    log_message(LogLevel::Warn, "deadman required for publisher '" + config_.publisher_kind +
                                    "' (not a sim): nothing moves without a human deadman "
                                    "(--hotkey win32); pass --allow-no-deadman to override "
                                    "(bench only)");
  }
  // Mode A (app/main.py's mode="analytic"): with mock, the self-collision
  // backstop checks the Mode A kinematics model. Non-sim publishers throw
  // std::invalid_argument without a configured, matching, source-verified model.
  SafetyConfig scfg =
      build_safety_config(config_.cfg, loop_dt, with_hotkey, config_.publisher_kind, "analytic");
  // Live mode: the watchdog runs on its own thread (§5.4). manual_step (tests):
  // the caller ticks it on its virtual clock.
  scfg.watchdog_thread = !config_.manual_step;
  if (human) {
    human_ = make_human_hotkey(scfg);
    log_message(LogLevel::Warn, "human operator keyboard: hold '" + scfg.deadman_key +
                                    "' (deadman), '" + scfg.estop_key + "' = E-stop, '" +
                                    human_->config().reset_key + "' = E-stop reset" +
                                    (config_.hotkey_any_window
                                         ? std::string(" (keys count in ANY window)")
                                         : std::string(" (deadman/reset only while this console "
                                                       "is the foreground window; estop always)")));
  } else if (with_hotkey) {
    hotkey_ = std::make_unique<ScriptedHotkey>(scfg.deadman_key, scfg.estop_key);
    if (!sim && config_.allow_scripted_operator)
      log_message(LogLevel::Warn,
                  "!!! --allow-scripted-operator: SCRIPTED deadman/reset events drive NON-SIM "
                  "publisher '" + config_.publisher_kind +
                  "' (a file, not a human, holds the deadman). Bench only, never on a robot "
                  "with people near it. Scripted resets still cannot clear fault E-stops. !!!");
  } else if (sim) {
    log_message(LogLevel::Warn,
                "!!! DEADMAN DISABLED: running without a deadman switch "
                "(allow_without_deadman=True). Sim/CI only. !!!");
  } else {
    log_message(LogLevel::Warn, "!!! --allow-no-deadman: commands flow to NON-SIM publisher '" +
                                    config_.publisher_kind +
                                    "' WITHOUT a deadman switch. Bench only, never on a robot "
                                    "with people near it. !!!");
  }
  gravity_cfg_ = config_gravity_up(config_.cfg);
  // Safety clock = default monotonic perf counter, the same base the
  // interpolating publishers use for command timestamps (perf_now_seconds).
  HotkeyBackend* hk = hotkey_ ? static_cast<HotkeyBackend*>(hotkey_.get()) : human_.get();
  // One clock source for the loop, the hotkey and SafetyLayer (reset-edge and
  // latch times are compared across them).
  safety_ = std::make_unique<SafetyLayer>(publisher_.get(), scfg, hk, clock_);
  // Poll thread -> E-stop at once. The thread runs only between safety start()
  // and stop() (and is stopped again on a failed start() and in ~AppRunner).
  if (human_)
    human_->set_estop_handler([this](const std::string& r) { safety_->trigger_estop(r); });
  // The source is destroyed before safety_ (reverse declaration order) and
  // stopped before it in stop(), so this callback never outlives safety_.
  source_ = source([this] { safety_->trigger_estop("event overflow"); });
  if (!source_) throw std::invalid_argument("AppRunner: source factory returned null");
  if (source_->lockstep())
    throw std::invalid_argument("AppRunner: lockstep sources run through run_lockstep_replay");
  // §4.8: a lost sidecar session latches E-stop at once (from the source's
  // supervisor thread). Same lifetime argument as the overflow callback.
  source_->set_session_loss_handler([this](const std::string& reason) {
    safety_->trigger_estop("sidecar session lost: " + reason);
  });
  pipeline_ = std::make_unique<ControlPipeline>(config_.cfg, *safety_, cycle_dt);
}

AppRunner::~AppRunner() {
  try {
    stop();
  } catch (...) {
    // stop() already logs; a destructor must not throw.
  }
  // Belt and braces: never destroy a joinable std::thread (std::terminate).
  if (control_.joinable()) {
    stop_flag_.store(true);
    control_.join();
  }
  // The poll thread's E-stop handler uses safety_ (destroyed before human_).
  if (human_) human_->stop();
}

void AppRunner::start() {
  std::lock_guard<std::mutex> lk(lifecycle_mtx_);
  if (started_) throw std::logic_error("AppRunner::start called twice");
  started_ = true;
#ifdef _WIN32
  timer_period_ = timeBeginPeriod(1) == TIMERR_NOERROR;
#endif
  try {
    source_->start();  // app/main.py order: tracker.start(), then safety.start()
    source_started_ = true;
    safety_->start();
    safety_started_ = true;
    pipeline_->start(clock_());
    if (!config_.manual_step) control_ = std::thread([this] { control_main(); });
  } catch (...) {
    // Unwind what was started, in the §5.6 order.
    stop_flag_.store(true);
    if (safety_started_) {
      try {
        safety_->stop();
      } catch (...) {
      }
      safety_started_ = false;
    }
    // SafetyLayer::start() starts the hotkey before the publisher: a failing
    // publisher start leaves the poll thread running.
    if (human_) human_->stop();
    if (source_started_) {
      try {
        source_->stop();
      } catch (...) {
      }
      source_started_ = false;
    }
#ifdef _WIN32
    if (timer_period_) timeEndPeriod(1);
#endif
    timer_period_ = false;
    stopped_ = true;
    throw;
  }
}

void AppRunner::stop() {
  // Before the lifecycle mutex: a hook calling stop() must get the error, not
  // block on the mutex its own thread's stop()er may hold while joining it.
  if (control_id_.load() == std::this_thread::get_id())
    throw std::logic_error("AppRunner::stop called from the control thread");
  std::lock_guard<std::mutex> lk(lifecycle_mtx_);
  if (stopped_) return;
  stopped_ = true;
  // 1. stop flag; 2. join control (the source is still running).
  stop_flag_.store(true);
  if (control_.joinable()) control_.join();
  {
    std::lock_guard<std::mutex> slk(state_mtx_);
    if (reason_ == StopReason::NotStopped) reason_ = StopReason::Requested;
  }
  // 3. safety.stop(): watchdog joined first, then publisher.stop(), hotkey.stop().
  std::exception_ptr first_error;
  if (safety_started_) {
    try {
      safety_->stop();
    } catch (const std::exception& e) {
      log_message(LogLevel::Error, std::string("shutdown: safety.stop failed: ") + e.what());
      first_error = std::current_exception();
    } catch (...) {
      log_message(LogLevel::Error, "shutdown: safety.stop failed");
      first_error = std::current_exception();
    }
    safety_started_ = false;
  }
  // 4. source.stop(): joins the source threads.
  if (source_started_) {
    try {
      source_->stop();
    } catch (const std::exception& e) {
      log_message(LogLevel::Error, std::string("shutdown: source.stop failed: ") + e.what());
      if (!first_error) first_error = std::current_exception();
    } catch (...) {
      log_message(LogLevel::Error, "shutdown: source.stop failed");
      if (!first_error) first_error = std::current_exception();
    }
    source_started_ = false;
  }
#ifdef _WIN32
  if (timer_period_) timeEndPeriod(1);
#endif
  timer_period_ = false;
  // 5. the log sink (caller-owned) outlives this.
  if (first_error) std::rethrow_exception(first_error);
}

bool AppRunner::wait_finished(double timeout_s) {
  std::unique_lock<std::mutex> lk(state_mtx_);
  return finished_cv_.wait_for(lk, std::chrono::duration<double>(std::max(timeout_s, 0.0)),
                               [this] { return finished_; });
}

AppRunResult AppRunner::run(const std::atomic<bool>* external_stop,
                            std::optional<double> duration_s) {
  start();
  const auto t0 = std::chrono::steady_clock::now();
  StopReason by_caller = StopReason::NotStopped;
  for (;;) {
    if (wait_finished(0.01)) break;
    if (external_stop != nullptr && external_stop->load()) {
      by_caller = StopReason::Requested;
      break;
    }
    if (duration_s.has_value() &&
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() >=
            *duration_s) {
      by_caller = StopReason::Duration;
      break;
    }
  }
  if (by_caller != StopReason::NotStopped) {
    std::lock_guard<std::mutex> lk(state_mtx_);
    if (reason_ == StopReason::NotStopped) reason_ = by_caller;
  }
  stop();
  AppRunResult r;
  r.reason = stop_reason();
  r.error = error();
  r.stats = stats();
  r.estopped = safety_->estopped();
  return r;
}

AppStats AppRunner::stats() const {
  AppStats s;
  s.wakeups = wakeups_.load();
  s.frames = frames_.load();
  s.cmds = cmds_.load();
  s.events = events_.load();
  s.source_timeouts = timeouts_.load();
  s.rejected_events = rejected_.load();
  return s;
}

StopReason AppRunner::stop_reason() const {
  std::lock_guard<std::mutex> lk(state_mtx_);
  return reason_;
}

std::string AppRunner::error() const {
  std::lock_guard<std::mutex> lk(state_mtx_);
  return error_;
}

void AppRunner::finish(StopReason reason, std::string error) {
  {
    std::lock_guard<std::mutex> lk(state_mtx_);
    if (reason_ == StopReason::NotStopped) {
      reason_ = reason;
      error_ = std::move(error);
    }
    finished_ = true;
  }
  finished_cv_.notify_all();
}

void AppRunner::control_main() {
  control_id_.store(std::this_thread::get_id());
  // Cleared on every exit, so a later thread reusing this id cannot make a
  // normal stop() throw.
  struct ClearId {
    std::atomic<std::thread::id>& id;
    ~ClearId() { id.store(std::thread::id{}); }
  } clear_id{control_id_};
  try {
    control_loop();
  } catch (const std::exception& e) {
    const std::string what = e.what();
    log_message(LogLevel::Error, "control loop failed: " + what);
    try {
      safety_->trigger_estop("control error: " + what);
    } catch (...) {
    }
    finish(StopReason::ControlError, what);
    return;
  } catch (...) {
    log_message(LogLevel::Error, "control loop failed (unknown exception)");
    try {
      safety_->trigger_estop("control error: unknown exception");
    } catch (...) {
    }
    finish(StopReason::ControlError, "unknown exception");
    return;
  }
  finish(StopReason::NotStopped);  // stop flag: reason set by the stopper
}

void AppRunner::apply_event(const OperatorEvent& e) {
  ++events_;
  // A human keyboard is the operator: a file never holds its deadman or resets.
  if (human_ && (e.key == "deadman" || e.key == "reset")) {
    ++rejected_;
    if (!rejected_warned_) {
      rejected_warned_ = true;
      log_message(LogLevel::Warn, "scripted deadman/reset events ignored: the human keyboard "
                                  "(--hotkey win32) is the operator input");
    }
    if (hooks_.after_event) hooks_.after_event(e);
    return;
  }
  // Non-sim publisher without the opt-in: a scripted deadman/reset is not an
  // operator. Reject it (estop presses below are always honoured).
  if (hotkey_ && !scripted_operator_ok_ && (e.key == "deadman" || e.key == "reset")) {
    ++rejected_;
    if (!rejected_warned_) {
      rejected_warned_ = true;
      log_message(LogLevel::Warn,
                  "scripted operator events rejected for NON-SIM publisher '" +
                      config_.publisher_kind +
                      "': deadman/reset from the replay are not a human (nothing moves; "
                      "--allow-scripted-operator overrides, bench only)");
    }
    if (hooks_.after_event) hooks_.after_event(e);
    return;
  }
  // reset press edge -> reset_estop() (it logs, and refuses while the deadman is
  // held); if the source lost its session, the same edge requests a new one
  // (§4.9: operator-driven respawn only; the E-stop stays latched if refused).
  // Non-sim: a scripted reset may only clear an "estop hotkey" latch; faults
  // need a real operator (refused -> no respawn either).
  if (hotkey_ && hotkey_->apply(e)) {
    const bool cleared =
        sim_ ? safety_->reset_estop() : safety_->reset_estop_if_reason("estop hotkey");
    if ((sim_ || cleared) && source_->state() == SourceState::Lost) source_->request_respawn();
  }
  if (e.key == "estop" && e.pressed) safety_->trigger_estop("estop hotkey");
  if (hooks_.after_event) hooks_.after_event(e);
}

void AppRunner::poll_human() {
  if (const std::optional<std::string> fault = human_->health_fault()) {
    safety_->trigger_estop(*fault);  // logs once per latch / new reason
    if (human_->take_reset_edge())
      log_message(LogLevel::Warn, "E-stop reset refused (" + *fault + ")");
    return;
  }
  const std::optional<ResetEdge> edge = human_->take_reset_edge();
  if (!edge) return;
  const std::string& key = human_->config().reset_key;
  // A reset edge is acted on only while fresh (<= 2 control cycles old).
  const double age = clock_() - edge->pressed_at;
  if (age > 2.0 * pipeline_->cycle_dt()) {
    char msg[128];
    std::snprintf(msg, sizeof(msg), "%.3f s old", age);
    log_message(LogLevel::Warn, "E-stop reset key (" + key + ") edge ignored: stale (" + msg +
                                    "); press it again");
    return;
  }
  const bool was = safety_->estopped();
  // Human: any latch; refused while the deadman is held, and (under the same
  // lock) when the press is older than the current latch.
  // released_at (the previous poll): a latch anywhere inside the poll window
  // that saw the press (e.g. estop + reset in the same poll) refuses it.
  const bool cleared = safety_->reset_estop_pressed_at(edge->released_at);
  if (was)
    log_message(LogLevel::Warn,
                cleared ? "E-stop reset by operator (" + key + "); press the deadman to resume"
                : human_->is_pressed(human_->config().deadman_key)
                    ? "E-stop reset refused (" + key + "): release the deadman, then retry"
                    : "E-stop reset refused (" + key + "): press it again");
  // Same rule as the sim scripted reset (§4.13): respawn even if refused.
  if (source_->state() == SourceState::Lost) source_->request_respawn();
}

void AppRunner::control_loop() {
  while (!stop_flag_.load())
    if (!wakeup()) return;
}

bool AppRunner::step() {
  if (!config_.manual_step) throw std::logic_error("AppRunner::step needs AppConfig::manual_step");
  {
    std::lock_guard<std::mutex> lk(lifecycle_mtx_);
    if (!started_ || stopped_) throw std::logic_error("AppRunner::step outside start()..stop()");
  }
  return wakeup();
}

bool AppRunner::wakeup() {
  // Wake at least every cycle, and exactly at the next D8 threshold.
  double timeout = pipeline_->cycle_dt();
  const double t_wait = clock_();
  if (const auto deadline = pipeline_->next_source_deadline(t_wait))
    timeout = std::min(timeout, std::max(*deadline - t_wait, 0.0));
  std::optional<FrameItem> item = source_->next_frame(timeout);
  if (stop_flag_.load()) return false;  // shutdown: no further pipeline/safety calls
  ++wakeups_;
  if (!item && config_.stop_at_end_of_source && source_->state() == SourceState::Stopped) {
    item = source_->next_frame(0.0);  // the last frame may land after the timeout
    if (!item) {
      // Trailing events (e.g. an estop after the last frame) were pushed
      // before Stopped: apply them before ending (lockstep parity).
      for (const OperatorEvent& e : source_->drain_events()) apply_event(e);
      finish(StopReason::EndOfSource);
      return false;
    }
  }
  for (const OperatorEvent& e : source_->drain_events()) apply_event(e);
  if (human_) poll_human();
  const double now = clock_();
  if (pipeline_->on_source_timeout(now)) ++timeouts_;
  if (!item) return true;
  // A new source session never inherits the previous one's smoother/filter
  // state. Checked before every frame (a frame of session N+1 can only arrive
  // after session_id() became N+1).
  if (const std::uint64_t sid = source_->session_id(); sid != seen_session_) {
    if (seen_session_ != 0) pipeline_->on_new_session(config_.recalibrate_on_new_session);
    seen_session_ = sid;
  }
  std::optional<SkeletonFrame> frame;
  if (!item->no_body)
    frame = std::move(item->frame);
  else if (item->frame.operator_reacquired)
    pipeline_->on_operator_reacquired();  // the flag rides on a no_body item: not lost
  const auto& g = item->gravity_up ? item->gravity_up : gravity_cfg_;
  const StepResult res = pipeline_->on_frame(frame, now, g);
  ++frames_;
  if (res.stage == StepResult::Stage::Cmd) {
    const std::uint64_t n = ++cmds_;
    safety_->watchdog_tick();  // app/main.py parity (after a forwarded command)
    // app/main.py periodic loop line (every main.latency_log_every commands):
    // what the safety layer blocks and why (C1c), at WARNING when anything is.
    if (n % static_cast<std::uint64_t>(log_every_) == 0) {
      const std::string status =
          safety_status_suffix(safety_->status(), pipeline_->avoidance_stalled());
      if (!status.empty()) log_message(LogLevel::Warn, "safety status" + status);
    }
  }
  if (hooks_.after_frame) hooks_.after_frame(res);
  return true;
}

}  // namespace itu
