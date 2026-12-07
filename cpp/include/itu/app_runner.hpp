// AppRunner — the threaded (non-lockstep) app loop, APP_LOOP_AND_IPC.md §5.4/§5.6.
//
// Threads while running:
//   * control  (owned here): wait for a frame (<= cycle_dt, and exactly at the
//     next D8 threshold) -> drain the lossless event FIFO -> on_source_timeout(now)
//     on EVERY wake-up -> ControlPipeline::on_frame if a frame arrived
//     (-> safety.watchdog_tick() after a cmd, app/main.py parity). Events are
//     drained after the wait so an event released before a frame is applied
//     before that frame (the §3.3 tie order).
//   * safety watchdog (SafetyLayer, watchdog_thread=true): watchdog_tick() every
//     cycle_dt; E-stop("watchdog") when no update/note_alive for
//     cycle_dt * watchdog_factor.
//   * publisher worker (InterpolatingPublisherBase), source threads (e.g. the
//     ReplaySource realtime pacing thread).
// Frames cross threads only through the source's LatestSlot (drop-oldest);
// operator events only through its EventFifo (lossless; overflow ->
// E-stop("event overflow")). ControlPipeline belongs to the control thread
// alone; SafetyLayer is the only object two threads touch (mutex-guarded).
//
// Operator events (ScriptedHotkey, created iff AppConfig::with_hotkey): the
// event updates the hotkey state; a reset press edge calls reset_estop() (which
// refuses while the deadman is held) and, when the source is Lost, also
// request_respawn() (IPC, §4.9); an estop press latches
// E-stop("estop hotkey") immediately (SafetyLayer::update would also latch it
// on its next call — this just does not wait for one).
// Scripted operator events on a NON-sim publisher (is_sim_publisher false):
// every event in this app comes from the source (replay file / --deadman-script),
// not from a human, so deadman and reset events are REJECTED (not applied,
// counted in AppStats::rejected_events, one warning) unless
// AppConfig::allow_scripted_operator is set (bench only, loud warning). estop
// presses are always applied (fail-safe direction). Even with the flag, a
// scripted reset on a non-sim publisher only clears an E-stop latched with the
// reason "estop hotkey" (SafetyLayer::reset_estop_if_reason); fault latches
// (watchdog, source lost, control error, sidecar session lost, ...) need a
// real operator, which C++ does not have yet. Sim publishers keep the
// unrestricted scripted behaviour (E2E parity with app/main.py).
// Human operator (AppConfig::hotkey = Win32, Win32HotkeyBackend, HANDOFF §8.10):
// the deadman is required for every publisher; source deadman/reset events are
// rejected (counted; estop presses still latch). Its estop key edge latches
// E-stop("estop hotkey") from the poll thread at once. Every control wake-up,
// before the D8 check: a hotkey health fault (stalled / error) latches E-stop
// with that reason (and drops a pending reset edge); else a reset key edge ->
// reset_estop() (a human may clear ANY latch; refused while the deadman is
// held) and, when the source is Lost, request_respawn() (the sim scripted rule).
// Session loss (FrameSource::set_session_loss_handler, IPC sources) latches
// E-stop("sidecar session lost: <reason>") at once, from the source's thread.
// A session_id() change seen by the control thread (before the next frame)
// calls ControlPipeline::on_new_session(recalibrate_on_new_session).
//
// Shutdown (normative order, §5.6), done by stop() and guarded again in the
// destructor:
//   1. stop_flag = true
//   2. join the control thread (it sees the flag when its frame wait returns,
//      <= cycle_dt); the source keeps running, so no spurious D8 E-stop; output
//      holds the last sent pose (no ramp on shutdown)
//   3. safety.stop(): joins the watchdog, then publisher.stop(), then hotkey.stop()
//      (the Win32 poll thread is joined there; start() failures and the
//      destructor stop it again before safety_ is destroyed)
//   4. source.stop(): joins the source threads
// The log sink is owned by the caller and must outlive the runner.
//
// An exception escaping the control loop -> log Error +
// trigger_estop("control error: <what>"), the loop ends, run() returns
// StopReason::ControlError; the shutdown above still runs (never std::terminate).
//
// Windows: start() calls timeBeginPeriod(1) and stop() the matching
// timeEndPeriod(1), so condition-variable waits and sleeps resolve to ~1 ms
// instead of the default ~15.6 ms scheduler tick (the watchdog and the frame
// wait time out on schedule).
#pragma once

#include "itu/control_pipeline.hpp"
#include "itu/frame_source.hpp"
#include "itu/publisher.hpp"
#include "itu/safety.hpp"
#include "itu/scripted_hotkey.hpp"
#include "itu/win32_hotkey.hpp"

#include <yaml-cpp/yaml.h>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>

namespace itu {

enum class HotkeyKind { Scripted, Win32 };

struct AppConfig {
  YAML::Node cfg;                      // full app config (config/default.yaml schema)
  // Required (AppRunner throws std::invalid_argument when empty): a forgotten
  // kind must not give a real publisher the sim rules. -> build_safety_config.
  std::string publisher_kind;
  // true: ScriptedHotkey driven by the source's operator events, deadman
  // required. false: no hotkey -> allow_without_deadman, but ONLY for sim
  // publishers (is_sim_publisher; loud warning). For any other publisher the
  // deadman stays required (a ScriptedHotkey that only source events can press;
  // with none, nothing moves); no override exists (allow_no_deadman is refused).
  bool with_hotkey = false;
  // itu_replay --allow-no-deadman / --allow-scripted-operator: REFUSED for a
  // non-sim publisher (constructor throws std::invalid_argument; Python parity,
  // hw-safety re-review #4 F9). Sim publishers do not need them.
  bool allow_no_deadman = false;
  bool allow_scripted_operator = false;
  // Operator input. Scripted: see with_hotkey. Win32: a HUMAN keyboard
  // (Win32HotkeyBackend; keys safety.deadman.key / estop_key / reset_key,
  // safety.hotkey_poll_hz (200) / hotkey_stale_s (0.1)); deadman required for
  // every publisher, with_hotkey / allow_no_deadman / allow_scripted_operator
  // are ignored. Not available off Windows without hotkey_key_state
  // (constructor throws std::invalid_argument).
  HotkeyKind hotkey = HotkeyKind::Scripted;
  // Win32: keys count whatever window has the focus (default: only while this
  // console is the foreground window; estop always counts).
  bool hotkey_any_window = false;
  // Tests only: fake key state / focus for the Win32 backend instead of
  // GetAsyncKeyState. Sim publishers only (else the constructor throws
  // std::invalid_argument). With manual_step the poll thread is off: the test
  // calls human_hotkey()->poll_once().
  std::function<bool(int vk)> hotkey_key_state;
  std::function<bool()> hotkey_focus;
  // Win32, NON-sim publishers only (hardware-safety gate), checked in the
  // constructor (std::invalid_argument -> itu_replay exit 2):
  //   * hotkey_any_window is refused;
  //   * safety.hotkey_stale_s must be <= min(0.25 s, cycle_dt * watchdog_factor);
  //   * a Remote Desktop session is refused (hotkey_remote_session, empty =
  //     win32_remote_session());
  //   * the console must be a classic conhost window, not a ConPTY pseudo
  //     console such as Windows Terminal (hotkey_console_is_conhost, empty =
  //     win32_console_is_conhost()).
  // On Windows the REAL checks always run; these hooks can only ADD a refusal
  // (refused if the real check OR the hook refuses), so tests may set them for
  // non-sim publishers. The remote-session check (real || hook) is repeated on
  // every hotkey poll: true later -> E-stop("hotkey error: remote session").
  std::function<bool()> hotkey_console_is_conhost;
  std::function<bool()> hotkey_remote_session;
  // Source session change (FrameSource::session_id(), IPC respawn): the
  // pipeline's smoother and filter are always reset; true also drops the
  // calibration so a new one is collected (default: carried over, logged).
  bool recalibrate_on_new_session = false;
  // End the run when the source reports Stopped and no frame is left (replay EOF).
  bool stop_at_end_of_source = true;
  // Tests only (P5.3 lockstep fault tests). Clock for the SafetyLayer and the
  // control loop's `now`; empty = perf_now_seconds (the base the interpolating
  // publishers stamp against; production always leaves it empty).
  std::function<double()> clock;
  // Tests only: start() spawns neither the control thread nor the safety
  // watchdog thread; the caller drives step() (one control wake-up) and
  // safety().watchdog_tick() itself, on a virtual clock.
  // manual_step or a custom clock with a NON-sim publisher -> the constructor
  // throws std::invalid_argument (never a real robot without the watchdog thread).
  bool manual_step = false;
};

// Test instrumentation; leave empty in production. Runs on the control thread.
struct AppHooks {
  // After every ControlPipeline::on_frame (and its watchdog_tick). May sleep
  // (stall tests) or throw (shutdown tests).
  std::function<void(const StepResult&)> after_frame;
  // After every operator event was applied.
  std::function<void(const OperatorEvent&)> after_event;
};

// is_sim_publisher (control_pipeline.hpp): the implicit no-deadman default is
// allowed for sim publishers only.

// Status suffix of the periodic loop log line (app/main.py _safety_status):
// " | ARM REFUSED: r" or " | E-STOP: r", " | HOLD: r", " | self-collision
// held: right,left", " | avoidance stalled: left (target clear), ..."; "" when
// nothing is blocked.
std::string safety_status_suffix(const SafetyLayer::Status& status,
                                 const std::map<std::string, std::string>& avoidance_stalled);

// Non-sim Win32 hotkey environment gate: the refusal reason, or nullopt when
// accepted. Refused when the real check or the (optional) hook refuses:
// remote = real_remote || hook_remote(); conhost = real_conhost && hook_conhost().
std::optional<std::string> nonsim_hotkey_env_refusal(bool real_remote, bool real_conhost,
                                                     const std::function<bool()>& hook_remote,
                                                     const std::function<bool()>& hook_conhost);

enum class StopReason { NotStopped, Requested, Duration, EndOfSource, ControlError };
const char* to_string(StopReason r);

struct AppStats {
  std::uint64_t wakeups = 0;
  std::uint64_t frames = 0;           // on_frame calls
  std::uint64_t cmds = 0;             // stage Cmd
  std::uint64_t events = 0;           // operator events drained and applied
  std::uint64_t source_timeouts = 0;  // wake-ups where the D8 rule fired
  std::uint64_t rejected_events = 0;  // scripted deadman/reset rejected (non-sim w/o opt-in, or Win32)
};

struct AppRunResult {
  StopReason reason = StopReason::NotStopped;
  std::string error;  // ControlError: the exception text
  AppStats stats;
  bool estopped = false;  // SafetyLayer latch at the end of the run
};

class AppRunner {
 public:
  // The factory is called once, inside the constructor, with the callback the
  // source must call when its event FIFO overflows (-> E-stop). Throws what
  // the config builders / factory throw.
  using SourceFactory =
      std::function<std::unique_ptr<FrameSource>(std::function<void()> on_event_overflow)>;

  AppRunner(AppConfig config, std::unique_ptr<Publisher> publisher, const SourceFactory& source,
            AppHooks hooks = {});
  ~AppRunner();  // stop(), never throws
  AppRunner(const AppRunner&) = delete;
  AppRunner& operator=(const AppRunner&) = delete;

  // Starts source, safety (publisher, hotkey, watchdog), then the control
  // thread. On failure everything started is stopped again and the exception
  // propagates. Call once.
  void start();
  // Async-safe request: only sets the stop flag (the control thread exits at
  // its next wake-up). Use stop() to finish the shutdown.
  void request_stop() { stop_flag_.store(true); }
  // Blocks until the control loop ended on its own (EOF / error) or timeout_s.
  bool wait_finished(double timeout_s);
  // Full ordered shutdown (see the file comment). Idempotent. Must not be
  // called from the control thread (or a hook).
  void stop();
  // AppConfig::manual_step only: one control wake-up exactly as the control
  // thread runs it (frame wait via source.next_frame(timeout), events, D8,
  // session change, on_frame). false when the loop would end (end of source,
  // stop requested). Exceptions propagate to the caller. Throws
  // std::logic_error without manual_step or outside start()..stop().
  bool step();

  // start(), then wait until the loop ends, *external_stop becomes true
  // (signal handler flag, polled every 10 ms) or duration_s elapses; then stop().
  AppRunResult run(const std::atomic<bool>* external_stop = nullptr,
                   std::optional<double> duration_s = std::nullopt);

  AppStats stats() const;
  StopReason stop_reason() const;
  std::string error() const;
  double cycle_dt() const { return pipeline_->cycle_dt(); }
  // true when commands need the deadman (a hotkey exists; see AppConfig).
  bool deadman_required() const { return hotkey_ != nullptr || human_ != nullptr; }
  // The Win32 human backend (AppConfig::hotkey = Win32), else null.
  Win32HotkeyBackend* human_hotkey() { return human_.get(); }
  SafetyLayer& safety() { return *safety_; }
  FrameSource& source() { return *source_; }
  Publisher& publisher() { return *publisher_; }

 private:
  void control_main();
  void control_loop();
  bool wakeup();  // one control-loop iteration; false = the loop ends
  void apply_event(const OperatorEvent& e);
  void poll_human();
  std::unique_ptr<Win32HotkeyBackend> make_human_hotkey(const SafetyConfig& scfg);
  void finish(StopReason reason, std::string error = {});

  // Declaration order = §5.6 ownership order; destruction runs in reverse, but
  // the destructor stops every thread first and never relies on it.
  AppConfig config_;
  AppHooks hooks_;
  std::function<double()> clock_;     // AppConfig::clock or perf_now_seconds
  std::optional<Eigen::Vector3d> gravity_cfg_;
  std::unique_ptr<Publisher> publisher_;
  std::unique_ptr<ScriptedHotkey> hotkey_;
  std::unique_ptr<Win32HotkeyBackend> human_;  // exclusive with hotkey_
  std::unique_ptr<SafetyLayer> safety_;
  std::unique_ptr<FrameSource> source_;
  std::unique_ptr<ControlPipeline> pipeline_;

  std::atomic<bool> stop_flag_{false};
  std::atomic<std::uint64_t> wakeups_{0}, frames_{0}, cmds_{0}, events_{0}, timeouts_{0},
      rejected_{0};
  bool sim_ = false;                  // is_sim_publisher(publisher_kind)
  int log_every_ = 30;                // main.latency_log_every (status line cadence)
  bool scripted_operator_ok_ = false; // sim_ || allow_scripted_operator
  bool rejected_warned_ = false;      // control thread only
  std::uint64_t seen_session_ = 0;    // control thread only: last session_id() seen

  mutable std::mutex state_mtx_;
  std::condition_variable finished_cv_;
  bool finished_ = false;
  StopReason reason_ = StopReason::NotStopped;
  std::string error_;

  std::mutex lifecycle_mtx_;
  bool started_ = false, source_started_ = false, safety_started_ = false;
  bool stopped_ = false, timer_period_ = false;
  std::thread control_;
  std::atomic<std::thread::id> control_id_{};  // set by the control thread itself
};

}  // namespace itu
