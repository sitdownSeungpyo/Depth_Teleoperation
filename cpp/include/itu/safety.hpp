// Safety Layer — deadman, E-stop latch, watchdog thread, ramp-to-safe, output
// slew limiter. Mirrors core/safety.py (same semantics and log messages).
#pragma once

#include "itu/publisher.hpp"
#include "itu/self_collision.hpp"
#include "itu/types.hpp"

#include <atomic>
#include <condition_variable>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace itu {

// Global hotkey backend interface (concrete Win32 impl lives in the device layer).
class HotkeyBackend {
 public:
  virtual ~HotkeyBackend() = default;
  virtual bool is_pressed(const std::string& key) = 0;
  virtual void start() = 0;
  virtual void stop() = 0;
};

struct SafetyConfig {
  std::string deadman_key = "space";
  std::string estop_key = "esc";
  double confidence_threshold = 0.5;
  double loss_grace_period_s = 0.5;
  double ramp_to_safe_s = 1.5;
  int watchdog_factor = 3;  // cycles
  double cycle_dt_s = 1.0 / 30.0;
  std::map<std::string, double> safe_pose;
  // Fail-closed: with no hotkey backend the deadman counts as NOT held unless
  // this is set explicitly (headless sim / CI only — never on real hardware).
  bool allow_without_deadman = false;
  // Run watchdog_tick() on an independent thread (period = cycle_dt_s) between
  // start() and stop(). Tests with an injected clock set this false.
  bool watchdog_thread = true;
  // Output slew limit, last stage: per joint |out - ref| <= v * dt with
  // dt = now - last_send_time capped at cycle_dt_s * watchdog_factor. The
  // reference is the accumulated last-sent value of that joint, else the
  // publisher's pose feedback. 3.0 rad/s sits below the filter's per-joint
  // max_velocity (6-8 rad/s), so normal motion is not throttled but step jumps
  // on state transitions are. <= 0 DISABLES it, re-allowing step jumps (UNSAFE
  // on real hardware). (Python also accepts None.)
  double max_output_velocity_rad_s = 3.0;
  // A joint with no slew reference (never sent, no finite pose feedback):
  // false -> pass it through unclamped (warning logged once per joint);
  // true  -> do NOT send it (error logged once per joint). Use true on real
  // hardware whose pose may be unknown.
  bool require_reference = false;
  // Arm (arm_groups()) speed-up limit of the slew stage, rad/s^2; nullopt =
  // off (Python max_output_acceleration_rad_s2): step <= (previous SENT
  // velocity along the step, >= 0, + a dt) dt. Braking is not limited; the D8
  // ramp is exempt. Same value as filter.max_acceleration_rad_s2.
  std::optional<double> max_output_acceleration_rad_s2;
  // Final per-joint position bound of what is sent, joint -> (lo, hi) rad
  // (hw-safety re-review #8 F6; build_safety_config: filter.mechanical_limits,
  // the configured mechanical range: a SOFTWARE clamp, only as right as the
  // config, not verified against the physical stops and no substitute for the
  // servo's own position limits). Each target — tracked command and D8 ramp alike —
  // is clamped into it BEFORE the slew stage, so the slewed output lies between
  // the reference and an in-range target: it never jumps, and it is in range
  // whenever the reference is (a pose-feedback reference outside the range
  // slews back in). A joint with no entry is not sent (error logged once).
  // safe_pose must lie inside it (the SafetyLayer constructor throws
  // std::invalid_argument otherwise). Empty = no position bound. Python
  // SafetyConfig.position_limits.
  std::map<std::string, std::pair<double, double>> position_limits;
  // Self-collision backstop, last stage (after the slew; tracked command and
  // D8 ramp alike; gate_check, self_collision.hpp): a capsule pair the step
  // from the last sent pose makes worse below -tolerance_m holds every group
  // (right / left / head joints) with a changed joint that moves either
  // capsule, at its last sent values (a joint never sent is not sent). Last
  // sent pose of a model joint never sent: the latest pose feedback read,
  // else the value about to be sent, else qpos0. Start reference (C1a): the
  // first feedback read before anything was sent — with no feedback and
  // check_first_pose, the first pose that would be sent — must not penetrate
  // (any pair below -tolerance_m): otherwise SafetyLayer refuses to arm
  // (E-stop with the reason, every reset refused). Required for non-sim
  // publishers (build_safety_config). nullopt = off. Python
  // SafetyConfig.self_collision.
  std::optional<SelfCollisionGateConfig> self_collision;
  // A D8 ramp the backstop keeps holding (some group held on every ramp send)
  // for this long latches the E-stop; a tracked command it keeps holding
  // latches the operator HOLD (s; build_safety_config: safety.source_estop_s).
  // Finite > 0 (the constructor throws std::invalid_argument otherwise).
  double ramp_blocked_estop_s = 3.0;
};

inline constexpr double kNonfiniteLogIntervalS = 1.0;
// Self-collision hold episodes: at most one "holding" warning per group per
// this interval (later episodes are counted and reported with the next one).
inline constexpr double kCollisionLogIntervalS = 1.0;
// While some joint still lacks a slew reference, pose feedback is re-read at most
// this often (a dead servo makes every read hit bus timeouts under the lock).
inline constexpr double kFeedbackRetryS = 0.5;
inline constexpr double kFeedbackLogIntervalS = 5.0;
// Position clamp episodes: at most one "clamp engaged" error per joint per this
// interval (later episodes are counted and reported with the next one).
inline constexpr double kClampLogIntervalS = 1.0;

// Wraps a Publisher; can override or hold commands at any time.
//
// Per update(): E-stop hotkey -> non-finite hold (no liveness refresh) ->
// E-stop / deadman hold -> tracking-loss ramp -> output slew limiter ->
// self-collision backstop -> publisher->set_target.
//
// Threading: mtx_ guards all mutable state and is held across
// publisher->set_target(), and the E-stop latch is taken under the same mutex,
// so no new command can be forwarded once trigger_estop() has returned. Lock
// order is always safety -> publisher/hotkey (their own leaf mutexes); neither
// calls back into SafetyLayer, so there is no cycle. publisher->on_estop() is
// called OUTSIDE mtx_: a driver hook may block on bus I/O or read estopped(),
// which must not deadlock or stall the watchdog thread.
//
// What is sent is always the accumulated per-joint pose: a joint is never
// dropped once sent, so joints missing from the current command are re-sent at
// their last value and slew from there when they come back.
//
// Lifetime: the Publisher (and HotkeyBackend, if any) must outlive the
// SafetyLayer. The destructor only joins the watchdog thread (which uses both);
// it does not stop the publisher — call stop() for that.
class SafetyLayer {
 public:
  // hotkey may be null (then fail-closed unless cfg.allow_without_deadman).
  // clock defaults to a monotonic perf-counter (seconds) when left empty.
  // Throws std::invalid_argument for a non-finite / empty position limit or a
  // safe_pose value outside its position limit.
  SafetyLayer(Publisher* publisher, SafetyConfig config, HotkeyBackend* hotkey = nullptr,
              std::function<double()> clock = {});
  ~SafetyLayer();
  SafetyLayer(const SafetyLayer&) = delete;
  SafetyLayer& operator=(const SafetyLayer&) = delete;

  void start();
  void stop();

  bool estopped() const { return estopped_.load(); }
  void trigger_estop(const std::string& reason = "manual");
  // Clears the latch only if the deadman is NOT held right now (operator must
  // release and re-press). Returns false when refused. Output then resumes
  // through the slew limiter from the held pose.
  bool reset_estop();
  // As reset_estop(), but also refuses (returns false, logs a warning) unless
  // EVERY reason triggered while latched (estop_reasons()) equals `reason`: a
  // fault that fires after an "estop hotkey" latch (trigger_estop returns early
  // then) still blocks this reset. Check and clear happen under one lock.
  // Not latched -> true (nothing to clear).
  bool reset_estop_if_reason(const std::string& reason);
  // Reason of the current latch (the first trigger_estop() since the last
  // reset); empty when not latched.
  // C++-only (Python SafetyLayer has no reason accessor; AppRunner needs it so a
  // scripted reset cannot clear a fault latch on a non-sim publisher). Not
  // part of the E2E parity surface.
  std::string estop_reason() const;
  // Every distinct reason passed to trigger_estop() since the latch, first one
  // first (also C++-only); empty when not latched.
  std::vector<std::string> estop_reasons() const;
  // Clock time of the current latch (the first trigger_estop() since the last
  // reset); nullopt when not latched. C++-only (AppRunner discards a human
  // reset key edge older than the latch).
  std::optional<double> estop_latched_at() const;
  // As reset_estop(), but also refuses (returns false, logs a warning) when the
  // reset was pressed (press_t, this layer's clock) before the current latch:
  // an older press cannot be the operator's answer to this E-stop. Check and
  // clear under one lock (Python reset_estop_pressed_at; AppRunner, human reset
  // key).
  bool reset_estop_pressed_at(double press_t);

  // deadman_sample: the caller's deadman sample of this frame (the pipeline's
  // resync decision used it). The deadman then counts as held only if that
  // sample AND this call's own read say so: a press landing between the two
  // reads neither commands nor clears a HOLD on a frame the pipeline judged
  // paused (it resyncs on the next one), and a release in between is still
  // honoured now (re-review #6 item 2). nullopt = this call's read only.
  // Returns true when this call TRACKED the command (the teleop path: held, not
  // E-stopped, no HOLD, no group held by the self-collision backstop; also when
  // no joint had a slew reference yet and nothing was ever sent — nothing to
  // reseed from); false when it held, ramped under a HOLD, the backstop held a
  // group or an E-stop was raised in this call (C1a / D8 ramp blocked). On false the pipeline resyncs on its next commanding frame, also
  // when its own deadman sample said held (re-review #7 F3; Python update()).
  // withhold: the pipeline has nothing to (re)seed from this frame (hardware, no
  // pose feedback yet): handled as if the deadman were released (nothing
  // tracked, the last sent pose held, false returned) while liveness, the E-stop
  // key poll and the operator HOLD release/press bookkeeping run on the REAL
  // deadman reading, so a held deadman is never recorded as a release (Python
  // update(withhold=)).
  bool update(const JointCommand& command, double mean_confidence = 1.0,
              std::optional<bool> deadman_sample = std::nullopt, bool withhold = false);
  // E-stop on a main-loop stall (armed by the first update()/note_alive()) or a
  // publisher fault. Called by the watchdog thread; public for tests. Both
  // watchdog_tick() and note_alive() also sample the E-stop key, as update()
  // does (re-review #5 item 1).
  void watchdog_tick();
  void note_alive();

  // Read-only snapshot for E2E records and tests (mirrors Python
  // SafetyLayer.debug_state(): keys estopped, ramping, loss_started_at, armed).
  struct DebugState {
    bool estopped = false;
    bool ramping = false;                   // tracking-loss ramp to safe_pose active
    std::optional<double> loss_started_at;  // clock time conf first dropped (Python None)
    bool armed = false;                     // watchdog armed by update()/note_alive()
  };
  DebugState debug_state() const;
  // Copy of the accumulated pose last sent to the publisher (every joint ever
  // sent, latest value); empty before the first send (Python sent_pose()).
  JointMap sent_pose() const;
  // Whether the deadman counts as held right now.
  bool deadman_held();
  // Operator HOLD latch (Python latch_hold / hold_latched): no teleop tracking
  // until a deadman release -> press edge; the D8 grace -> ramp still runs while
  // tracking is lost, else the sent pose is held. Enforced only with a hotkey
  // backend (logged once and ignored without one: sim / CI).
  void latch_hold(const std::string& reason);
  std::optional<std::string> hold_latched() const;
  // True while the HOLD would still block tracking on the next update():
  // latched, and no deadman release seen by update() yet or the deadman not held
  // now. False on the press that clears it, so the pipeline resyncs on THAT
  // frame (Python hold_pending; re-review #5 item 2). deadman_sample: the
  // caller's deadman sample of this frame, also passed to update() (re-review
  // #6 item 2); nullopt = read it now.
  bool hold_pending(std::optional<bool> deadman_sample = std::nullopt);
  // Finite pose feedback when require_reference, else {} (filter start seed).
  // A penetrating start reference read here latches the E-stop (C1a). After a
  // read that returned nothing the bus is not read again for kFeedbackRetryS
  // ({} meanwhile; the same timer as the slew stage's feedback backoff), so a
  // caller retrying every frame costs at most one read per interval in total
  // (Python initial_reference_pose).
  JointMap initial_reference_pose();
  // cfg.require_reference (hardware): the pipeline must not command before it
  // could (re)seed from a reference (Python require_reference).
  bool require_reference() const { return cfg_.require_reference; }

  // Robot whose collision model the backstop uses (nullopt: no backstop).
  std::optional<std::string> self_collision_robot() const;
  // Groups (right / left / head) the backstop is holding as of the last
  // gated send, sorted. Read-only.
  std::vector<std::string> collision_held() const;
  // Operator-facing state (Python SafetyLayer.status()). Read-only.
  struct Status {
    bool estopped = false;
    std::optional<std::string> estop_reason;  // of the current latch
    std::optional<std::string> hold_latched;
    std::vector<std::string> collision_held;
    std::optional<std::string> arm_refused;  // start-reference refusal (C1a)
  };
  Status status() const;

 private:
  struct LossState {
    std::optional<double> started_at;
    bool ramping = false;
    double ramp_start = 0.0;
    std::map<std::string, double> ramp_from;
    // Clock time since which every ramp send had a group held by the
    // self-collision backstop (nullopt: not blocked).
    std::optional<double> blocked_since;
  };

  // All *_locked helpers require mtx_ to be held.
  bool deadman_held_locked();
  void check_estop_key();
  JointCommand maybe_ramp_locked(const JointCommand& command, double mean_confidence,
                                 double now);
  JointMap slew_locked(const JointCommand& cmd, double now);
  // cmd with every target clamped to its position limit and joints without one
  // removed (no-op without position_limits).
  JointCommand clamp_to_limits_locked(const JointCommand& cmd, double now);
  JointMap robot_pose_locked();
  JointMap feedback_with_backoff_locked(const JointCommand& cmd, double now);
  void hold_locked(double now);
  // Merge out into sent_pose_ (velocities updated) and send it.
  void send_locked(const JointMap& out, const JointCommand& command, double now);
  void log_nonfinite_locked(double now);
  bool update_locked(const JointCommand& command, double mean_confidence,
                     std::optional<bool> deadman_sample, bool withhold);
  void latch_hold_locked(const std::string& reason);
  // C1a: the first feedback / first pose before anything was sent must not
  // penetrate; otherwise arm_refused_ + pending_estop_.
  void check_start_reference_locked(const JointMap& pose);
  // Latch an E-stop raised under mtx_ (mtx_ NOT held).
  void flush_pending_estop();
  // Backstop on the slewed, finite `out`: held groups' joints at their last
  // sent values (never-sent ones removed).
  JointMap collision_gate_locked(const JointMap& out, double now);
  void note_track_gate_locked(double now);
  void note_ramp_gate_locked(double now);
  void watchdog_loop();
  void stop_watchdog();
  bool reset_estop_impl(const std::string* only_reason, const double* press_t);

  Publisher* pub_;
  SafetyConfig cfg_;
  HotkeyBackend* hotkey_;
  std::function<double()> clock_;

  mutable std::mutex mtx_;
  std::atomic<bool> estopped_{false};
  std::string estop_reason_;                // guarded by mtx_
  std::vector<std::string> estop_reasons_;  // guarded by mtx_; distinct, in order
  std::optional<double> estop_time_;        // guarded by mtx_
  double last_update_ = 0.0;
  bool armed_ = false;
  LossState loss_;
  JointMap sent_pose_;                     // accumulated per-joint last sent
  std::optional<JointCommand> last_sent_;  // snapshot of sent_pose_
  std::optional<double> last_send_time_;
  std::set<std::string> noref_logged_;
  // Joint without a position limit (logged once).
  std::set<std::string> clamp_logged_;
  // Position-clamp log state of one limited joint (Python _ClampLog).
  struct ClampLog {
    bool engaged = false;               // target clamped since the last in-range target (an episode)
    std::optional<double> logged_at;    // clock time of the last "clamp engaged" error
    int unlogged = 0;                   // episodes since logged_at not logged (rate limit)
  };
  // Position clamp engaged: logged once per episode (until the joint's target
  // is back in range), at most once per kClampLogIntervalS. One entry per
  // limited joint, made in the constructor (none on the control path).
  std::map<std::string, ClampLog> clamp_log_;
  std::optional<double> feedback_retry_at_;
  std::optional<double> feedback_logged_at_;
  std::optional<double> nonfinite_logged_at_;
  JointMap sent_vel_;                       // velocity of the last sent step (rad/s)
  std::optional<std::string> hold_latched_;  // operator HOLD reason
  bool hold_release_seen_ = false;
  bool hold_unenforced_logged_ = false;

  // Self-collision backstop (all guarded by mtx_).
  std::unique_ptr<CollisionModel> collision_;
  std::map<std::string, int> collision_hold_;       // group -> consecutive gated sends held
  std::map<std::string, double> collision_log_at_;  // group -> last "holding" warning
  std::map<std::string, int> collision_unlogged_;   // group -> episodes not logged since
  std::set<std::string> collision_logged_;          // current episodes whose start was logged
  std::optional<JointMap> fb_snapshot_;             // latest non-empty pose feedback read
  bool start_ref_checked_ = false;
  std::optional<std::string> arm_refused_;
  std::optional<double> track_blocked_since_;  // C1b tracked-path hold start
  std::optional<std::string> pending_estop_;    // raised under mtx_, latched after

  std::mutex wd_mtx_;
  std::condition_variable wd_cv_;
  bool wd_stop_ = false;
  std::thread wd_thread_;
};

}  // namespace itu
