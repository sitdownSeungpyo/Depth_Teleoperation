#include "itu/safety.hpp"

#include <sstream>
#include <stdexcept>
#include <tuple>
#include <vector>

#include <algorithm>  // std::max, std::min
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>

#include "itu/log.hpp"

namespace itu {

namespace {
constexpr double kPi = 3.14159265358979323846;

double perf_counter_seconds() {
  using namespace std::chrono;
  return duration<double>(steady_clock::now().time_since_epoch()).count();
}

bool all_finite(const JointMap& positions) {
  for (const auto& [j, v] : positions)
    if (!std::isfinite(v)) return false;
  return true;
}
}  // namespace

SafetyLayer::SafetyLayer(Publisher* publisher, SafetyConfig config, HotkeyBackend* hotkey,
                         std::function<double()> clock)
    : pub_(publisher), cfg_(std::move(config)), hotkey_(hotkey),
      clock_(clock ? std::move(clock) : std::function<double()>(&perf_counter_seconds)) {
  // Python SafetyLayer.__init__ (hw-safety re-review #8 F6).
  for (const auto& [joint, lim] : cfg_.position_limits) {
    if (!(std::isfinite(lim.first) && std::isfinite(lim.second) && lim.first < lim.second)) {
      std::ostringstream o;
      o.precision(17);
      o << "safety position limit of " << joint << " must be finite with lo < hi, got ["
        << lim.first << ", " << lim.second << "]";
      throw std::invalid_argument(o.str());
    }
  }
  for (const auto& [joint, v] : cfg_.safe_pose) {
    const auto it = cfg_.position_limits.find(joint);
    if (it != cfg_.position_limits.end() && !(it->second.first <= v && v <= it->second.second)) {
      std::ostringstream o;  // NaN fails the comparison too
      o.precision(17);
      o << "safety.safe_pose." << joint << " = " << v << " is outside its joint limits ["
        << it->second.first << ", " << it->second.second << "]; refusing to ramp to it";
      throw std::invalid_argument(o.str());
    }
  }
  last_update_ = clock_();
}

SafetyLayer::~SafetyLayer() { stop_watchdog(); }

void SafetyLayer::start() {
  if (hotkey_ != nullptr) {
    hotkey_->start();
  } else if (cfg_.allow_without_deadman) {
    log_message(LogLevel::Warn,
                "no deadman hotkey backend; allow_without_deadman=True -> "
                "commands flow WITHOUT a deadman (sim/CI only)");
  } else {
    log_message(LogLevel::Warn,
                "no deadman hotkey backend and allow_without_deadman=False; "
                "commands will not flow");
  }
  pub_->start();
  {
    std::lock_guard<std::mutex> lk(mtx_);
    last_update_ = clock_();
    armed_ = false;
    if (cfg_.require_reference && robot_pose_locked().empty())
      log_message(LogLevel::Error,
                  "require_reference=True but the publisher reports no pose feedback: "
                  "joints never sent before will NOT be sent (nothing will move)");
  }
  if (cfg_.watchdog_thread && !wd_thread_.joinable()) {
    {
      std::lock_guard<std::mutex> lk(wd_mtx_);
      wd_stop_ = false;
    }
    wd_thread_ = std::thread(&SafetyLayer::watchdog_loop, this);
  }
}

void SafetyLayer::stop() {
  try {
    stop_watchdog();
    pub_->stop();
  } catch (...) {
    if (hotkey_ != nullptr) hotkey_->stop();
    throw;
  }
  if (hotkey_ != nullptr) hotkey_->stop();
}

void SafetyLayer::stop_watchdog() {
  {
    std::lock_guard<std::mutex> lk(wd_mtx_);
    wd_stop_ = true;
  }
  wd_cv_.notify_all();
  if (wd_thread_.joinable()) wd_thread_.join();
}

void SafetyLayer::watchdog_loop() {
  const auto period = std::chrono::duration_cast<std::chrono::steady_clock::duration>(
      std::chrono::duration<double>(std::max(cfg_.cycle_dt_s, 1e-3)));
  std::unique_lock<std::mutex> lk(wd_mtx_);
  while (!wd_cv_.wait_for(lk, period, [this] { return wd_stop_; })) {
    lk.unlock();  // never hold wd_mtx_ while touching mtx_ / the publisher
    try {
      watchdog_tick();
    } catch (const std::exception& e) {
      // A broken watchdog must fail closed.
      log_message(LogLevel::Error, std::string("watchdog tick failed: ") + e.what());
      trigger_estop("watchdog error");
    } catch (...) {
      log_message(LogLevel::Error, "watchdog tick failed (unknown exception)");
      trigger_estop("watchdog error");
    }
    lk.lock();
  }
}

// Latch E-stop. on_estop() is called once per latch, outside mtx_; no driver
// disables torque there by design (see Publisher::on_estop).
void SafetyLayer::trigger_estop(const std::string& reason) {
  bool was_estopped;
  bool new_reason = false;
  {
    std::lock_guard<std::mutex> lk(mtx_);
    was_estopped = estopped_.exchange(true);
    if (!was_estopped) {
      estop_reason_ = reason;
      estop_time_ = clock_();
    }
    // Every reason is kept while latched (a later fault must block a
    // reason-gated reset); each distinct one once.
    if (std::find(estop_reasons_.begin(), estop_reasons_.end(), reason) == estop_reasons_.end()) {
      estop_reasons_.push_back(reason);
      new_reason = was_estopped;
    }
  }
  if (new_reason)
    log_message(LogLevel::Warn, "E-STOP also triggered (" + reason + ") while latched");
  if (was_estopped) return;
  log_message(LogLevel::Warn, "E-STOP triggered (" + reason + ")");
  try {
    pub_->on_estop();  // outside mtx_: see class comment
  } catch (const std::exception& e) {
    log_message(LogLevel::Error, std::string("publisher on_estop hook failed: ") + e.what());
  } catch (...) {
    log_message(LogLevel::Error, "publisher on_estop hook failed");
  }
}

SafetyLayer::DebugState SafetyLayer::debug_state() const {
  std::lock_guard<std::mutex> lk(mtx_);
  DebugState d;
  d.estopped = estopped_.load();
  d.ramping = loss_.ramping;
  d.loss_started_at = loss_.started_at;
  d.armed = armed_;
  return d;
}

JointMap SafetyLayer::sent_pose() const {
  std::lock_guard<std::mutex> lk(mtx_);
  return sent_pose_;
}

bool SafetyLayer::deadman_held() {
  std::lock_guard<std::mutex> lk(mtx_);
  return deadman_held_locked();
}

void SafetyLayer::latch_hold(const std::string& reason) {
  std::lock_guard<std::mutex> lk(mtx_);
  if (hotkey_ == nullptr) {
    if (!hold_unenforced_logged_)
      log_message(LogLevel::Warn, "operator HOLD (" + reason +
                                      ") not enforced: no deadman hotkey backend (sim/CI)");
    hold_unenforced_logged_ = true;
    return;
  }
  if (!hold_latched_)
    log_message(LogLevel::Warn, "operator HOLD latched (" + reason +
                                    "): release and press the deadman to resume");
  hold_latched_ = reason;
  hold_release_seen_ = false;
}

std::optional<std::string> SafetyLayer::hold_latched() const {
  std::lock_guard<std::mutex> lk(mtx_);
  return hold_latched_;
}

bool SafetyLayer::hold_pending(std::optional<bool> deadman_sample) {
  std::lock_guard<std::mutex> lk(mtx_);
  if (!hold_latched_) return false;
  const bool held = deadman_sample.has_value() ? *deadman_sample : deadman_held_locked();
  return !(hold_release_seen_ && held);
}

JointMap SafetyLayer::initial_reference_pose() {
  std::lock_guard<std::mutex> lk(mtx_);
  return cfg_.require_reference ? robot_pose_locked() : JointMap{};
}

bool SafetyLayer::reset_estop() { return reset_estop_impl(nullptr, nullptr); }

bool SafetyLayer::reset_estop_pressed_at(double press_t) {
  return reset_estop_impl(nullptr, &press_t);
}

bool SafetyLayer::reset_estop_if_reason(const std::string& reason) {
  return reset_estop_impl(&reason, nullptr);
}

std::string SafetyLayer::estop_reason() const {
  std::lock_guard<std::mutex> lk(mtx_);
  return estop_reason_;
}

std::vector<std::string> SafetyLayer::estop_reasons() const {
  std::lock_guard<std::mutex> lk(mtx_);
  return estop_reasons_;
}

std::optional<double> SafetyLayer::estop_latched_at() const {
  std::lock_guard<std::mutex> lk(mtx_);
  return estop_time_;
}

bool SafetyLayer::reset_estop_impl(const std::string* only_reason, const double* press_t) {
  std::string refused;  // logged after mtx_ is released
  {
    std::lock_guard<std::mutex> lk(mtx_);
    if (!estopped_.load()) return true;
    if (press_t != nullptr && estop_time_.has_value() && *press_t < *estop_time_) {
      refused = "E-stop reset refused: the reset was pressed before this E-stop latched "
                "(press it again)";
    } else if (hotkey_ != nullptr && hotkey_->is_pressed(cfg_.estop_key)) {
      // Held (or tapped, edge unread): the next check would re-latch at once;
      // refuse instead of reporting a reset (re-review #7 F4; Python _reset_estop).
      refused = "E-stop reset refused: release the E-stop key first";
    } else if (only_reason != nullptr) {
      bool only = true;
      std::string all;
      for (const auto& r : estop_reasons_) {
        if (r != *only_reason) only = false;
        all += (all.empty() ? "'" : ", '") + r + "'";
      }
      if (!only || estop_reasons_.empty())
        refused = "E-stop reset refused: latched by " + all + ", only '" + *only_reason +
                  "' may be cleared here (a real operator must reset it)";
    }
    if (refused.empty() && deadman_held_locked())
      refused = "E-stop reset refused: release the deadman first";
    if (refused.empty()) {
      estopped_ = false;
      estop_reason_.clear();
      estop_reasons_.clear();
      estop_time_.reset();
      loss_ = LossState{};
      last_update_ = clock_();
    }
  }
  if (!refused.empty()) {
    log_message(LogLevel::Warn, refused);
    return false;
  }
  log_message(LogLevel::Warn, "E-stop reset");
  return true;
}

bool SafetyLayer::deadman_held_locked() {
  if (hotkey_ == nullptr) return cfg_.allow_without_deadman;  // fail-closed default
  return hotkey_->is_pressed(cfg_.deadman_key);
}

// Level, or an unread press edge (Win32HotkeyBackend / ScriptedHotkey report it
// through is_pressed once). Called by update(), note_alive() and
// watchdog_tick(): a tap during update()-free stretches (calibration,
// retarget errors, before the first command) is not lost (re-review #5 item 1).
void SafetyLayer::check_estop_key() {
  if (hotkey_ != nullptr && hotkey_->is_pressed(cfg_.estop_key)) trigger_estop("estop hotkey");
}

JointCommand SafetyLayer::maybe_ramp_locked(const JointCommand& command, double mean_confidence,
                                            double now) {
  if (mean_confidence < cfg_.confidence_threshold) {
    if (!loss_.started_at.has_value()) {
      loss_.started_at = now;
    } else if (now - *loss_.started_at > cfg_.loss_grace_period_s && !loss_.ramping) {
      loss_.ramping = true;
      loss_.ramp_start = now;
      // From the pose actually SENT (re-review #4 F12; Python _maybe_ramp).
      loss_.ramp_from = command.positions;
      for (const auto& [j, v] : sent_pose_) loss_.ramp_from[j] = v;
      char msg[96];
      std::snprintf(msg, sizeof(msg), "tracking loss > %.2fs; ramping to safe pose",
                    cfg_.loss_grace_period_s);
      log_message(LogLevel::Warn, msg);
    }
  } else {
    loss_ = LossState{};
  }

  if (!loss_.ramping) return command;

  const double elapsed = now - loss_.ramp_start;
  const double u = std::min(1.0, elapsed / std::max(cfg_.ramp_to_safe_s, 1e-3));
  const double e = 0.5 - 0.5 * std::cos(kPi * u);  // cosine ease-in/out

  auto get_or = [](const std::map<std::string, double>& m, const std::string& k, double dflt) {
    auto it = m.find(k);
    return it != m.end() ? it->second : dflt;
  };

  JointMap positions;
  for (const auto& [joint, cur] : command.positions) {
    const double from = get_or(loss_.ramp_from, joint, cur);
    const double to = get_or(cfg_.safe_pose, joint, cur);
    positions[joint] = from * (1.0 - e) + to * e;
  }
  JointCommand out;
  out.timestamp = command.timestamp;
  out.positions = std::move(positions);
  out.source_frame_ts = command.source_frame_ts;
  return out;
}

JointMap SafetyLayer::robot_pose_locked() {
  std::optional<JointMap> pose;
  try {
    pose = pub_->joint_state_feedback();
  } catch (const std::exception& e) {
    log_message(LogLevel::Error, std::string("publisher current_joint_state failed: ") + e.what());
    return {};
  } catch (...) {
    log_message(LogLevel::Error, "publisher current_joint_state failed");
    return {};
  }
  JointMap out;
  if (!pose.has_value()) return out;
  // A non-finite feedback value counts as "no reference" for that joint.
  for (const auto& [j, v] : *pose)
    if (std::isfinite(v)) out[j] = v;
  return out;
}

JointMap SafetyLayer::feedback_with_backoff_locked(const JointCommand& cmd, double now) {
  if (feedback_retry_at_.has_value() && now < *feedback_retry_at_) return {};
  JointMap pose = robot_pose_locked();
  std::string missing;
  for (const auto& [j, v] : cmd.positions) {  // std::map: sorted like Python
    if (sent_pose_.count(j) || pose.count(j)) continue;
    if (!missing.empty()) missing += ",";
    missing += j;
  }
  if (!missing.empty()) {
    feedback_retry_at_ = now + kFeedbackRetryS;
    if (!feedback_logged_at_.has_value() || now - *feedback_logged_at_ >= kFeedbackLogIntervalS) {
      char tail[48];
      std::snprintf(tail, sizeof(tail), "; retrying every %.1fs", kFeedbackRetryS);
      log_message(LogLevel::Warn, "pose feedback unavailable for " + missing + tail);
      feedback_logged_at_ = now;
    }
  } else {
    feedback_retry_at_.reset();
  }
  return pose;
}

JointCommand SafetyLayer::clamp_to_limits_locked(const JointCommand& cmd) {
  if (cfg_.position_limits.empty()) return cmd;
  JointCommand out;
  out.timestamp = cmd.timestamp;
  out.source_frame_ts = cmd.source_frame_ts;
  for (const auto& [joint, value] : cmd.positions) {
    const auto it = cfg_.position_limits.find(joint);
    if (it == cfg_.position_limits.end()) {
      if (clamp_logged_.insert(joint).second)
        log_message(LogLevel::Error, "no position limit for " + joint + "; not sending it");
      continue;
    }
    const auto [lo, hi] = it->second;
    const double v = std::min(std::max(value, lo), hi);
    if (v != value && std::isfinite(value) && clamp_logged_.insert(joint).second) {
      char msg[160];
      std::snprintf(msg, sizeof(msg), "position clamp engaged on %s: %.4f -> [%.4f, %.4f]",
                    joint.c_str(), value, lo, hi);
      log_message(LogLevel::Error, msg);
    }
    out.positions[joint] = v;
  }
  return out;
}

JointMap SafetyLayer::slew_locked(const JointCommand& cmd_in, double now) {
  // Targets first clamped to position_limits (SafetyConfig; re-review #8 F6).
  const JointCommand cmd = clamp_to_limits_locked(cmd_in);
  const double vmax = cfg_.max_output_velocity_rad_s;
  if (!(vmax > 0.0)) return cmd.positions;  // disabled (also catches NaN)
  const double cap = cfg_.cycle_dt_s * cfg_.watchdog_factor;
  const double dt_sent = last_send_time_.has_value()
                             ? std::min(std::max(now - *last_send_time_, 0.0), cap)
                             : cfg_.cycle_dt_s;
  std::optional<JointMap> feedback;
  JointMap out;
  std::map<std::string, std::tuple<double, double, double>> stepped;  // joint -> (ref, value, step)
  const auto& acc = cfg_.max_output_acceleration_rad_s2;
  // Every joint, the D8 ramp included (re-review #4 F8 / F12).
  const bool accel_on = acc.has_value() && *acc > 0.0;
  for (const auto& [joint, value] : cmd.positions) {
    std::optional<double> ref;
    double dt = dt_sent;
    if (auto it = sent_pose_.find(joint); it != sent_pose_.end()) {
      ref = it->second;
    } else {
      if (!feedback.has_value()) feedback = feedback_with_backoff_locked(cmd, now);
      if (auto f = feedback->find(joint); f != feedback->end()) ref = f->second;
      dt = cfg_.cycle_dt_s;
    }
    if (!ref.has_value()) {
      const bool first = noref_logged_.insert(joint).second;
      if (cfg_.require_reference) {
        if (first)
          log_message(LogLevel::Error, "no slew reference for " + joint +
                                           " (never sent, no pose feedback); "
                                           "not sending it (require_reference)");
        continue;
      }
      if (first)
        log_message(LogLevel::Warn, "no slew reference for " + joint +
                                        " (never sent, no pose feedback); "
                                        "passing it without slew limiting");
      out[joint] = value;
      continue;
    }
    double step = vmax * dt;
    if (accel_on && value != *ref) {
      const auto vit = sent_vel_.find(joint);
      const double vprev = vit == sent_vel_.end() ? 0.0 : vit->second;
      const double v_along = std::max(0.0, std::copysign(1.0, value - *ref) * vprev);
      step = std::min(step, (v_along + *acc * dt) * dt);
    }
    out[joint] = std::min(std::max(value, *ref - step), *ref + step);
    stepped[joint] = {*ref, value, step};
  }
  // Arm joints are slewed as a unit (arm_groups(); Python SafetyLayer._slew):
  // all joints of an arm move the same fraction, the largest that keeps every
  // joint within its own cap. Never exceeds the per-joint cap.
  for (const auto& group : arm_groups()) {
    std::vector<const std::string*> members;
    for (const auto& j : group)
      if (stepped.count(j)) members.push_back(&j);
    if (members.size() < 2) continue;
    double frac = 1.0;
    for (const std::string* j : members) {
      const auto& [ref, value, step] = stepped.at(*j);
      const double d = std::abs(value - ref);
      if (d > step) frac = std::min(frac, step / d);
    }
    if (frac < 1.0) {
      for (const std::string* j : members) {
        const auto& [ref, value, step] = stepped.at(*j);
        (void)step;
        out[*j] = ref + frac * (value - ref);
      }
    }
  }
  return out;
}

void SafetyLayer::hold_locked(double now) {
  sent_vel_.clear();  // holding: the output is at rest
  // Re-send the accumulated last-sent pose (nothing if none was ever sent).
  if (last_sent_.has_value()) {
    pub_->set_target(*last_sent_);
    last_send_time_ = now;
  }
}

void SafetyLayer::log_nonfinite_locked(double now) {
  if (!nonfinite_logged_at_.has_value() || now - *nonfinite_logged_at_ >= kNonfiniteLogIntervalS) {
    log_message(LogLevel::Warn, "non-finite joint command; holding last sent command");
    nonfinite_logged_at_ = now;
  }
}

bool SafetyLayer::update(const JointCommand& command, double mean_confidence,
                         std::optional<bool> deadman_sample) {
  check_estop_key();  // may latch (takes mtx_ itself) — must run before we lock
  std::lock_guard<std::mutex> lk(mtx_);
  const double now = clock_();
  if (!all_finite(command.positions)) {
    // Not a valid command: hold, and do NOT refresh liveness.
    log_nonfinite_locked(now);
    hold_locked(now);
    return false;
  }
  last_update_ = now;
  armed_ = true;
  const bool held = deadman_held_locked() && deadman_sample.value_or(true);
  if (hold_latched_) {
    if (!held) {
      hold_release_seen_ = true;
    } else if (hold_release_seen_) {
      log_message(LogLevel::Warn, "operator HOLD (" + *hold_latched_ + ") cleared by deadman press");
      hold_latched_.reset();
    }
  }
  if (estopped_.load() || !held) {
    // Hold the last command actually sent; never synthesise a pose.
    hold_locked(now);
    return false;
  }

  const double conf = std::isfinite(mean_confidence) ? mean_confidence : 0.0;
  if (hold_latched_) {
    // Operator HOLD: no teleop tracking, but the D8 grace -> ramp -> E-stop
    // still runs from the sent pose (re-review #4 F6; Python update()).
    JointCommand base;
    base.timestamp = command.timestamp;
    base.source_frame_ts = command.source_frame_ts;
    base.positions = sent_pose_;
    const JointCommand ramped = maybe_ramp_locked(base, conf, now);
    if (!loss_.ramping) {
      hold_locked(now);
      return false;
    }
    const JointMap out = slew_locked(ramped, now);
    if (!all_finite(out)) {
      log_nonfinite_locked(now);
      hold_locked(now);
      return false;
    }
    if (out.empty() && sent_pose_.empty()) return false;  // nothing ever sent (re-review #5 item 3)
    send_locked(out, ramped, now);
    return false;  // ramped, not tracked
  }
  const JointMap out = slew_locked(maybe_ramp_locked(command, conf, now), now);
  if (!all_finite(out)) {  // e.g. a non-finite safe_pose
    log_nonfinite_locked(now);
    hold_locked(now);
    return false;
  }
  // No reference, nothing ever sent: the tracking path, nothing to reseed from.
  if (out.empty() && sent_pose_.empty()) return true;
  send_locked(out, command, now);
  return true;
}

void SafetyLayer::send_locked(const JointMap& out, const JointCommand& command, double now) {
  {
    const double cap = cfg_.cycle_dt_s * cfg_.watchdog_factor;
    const double dt_v = last_send_time_.has_value()
                            ? std::min(std::max(now - *last_send_time_, 0.0), cap)
                            : cfg_.cycle_dt_s;
    for (const auto& [j, v] : out) {
      const auto it = sent_pose_.find(j);
      sent_vel_[j] = (it == sent_pose_.end() || dt_v <= 0.0) ? 0.0 : (v - it->second) / dt_v;
    }
  }
  for (const auto& [j, v] : out) sent_pose_[j] = v;
  JointCommand cmd;
  cmd.timestamp = command.timestamp;
  cmd.source_frame_ts = command.source_frame_ts;
  cmd.positions = sent_pose_;
  pub_->set_target(cmd);
  last_sent_ = std::move(cmd);
  last_send_time_ = now;
}

void SafetyLayer::watchdog_tick() {
  if (pub_->faulted()) {
    trigger_estop("publisher fault");
    return;
  }
  check_estop_key();  // also between update()s (re-review #5 item 1)
  bool stalled;
  {
    std::lock_guard<std::mutex> lk(mtx_);
    stalled = armed_ && clock_() - last_update_ > cfg_.cycle_dt_s * cfg_.watchdog_factor;
  }
  if (stalled) trigger_estop("watchdog");
}

void SafetyLayer::note_alive() {
  check_estop_key();  // may latch (takes mtx_ itself); re-review #5 item 1
  std::lock_guard<std::mutex> lk(mtx_);
  last_update_ = clock_();
  armed_ = true;
}

}  // namespace itu
