// ControlPipeline — deterministic Mode A (analytic) per-frame composition, the C++
// mirror of core/teleop_step.py::TeleopStep (APP_LOOP_AND_IPC.md §3.2, §5.2, §5.5):
//
//   keypoint smoother -> align_to_torso -> CalibrationCollector (until ready)
//   -> retarget_full_upper_body -> output_gain -> [non-finite -> nan_hold]
//   -> self-collision avoidance (avoid_arms) -> FilterAndLimiter
//   -> safety.update / safety.note_alive
//
// No threads, no clock reads, no I/O besides logging: the caller passes `now`
// and the resolved gravity-up vector. The pipeline owns its safety calls and
// makes exactly the same call sequence (update / note_alive / trigger_estop) as
// the Python TeleopStep; test_control_pipeline pins it with a spy.
//
// Source loss (D8, §5.5): call on_source_timeout(now) on every tick (lockstep)
// or control wake-up (live). Usable frames = stages Calib, Cmd, RetargetErr;
// NoBody, AlignErr, NanHold, NoArms (Mode N) and no frame at all are not. The
// D8 hold pose is the per-joint union of every filtered command so far.
//
// Mode N (numik, D6 / P6): constructed with an ArmIkSolver (RobotModel when
// ITU_BUILD_NUMIK). Mirrors TeleopStep(mode="numik"):
//
//   keypoint smoother -> align_to_torso -> [non-finite arm keypoint -> nan_hold]
//   -> solver.set_seed(last filtered) -> solve_arm right, left
//   -> [non-finite -> nan_hold] [none solved -> no_arms (NOT usable)]
//   -> self-collision avoidance -> FilterAndLimiter -> safety.update; seed <- filtered
//
// No calibration, no output_gain (app/sim_teleop.py --ik numeric). D8 unchanged.
#pragma once

#include "itu/arm_ik_solver.hpp"
#include "itu/filter.hpp"
#include "itu/retarget.hpp"
#include "itu/safety.hpp"
#include "itu/types.hpp"

#include <yaml-cpp/yaml.h>

#include <Eigen/Core>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>

namespace itu {

// What the pipeline calls on the safety layer. SafetyLayer itself is not
// virtual; SafetyLayerCalls forwards to it, tests substitute a spy.
class SafetyCalls {
 public:
  virtual ~SafetyCalls() = default;
  // deadman_sample: SafetyLayer::update (the pipeline's per-frame sample, or
  // nullopt).
  virtual void update(const JointCommand& command, double mean_confidence,
                      std::optional<bool> deadman_sample) = 0;
  // As update(), returning whether it TRACKED the command (SafetyLayer::update;
  // false -> the pipeline resyncs on its next commanding frame, re-review #7
  // F3). Default (test spies): update(), tracked.
  virtual bool update_tracked(const JointCommand& command, double mean_confidence,
                              std::optional<bool> deadman_sample) {
    update(command, mean_confidence, deadman_sample);
    return true;
  }
  // A frame the pipeline withholds (hardware, nothing to (re)seed from):
  // SafetyLayer::update with withhold — nothing commanded, liveness and the
  // per-cycle checks run, the HOLD bookkeeping sees the real deadman_sample
  // (Python TeleopStep._safety_update). Default (test spies, which have no
  // HOLD state): update_tracked() with the sample false (not commanding).
  virtual bool update_withheld(const JointCommand& command, double mean_confidence,
                               bool /*deadman_sample*/) {
    return update_tracked(command, mean_confidence, false);
  }
  virtual void note_alive() = 0;
  virtual void trigger_estop(const std::string& reason) = 0;
  // Interruption check (TeleopStep._resync_after_interruption). Defaults: never
  // E-stopped / ramping, nothing sent (test spies).
  virtual SafetyLayer::DebugState debug_state() const { return {}; }
  virtual JointMap sent_pose() const { return {}; }
  virtual bool deadman_held() { return true; }
  virtual void latch_hold(const std::string& /*reason*/) {}
  virtual std::optional<std::string> hold_latched() const { return std::nullopt; }
  virtual bool hold_pending(bool /*deadman_sample*/) { return false; }
  virtual JointMap initial_reference_pose() { return {}; }
  // SafetyLayer::require_reference (hardware); default false (test spies,
  // Python getattr default).
  virtual bool require_reference() const { return false; }
  // Robot the self-collision backstop checks (nullopt: none; test spies).
  virtual std::optional<std::string> self_collision_robot() const { return std::nullopt; }
};

class SafetyLayerCalls final : public SafetyCalls {
 public:
  explicit SafetyLayerCalls(SafetyLayer& s) : s_(s) {}
  void update(const JointCommand& c, double conf, std::optional<bool> deadman) override {
    s_.update(c, conf, deadman);
  }
  bool update_tracked(const JointCommand& c, double conf, std::optional<bool> deadman) override {
    return s_.update(c, conf, deadman);
  }
  bool update_withheld(const JointCommand& c, double conf, bool deadman) override {
    return s_.update(c, conf, deadman, /*withhold=*/true);
  }
  void note_alive() override { s_.note_alive(); }
  void trigger_estop(const std::string& reason) override { s_.trigger_estop(reason); }
  SafetyLayer::DebugState debug_state() const override { return s_.debug_state(); }
  JointMap sent_pose() const override { return s_.sent_pose(); }
  bool deadman_held() override { return s_.deadman_held(); }
  void latch_hold(const std::string& reason) override { s_.latch_hold(reason); }
  std::optional<std::string> hold_latched() const override { return s_.hold_latched(); }
  bool hold_pending(bool deadman) override { return s_.hold_pending(deadman); }
  JointMap initial_reference_pose() override { return s_.initial_reference_pose(); }
  bool require_reference() const override { return s_.require_reference(); }
  std::optional<std::string> self_collision_robot() const override {
    return s_.self_collision_robot();
  }

 private:
  SafetyLayer& s_;
};

// ---- config builders (mirror core/teleop_step.py; throw std::runtime_error on
// a missing/invalid key, std::invalid_argument on a bad source-loss limit) ----

// 1 / main.loop_rate_hz (default 60 Hz).
double default_loop_dt(const YAML::Node& cfg);
// max(loop_dt, 1 / tracker.realsense.fps); fps absent/null/0 -> loop_dt.
double cycle_dt_from_cfg(const YAML::Node& cfg, double loop_dt);
// (source_timeout_s, source_estop_s): null/absent -> (2 x cycle_dt, 3.0 s).
// Both must be finite, timeout > 0 and estop >= timeout.
std::pair<double, double> source_loss_limits(const YAML::Node& cfg, double cycle_dt);
// SafetyConfig from safety.* (+ cycle_dt); publisher_kind is required (no
// default: a forgotten kind must not get the sim rules). watchdog_thread stays true (callers
// in lockstep mode set it false). require_reference = publisher_kind not in
// {mock, mujoco, pybullet}. max_output_velocity_rad_s <= 0 (slew limiter off)
// throws std::invalid_argument for any other publisher kind (sim: warning).
// position_limits = mechanical_limits(cfg) (the configured mechanical range,
// not x joint_limits_factor; a software clamp, not a hardware limit;
// hw-safety re-review #8 F6). self_collision =
// self_collision_gate_config(cfg, publisher_kind, mode) (throws
// std::invalid_argument for a non-sim publisher without a usable model);
// ramp_blocked_estop_s = safety.source_estop_s.
SafetyConfig build_safety_config(const YAML::Node& cfg, double loop_dt, bool with_hotkey,
                                 const std::string& publisher_kind,
                                 const std::optional<std::string>& mode = std::nullopt);
// The SafetyLayer self-collision backstop for publisher_kind: the collision
// model (self_collision.models) of the robot it drives (publisher_model_name;
// mock drives nothing: the model the command is computed for when `mode` is
// given, else none). Non-sim publishers: required (model listed,
// gate.tolerance_m <= kMaxHwGateToleranceM, avoidance.enabled true,
// avoidance.max_iters in [1, kMaxHwAvoidIters], verify_source on), else
// std::invalid_argument. Mirrors
// core/teleop_step.py self_collision_gate_config.
std::optional<SelfCollisionGateConfig> self_collision_gate_config(
    const YAML::Node& cfg, const std::string& publisher_kind,
    const std::optional<std::string>& mode = std::nullopt);
// Robot model the command is computed for: Mode N ("numik") robot.model_path
// stem, Mode A retarget.robot.kinematics (default ubp).
std::string command_model_name(const YAML::Node& cfg, const std::string& mode);
// IK-side avoidance for `robot`: nullopt when self_collision.avoidance.enabled
// is false or the robot has no model; throws std::invalid_argument when the
// model file is another robot's or a value is out of range. Mirrors
// core/teleop_step.py build_avoidance.
std::optional<std::pair<std::shared_ptr<const CollisionModel>, AvoidanceConfig>> build_avoidance(
    const YAML::Node& cfg, const std::string& robot);
// filter.mechanical_limits as joint -> (lo, hi) ({} when absent); throws
// std::runtime_error unless every pair is finite with lo < hi (hw-safety
// re-review #8 F2). The one check every commanding path goes through
// (ControlPipelineConfig::from_yaml, build_safety_config). Mirrors
// core/teleop_step.py mechanical_limits.
std::map<std::string, std::pair<double, double>> mechanical_limits(const YAML::Node& cfg);
// tracker.realsense.gravity_up when it is a non-empty sequence (Python truthiness).
std::optional<Eigen::Vector3d> config_gravity_up(const YAML::Node& cfg);

// Sim publishers (mock, mujoco, pybullet; core/teleop_step.py SIM_PUBLISHERS):
// the one definition every sim / hardware decision uses (require_reference,
// the self-collision backstop requirement, the AppRunner deadman default).
bool is_sim_publisher(const std::string& kind);

// Hardware publishers drive the UBP (pinned; core/teleop_step.py HARDWARE_ROBOT_MODEL).
inline constexpr const char* kHardwareRobotModel = "ubp";

// Robot a publisher drives (model file stem / kinematics table name); nullopt
// for "mock". mujoco / pybullet: publisher.<kind>.model_path / urdf_path stem;
// any other kind is hardware: kHardwareRobotModel.
// Mirrors core/teleop_step.py publisher_model_name.
std::optional<std::string> publisher_model_name(const YAML::Node& cfg,
                                                const std::string& publisher_kind);

// Guard (check_publisher_model): throws std::runtime_error when the model the
// command is computed for (Mode A: retarget.robot.kinematics, mode "analytic";
// Mode N: robot.model_path stem, mode "numik") is not the publisher's robot —
// its joint values would drive the real arms in the wrong directions.
void check_publisher_model(const YAML::Node& cfg, const std::string& publisher_kind,
                           const std::string& mode);
void check_numik_publisher(const YAML::Node& cfg, const std::string& publisher_kind);

struct ControlPipelineConfig {
  double cycle_dt = 1.0 / 30.0;
  double source_timeout_s = 2.0 / 30.0;
  double source_estop_s = 3.0;
  double hold_after_loss_s = 0.5;  // safety.hold_after_loss_s (operator HOLD after a loss)
  OneEuroParams keypoint_smoother{0.5, 0.005, 1.0};
  OneEuroParams one_euro;
  JointLimiterConfig limiter;
  JointMap output_gain;  // empty = pass-through
  bool decouple_pitch_elbow = false;
  RobotGeometry robot{0.0, 0.0, {0.0, 0.0, 0.0}};
  double fallback_arm_length = 0.55;
  int calibration_frames = 30;
  JointMap rest_offsets;  // retarget.rest_offsets (null/empty = none)
  // Self-collision avoidance before the filter (both modes); null = off. The
  // YAML constructor sets it (build_avoidance on command_model_name).
  std::shared_ptr<const CollisionModel> avoid_model;
  AvoidanceConfig avoid_cfg;
  // Test seam (Python tests monkeypatch avoid_arms): when set, called instead
  // of avoid_arms(*avoid_model, targets, prev, ...) — returns (targets after
  // avoidance, stalled arm -> kind); the stall-episode HOLD logic is unchanged.
  // Never set by from_yaml / the YAML constructor.
  using AvoidFn = std::function<std::pair<JointMap, std::map<std::string, std::string>>(
      const JointMap& targets, const JointMap& prev)>;
  AvoidFn avoid_fn;

  // cycle_dt nullopt -> cycle_dt_from_cfg(cfg, default_loop_dt(cfg)).
  static ControlPipelineConfig from_yaml(const YAML::Node& cfg,
                                         std::optional<double> cycle_dt = std::nullopt);
};

struct StepResult {
  enum class Stage { AlignErr, NoBody, Calib, RetargetErr, Cmd, SourceLost, NanHold, NoArms };
  Stage stage = Stage::NoBody;
  std::optional<JointMap> raw;            // after output_gain, before filter (Cmd only)
  std::optional<JointCommand> filtered;   // filter output (Cmd only)
  double mean_confidence = 0.0;
  bool calibration_done = false;          // calibration finalised on THIS frame
};

// "align_err" | "no_body" | "calib" | "retarget_err" | "cmd" | "source_lost" | "nan_hold"
// | "no_arms"
const char* to_string(StepResult::Stage s);

// numpy float64 mean (np.mean = pairwise add.reduce / n) of the confidences in
// map order, bit-identical to Python SkeletonFrame.mean_confidence().
double numpy_mean_confidence(const SkeletonFrame& frame);

class ControlPipeline {
 public:
  // Mode A when ik_solver is null, Mode N (numik) otherwise (D6). The
  // SafetyLayer / SafetyCalls and the solver must outlive the pipeline.
  // Both constructors, when safety.self_collision_robot() is set (a
  // backstop), throw std::invalid_argument unless a self-collision avoidance
  // is set (YAML: self_collision.avoidance.enabled; config: avoid_model or
  // avoid_fn) and avoid_model (if set) is that robot's model
  // (check_backstop_avoidance). The YAML constructor also requires the
  // commands to be computed for that robot.
  ControlPipeline(const YAML::Node& cfg, SafetyLayer& safety,
                  std::optional<double> cycle_dt = std::nullopt,
                  ArmIkSolver* ik_solver = nullptr);
  ControlPipeline(ControlPipelineConfig config, SafetyCalls& safety,
                  ArmIkSolver* ik_solver = nullptr);

  // Starts the D8 timer at `now` (default origin 0.0 = lockstep clock origin).
  void start(double now) { last_usable_t_ = now; }

  // no_body -> pass nullopt. Calls safety.update / note_alive itself (§5.5).
  StepResult on_frame(const std::optional<SkeletonFrame>& frame, double now,
                      const std::optional<Eigen::Vector3d>& gravity_up);
  // D8 rule; nullopt while a usable frame arrived < source_timeout_s ago.
  std::optional<StepResult> on_source_timeout(double now);
  // Absolute time of the next D8 threshold after `now` (timeout, then E-stop),
  // nullopt once both have passed (live loops cap their frame wait with it).
  // It is the earliest time on_source_timeout() fires for that threshold (may
  // be a few ulp after last_usable + limit), so a wake-up there never misses it.
  std::optional<double> next_source_deadline(double now) const;

  // A new source session (IPC sidecar respawn) starts: reset the keypoint
  // smoother and the joint filter's per-joint references (the old session's
  // observations must not shape the new one; the safety slew limiter still
  // bounds the output from the held pose). last_filtered_ (the D8 hold pose)
  // and the D8 timer are kept. Calibration is kept (logged as carried over)
  // unless require_recalibration, which drops it and collects a new one.
  // C++-only (Python TeleopStep has no session concept).
  void on_new_session(bool require_recalibration);
  // The tracker acquired an operator (first acquisition / re-acquisition):
  // latch the SafetyLayer operator HOLD, resync, recalibrate. Called by
  // on_frame for a frame carrying the flag, and by AppRunner for a no_body
  // item that carries it (the flag must not be lost; re-review #4 F2).
  void on_operator_reacquired();
  // The decomposition's continuity reference (retarget prev); tests only.
  const JointMap& continuity_reference() const { return last_raw_; }

  const std::optional<Calibration>& calibration() const { return calibration_; }
  const ControlPipelineConfig& config() const { return cfg_; }
  double cycle_dt() const { return cfg_.cycle_dt; }
  bool numik() const { return ik_ != nullptr; }
  // Last filtered command per joint (reseeded to the sent pose / pose feedback
  // after an interruption): Mode N's IK warm start (ArmIkSolver::set_seed) and
  // where the self-collision avoidance tracks from (both modes).
  const JointMap& ik_seed() const { return ik_seed_; }
  // Arms the avoidance kept at their last command on the last commanding frame
  // although their targets differ -> kind (kStallClear / kStallInside).
  // A copy: the status line may be built between frames.
  std::map<std::string, std::string> avoidance_stalled() const { return avoid_stalled_; }

 private:
  // last_filtered_ = union(last_filtered_, cmd) per joint (D8 hold pose).
  void remember_filtered(const JointCommand& cmd);
  // TeleopStep._remember_raw / _resync_after_interruption.
  void remember_raw(const JointMap& raw);
  // Returns {deadman, withhold}: this frame's single deadman sample (passed to
  // its update()) and whether the frame is withheld (hardware, nothing to
  // reseed from; update_withheld() with the same real sample).
  std::pair<bool, bool> resync_after_interruption(double now);
  // NoBody / AlignErr frames: clear loss_commanding_ when this frame's sample
  // shows an interruption (E-stopped, released, HOLD blocking); F1.
  void end_loss_commanding_if_paused();
  void init_retarget_limits();
  // Shared by both constructors (see above): a SafetyLayer self-collision
  // backstop alone holds arms at contact, so it needs the avoidance in front
  // of it, on the same robot.
  void check_backstop_avoidance() const;
  // TeleopStep._avoid_self_collision: avoid_arms from ik_seed_, stall
  // episodes (a CLEAR stall starts one, a frame without a stall ends it) ->
  // operator HOLD after source_estop_s. No-op when avoidance is off.
  JointMap avoid_self_collision(const JointMap& targets, double now);
  StepResult numik_frame(const SkeletonFrame& frame, const AlignedFrame& aligned, double now,
                         StepResult res, bool deadman, bool withhold);

  ControlPipelineConfig cfg_;
  std::unique_ptr<SafetyLayerCalls> owned_calls_;
  SafetyCalls* safety_;
  KeypointSmoother smoother_;
  FilterAndLimiter filter_;
  CalibrationCollector collector_;
  std::optional<Calibration> calibration_;
  double last_usable_t_ = 0.0;
  std::optional<JointCommand> last_filtered_;
  ArmIkSolver* ik_ = nullptr;
  JointMap ik_seed_;
  // Continuity reference of the decomposition: union of raw retarget outputs
  // (retarget units); cleared after an interruption, per arm after
  // kArmOmitFrames frames without that arm (TeleopStep._last_raw).
  JointMap last_raw_;
  int arm_missing_r_ = 0, arm_missing_l_ = 0;
  bool resync_ = false;
  bool seeded_ = false;  // filter seeded from pose feedback before the first cmd
  // The last frame was a cmd frame tracked from a reseeded filter and sent:
  // only then may a source timeout re-command last_filtered_
  // (TeleopStep._loss_commanding). Cleared by an interruption seen on any
  // frame, a new session and an operator re-acquisition (F1).
  bool loss_commanding_ = false;
  // Retarget-unit soft limits (filter soft range / output_gain).
  std::map<std::string, std::pair<double, double>> retarget_limits_;
  // Joint limits the avoidance keeps: the filter soft limits, Mode N the IK limits.
  LimitMap avoid_limits_;
  std::map<std::string, std::string> avoid_stalled_;
  std::map<std::string, double> avoid_stalled_since_;  // arm -> first CLEAR stall frame
  static constexpr int kArmOmitFrames = 3;  // TeleopStep.ARM_OMIT_FRAMES
};

}  // namespace itu
