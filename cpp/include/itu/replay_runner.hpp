// Lockstep replay runner — the C++ side of the E2E harness (APP_LOOP_AND_IPC.md
// §3.1-§3.4, §5.7). Mirrors cpp/tools/e2e/run_reference.py::run_reference:
//
//   SafetyLayer(CapturePublisher, build_safety_config(...) with
//               watchdog_thread=false, ScriptedHotkey | null, clock=vclock)
//   ControlPipeline(cfg, safety, cycle_dt[, ik_solver]); safety.start(); pipeline.start(0)
//   LockstepDriver::run(items) -> one E2ERecord per replay item; safety.stop()
//
// Hotkey: with deadman/estop/reset events in the replay, or deadman_script, a
// ScriptedHotkey is used and allow_without_deadman=false; otherwise no hotkey
// and allow_without_deadman=true (main.py without --deadman).
#pragma once

#include "itu/arm_ik_solver.hpp"
#include "itu/replay_source.hpp"
#include "itu/types.hpp"

#include <yaml-cpp/yaml.h>

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace itu {

// One §3.4 record.
struct E2ERecord {
  std::size_t i = 0;
  double t = 0.0;                    // t_item (rebased, without proc_delay)
  std::string stage;                 // StepResult stage, or "event" / "gap"
  double mean_conf = 0.0;
  std::optional<JointMap> raw;       // cmd only (null when empty, like Python)
  std::optional<JointMap> filtered;  // cmd only
  std::vector<JointMap> sent;        // every set_target since the previous record
  bool estopped = false;
  bool ramping = false;
  int source_lost = 0;               // ticks since the previous record where D8 fired
};

struct ReplayRunOptions {
  // Required (run_lockstep_replay throws std::invalid_argument when empty): a
  // forgotten kind must not silently get the sim rules. -> build_safety_config.
  std::string publisher_kind;
  bool feedback_zeros = false;  // --feedback zeros: joint_state_feedback = 0 for safe_pose joints
  bool deadman_script = false;  // --deadman-script
  double proc_delay = 0.0;      // --proc-delay
  // When set, receives the wall time (s) of every ControlPipeline::on_frame call
  // (pipeline + its safety.update / note_alive) — the perf baseline (§7 P4.4).
  std::vector<double>* frame_step_seconds = nullptr;
  // Mode N (--mode numik): the IK solver (RobotModel, itu_numik); null = Mode A.
  // Not owned; must outlive the run.
  ArmIkSolver* ik_solver = nullptr;
};

// Runs the whole replay in lockstep. Throws std::runtime_error /
// std::invalid_argument on a bad config.
std::vector<E2ERecord> run_lockstep_replay(const YAML::Node& cfg, const ReplayData& data,
                                           const ReplayRunOptions& options = {});

// One compact JSONL line (no trailing newline), byte-compatible with
// run_reference.py (json.dumps separators (",", ":"), key order i, t, stage,
// mean_conf, raw, filtered, sent, estopped, ramping, source_lost; joint dicts
// key-sorted; floats = py_float_repr (udp_publisher.hpp); non-finite -> null).
std::string render_record(const E2ERecord& r);

}  // namespace itu
