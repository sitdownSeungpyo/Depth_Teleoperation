#include "itu/replay_runner.hpp"

#include "itu/capture_publisher.hpp"
#include "itu/control_pipeline.hpp"
#include "itu/lockstep_driver.hpp"
#include "itu/safety.hpp"
#include "itu/scripted_hotkey.hpp"
#include "itu/udp_publisher.hpp"  // py_float_repr

#include <chrono>
#include <cmath>
#include <cstdio>
#include <memory>
#include <stdexcept>

namespace itu {

namespace {

// LockstepStep over ControlPipeline; remembers what the record needs
// (run_reference.py::_StepAdapter).
class PipelineStep final : public LockstepStep {
 public:
  PipelineStep(ControlPipeline& p, std::optional<Eigen::Vector3d> gravity_cfg,
               std::vector<double>* timing)
      : p_(p), gravity_cfg_(std::move(gravity_cfg)), timing_(timing) {}

  void on_frame(const FrameItem& item, double now) override {
    const std::optional<Eigen::Vector3d>& g = item.gravity_up ? item.gravity_up : gravity_cfg_;
    std::optional<SkeletonFrame> f;
    if (!item.no_body) f = item.frame;
    if (timing_ != nullptr) {
      const auto t0 = std::chrono::steady_clock::now();
      last = p_.on_frame(f, now, g);
      const auto t1 = std::chrono::steady_clock::now();
      timing_->push_back(std::chrono::duration<double>(t1 - t0).count());
    } else {
      last = p_.on_frame(f, now, g);
    }
  }

  void on_source_timeout(double now) override {
    if (p_.on_source_timeout(now)) ++lost_ticks;
  }

  std::optional<StepResult> last;
  int lost_ticks = 0;

 private:
  ControlPipeline& p_;
  std::optional<Eigen::Vector3d> gravity_cfg_;
  std::vector<double>* timing_;
};

void append_number(std::string& out, double v) {
  if (std::isfinite(v))
    out += py_float_repr(v);
  else
    out += "null";
}

void append_string(std::string& out, const std::string& s) {
  out += '"';
  for (const char ch : s) {
    const auto c = static_cast<unsigned char>(ch);
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof buf, "\\u%04x", c);
          out += buf;
        } else {
          out += ch;  // joint names are ASCII (json.dumps ensure_ascii is moot)
        }
    }
  }
  out += '"';
}

void append_joints(std::string& out, const JointMap& m) {
  out += '{';
  bool first = true;
  for (const auto& [k, v] : m) {
    if (!first) out += ',';
    first = false;
    append_string(out, k);
    out += ':';
    append_number(out, v);
  }
  out += '}';
}

}  // namespace

std::string render_record(const E2ERecord& r) {
  std::string out;
  out.reserve(512);
  out += "{\"i\":";
  out += std::to_string(r.i);
  out += ",\"t\":";
  append_number(out, r.t);
  out += ",\"stage\":";
  append_string(out, r.stage);
  out += ",\"mean_conf\":";
  append_number(out, r.mean_conf);
  out += ",\"raw\":";
  if (r.raw)
    append_joints(out, *r.raw);
  else
    out += "null";
  out += ",\"filtered\":";
  if (r.filtered)
    append_joints(out, *r.filtered);
  else
    out += "null";
  out += ",\"sent\":[";
  for (std::size_t k = 0; k < r.sent.size(); ++k) {
    if (k) out += ',';
    append_joints(out, r.sent[k]);
  }
  out += "],\"estopped\":";
  out += r.estopped ? "true" : "false";
  out += ",\"ramping\":";
  out += r.ramping ? "true" : "false";
  out += ",\"source_lost\":";
  out += std::to_string(r.source_lost);
  out += '}';
  return out;
}

std::vector<E2ERecord> run_lockstep_replay(const YAML::Node& cfg, const ReplayData& data,
                                           const ReplayRunOptions& opt) {
  if (opt.publisher_kind.empty())
    throw std::invalid_argument("run_lockstep_replay: ReplayRunOptions::publisher_kind is required (mock, "
                                "mujoco, pybullet, udp, dynamixel, ...)");
  // The command's model must be the robot the publisher drives (exit 2 in itu_replay).
  check_publisher_model(cfg, opt.publisher_kind, opt.ik_solver != nullptr ? "numik" : "analytic");
  const double loop_dt = default_loop_dt(cfg);
  const double cycle_dt = cycle_dt_from_cfg(cfg, loop_dt);
  bool has_events = false;
  for (const auto& it : data.items)
    if (it.kind == ReplayItem::Kind::Event) has_events = true;
  const bool with_hotkey = has_events || opt.deadman_script;
  SafetyConfig scfg = build_safety_config(cfg, loop_dt, with_hotkey, opt.publisher_kind);
  scfg.watchdog_thread = false;

  std::unique_ptr<ScriptedHotkey> hotkey;
  if (with_hotkey) hotkey = std::make_unique<ScriptedHotkey>(scfg.deadman_key, scfg.estop_key);
  std::optional<JointMap> feedback;
  if (opt.feedback_zeros) {
    JointMap fb;
    for (const auto& [j, v] : scfg.safe_pose) fb[j] = 0.0;
    feedback = std::move(fb);
  }

  VirtualClock vclock;
  CapturePublisher pub(vclock.fn(), feedback);
  SafetyLayer safety(&pub, scfg, hotkey.get(), vclock.fn());
  ControlPipeline pipeline(cfg, safety, cycle_dt, opt.ik_solver);
  PipelineStep step(pipeline, config_gravity_up(cfg), opt.frame_step_seconds);
  LockstepDriver driver(vclock, safety, step, hotkey.get(), {cycle_dt, opt.proc_delay});

  std::vector<E2ERecord> records;
  records.reserve(data.items.size());
  auto on_item_done = [&](std::size_t i, const ReplayItem& item) {
    E2ERecord r;
    r.i = i;
    r.t = item.t;
    if (item.kind == ReplayItem::Kind::Frame) {
      if (!step.last) throw std::logic_error("replay runner: frame without a step result");
      const StepResult& res = *step.last;
      r.stage = to_string(res.stage);
      r.mean_conf = res.mean_confidence;
      if (res.raw && !res.raw->empty()) r.raw = *res.raw;  // Python: `if res.raw_targets`
      if (res.filtered) r.filtered = res.filtered->positions;
    } else {
      r.stage = item.kind == ReplayItem::Kind::Event ? "event" : "gap";
    }
    for (const auto& c : pub.take_new()) r.sent.push_back(c.command.positions);
    const auto dbg = safety.debug_state();
    r.estopped = dbg.estopped;
    r.ramping = dbg.ramping;
    r.source_lost = step.lost_ticks;
    step.lost_ticks = 0;
    step.last.reset();
    records.push_back(std::move(r));
  };

  safety.start();
  pipeline.start(vclock.t);
  try {
    driver.run(data.items, on_item_done);
  } catch (...) {
    safety.stop();
    throw;
  }
  safety.stop();
  return records;
}

}  // namespace itu
