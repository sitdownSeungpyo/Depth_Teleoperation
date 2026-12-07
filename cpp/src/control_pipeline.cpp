#include "itu/control_pipeline.hpp"

#include "itu/aligner.hpp"
#include "itu/log.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace itu {

namespace {

// Child of a map node, or an undefined-safe null Node when `n` is not a map or
// has no such key (yaml-cpp's const operator[] on a missing key is not chainable).
YAML::Node child(const YAML::Node& n, const char* key) {
  if (!n.IsDefined() || !n.IsMap()) return YAML::Node();
  const YAML::Node c = n[key];
  return c.IsDefined() ? c : YAML::Node();
}

bool present(const YAML::Node& n) { return n.IsDefined() && !n.IsNull(); }

YAML::Node require(const YAML::Node& n, const char* key, const std::string& path) {
  YAML::Node c = child(n, key);
  if (!present(c)) throw std::runtime_error("config: missing key " + path);
  return c;
}

double as_double(const YAML::Node& n, const std::string& path) {
  try {
    return n.as<double>();
  } catch (const YAML::Exception&) {
    throw std::runtime_error("config: " + path + " must be a number");
  }
}

double get_double(const YAML::Node& n, const char* key, const std::string& path) {
  return as_double(require(n, key, path), path);
}

double get_double_or(const YAML::Node& n, const char* key, double dflt, const std::string& path) {
  const YAML::Node c = child(n, key);
  return present(c) ? as_double(c, path) : dflt;
}

std::string get_string(const YAML::Node& n, const char* key, const std::string& path) {
  try {
    return require(n, key, path).as<std::string>();
  } catch (const YAML::Exception&) {
    throw std::runtime_error("config: " + path + " must be a string");
  }
}

JointMap get_joint_map(const YAML::Node& n, const std::string& path) {
  JointMap out;
  if (!present(n)) return out;
  if (!n.IsMap()) throw std::runtime_error("config: " + path + " must be a mapping");
  for (const auto& kv : n) {
    const auto key = kv.first.as<std::string>();
    out[key] = as_double(kv.second, path + "." + key);
  }
  return out;
}

OneEuroParams one_euro_params(const YAML::Node& n, OneEuroParams dflt, bool required,
                              const std::string& path) {
  OneEuroParams p = dflt;
  if (required) {
    p.min_cutoff = get_double(n, "min_cutoff", path + ".min_cutoff");
    p.beta = get_double(n, "beta", path + ".beta");
  } else {
    p.min_cutoff = get_double_or(n, "min_cutoff", dflt.min_cutoff, path + ".min_cutoff");
    p.beta = get_double_or(n, "beta", dflt.beta, path + ".beta");
  }
  p.d_cutoff = get_double_or(n, "d_cutoff", dflt.d_cutoff, path + ".d_cutoff");
  return p;
}

std::string canonical_joint(const std::string& n) {
  const std::string suffix = "_joint";
  if (n.size() > suffix.size() && n.compare(n.size() - suffix.size(), suffix.size(), suffix) == 0)
    return n.substr(0, n.size() - suffix.size());
  return n;
}

bool all_finite(const JointMap& m) {
  for (const auto& [j, v] : m)
    if (!std::isfinite(v)) return false;
  return true;
}

// numpy DOUBLE_pairwise_sum (numpy/_core/src/umath/loops_utils.h.src).
double pairwise_sum(const double* a, std::size_t n) {
  if (n < 8) {
    double res = 0.0;
    for (std::size_t i = 0; i < n; ++i) res += a[i];
    return res;
  }
  if (n <= 128) {
    double r[8];
    for (int j = 0; j < 8; ++j) r[j] = a[j];
    std::size_t i = 8;
    for (; i < n - (n % 8); i += 8)
      for (int j = 0; j < 8; ++j) r[j] += a[i + static_cast<std::size_t>(j)];
    double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; ++i) res += a[i];
    return res;
  }
  std::size_t n2 = n / 2;
  n2 -= n2 % 8;
  return pairwise_sum(a, n2) + pairwise_sum(a + n2, n - n2);
}

}  // namespace

std::map<std::string, std::pair<double, double>> mechanical_limits(const YAML::Node& cfg) {
  std::map<std::string, std::pair<double, double>> out;
  const YAML::Node mech = child(child(cfg, "filter"), "mechanical_limits");
  if (!present(mech)) return out;
  if (!mech.IsMap()) throw std::runtime_error("config: filter.mechanical_limits must be a mapping");
  for (const auto& kv : mech) {
    const auto joint = kv.first.as<std::string>();
    const std::string path = "filter.mechanical_limits." + joint;
    if (!kv.second.IsSequence() || kv.second.size() != 2)
      throw std::runtime_error("config: " + path + " must be [lo, hi]");
    const double lo = as_double(kv.second[0], path);
    const double hi = as_double(kv.second[1], path);
    if (!(std::isfinite(lo) && std::isfinite(hi) && lo < hi)) {
      std::ostringstream o;
      o.precision(17);
      o << "config: " << path << " must be finite with lo < hi, got [" << lo << ", " << hi << "]";
      throw std::runtime_error(o.str());
    }
    out[joint] = {lo, hi};
  }
  return out;
}

const char* to_string(StepResult::Stage s) {
  switch (s) {
    case StepResult::Stage::AlignErr: return "align_err";
    case StepResult::Stage::NoBody: return "no_body";
    case StepResult::Stage::Calib: return "calib";
    case StepResult::Stage::RetargetErr: return "retarget_err";
    case StepResult::Stage::Cmd: return "cmd";
    case StepResult::Stage::SourceLost: return "source_lost";
    case StepResult::Stage::NanHold: return "nan_hold";
    case StepResult::Stage::NoArms: return "no_arms";
  }
  return "?";
}

double numpy_mean_confidence(const SkeletonFrame& frame) {
  if (frame.confidence.empty()) return 0.0;
  std::vector<double> v;
  v.reserve(frame.confidence.size());
  for (const auto& [name, c] : frame.confidence) v.push_back(c);
  // np.add.reduce starts from the identity 0.0, then the pairwise sum.
  return (0.0 + pairwise_sum(v.data(), v.size())) / static_cast<double>(v.size());
}

// ------------------------------------------------------------------ config
double default_loop_dt(const YAML::Node& cfg) {
  const double hz = get_double_or(child(cfg, "main"), "loop_rate_hz", 60.0, "main.loop_rate_hz");
  // 0 -> dt = inf would disable the watchdog and make the frame wait unbounded.
  if (!(std::isfinite(hz) && hz > 0.0)) {
    std::ostringstream o;
    o.precision(17);
    o << "main.loop_rate_hz must be finite and > 0, got " << hz;
    throw std::invalid_argument(o.str());
  }
  return 1.0 / hz;
}

double cycle_dt_from_cfg(const YAML::Node& cfg, double loop_dt) {
  // The main loop is paced by the camera fps, not loop_rate_hz: the watchdog
  // budget is based on the slower of the two.
  const double cam_fps = get_double_or(child(child(cfg, "tracker"), "realsense"), "fps", 0.0,
                                       "tracker.realsense.fps");
  const double frame_dt = cam_fps > 0.0 ? 1.0 / cam_fps : loop_dt;
  const double cycle_dt = std::max(loop_dt, frame_dt);
  if (!(std::isfinite(cycle_dt) && cycle_dt > 0.0)) {
    std::ostringstream o;
    o.precision(17);
    o << "cycle_dt must be finite and > 0, got " << cycle_dt;
    throw std::invalid_argument(o.str());
  }
  return cycle_dt;
}

std::pair<double, double> source_loss_limits(const YAML::Node& cfg, double cycle_dt) {
  const YAML::Node s = child(cfg, "safety");
  const double timeout_s =
      get_double_or(s, "source_timeout_s", 2.0 * cycle_dt, "safety.source_timeout_s");
  const double estop_s = get_double_or(s, "source_estop_s", 3.0, "safety.source_estop_s");
  if (!(std::isfinite(timeout_s) && timeout_s > 0.0)) {
    std::ostringstream o;
    o.precision(17);
    o << "safety.source_timeout_s must be finite and > 0, got " << timeout_s;
    throw std::invalid_argument(o.str());
  }
  if (!(std::isfinite(estop_s) && estop_s >= timeout_s)) {
    std::ostringstream o;
    o.precision(17);
    o << "safety.source_estop_s must be finite and >= source_timeout_s (" << timeout_s
      << "), got " << estop_s;
    throw std::invalid_argument(o.str());
  }
  return {timeout_s, estop_s};
}

namespace {
std::string path_stem(const std::string& p) { return std::filesystem::path(p).stem().string(); }

std::string scalar_or(const YAML::Node& n, const char* a, const char* b, const std::string& dflt) {
  if (!n.IsDefined() || !n.IsMap()) return dflt;
  const YAML::Node x = n[a];
  if (!x.IsDefined() || !x.IsMap()) return dflt;
  const YAML::Node y = x[b];
  return (y.IsDefined() && y.IsScalar()) ? y.as<std::string>() : dflt;
}

// self_collision.models.<robot> (nullopt when absent / null).
std::optional<std::string> collision_model_path(const YAML::Node& cfg, const std::string& robot) {
  const YAML::Node p = child(child(child(cfg, "self_collision"), "models"), robot.c_str());
  if (!present(p)) return std::nullopt;
  return p.as<std::string>();
}

bool avoidance_enabled(const YAML::Node& cfg) {
  const YAML::Node e = child(child(child(cfg, "self_collision"), "avoidance"), "enabled");
  if (!present(e)) return false;
  try {
    return e.as<bool>();
  } catch (const YAML::Exception&) {
    throw std::runtime_error("config: self_collision.avoidance.enabled must be a boolean");
  }
}

int as_int_trunc(const YAML::Node& n, const std::string& path) {
  try {
    return n.as<int>();
  } catch (const YAML::Exception&) {
    // Python int(float) truncates (and raises on NaN / inf); out of int range
    // would be UB in the cast.
    const double d = as_double(n, path);
    if (!(std::isfinite(d) && d > static_cast<double>(std::numeric_limits<int>::min()) - 1.0 &&
          d < static_cast<double>(std::numeric_limits<int>::max()) + 1.0))
      throw std::invalid_argument("config: " + path + " must be a finite integer");
    return static_cast<int>(d);
  }
}
}  // namespace

bool is_sim_publisher(const std::string& kind) {
  return kind == "mock" || kind == "mujoco" || kind == "pybullet";
}

std::string command_model_name(const YAML::Node& cfg, const std::string& mode) {
  if (mode == "numik") {
    const YAML::Node robot = cfg["robot"];
    if (!robot.IsDefined() || !robot.IsMap() || !robot["model_path"].IsDefined())
      throw std::runtime_error("config: missing key robot.model_path");
    return path_stem(robot["model_path"].as<std::string>());
  }
  return scalar_or(cfg["retarget"], "robot", "kinematics", "ubp");
}

std::optional<SelfCollisionGateConfig> self_collision_gate_config(
    const YAML::Node& cfg, const std::string& publisher_kind, const std::optional<std::string>& mode) {
  std::optional<std::string> robot = publisher_model_name(cfg, publisher_kind);
  if (!robot && mode) robot = command_model_name(cfg, *mode);
  const std::optional<std::string> path = robot ? collision_model_path(cfg, *robot) : std::nullopt;
  const bool hardware = !is_sim_publisher(publisher_kind);
  if (!path) {
    if (hardware)
      throw std::invalid_argument("self_collision.models has no collision model for robot " +
                                  (robot ? "'" + *robot + "'" : std::string("None")) +
                                  ": the self-collision backstop is required for publisher '" +
                                  publisher_kind + "' (not a sim)");
    return std::nullopt;
  }
  const YAML::Node sc = child(cfg, "self_collision");
  const YAML::Node tol = child(child(sc, "gate"), "tolerance_m");
  if (!present(tol))
    throw std::invalid_argument("self_collision.gate.tolerance_m is required with self_collision.models");
  SelfCollisionGateConfig g;
  g.robot = *robot;
  g.model_path = *path;
  g.tolerance_m = as_double(tol, "self_collision.gate.tolerance_m");
  if (hardware && !(g.tolerance_m <= kMaxHwGateToleranceM)) {
    std::ostringstream o;
    o.precision(17);
    o << "self_collision.gate.tolerance_m " << g.tolerance_m << " is outside the allowed range <= "
      << kMaxHwGateToleranceM << " m for publisher '" << publisher_kind << "' (not a sim)";
    throw std::invalid_argument(o.str());
  }
  if (hardware && !avoidance_enabled(cfg))
    // No opt-out: on hardware the backstop alone holds arms at contact.
    throw std::invalid_argument("self_collision.avoidance.enabled must be true for publisher '" +
                                publisher_kind + "' (not a sim)");
  if (hardware) {
    // >= 1: max_iters 0 silently turns the avoidance off (the backstop alone
    // holds arms at contact); <= kMaxHwAvoidIters: bounded per-frame cost on
    // the control path.
    const int iters = as_int_trunc(
        require(child(sc, "avoidance"), "max_iters", "self_collision.avoidance.max_iters"),
        "self_collision.avoidance.max_iters");
    if (!(1 <= iters && iters <= kMaxHwAvoidIters))
      throw std::invalid_argument("self_collision.avoidance.max_iters " + std::to_string(iters) +
                                  " is outside the allowed range [1, " + std::to_string(kMaxHwAvoidIters) +
                                  "] for publisher '" + publisher_kind + "' (not a sim)");
  }
  g.inflation_m = get_double_or(sc, "inflation_m", 0.0, "self_collision.inflation_m");
  g.verify_source = hardware;
  g.check_first_pose = true;
  g.validate();
  return g;
}

std::optional<std::pair<std::shared_ptr<const CollisionModel>, AvoidanceConfig>> build_avoidance(
    const YAML::Node& cfg, const std::string& robot) {
  const std::optional<std::string> path = collision_model_path(cfg, robot);
  if (!avoidance_enabled(cfg) || !path) return std::nullopt;
  const YAML::Node sc = child(cfg, "self_collision");
  const YAML::Node a = child(sc, "avoidance");
  AvoidanceConfig acfg;
  acfg.margin_m = get_double(a, "margin_m", "self_collision.avoidance.margin_m");
  acfg.max_iters = as_int_trunc(require(a, "max_iters", "self_collision.avoidance.max_iters"),
                                "self_collision.avoidance.max_iters");
  acfg.damping_m = get_double(a, "damping_m", "self_collision.avoidance.damping_m");
  acfg.max_step_rad = get_double(a, "max_step_rad", "self_collision.avoidance.max_step_rad");
  acfg.validate();
  auto model = std::make_shared<const CollisionModel>(CollisionModel::load(
      resolve_collision_path(*path), get_double_or(sc, "inflation_m", 0.0, "self_collision.inflation_m")));
  if (model->robot != robot)
    throw std::invalid_argument("self_collision.models." + robot + " (" + *path +
                                ") is the collision model of robot '" + model->robot + "'");
  return std::make_pair(std::shared_ptr<const CollisionModel>(model), acfg);
}

SafetyConfig build_safety_config(const YAML::Node& cfg, double loop_dt, bool with_hotkey,
                                 const std::string& publisher_kind,
                                 const std::optional<std::string>& mode) {
  const YAML::Node s = require(cfg, "safety", "safety");
  SafetyConfig c;
  c.deadman_key = get_string(require(s, "deadman", "safety.deadman"), "key", "safety.deadman.key");
  c.estop_key = get_string(s, "estop_key", "safety.estop_key");
  c.confidence_threshold = get_double(s, "confidence_threshold", "safety.confidence_threshold");
  c.loss_grace_period_s = get_double(s, "loss_grace_period_s", "safety.loss_grace_period_s");
  c.ramp_to_safe_s = get_double(s, "ramp_to_safe_s", "safety.ramp_to_safe_s");
  const YAML::Node wf = child(s, "watchdog_factor");
  if (present(wf)) {
    try {
      c.watchdog_factor = wf.as<int>();
    } catch (const YAML::Exception&) {
      // Python int(float) truncates toward zero.
      c.watchdog_factor = static_cast<int>(as_double(wf, "safety.watchdog_factor"));
    }
  } else {
    c.watchdog_factor = 4;
  }
  c.cycle_dt_s = cycle_dt_from_cfg(cfg, loop_dt);
  c.safe_pose = get_joint_map(require(s, "safe_pose", "safety.safe_pose"), "safety.safe_pose");
  // Without a hotkey backend SafetyLayer is fail-closed; opt in explicitly to
  // keep the headless/sim behaviour (main.py without --deadman).
  c.allow_without_deadman = !with_hotkey;
  c.max_output_velocity_rad_s =
      get_double_or(s, "max_output_velocity_rad_s", 3.0, "safety.max_output_velocity_rad_s");
  const bool sim = is_sim_publisher(publisher_kind);
  c.require_reference = !sim;
  // Same speed-up limit as the filter (hw-safety re-review #3, item 2);
  // required for non-sim publishers (re-review #4 F7).
  if (const YAML::Node f = child(cfg, "filter"); present(f)) {
    if (const YAML::Node acc = child(f, "max_acceleration_rad_s2"); present(acc) && !acc.IsNull()) {
      const double a = as_double(acc, "filter.max_acceleration_rad_s2");
      if (!(std::isfinite(a) && a > 0.0))
        throw std::runtime_error("config: filter.max_acceleration_rad_s2 must be finite and > 0 (or null)");
      c.max_output_acceleration_rad_s2 = a;
    }
  }
  if (!c.max_output_acceleration_rad_s2 && !sim)
    throw std::invalid_argument("filter.max_acceleration_rad_s2 is required (finite > 0) for "
                                "publisher '" + publisher_kind + "' (not a sim)");
  // Final position bound of what is sent = the MECHANICAL limits: the filter
  // already clamps to the soft limits, so this never engages in normal
  // operation; it bounds what bypasses or follows the filter (D8 ramp) by the
  // configured mechanical range (re-review #8 F6) — a software clamp, not
  // verified against the physical stops.
  c.position_limits = mechanical_limits(cfg);
  if (!sim) {  // Re-review #9 F2: no position bound on hardware (empty = none at all).
    std::string missing;
    for (const auto& j : required_limit_joints())
      if (!c.position_limits.count(j)) missing += (missing.empty() ? "" : ", ") + j;
    if (!missing.empty())
      throw std::invalid_argument("filter.mechanical_limits has no entry for " + missing +
                                  ": the final position bound is required for publisher '" +
                                  publisher_kind + "' (not a sim)");
  }
  if (!(c.max_output_velocity_rad_s > 0.0)) {  // <= 0 or NaN: slew limiter disabled
    // The output slew limiter is the last bound on step jumps (e.g. after a
    // new-session filter reset); a non-sim publisher must not run without it.
    if (!sim) {
      std::ostringstream o;
      o.precision(17);
      o << "safety.max_output_velocity_rad_s must be > 0 for publisher '" << publisher_kind
        << "' (not a sim): the output slew limiter cannot be disabled, got "
        << c.max_output_velocity_rad_s;
      throw std::invalid_argument(o.str());
    }
    log_message(LogLevel::Warn, "safety.max_output_velocity_rad_s <= 0: output slew limiter "
                                "DISABLED (sim publisher '" + publisher_kind + "' only)");
  }
  c.self_collision = self_collision_gate_config(cfg, publisher_kind, mode);
  // A D8 ramp the backstop keeps blocking ends like a source loss does.
  c.ramp_blocked_estop_s = source_loss_limits(cfg, c.cycle_dt_s).second;
  return c;
}

std::optional<Eigen::Vector3d> config_gravity_up(const YAML::Node& cfg) {
  const YAML::Node g = child(child(child(cfg, "tracker"), "realsense"), "gravity_up");
  if (!present(g)) return std::nullopt;
  if (!g.IsSequence()) throw std::runtime_error("config: tracker.realsense.gravity_up must be a list");
  if (g.size() == 0) return std::nullopt;
  if (g.size() != 3)
    throw std::runtime_error("config: tracker.realsense.gravity_up must have 3 elements");
  Eigen::Vector3d v;
  for (int i = 0; i < 3; ++i)
    v[i] = as_double(g[static_cast<std::size_t>(i)], "tracker.realsense.gravity_up");
  return v;
}

ControlPipelineConfig ControlPipelineConfig::from_yaml(const YAML::Node& cfg,
                                                       std::optional<double> cycle_dt) {
  ControlPipelineConfig c;
  c.cycle_dt = cycle_dt ? *cycle_dt : cycle_dt_from_cfg(cfg, default_loop_dt(cfg));
  std::tie(c.source_timeout_s, c.source_estop_s) = source_loss_limits(cfg, c.cycle_dt);
  if (const YAML::Node h = child(child(cfg, "safety"), "hold_after_loss_s"); present(h) && !h.IsNull()) {
    c.hold_after_loss_s = as_double(h, "safety.hold_after_loss_s");
    if (!(std::isfinite(c.hold_after_loss_s) && c.hold_after_loss_s > 0.0))
      throw std::invalid_argument("safety.hold_after_loss_s must be finite and > 0");
  }

  // build_filter
  const YAML::Node f = require(cfg, "filter", "filter");
  c.one_euro = one_euro_params(require(f, "one_euro", "filter.one_euro"), OneEuroParams{1.0, 0.05, 1.0},
                               /*required=*/true, "filter.one_euro");
  const double factor = get_double(f, "joint_limits_factor", "filter.joint_limits_factor");
  // (0, 1]: a factor > 1 would put the soft limit past the mechanical one
  // (hw-safety re-review #9 F1).
  if (!(std::isfinite(factor) && factor > 0.0 && factor <= 1.0)) {
    std::ostringstream o;
    o.precision(17);
    o << "config: filter.joint_limits_factor must be finite and in (0, 1], got " << factor;
    throw std::runtime_error(o.str());
  }
  const double max_v = get_double(f, "max_velocity_rad_s", "filter.max_velocity_rad_s");
  const YAML::Node mech = require(f, "mechanical_limits", "filter.mechanical_limits");
  if (!mech.IsMap()) throw std::runtime_error("config: filter.mechanical_limits must be a mapping");
  // Fail closed (Python build_filter): an unlisted joint would be commanded with
  // no soft limit, velocity / acceleration clamp or violation check (re-review #8).
  std::string missing;
  for (const auto& j : required_limit_joints())
    if (!present(child(mech, j.c_str()))) missing += (missing.empty() ? "" : ", ") + j;
  if (!missing.empty())
    throw std::runtime_error("config: filter.mechanical_limits has no entry for " + missing +
                             "; refusing to command a joint without position / velocity limits");
  for (const auto& [joint, lohi] : mechanical_limits(cfg)) {  // finite, lo < hi (F2)
    // Intersected with the mechanical range: x factor alone moves a bound of a
    // range that excludes 0 outward (elbow [0.05, ...] x 0.9 -> 0.045). The
    // factor only shrinks bounds AWAY from 0: a bound at 0 or on the far side
    // of it (lo >= 0 / hi <= 0) keeps NO margin (soft = mechanical; elbow
    // [0, 2.79] -> soft_min 0). Every shipped range has lo <= 0 <= hi.
    const double soft_lo = std::max(lohi.first * factor, lohi.first);
    const double soft_hi = std::min(lohi.second * factor, lohi.second);
    if (!(soft_lo < soft_hi)) {
      std::ostringstream o;
      o.precision(17);
      o << "config: filter.mechanical_limits." << joint << " x joint_limits_factor " << factor
        << " leaves an empty soft range [" << soft_lo << ", " << soft_hi << "]";
      throw std::runtime_error(o.str());
    }
    c.limiter.limits[joint] = JointLimits{soft_lo, soft_hi, max_v};
  }
  c.limiter.velocity_violation_factor =
      get_double_or(f, "velocity_violation_factor", 5.0, "filter.velocity_violation_factor");
  c.limiter.max_dt_s = get_double_or(f, "max_dt_s", 0.15, "filter.max_dt_s");
  if (const YAML::Node acc = child(f, "max_acceleration_rad_s2"); present(acc) && !acc.IsNull()) {
    const double a = as_double(acc, "filter.max_acceleration_rad_s2");
    if (!(std::isfinite(a) && a > 0.0))
      throw std::runtime_error("config: filter.max_acceleration_rad_s2 must be finite and > 0 (or null)");
    c.limiter.max_acceleration = a;
  }

  c.keypoint_smoother = one_euro_params(child(f, "keypoint_smoother"), OneEuroParams{0.5, 0.005, 1.0},
                                        /*required=*/false, "filter.keypoint_smoother");

  const YAML::Node r = require(cfg, "retarget", "retarget");
  c.output_gain = get_joint_map(child(r, "output_gain"), "retarget.output_gain");
  const YAML::Node dpe = child(r, "decouple_pitch_elbow");
  c.decouple_pitch_elbow = present(dpe) ? dpe.as<bool>() : false;
  const YAML::Node robot = require(r, "robot", "retarget.robot");
  c.robot.upper_arm_length = get_double(robot, "upper_arm_length", "retarget.robot.upper_arm_length");
  c.robot.lower_arm_length = get_double(robot, "lower_arm_length", "retarget.robot.lower_arm_length");
  const YAML::Node so = require(robot, "shoulder_offset", "retarget.robot.shoulder_offset");
  if (!so.IsSequence() || so.size() != 3)
    throw std::runtime_error("config: retarget.robot.shoulder_offset must have 3 elements");
  for (std::size_t i = 0; i < 3; ++i)
    c.robot.shoulder_offset[i] = as_double(so[i], "retarget.robot.shoulder_offset");
  if (const YAML::Node kin = child(robot, "kinematics"); present(kin))
    c.robot.kinematics = kin.as<std::string>();
  check_kinematics(c.robot.kinematics);  // unknown table -> error at startup (Python: ValueError)
  c.fallback_arm_length = get_double(r, "fixed_arm_length", "retarget.fixed_arm_length");
  const YAML::Node cf = child(r, "calibration_frames");
  c.calibration_frames = present(cf) ? cf.as<int>() : 30;
  c.rest_offsets = get_joint_map(child(r, "rest_offsets"), "retarget.rest_offsets");
  return c;
}

// ------------------------------------------------------------------ pipeline
ControlPipeline::ControlPipeline(const YAML::Node& cfg, SafetyLayer& safety,
                                 std::optional<double> cycle_dt, ArmIkSolver* ik_solver)
    : cfg_(ControlPipelineConfig::from_yaml(cfg, cycle_dt)),
      owned_calls_(std::make_unique<SafetyLayerCalls>(safety)),
      safety_(owned_calls_.get()),
      smoother_(cfg_.keypoint_smoother),
      filter_(cfg_.one_euro, cfg_.limiter),
      collector_(cfg_.calibration_frames),
      ik_(ik_solver) {
  // Self-collision avoidance on the model the command is computed for; the
  // SafetyLayer backstop must check the same robot (TeleopStep.__init__).
  const std::string robot = command_model_name(cfg, ik_solver != nullptr ? "numik" : "analytic");
  if (const auto gate_robot = safety_->self_collision_robot(); gate_robot && *gate_robot != robot)
    throw std::invalid_argument("the SafetyLayer self-collision backstop checks robot '" + *gate_robot +
                                "' but the commands are computed for '" + robot + "'");
  if (auto avoid = build_avoidance(cfg, robot)) {
    cfg_.avoid_model = std::move(avoid->first);
    cfg_.avoid_cfg = avoid->second;
  }
  check_backstop_avoidance();
  init_retarget_limits();
}

ControlPipeline::ControlPipeline(ControlPipelineConfig config, SafetyCalls& safety,
                                 ArmIkSolver* ik_solver)
    : cfg_(std::move(config)),
      safety_(&safety),
      smoother_(cfg_.keypoint_smoother),
      filter_(cfg_.one_euro, cfg_.limiter),
      collector_(cfg_.calibration_frames),
      ik_(ik_solver) {
  if (!(std::isfinite(cfg_.source_timeout_s) && cfg_.source_timeout_s > 0.0) ||
      !(std::isfinite(cfg_.source_estop_s) && cfg_.source_estop_s >= cfg_.source_timeout_s))
    throw std::invalid_argument("ControlPipeline: invalid source_timeout_s / source_estop_s");
  check_backstop_avoidance();
  init_retarget_limits();
}

void ControlPipeline::check_backstop_avoidance() const {
  // Python TeleopStep.__init__ (the avoidance check after build_avoidance).
  const auto gate_robot = safety_->self_collision_robot();
  if (!gate_robot) return;
  if (!cfg_.avoid_model && !cfg_.avoid_fn)
    throw std::invalid_argument("the SafetyLayer self-collision backstop checks robot '" + *gate_robot +
                                "' but no self-collision avoidance is set (self_collision.avoidance.enabled "
                                "/ avoid_model / avoid_fn)");
  if (cfg_.avoid_model && cfg_.avoid_model->robot != *gate_robot)
    throw std::invalid_argument("the SafetyLayer self-collision backstop checks robot '" + *gate_robot +
                                "' but the avoidance model is robot '" + cfg_.avoid_model->robot + "'");
}

void ControlPipeline::init_retarget_limits() {
  for (const auto& [j, lim] : cfg_.limiter.limits) {
    double g = 1.0;
    if (auto it = cfg_.output_gain.find(j); it != cfg_.output_gain.end()) g = it->second;
    if (g == 0.0) continue;
    const double lo = lim.soft_min / g, hi = lim.soft_max / g;
    retarget_limits_[j] = {std::min(lo, hi), std::max(lo, hi)};
  }
  // Joint limits the avoidance keeps: Mode A the filter's soft limits, Mode N
  // the IK limits (TeleopStep._avoid_limits).
  for (const auto& [j, lim] : cfg_.limiter.limits) avoid_limits_[j] = {lim.soft_min, lim.soft_max};
  if (ik_ != nullptr)
    for (const auto& [j, lohi] : ik_->joint_limits()) avoid_limits_[j] = lohi;
}

JointMap ControlPipeline::avoid_self_collision(const JointMap& targets, double now) {
  if (!cfg_.avoid_model && !cfg_.avoid_fn) return targets;
  auto [out, stalled] = cfg_.avoid_fn
                            ? cfg_.avoid_fn(targets, ik_seed_)
                            : avoid_arms(*cfg_.avoid_model, targets, ik_seed_, cfg_.avoid_cfg, avoid_limits_);
  avoid_stalled_ = stalled;
  auto& since = avoid_stalled_since_;
  for (auto it = since.begin(); it != since.end();)
    it = stalled.count(it->first) ? std::next(it) : since.erase(it);  // a frame without a stall ends it
  for (const auto& [arm, kind] : stalled)
    if (kind == kStallClear && !since.count(arm)) since[arm] = now;
  std::string due;
  double t0 = std::numeric_limits<double>::infinity();
  for (const auto& [arm, t] : since)
    if (now - t >= cfg_.source_estop_s) {
      due += (due.empty() ? "" : ", ") + arm;
      t0 = std::min(t0, t);
    }
  if (!due.empty()) {
    char held[32];
    std::snprintf(held, sizeof held, "%.2f", now - t0);
    const std::string reason = "self-collision avoidance kept " + due + " at its last command for " +
                               held + " s (target clear, no clear path to it)";
    log_message(LogLevel::Warn, reason + ": operator HOLD");
    safety_->latch_hold(reason);
    since.clear();
    resync_ = true;
  }
  return out;
}

void ControlPipeline::remember_raw(const JointMap& raw) {
  for (const auto& [j, v] : raw) last_raw_[j] = v;
  for (const char* p : {"r", "l"}) {
    int& missing = p[0] == 'r' ? arm_missing_r_ : arm_missing_l_;
    if (raw.count(std::string(p) + "_shoulder_pitch")) {
      missing = 0;
      continue;
    }
    if (++missing > kArmOmitFrames) {
      const std::string prefix = std::string(p) + "_";
      for (auto it = last_raw_.begin(); it != last_raw_.end();)
        it = it->first.rfind(prefix, 0) == 0 ? last_raw_.erase(it) : std::next(it);
    }
  }
}

std::pair<bool, bool> ControlPipeline::resync_after_interruption(double now) {
  const SafetyLayer::DebugState st = safety_->debug_state();
  // One deadman sample per frame: the same reading decides "paused" here
  // (hold_pending too) and goes to this frame's update(), so a press landing
  // between the two cannot command toward a target that was not reseeded
  // (re-review #6 item 2; Python _resync_after_interruption).
  const bool held = safety_->deadman_held();
  // Not commanding (E-stopped, deadman released, operator HOLD still blocking)
  // -> resync on the first commanding frame (Python _resync_after_interruption).
  // The HOLD-clearing press already counts (hold_pending() false): update()
  // clears the latch later in this frame (re-review #5 item 2).
  const bool paused = st.estopped || !held || safety_->hold_pending(held);
  if (paused || st.ramping) {
    resync_ = true;
    avoid_stalled_.clear();  // not commanding: no stall episode
    avoid_stalled_since_.clear();
  }
  // A source loss must not resume the pre-interruption target (F1). Not on
  // ramping alone: the D8 ramp of a loss runs through the commanding timeout
  // path and must not be stalled by an unusable frame in between.
  if (paused) loss_commanding_ = false;
  if (!resync_ || paused) return {held, false};
  // Nothing sent yet (e.g. the first deadman press after calibrating with it
  // released, while the filter tracked the operator): from the pose feedback
  // (hardware) instead; canonical only when there is neither — on hardware
  // (require_reference) never: keep the resync armed and withhold this frame
  // (the filter tracked the operator; the slew stage would move from the robot
  // pose toward it once a feedback read succeeds). The deadman sample stays the
  // real one: update() must never see a made-up release. Python
  // _resync_after_interruption.
  JointMap sent = safety_->sent_pose();
  if (sent.empty()) {
    sent = safety_->initial_reference_pose();
    if (!sent.empty())
      seeded_ = true;  // the start seed is this reseed
    else if (safety_->require_reference())
      return {held, true};
  }
  if (!sent.empty()) {
    filter_.reseed(sent, now - cfg_.cycle_dt);  // one normal cycle step from the sent pose
    for (const auto& [j, v] : sent) ik_seed_[j] = v;
  }
  // Continuity from the SENT pose (/ output_gain): resume on the robot's own
  // shoulder branch, canonical only when nothing was sent (re-review #4 F1).
  last_raw_.clear();
  for (const auto& [j, v] : sent) {
    double g = 1.0;
    if (auto it = cfg_.output_gain.find(j); it != cfg_.output_gain.end()) g = it->second;
    if (g != 0.0) last_raw_[j] = v / g;
  }
  resync_ = false;
  return {held, false};
}

void ControlPipeline::end_loss_commanding_if_paused() {
  // NoBody / AlignErr return before resync_after_interruption: the same
  // "paused" check on this frame's own sample (F1). With no interruption the
  // flag stays, so the D8 grace -> ramp of a sustained unusable stream keeps
  // running from the first timeout. Python _end_loss_commanding_if_paused.
  const bool held = safety_->deadman_held();
  if (safety_->debug_state().estopped || !held || safety_->hold_pending(held))
    loss_commanding_ = false;
}

void ControlPipeline::on_operator_reacquired() {
  // HOLD until a deadman release -> press, resync, and calibrate again: arm
  // length / rest offsets belong to the previous person (re-review #4 F11).
  safety_->latch_hold("operator re-acquired");
  resync_ = true;
  loss_commanding_ = false;  // the previous operator's target (F1)
  if (calibration_)
    log_message(LogLevel::Warn, "operator re-acquired: recalibrating (" +
                                    std::to_string(cfg_.calibration_frames) + " frames)");
  calibration_.reset();
  collector_ = CalibrationCollector(cfg_.calibration_frames);
}

void ControlPipeline::on_new_session(bool require_recalibration) {
  smoother_.reset();
  filter_.reset();
  last_raw_.clear();  // the old session's decomposition must not shape the new one
  resync_ = true;     // resume from the sent pose (hw-safety re-review #3)
  loss_commanding_ = false;  // the old session's target is never re-commanded (F1)
  if (require_recalibration) {
    calibration_.reset();
    collector_ = CalibrationCollector(cfg_.calibration_frames);
    log_message(LogLevel::Warn, "new source session: smoother/filter reset, recalibrating");
  } else if (calibration_) {
    log_message(LogLevel::Warn, "new source session: smoother/filter reset, calibration carried "
                                "over from the previous session");
  } else {
    collector_ = CalibrationCollector(cfg_.calibration_frames);
    log_message(LogLevel::Warn, "new source session: smoother/filter reset, calibration restarts");
  }
}

std::optional<double> ControlPipeline::next_source_deadline(double now) const {
  for (const double limit : {cfg_.source_timeout_s, cfg_.source_estop_s}) {
    // The first time at which on_source_timeout's `now - last_usable_t_ >= limit`
    // holds. In floating point that can be 1-2 ulp after last_usable_t_ + limit;
    // waking at the plain sum would then miss the threshold and the next wake-up
    // would only come one cycle later (found by FaultSafety.*: E-stop 33 ms late).
    double deadline = last_usable_t_ + limit;
    while (deadline - last_usable_t_ < limit)
      deadline = std::nextafter(deadline, std::numeric_limits<double>::infinity());
    if (deadline > now) return deadline;
  }
  return std::nullopt;
}

void ControlPipeline::remember_filtered(const JointCommand& cmd) {
  JointCommand held = cmd;
  if (last_filtered_) {
    held.positions = last_filtered_->positions;
    for (const auto& [j, v] : cmd.positions) held.positions[j] = v;
  }
  last_filtered_ = std::move(held);
}

std::optional<StepResult> ControlPipeline::on_source_timeout(double now) {
  const double lost_for = now - last_usable_t_;
  if (lost_for < cfg_.source_timeout_s) return std::nullopt;
  StepResult res;
  res.stage = StepResult::Stage::SourceLost;
  if (!last_filtered_) {  // nothing commanded yet: never ramps or E-stops
    safety_->note_alive();
    return res;
  }
  JointCommand c;
  c.timestamp = now;
  c.positions = last_filtered_->positions;
  c.source_frame_ts = last_filtered_->source_frame_ts;
  // Resync (restart from the sent pose) only when the loss changed what was
  // sent: HOLD, the D8 ramp, or update() not tracking the last filtered
  // command. A single dropped frame right after a cmd frame re-sends it and the
  // filter continues without a restart from rest (so does a sustained unusable
  // stream); an interruption seen on any frame in between, a new session or an
  // operator re-acquisition cleared loss_commanding_ (F1). Timing: detection,
  // HOLD latch and E-stop count from the last usable frame on both branches;
  // the D8 grace starts at the first conf-0 update that is not withheld with
  // the deadman held (SafetyLayer maybe_ramp): commanding, the first timeout;
  // not commanding (deadman held, no HOLD pending), only the HOLD-path update
  // once the HOLD latches at hold_after_loss_s, so the ramp starts
  // (hold_after_loss_s - source_timeout_s) later. Released: no ramp until the
  // E-stop (Python TeleopStep.on_source_timeout).
  if (lost_for >= cfg_.hold_after_loss_s) {
    safety_->latch_hold("source lost");  // HOLD until a deadman release -> press
    resync_ = true;
  }
  // The update may track last_filtered_ only while it continues what was being
  // commanded (the last cmd frame tracked from a reseeded filter and sent, no
  // release / E-stop since). Otherwise the filter state was never reseeded from
  // the robot: the real deadman sample with withhold (liveness, E-stop key, HOLD
  // bookkeeping; nothing commanded), or the plain update while the HOLD stays
  // latched through it (its HOLD path commands only the sent pose or the D8
  // ramp from it); the resync stays armed (Python TeleopStep.on_source_timeout).
  const bool held = safety_->deadman_held();  // this call's sample (as a frame's)
  bool tracked = false;
  if (loss_commanding_) {
    tracked = safety_->update_tracked(c, 0.0, held);  // grace, then ramp
    // A release (or E-stop) ends what was being commanded: a later press must
    // not resume toward last_filtered_.
    if (!(held && safety_->deadman_held()) || safety_->debug_state().estopped)
      loss_commanding_ = false;
  } else {
    if (safety_->hold_pending(held))
      safety_->update_tracked(c, 0.0, held);  // HOLD path: never tracks c
    else
      safety_->update_withheld(c, 0.0, held);
    resync_ = true;
  }
  if (!tracked || safety_->debug_state().ramping) resync_ = true;
  if (lost_for >= cfg_.source_estop_s) safety_->trigger_estop("source lost");
  return res;
}

StepResult ControlPipeline::on_frame(const std::optional<SkeletonFrame>& frame_in, double now,
                                     const std::optional<Eigen::Vector3d>& gravity_up) {
  StepResult res;
  if (last_filtered_ && now - last_usable_t_ >= cfg_.hold_after_loss_s) {
    // A gap this long ended without on_source_timeout seeing it: same rule.
    safety_->latch_hold("source lost");
    resync_ = true;
  }
  if (!frame_in) {  // no body detected
    safety_->note_alive();
    end_loss_commanding_if_paused();
    res.stage = StepResult::Stage::NoBody;
    return res;
  }

  if (frame_in->operator_reacquired) on_operator_reacquired();
  // Smooth keypoints BEFORE alignment + IK (singularity noise suppression).
  const SkeletonFrame frame = smoother_.smooth(*frame_in);
  res.mean_confidence = numpy_mean_confidence(frame);

  AlignedFrame aligned;
  try {
    aligned = align_to_torso(frame, gravity_up);
  } catch (const AlignmentError& e) {
    log_message(LogLevel::Warn, std::string("aligner skipped frame: ") + e.what());
    safety_->note_alive();
    end_loss_commanding_if_paused();
    res.stage = StepResult::Stage::AlignErr;
    return res;
  }

  auto [deadman, withhold] = resync_after_interruption(now);
  const bool hw_unseeded =
      !seeded_ && safety_->require_reference() && safety_->sent_pose().empty();
  if (!seeded_ && (!last_filtered_ || hw_unseeded)) {
    // Hardware (require_reference) with pose feedback: start from the robot pose.
    // Retried on aligned frames until the feedback is there (the bus read is
    // rate-limited by initial_reference_pose()); on hardware nothing is
    // commanded before it (also with the deadman held from the start, when no
    // resync runs). Python TeleopStep.on_frame.
    const JointMap pose = safety_->initial_reference_pose();
    if (!pose.empty()) {
      filter_.reseed(pose, now - cfg_.cycle_dt);
      for (const auto& [j, v] : pose) ik_seed_[j] = v;
      seeded_ = true;
    } else if (hw_unseeded) {
      withhold = true;  // update() holds (nothing sent); seed retried next frame
    }
  }
  if (ik_ != nullptr) return numik_frame(frame, aligned, now, std::move(res), deadman, withhold);

  if (!calibration_) {
    collector_.push(aligned);
    if (collector_.ready()) {
      Calibration calibration;
      try {
        calibration = collector_.finalise(cfg_.robot, cfg_.decouple_pitch_elbow);
        // Config rest_offsets (if any) override auto-captured values per joint.
        for (const auto& [j, v] : cfg_.rest_offsets) calibration.rest_offsets[j] = v;
        // WARNING on purpose (hw-safety F-E): wrist offsets are session-dependent.
        std::ostringstream o;
        o.precision(3);
        o << std::fixed << "calibration done: operator_arm_length="
          << calibration.operator_arm_length << " m; rest offsets (deg)";
        o.precision(1);
        for (const auto& [j, v] : calibration.rest_offsets) o << " " << j << "=" << v * 57.29577951308232;
        o << "; NOT captured (zero offset):";
        bool any_missing = false;
        for (const char* j : {"r_elbow", "l_elbow", "r_wrist_pitch", "l_wrist_pitch", "r_wrist_yaw",
                              "l_wrist_yaw"})
          if (!calibration.rest_offsets.count(j)) {
            o << " " << j;
            any_missing = true;
          }
        if (!any_missing) o << " none";
        log_message(LogLevel::Warn, o.str());
      } catch (const SingularConfigurationError&) {
        calibration = Calibration{};
        calibration.operator_arm_length = cfg_.fallback_arm_length;
      }
      calibration_ = std::move(calibration);
      res.calibration_done = true;
    } else {
      safety_->note_alive();
      last_usable_t_ = now;
      res.stage = StepResult::Stage::Calib;
      return res;
    }
  }

  // Continuity reference: previous raw retarget outputs (TeleopStep._retarget_prev).
  const JointMap* prev = last_raw_.empty() ? nullptr : &last_raw_;
  // Rejected (confidence 0) but FINITE arm / hand keypoints with stale
  // coordinates are dropped before retargeting (_without_rejected_arm_points).
  AlignedFrame for_retarget = aligned;
  for (const char* side : {"left", "right"}) {
    for (const char* n : {"_shoulder", "_elbow", "_wrist", "_hand_middle_mcp", "_hand_index_mcp",
                          "_hand_pinky_mcp"}) {
      const std::string name = std::string(side) + n;
      const auto c = frame.confidence.find(name);
      const auto k = for_retarget.keypoints.find(name);
      if (c != frame.confidence.end() && c->second <= 0.0 && k != for_retarget.keypoints.end() &&
          k->second.allFinite())
        for_retarget.keypoints.erase(k);
    }
  }

  JointMap targets;
  try {
    const JointMap prev_copy = prev ? *prev : JointMap{};
    targets = retarget_full_upper_body(for_retarget, cfg_.robot, *calibration_,
                                       cfg_.decouple_pitch_elbow, prev ? &prev_copy : nullptr,
                                       &retarget_limits_);
  } catch (const SingularConfigurationError& e) {
    log_message(LogLevel::Warn, std::string("retarget skipped frame: ") + e.what());
    safety_->note_alive();
    last_usable_t_ = now;
    res.stage = StepResult::Stage::RetargetErr;
    return res;
  }

  remember_raw(targets);
  // Per-joint motion scaling (1.0 = pass through).
  if (!cfg_.output_gain.empty()) {
    for (auto& [j, v] : targets) {
      const auto it = cfg_.output_gain.find(j);
      v = v * (it != cfg_.output_gain.end() ? it->second : 1.0);
    }
  }

  if (!all_finite(targets)) {
    // Non-finite targets (e.g. a NaN wrist): forwarding the filter's held
    // command with this frame's confidence would refresh liveness and reset
    // the tracking-loss state forever. Unusable frame instead (D8 applies).
    log_message(LogLevel::Warn, "non-finite joint target; frame not used (nan_hold)");
    safety_->note_alive();
    res.stage = StepResult::Stage::NanHold;
    return res;
  }

  targets = avoid_self_collision(targets, now);
  JointCommand cmd = filter_(targets, now, frame.timestamp);
  // Not tracked although the resync sample said held (e.g. update()'s own
  // deadman read saw a release): reseed on the next commanding frame
  // (re-review #7 F3; Python TeleopStep). A withheld frame is never tracked.
  const bool tracked = withhold ? safety_->update_withheld(cmd, res.mean_confidence, deadman)
                                : safety_->update_tracked(cmd, res.mean_confidence, deadman);
  if (!tracked) resync_ = true;
  // A source loss after this frame may continue it only if it was tracked from
  // a reseeded filter and sent (on hardware: something was sent). last_filtered_
  // is recorded either way (it arms the source-loss HOLD / E-stop).
  loss_commanding_ = !(resync_ || withhold) &&
                     (!safety_->require_reference() || !safety_->sent_pose().empty());
  remember_filtered(cmd);
  last_usable_t_ = now;
  for (const auto& [j, v] : cmd.positions) ik_seed_[j] = v;  // the avoidance tracks from it
  res.stage = StepResult::Stage::Cmd;
  res.raw = std::move(targets);
  res.filtered = std::move(cmd);
  return res;
}

std::optional<std::string> publisher_model_name(const YAML::Node& cfg_in,
                                                const std::string& publisher_kind) {
  if (publisher_kind == "mock") return std::nullopt;
  const YAML::Node& cfg = cfg_in;
  if (publisher_kind == "mujoco")
    return path_stem(scalar_or(cfg["publisher"], "mujoco", "model_path", "./models/ubp.xml"));
  if (publisher_kind == "pybullet")
    return path_stem(scalar_or(cfg["publisher"], "pybullet", "urdf_path", "./models/ubp.urdf"));
  return std::string(kHardwareRobotModel);  // hardware kinds: pinned
}

void check_publisher_model(const YAML::Node& cfg_in, const std::string& publisher_kind,
                           const std::string& mode) {
  const auto target = publisher_model_name(cfg_in, publisher_kind);
  if (!target) return;
  const std::string model = command_model_name(cfg_in, mode);
  const std::string what = mode == "numik" ? "Mode N IK model (robot.model_path)"
                                           : "Mode A kinematics (retarget.robot.kinematics)";
  if (model != *target)
    throw std::runtime_error("config: " + what + " '" + model + "' does not match the '" +
                             publisher_kind + "' publisher's robot '" + *target +
                             "'; refusing to send its joint values (Mode N: set robot.model_path, "
                             "the arms' body/joint names and robot.operator_to_robot_R for that "
                             "robot; Mode A: retarget.robot.kinematics)");
}

void check_numik_publisher(const YAML::Node& cfg, const std::string& publisher_kind) {
  check_publisher_model(cfg, publisher_kind, "numik");
}

// Mode N (mirror of TeleopStep._numik_frame).
StepResult ControlPipeline::numik_frame(const SkeletonFrame& frame, const AlignedFrame& aligned,
                                        double now, StepResult res, bool deadman,
                                        bool withhold) {
  struct ArmPoints {
    const char* side;
    Eigen::Vector3d sh, el, wr;
  };
  std::vector<ArmPoints> arms;
  bool finite = true;
  for (const char* side : {"right", "left"}) {  // app/sim_teleop.py::_SIDES order
    if (!ik_->has_arm(side)) continue;
    const std::string s(side);
    const auto sh = aligned.keypoints.find(s + "_shoulder");
    const auto el = aligned.keypoints.find(s + "_elbow");
    const auto wr = aligned.keypoints.find(s + "_wrist");
    const auto end = aligned.keypoints.end();
    if (sh == end || el == end || wr == end) continue;
    if (!sh->second.allFinite() || !el->second.allFinite() || !wr->second.allFinite()) {
      finite = false;  // checked BEFORE the solver: MuJoCo never sees NaN
      continue;
    }
    // app/sim_teleop.py::_valid: an all-zero keypoint is "missing"; so is a
    // rejected one (confidence 0), whatever coordinates it carries.
    if (sh->second.norm() < 1e-6 || el->second.norm() < 1e-6 || wr->second.norm() < 1e-6)
      continue;
    bool rejected = false;
    for (const char* n : {"_shoulder", "_elbow", "_wrist"}) {
      const auto c = frame.confidence.find(s + n);
      rejected = rejected || (c != frame.confidence.end() && c->second <= 0.0);
    }
    if (rejected) continue;
    arms.push_back({side, sh->second, el->second, wr->second});
  }

  JointMap targets;
  if (finite) {
    ik_->set_seed(ik_seed_);  // warm start = last filtered command (explicit coupling)
    for (const auto& a : arms) {
      const auto sol = ik_->solve_arm(a.side, a.sh, a.el, a.wr);
      if (!sol) continue;  // degenerate direction: this arm is skipped
      for (const auto& [n, v] : *sol) targets[canonical_joint(n)] = v;
    }
    finite = all_finite(targets);
  }

  if (!finite) {
    // Same rule as Mode A: unusable frame, note_alive only (D8 applies).
    log_message(LogLevel::Warn, "non-finite IK input/target; frame not used (nan_hold)");
    safety_->note_alive();
    res.stage = StepResult::Stage::NanHold;
    return res;
  }
  if (targets.empty()) {
    // Unusable (unlike Mode A's one-off retarget_err): an occluded pair of arms
    // must not hold the pose forever — D8 ramps and E-stops.
    log_message(LogLevel::Warn, "numik skipped frame: no arm solvable (no_arms)");
    safety_->note_alive();
    res.stage = StepResult::Stage::NoArms;
    return res;
  }

  targets = avoid_self_collision(targets, now);
  JointCommand cmd = filter_(targets, now, frame.timestamp);
  // Not tracked although the resync sample said held (e.g. update()'s own
  // deadman read saw a release): reseed on the next commanding frame
  // (re-review #7 F3; Python TeleopStep). A withheld frame is never tracked.
  const bool tracked = withhold ? safety_->update_withheld(cmd, res.mean_confidence, deadman)
                                : safety_->update_tracked(cmd, res.mean_confidence, deadman);
  if (!tracked) resync_ = true;
  // A source loss after this frame may continue it only if it was tracked from
  // a reseeded filter and sent (on hardware: something was sent). last_filtered_
  // is recorded either way (it arms the source-loss HOLD / E-stop).
  loss_commanding_ = !(resync_ || withhold) &&
                     (!safety_->require_reference() || !safety_->sent_pose().empty());
  remember_filtered(cmd);
  last_usable_t_ = now;
  for (const auto& [j, v] : cmd.positions) ik_seed_[j] = v;  // next frame warm-starts here
  res.stage = StepResult::Stage::Cmd;
  res.raw = std::move(targets);
  res.filtered = std::move(cmd);
  return res;
}

}  // namespace itu
