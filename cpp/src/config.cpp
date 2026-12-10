#include "itu/config.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace itu {

namespace {
// Python: `yaml.safe_load(f) or {}` — an empty file (or explicit `~`) is a map.
YAML::Node empty_as_map(YAML::Node n) {
  if (!n.IsDefined() || n.IsNull()) return YAML::Node(YAML::NodeType::Map);
  return n;
}
}  // namespace

YAML::Node deep_merge(const YAML::Node& base_in, const YAML::Node& override_in) {
  // Treat Null/undefined as an empty map so an empty include cannot wipe `base`
  // (Python's loader turns empty files into {} before merging).
  const YAML::Node base = empty_as_map(base_in);
  const YAML::Node override = empty_as_map(override_in);
  // Scalars and sequences replace; only two maps merge recursively.
  if (!base.IsMap() || !override.IsMap()) return YAML::Clone(override);

  YAML::Node out(YAML::NodeType::Map);
  std::set<std::string> base_keys;
  for (const auto& kv : base) {
    auto key = kv.first.as<std::string>();
    base_keys.insert(key);
    out[key] = YAML::Clone(kv.second);
  }
  for (const auto& kv : override) {
    auto key = kv.first.as<std::string>();
    const YAML::Node oval = kv.second;
    if (base_keys.count(key) && base[key].IsMap() && oval.IsMap()) {
      out[key] = deep_merge(base[key], oval);
    } else {
      out[key] = YAML::Clone(oval);
    }
  }
  return out;
}

namespace {
YAML::Node load_merged(const fs::path& path) {
  YAML::Node raw = empty_as_map(YAML::LoadFile(path.string()));
  // Python returns a non-dict root as-is, and an includer then fails merging it
  // (AttributeError on .items()). Fail loudly here for both cases instead of
  // letting a scalar/sequence silently replace the merged config.
  if (!raw.IsMap())
    throw std::runtime_error("config root must be a mapping: " + path.string());

  // Python: `includes = raw.pop("include", None) or []`, then iterates it. A
  // null/empty value means no includes; a sequence is a list of paths. Python
  // would iterate a scalar string character-by-character (a latent bug); we
  // treat a scalar as a one-item list instead. Maps are rejected loudly.
  std::vector<std::string> includes;
  if (const YAML::Node inc = raw["include"]; inc.IsDefined() && !inc.IsNull()) {
    if (inc.IsSequence()) {
      for (const auto& item : inc) {
        if (!item.IsScalar())
          throw std::runtime_error("config 'include' entries must be paths: " + path.string());
        includes.push_back(item.as<std::string>());
      }
    } else if (inc.IsScalar()) {
      if (!inc.Scalar().empty()) includes.push_back(inc.as<std::string>());
    } else {
      throw std::runtime_error("config 'include' must be a path or a list of paths: " +
                               path.string());
    }
  }

  // `raw` minus its own `include:` key (Python pops it before merging).
  YAML::Node raw_no_inc(YAML::NodeType::Map);
  for (const auto& kv : raw) {
    auto key = kv.first.as<std::string>();
    if (key == "include") continue;
    raw_no_inc[key] = YAML::Clone(kv.second);
  }

  YAML::Node merged(YAML::NodeType::Map);
  for (const auto& inc : includes) {
    merged = deep_merge(merged, load_merged(path.parent_path() / inc));
  }
  return deep_merge(merged, raw_no_inc);
}

std::string canonical_joint(const std::string& j) {
  const std::string suffix = "_joint";
  if (j.size() > suffix.size() && j.compare(j.size() - suffix.size(), suffix.size(), suffix) == 0)
    return j.substr(0, j.size() - suffix.size());
  return j;
}
}  // namespace

void apply_joint_limit_policy(YAML::Node& cfg) {
  if (!cfg.IsMap()) return;
  const YAML::Node& ccfg = cfg;  // const operator[]: never inserts a missing key
  const YAML::Node robot = ccfg["robot"];
  const YAML::Node filt = ccfg["filter"];
  if (!robot.IsDefined() || !robot.IsMap() || !filt.IsDefined() || !filt.IsMap()) return;
  const YAML::Node mech = filt["mechanical_limits"];
  if (!mech.IsDefined() || !mech.IsMap() || mech.size() == 0) return;
  const YAML::Node fac = filt["joint_limits_factor"];
  const double factor = (fac.IsDefined() && !fac.IsNull()) ? fac.as<double>() : 1.0;
  // Same rule as from_yaml / Python (re-review #9 F1): a NaN factor wrote NaN
  // IK limits, a factor > 1 IK limits past the mechanical range.
  if (!(std::isfinite(factor) && factor > 0.0 && factor <= 1.0)) {
    std::ostringstream o;
    o.precision(17);
    o << "config: filter.joint_limits_factor must be finite and in (0, 1], got " << factor;
    throw std::runtime_error(o.str());
  }

  // Insertion-ordered like the Python dict: IK keys first, then filter keys.
  std::vector<std::string> order;
  std::map<std::string, std::pair<double, double>> lim;
  const YAML::Node ik = robot["joint_limits"];
  std::map<std::string, std::pair<double, double>> ik_lim;
  if (ik.IsDefined() && ik.IsMap()) {
    for (const auto& kv : ik) {
      const std::string name = canonical_joint(kv.first.as<std::string>());
      if (!kv.second.IsSequence() || kv.second.size() != 2)
        throw std::runtime_error("config: robot.joint_limits." + name + " must be [lo, hi]");
      const std::pair<double, double> v{kv.second[0].as<double>(), kv.second[1].as<double>()};
      if (v.first > v.second)
        throw std::runtime_error("config: robot.joint_limits." + name + ": lo > hi");
      // Non-finite bounds are no limit at all (re-review #8 F2; Python _pair).
      if (!(std::isfinite(v.first) && std::isfinite(v.second)))
        throw std::runtime_error("config: robot.joint_limits." + name + " must be finite");
      if (!lim.count(name)) order.push_back(name);
      lim[name] = v;
      ik_lim[name] = v;
    }
  }
  for (const auto& kv : mech) {
    const std::string name = kv.first.as<std::string>();
    if (!kv.second.IsSequence() || kv.second.size() != 2)
      throw std::runtime_error("config: filter.mechanical_limits." + name + " must be [lo, hi]");
    const double lo = kv.second[0].as<double>(), hi = kv.second[1].as<double>();
    if (lo > hi) throw std::runtime_error("config: filter.mechanical_limits." + name + ": lo > hi");
    if (!(std::isfinite(lo) && std::isfinite(hi)))
      throw std::runtime_error("config: filter.mechanical_limits." + name + " must be finite");
    // Soft limit = mechanical x factor intersected with the mechanical range
    // (same as from_yaml): never wider than the configured mechanical range.
    std::pair<double, double> soft{std::max(lo * factor, lo), std::min(hi * factor, hi)};
    if (!(soft.first < soft.second)) {
      std::ostringstream o;
      o.precision(17);
      o << "config: filter.mechanical_limits." << name << " x joint_limits_factor " << factor
        << " leaves an empty soft range [" << soft.first << ", " << soft.second << "]";
      throw std::runtime_error(o.str());
    }
    if (const auto it = ik_lim.find(name); it != ik_lim.end())
      soft = {std::max(it->second.first, soft.first), std::min(it->second.second, soft.second)};
    if (soft.first > soft.second)
      throw std::runtime_error("config: joint limits for '" + name +
                               "': IK and filter ranges do not overlap");
    if (!lim.count(name)) order.push_back(name);
    lim[name] = soft;
  }
  YAML::Node out(YAML::NodeType::Map);
  for (const auto& name : order) {
    YAML::Node pair(YAML::NodeType::Sequence);
    pair.push_back(lim[name].first);
    pair.push_back(lim[name].second);
    out[name] = pair;
  }
  cfg["robot"]["joint_limits"] = out;
}

namespace {
// The gripper (Python core/gripper.py, EXTENSION_SPEC R4-5) is not ported: an
// enabled gripper refuses to start instead of being silently ignored.
void refuse_enabled_gripper(const YAML::Node& cfg) {
  if (!cfg.IsMap()) return;
  const YAML::Node g = cfg["gripper"];
  if (!g.IsDefined() || g.IsNull()) return;
  // Same section checks as Python core/gripper.py gripper_config.
  if (!g.IsMap()) throw std::runtime_error("config: gripper must be a mapping");
  const YAML::Node en = g["enabled"];
  if (!en.IsDefined()) return;  // Python: g.get("enabled", False)
  bool enabled = false;
  // A quoted scalar ("true") is a string in Python, not a bool: refuse it too;
  // so are y / n, which yaml-cpp reads as bool but PyYAML does not.
  if (!en.IsScalar() || en.Tag() == "!" || en.Scalar().size() < 2 ||
      !YAML::convert<bool>::decode(en, enabled))
    throw std::runtime_error("config: gripper.enabled must be true or false");
  if (enabled)
    throw std::runtime_error(
        "config: gripper.enabled is true, but the C++ app has no gripper support (the gripper "
        "would never be commanded); run the Python app or set gripper.enabled: false. "
        "See docs/GRIPPER.md");
}
}  // namespace

YAML::Node load_config(const fs::path& path) {
  YAML::Node cfg = load_merged(path);
  refuse_enabled_gripper(cfg);
  apply_joint_limit_policy(cfg);
  return cfg;
}

}  // namespace itu
