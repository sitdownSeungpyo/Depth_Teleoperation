#include "itu/config.hpp"

#include <set>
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

YAML::Node load_config(const fs::path& path) {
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
    merged = deep_merge(merged, load_config(path.parent_path() / inc));
  }
  return deep_merge(merged, raw_no_inc);
}

}  // namespace itu
