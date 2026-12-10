// Config loader with file includes + deep-merge. Mirrors core/config.py.
#pragma once

#include <yaml-cpp/yaml.h>

#include <filesystem>
#include <string>

namespace itu {

// Load a YAML config, resolving and deep-merging any top-level `include:` files
// (paths relative to the including file). Merge rule: nested maps merge
// recursively; scalars and sequences replace. The including file's own keys are
// merged on top last, so it can override included values. An empty file is an
// empty map; a file whose root is a scalar or sequence throws std::runtime_error.
// A merged config with gripper.enabled: true (or a non-bool gripper.enabled)
// throws std::runtime_error: the gripper is not ported (docs/GRIPPER.md).
// The merged config then goes through apply_joint_limit_policy.
YAML::Node load_config(const std::filesystem::path& path);

// One source of truth for joint limits (core/config.py apply_joint_limit_policy):
// with a `robot` section and filter.mechanical_limits, robot.joint_limits :=
// mechanical_limits x filter.joint_limits_factor intersected with
// mechanical_limits (the filter's soft limits),
// intersected with any IK-only tightening already in robot.joint_limits
// (canonical joint names). Disjoint ranges throw std::runtime_error.
void apply_joint_limit_policy(YAML::Node& cfg);

// Deep-merge `override` onto `base` (returns a new node). Exposed for tests.
YAML::Node deep_merge(const YAML::Node& base, const YAML::Node& override);

}  // namespace itu
