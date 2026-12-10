#include "itu/config.hpp"

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

using namespace itu;

TEST(Config, DeepMergeNestedMapsMergeRecursively) {
  YAML::Node base = YAML::Load("a:\n  x: 1\n  y: 2\nb: 5");
  YAML::Node over = YAML::Load("a:\n  y: 9\n  z: 3\nc: 7");
  YAML::Node out = deep_merge(base, over);
  EXPECT_EQ(out["a"]["x"].as<int>(), 1);  // kept from base
  EXPECT_EQ(out["a"]["y"].as<int>(), 9);  // overridden
  EXPECT_EQ(out["a"]["z"].as<int>(), 3);  // added
  EXPECT_EQ(out["b"].as<int>(), 5);
  EXPECT_EQ(out["c"].as<int>(), 7);
}

TEST(Config, DeepMergeScalarReplacesMap) {
  YAML::Node base = YAML::Load("a:\n  x: 1");
  YAML::Node over = YAML::Load("a: 42");
  YAML::Node out = deep_merge(base, over);
  EXPECT_EQ(out["a"].as<int>(), 42);
}

TEST(Config, DeepMergeSequenceReplaces) {
  YAML::Node base = YAML::Load("a: [1, 2, 3]");
  YAML::Node over = YAML::Load("a: [9]");
  YAML::Node out = deep_merge(base, over);
  ASSERT_TRUE(out["a"].IsSequence());
  EXPECT_EQ(out["a"].size(), 1u);
  EXPECT_EQ(out["a"][0].as<int>(), 9);
}

namespace {
namespace fs = std::filesystem;

// Fresh per-test directory under the system temp dir.
fs::path make_tmp_dir(const std::string& name) {
  const fs::path dir = fs::temp_directory_path() / ("itu_config_test_" + name);
  fs::remove_all(dir);
  fs::create_directories(dir);
  return dir;
}

void write_file(const fs::path& p, const std::string& text) {
  std::ofstream f(p, std::ios::binary);
  ASSERT_TRUE(f.good()) << p;
  f << text;
}
}  // namespace

TEST(Config, DeepMergeNullOverrideKeepsBase) {
  YAML::Node base = YAML::Load("a: 1");
  YAML::Node out = deep_merge(base, YAML::Node());  // Null node
  ASSERT_TRUE(out.IsMap());
  EXPECT_EQ(out["a"].as<int>(), 1);
}

TEST(Config, EmptyTopLevelFileIsEmptyMap) {
  const fs::path dir = make_tmp_dir("empty_top");
  write_file(dir / "main.yaml", "");
  YAML::Node cfg = load_config(dir / "main.yaml");
  EXPECT_TRUE(cfg.IsMap());
  EXPECT_EQ(cfg.size(), 0u);
}

TEST(Config, EmptyIncludeDoesNotWipeEarlierIncludes) {
  const fs::path dir = make_tmp_dir("empty_inc");
  write_file(dir / "a.yaml", "a: 1\nnested:\n  x: 2\n");
  write_file(dir / "empty.yaml", "");
  write_file(dir / "main.yaml", "include: [a.yaml, empty.yaml]\nb: 3\n");
  YAML::Node cfg = load_config(dir / "main.yaml");
  ASSERT_TRUE(cfg.IsMap());
  EXPECT_EQ(cfg["a"].as<int>(), 1);
  EXPECT_EQ(cfg["nested"]["x"].as<int>(), 2);
  EXPECT_EQ(cfg["b"].as<int>(), 3);
  EXPECT_FALSE(cfg["include"]);
}

TEST(Config, ScalarIncludeIsOneItemList) {
  const fs::path dir = make_tmp_dir("scalar_inc");
  write_file(dir / "a.yaml", "a: 1\nb: 1\n");
  write_file(dir / "main.yaml", "include: a.yaml\nb: 2\n");
  YAML::Node cfg = load_config(dir / "main.yaml");
  EXPECT_EQ(cfg["a"].as<int>(), 1);
  EXPECT_EQ(cfg["b"].as<int>(), 2);  // including file wins
}

TEST(Config, NullIncludeMeansNoIncludes) {
  const fs::path dir = make_tmp_dir("null_inc");
  write_file(dir / "main.yaml", "include:\nb: 2\n");
  YAML::Node cfg = load_config(dir / "main.yaml");
  EXPECT_EQ(cfg["b"].as<int>(), 2);
  EXPECT_FALSE(cfg["include"]);
}

TEST(Config, NonMapIncludedRootThrows) {
  const fs::path dir = make_tmp_dir("nonmap_inc");
  write_file(dir / "a.yaml", "a: 1\n");
  write_file(dir / "scalar.yaml", "42\n");
  write_file(dir / "seq.yaml", "- 1\n- 2\n");
  write_file(dir / "main_scalar.yaml", "include: [a.yaml, scalar.yaml]\n");
  write_file(dir / "main_seq.yaml", "include: [a.yaml, seq.yaml]\n");
  EXPECT_THROW(load_config(dir / "main_scalar.yaml"), std::runtime_error);
  EXPECT_THROW(load_config(dir / "main_seq.yaml"), std::runtime_error);
}

TEST(Config, NonMapTopLevelRootThrows) {
  const fs::path dir = make_tmp_dir("nonmap_top");
  write_file(dir / "main.yaml", "- 1\n- 2\n");
  EXPECT_THROW(load_config(dir / "main.yaml"), std::runtime_error);
}

TEST(Config, MapIncludeThrows) {
  const fs::path dir = make_tmp_dir("map_inc");
  write_file(dir / "main.yaml", "include:\n  x: a.yaml\n");
  EXPECT_THROW(load_config(dir / "main.yaml"), std::runtime_error);
}

// One source of truth for joint limits (core/config.py apply_joint_limit_policy):
// IK limits = filter soft limits (mechanical x factor) ∩ IK-only tightening.
TEST(Config, JointLimitPolicyMakesIkMatchFilterSoftLimits) {
  const fs::path dir = make_tmp_dir("jl_policy");
  write_file(dir / "main.yaml",
             "robot:\n  joint_limits:\n    r_elbow_joint: [0.0, 2.79]\n    r_shoulder_yaw: [-1.57, 1.57]\n"
             "filter:\n  joint_limits_factor: 0.9\n  mechanical_limits:\n"
             "    r_elbow: [0.0, 2.79]\n    r_shoulder_yaw: [-3.14, 3.14]\n    r_wrist_pitch: [-1.57, 1.57]\n");
  const YAML::Node cfg = load_config(dir / "main.yaml");
  const YAML::Node jl = cfg["robot"]["joint_limits"];
  EXPECT_EQ(jl["r_elbow"][1].as<double>(), 2.79 * 0.9);  // exact double round trip
  EXPECT_EQ(jl["r_elbow"][0].as<double>(), 0.0);
  EXPECT_EQ(jl["r_shoulder_yaw"][0].as<double>(), -1.57);  // IK-only tightening kept
  EXPECT_EQ(jl["r_wrist_pitch"][1].as<double>(), 1.57 * 0.9);
  EXPECT_FALSE(jl["r_elbow_joint"].IsDefined());  // canonical names

  write_file(dir / "bad.yaml",
             "robot:\n  joint_limits:\n    r_elbow: [2.6, 2.7]\n"
             "filter:\n  joint_limits_factor: 0.9\n  mechanical_limits:\n    r_elbow: [0.0, 2.79]\n");
  EXPECT_THROW(load_config(dir / "bad.yaml"), std::runtime_error);

  write_file(dir / "norobot.yaml", "filter:\n  mechanical_limits:\n    r_elbow: [0.0, 2.79]\n");
  EXPECT_FALSE(load_config(dir / "norobot.yaml")["robot"].IsDefined());
}

// R4-5 (docs/GRIPPER.md): the C++ port has no gripper; an enabled gripper must
// refuse to start, never be silently ignored. Checked after include merging.
namespace {
std::string load_error(const fs::path& p) {
  try {
    load_config(p);
  } catch (const std::runtime_error& e) {
    return e.what();
  }
  return "";
}
}  // namespace

TEST(Config, GripperEnabledRefusesToStart) {
  const fs::path dir = make_tmp_dir("gripper_on");
  write_file(dir / "base.yaml", "gripper:\n  enabled: true\n  mode: binary\n");
  write_file(dir / "main.yaml", "include: base.yaml\nfilter:\n  joint_limits_factor: 0.9\n");
  const std::string err = load_error(dir / "main.yaml");
  EXPECT_NE(err.find("gripper.enabled"), std::string::npos) << err;
  EXPECT_NE(err.find("docs/GRIPPER.md"), std::string::npos) << err;
  // An override on top of an enabled include turns it off again.
  write_file(dir / "off.yaml", "include: base.yaml\ngripper:\n  enabled: false\n");
  EXPECT_NO_THROW(load_config(dir / "off.yaml"));
  // The shipped gripper config is refused as well.
  const std::string shipped =
      load_error(fs::path(GOLDEN_REPO_ROOT) / "config" / "talos_gripper.yaml");
  EXPECT_NE(shipped.find("docs/GRIPPER.md"), std::string::npos) << shipped;
}

TEST(Config, GripperAbsentOrDisabledIsUnchanged) {
  const fs::path dir = make_tmp_dir("gripper_off");
  const std::string body =
      "robot:\n  joint_limits:\n    r_elbow: [0.0, 2.79]\n"
      "filter:\n  joint_limits_factor: 0.9\n  mechanical_limits:\n    r_elbow: [0.0, 2.79]\n";
  write_file(dir / "absent.yaml", body);
  write_file(dir / "null.yaml", body + "gripper:\n");
  write_file(dir / "noflag.yaml", body + "gripper:\n  mode: binary\n");
  write_file(dir / "false.yaml", body + "gripper:\n  enabled: false\n  mode: binary\n");
  const YAML::Node ref = load_config(dir / "absent.yaml");
  for (const char* name : {"null.yaml", "noflag.yaml", "false.yaml"}) {
    SCOPED_TRACE(name);
    YAML::Node cfg;
    ASSERT_NO_THROW(cfg = load_config(dir / name));
    EXPECT_EQ(cfg["robot"]["joint_limits"]["r_elbow"][1].as<double>(),
              ref["robot"]["joint_limits"]["r_elbow"][1].as<double>());
    EXPECT_EQ(cfg["filter"]["joint_limits_factor"].as<double>(), 0.9);
  }
  EXPECT_FALSE(ref["gripper"].IsDefined());
}

TEST(Config, GripperNonBoolEnabledIsRefused) {
  const fs::path dir = make_tmp_dir("gripper_nonbool");
  int i = 0;
  for (const char* v : {"1", "\"true\"", "'false'", "maybe", "n", "", "[true]", "{a: 1}"}) {
    SCOPED_TRACE(v);
    const fs::path p = dir / ("c" + std::to_string(i++) + ".yaml");
    write_file(p, std::string("gripper:\n  enabled: ") + v + "\n");
    const std::string err = load_error(p);
    EXPECT_NE(err.find("gripper.enabled must be true or false"), std::string::npos) << err;
  }
  write_file(dir / "scalar.yaml", "gripper: true\n");
  EXPECT_NE(load_error(dir / "scalar.yaml").find("gripper must be a mapping"), std::string::npos);
}
