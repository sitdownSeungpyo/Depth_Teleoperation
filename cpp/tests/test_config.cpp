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
