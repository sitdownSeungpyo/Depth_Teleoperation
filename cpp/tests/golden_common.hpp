// Shared helpers for golden tests: locate + load the committed JSON data.
#pragma once

#include <Eigen/Core>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

namespace golden {

using json = nlohmann::json;

// Loads cpp/tests/golden/data/<name>; false when the file is absent.
inline bool load(const std::string& name, json& out) {
  const std::string path = std::string(GOLDEN_DATA_DIR) + "/" + name;
  std::ifstream f(path);
  if (!f.is_open()) return false;
  f >> out;
  return true;
}

// ITU_REQUIRE_GOLDEN=1 turns a missing golden file into a FAILURE instead of a
// skip. CMake sets it for every ctest run (option ITU_REQUIRE_GOLDEN, ON by
// default), so a skip only happens when someone explicitly opts out.
inline bool require_golden() {
#ifdef _MSC_VER
  char* v = nullptr;
  std::size_t n = 0;
  if (_dupenv_s(&v, &n, "ITU_REQUIRE_GOLDEN") != 0 || v == nullptr) return false;
  const bool on = std::string(v) == "1";
  std::free(v);
  return on;
#else
  const char* v = std::getenv("ITU_REQUIRE_GOLDEN");
  return v != nullptr && std::string(v) == "1";
#endif
}

// Resolve a repo-relative path stored in golden data (e.g. numik model_path).
inline std::string repo_path(const std::string& p) {
  const bool absolute = !p.empty() && (p[0] == '/' || p[0] == '\\' ||
                                       (p.size() > 1 && p[1] == ':'));
  return absolute ? p : std::string(GOLDEN_REPO_ROOT) + "/" + p;
}

inline Eigen::Vector3d vec3(const json& a) {
  return Eigen::Vector3d(a[0].get<double>(), a[1].get<double>(), a[2].get<double>());
}

// JSON has no NaN/Inf: the generator encodes them as "nan" / "inf" / "-inf".
inline double num(const json& v) {
  if (v.is_string()) {
    const std::string s = v.get<std::string>();
    if (s == "nan") return std::numeric_limits<double>::quiet_NaN();
    if (s == "inf") return std::numeric_limits<double>::infinity();
    if (s == "-inf") return -std::numeric_limits<double>::infinity();
  }
  return v.get<double>();
}

}  // namespace golden

// Missing golden data: FAIL when ITU_REQUIRE_GOLDEN=1 (the ctest default), else
// skip with a clear message.
#define LOAD_GOLDEN_OR_SKIP(name, var)                                                \
  golden::json var;                                                                   \
  if (!golden::load(name, var)) {                                                     \
    if (golden::require_golden()) {                                                   \
      GTEST_FAIL() << "missing golden data '" << name                                 \
                   << "' (ITU_REQUIRE_GOLDEN=1); it is committed under "              \
                   << "cpp/tests/golden/data — restore it or run "                    \
                   << "python cpp/tools/golden/gen_golden.py";                        \
    }                                                                                 \
    GTEST_SKIP() << "missing golden data '" << name                                   \
                 << "'; run: python cpp/tools/golden/gen_golden.py";                  \
  }
