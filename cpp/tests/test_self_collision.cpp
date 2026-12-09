// Self-collision port (core/self_collision.py): golden replay of
// cpp/tests/golden/data/self_collision.json (gen_golden.py gen_self_collision)
// for ubp, upperbody_sim, g1_upperbody and the sim-only booster_t1_upperbody /
// apollo_upperbody, the SafetyLayer backstop scenarios,
// and the fail-closed refusals of the config builders / SafetyLayer.
#include "itu/app_runner.hpp"
#include "itu/config.hpp"
#include "itu/control_pipeline.hpp"
#include "itu/safety.hpp"
#include "itu/self_collision.hpp"

#include "golden_common.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace itu;

namespace {

constexpr double kTol = 1e-12;  // gen_golden.py TOL (mixed abs / rel)
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

bool close(double a, double b) {
  if (std::isnan(a) || std::isnan(b)) return std::isnan(a) && std::isnan(b);
  if (std::isinf(a) || std::isinf(b)) return a == b;
  return std::abs(a - b) <= kTol * std::max({1.0, std::abs(a), std::abs(b)});
}

#define EXPECT_CLOSE(a, b, ctx)                                                          \
  do {                                                                                   \
    const double _a = (a), _b = (b);                                                     \
    EXPECT_TRUE(close(_a, _b)) << (ctx) << ": got " << _a << " want " << _b              \
                               << " |d|=" << std::abs(_a - _b);                          \
  } while (0)

JointMap jmap(const golden::json& j) {
  JointMap m;
  for (auto it = j.begin(); it != j.end(); ++it) m[it.key()] = golden::num(it.value());
  return m;
}

void expect_jmap(const JointMap& got, const golden::json& want, const std::string& ctx) {
  ASSERT_EQ(got.size(), want.size()) << ctx;
  for (auto it = want.begin(); it != want.end(); ++it) {
    const auto g = got.find(it.key());
    ASSERT_NE(g, got.end()) << ctx << " missing " << it.key();
    EXPECT_CLOSE(g->second, golden::num(it.value()), ctx + " " + it.key());
  }
}

void expect_v3(const V3& got, const golden::json& want, const std::string& ctx) {
  for (std::size_t k = 0; k < 3; ++k) EXPECT_CLOSE(got[k], want[k].get<double>(), ctx);
}

LimitMap limits_of(const golden::json& j) {
  LimitMap m;
  for (auto it = j.begin(); it != j.end(); ++it)
    m[it.key()] = {it.value()[0].get<double>(), it.value()[1].get<double>()};
  return m;
}

AvoidanceConfig avoid_cfg_of(const golden::json& j) {
  AvoidanceConfig c;
  c.margin_m = j["margin_m"].get<double>();
  c.max_iters = j["max_iters"].get<int>();
  c.damping_m = j["damping_m"].get<double>();
  c.max_step_rad = j["max_step_rad"].get<double>();
  return c;
}

// Avoidance outputs (push_arm_clear / track_arm_clear / avoid_arms) are
// compared at kAvoidTol, not kTol. The push step solves G W⁻¹ Gᵀ x = d with
// nearly parallel rows (1e-9 regularisation): its result depends on the LU /
// BLAS operation order at that condition number. Evidence (scratch
// py_vs_py.py on these golden cases): Python re-run with solve(A, b) replaced
// by inv(A) @ b moves the golden SEQUENCE outputs (each output fed back as the
// next prev) by up to 2.3e-3 (ubp), 6.4e-6 (upperbody_sim), 5.3e-6
// (g1_upperbody); a single step on the same inputs moves by <= 1.9e-9 rad
// (ubp), 9.8e-9 (upperbody_sim), 5.3e-6 (g1_upperbody) (hw-safety review
// measurement on the golden inputs). C++ (Eigen PartialPivLU) vs numpy
// (LAPACK gesv): <= 6.6e-7. A push that converges onto margin_m can stop one
// iteration earlier or later on a last-bit tie, so `evaluations` may differ
// by one push iteration's line search (kAvoidEvalSlack). changed / stalled
// are exact. FK, clearances, gate_check and the SafetyLayer scenarios stay at
// kTol.
constexpr double kAvoidTol = 1e-6;
constexpr int kAvoidEvalSlack = 4;
double g_avoid_max_diff = 0.0;

void expect_avoid(double got, double want, const std::string& ctx) {
  if (std::isnan(got) || std::isnan(want)) {
    EXPECT_TRUE(std::isnan(got) && std::isnan(want)) << ctx;
    return;
  }
  g_avoid_max_diff = std::max(g_avoid_max_diff, std::abs(got - want));
  EXPECT_LE(std::abs(got - want), kAvoidTol) << ctx << ": got " << got << " want " << want;
}

void expect_avoid_jmap(const JointMap& got, const golden::json& want, const std::string& ctx) {
  ASSERT_EQ(got.size(), want.size()) << ctx;
  for (auto it = want.begin(); it != want.end(); ++it) {
    const auto g = got.find(it.key());
    ASSERT_NE(g, got.end()) << ctx << " missing " << it.key();
    expect_avoid(g->second, golden::num(it.value()), ctx + " " + it.key());
  }
}

void expect_info(const AvoidInfo& got, const golden::json& want, const std::string& ctx) {
  expect_avoid(got.clearance_in, golden::num(want[0]), ctx + " clearance_in");
  expect_avoid(got.clearance_out, golden::num(want[1]), ctx + " clearance_out");
  EXPECT_LE(std::abs(got.evaluations - want[2].get<int>()), kAvoidEvalSlack) << ctx << " evaluations";
  EXPECT_EQ(got.changed, want[3].get<bool>()) << ctx << " changed";
}

// The golden replays below loop over data["robots"]; a dropped robot or an
// emptied section would otherwise pass vacuously.
void expect_golden_robots(const golden::json& data, std::initializer_list<const char*> sections) {
  ASSERT_TRUE(data.contains("robots") && data["robots"].is_object());
  std::set<std::string> keys;
  for (auto it = data["robots"].begin(); it != data["robots"].end(); ++it) keys.insert(it.key());
  EXPECT_EQ(keys, (std::set<std::string>{"ubp", "upperbody_sim", "g1_upperbody", "booster_t1_upperbody",
                                         "apollo_upperbody"}));
  for (auto it = data["robots"].begin(); it != data["robots"].end(); ++it) {
    for (const char* s : sections) {
      ASSERT_TRUE(it.value().contains(s)) << it.key() << " missing " << s;
      const auto& v = it.value()[s];
      const bool filled = v.is_string() ? !v.get<std::string>().empty() : (v.is_structured() && !v.empty());
      EXPECT_TRUE(filled) << it.key() << " " << s << " is empty";
      if (std::string(s) == "avoid_arms")
        for (std::size_t k = 0; k < v.size(); ++k)
          EXPECT_FALSE(v[k].empty()) << it.key() << " avoid_arms sequence " << k << " is empty";
    }
  }
}

std::string read_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

}  // namespace

TEST(SelfCollision, Sha256KnownVectors) {
  EXPECT_EQ(sha256_hex(""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
  EXPECT_EQ(sha256_hex("abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  EXPECT_EQ(sha256_hex(std::string(1000, 'a')),
            "41edece42d63e8d9bf515a9ba6932e1c20cbc9f5a5d134645adb5db1b9737ea3");
}

TEST(SelfCollision, ModelGolden) {
  LOAD_GOLDEN_OR_SKIP("self_collision.json", data);
  ASSERT_NO_FATAL_FAILURE(expect_golden_robots(data, {"model_path", "model"}));
  for (auto it = data["robots"].begin(); it != data["robots"].end(); ++it) {
    const std::string robot = it.key();
    const auto& r = it.value();
    const CollisionModel m = CollisionModel::load(golden::repo_path(r["model_path"].get<std::string>()));
    EXPECT_NO_THROW(check_model_source(m)) << robot;
    const auto& s = r["model"];
    EXPECT_EQ(m.robot, s["robot"].get<std::string>());
    EXPECT_EQ(m.joints(), s["joints"].get<std::vector<std::string>>()) << robot;
    for (std::size_t k = 0; k < m.joints().size(); ++k)
      EXPECT_CLOSE(m.qpos0(static_cast<int>(k)), s["qpos0"][k].get<double>(), robot + " qpos0");
    EXPECT_EQ(m.cap_label, s["cap_label"].get<std::vector<std::string>>()) << robot;
    EXPECT_EQ(m.cap_body, s["cap_body"].get<std::vector<int>>()) << robot;
    EXPECT_EQ(m.cap_cluster, s["cap_cluster"].get<std::vector<int>>()) << robot;
    EXPECT_EQ(m.cl_body, s["cl_body"].get<std::vector<int>>()) << robot;
    ASSERT_EQ(m.cap_r.size(), s["cap_r"].size());
    for (std::size_t k = 0; k < m.cap_r.size(); ++k) EXPECT_CLOSE(m.cap_r[k], s["cap_r"][k].get<double>(), robot);
    ASSERT_EQ(m.cl_radius.size(), s["cl_radius"].size());
    for (std::size_t k = 0; k < m.cl_radius.size(); ++k)
      EXPECT_CLOSE(m.cl_radius[k], s["cl_radius"][k].get<double>(), robot + " cl_radius");
    EXPECT_EQ(static_cast<int>(m.pair_i.size()), s["n_pairs"].get<int>()) << robot;
    EXPECT_EQ(m.n_cross_pairs, s["n_cross_pairs"].get<int>()) << robot;
    std::string pairs;
    for (std::size_t k = 0; k < m.pair_i.size(); ++k)
      pairs += (k ? "\n" : "") + std::to_string(m.pair_i[k]) + "," + std::to_string(m.pair_j[k]) + "," +
               m.pair_label[k];
    EXPECT_EQ(sha256_hex(pairs), s["pairs_sha256"].get<std::string>()) << robot << " pair order";
    EXPECT_CLOSE(m.gate_step_m, s["gate_step_m"].get<double>(), robot + " gate_step_m");
    EXPECT_EQ(m.groups, s["groups"].get<std::vector<std::string>>()) << robot;
    for (auto g = s["group_joints"].begin(); g != s["group_joints"].end(); ++g) {
      std::vector<std::string> names;
      for (int j : m.group_joints.at(g.key())) names.push_back(m.joints()[static_cast<std::size_t>(j)]);
      EXPECT_EQ(names, g.value().get<std::vector<std::string>>()) << robot << " " << g.key();
    }
    for (auto a = s["arms"].begin(); a != s["arms"].end(); ++a) {
      const ArmSpec& arm = m.arms.at(a.key());
      const auto& w = a.value();
      EXPECT_EQ(arm.joints, w["joints"].get<std::vector<std::string>>());
      EXPECT_EQ(arm.ik_joints, w["ik_joints"].get<std::vector<std::string>>());
      EXPECT_EQ(arm.elbow_body, w["elbow_body"].get<int>());
      EXPECT_EQ(arm.wrist_body, w["wrist_body"].get<int>());
      EXPECT_EQ(arm.bodies, w["bodies"].get<std::vector<int>>());
      for (std::size_t k = 0; k < 4; ++k) EXPECT_CLOSE(arm.lever[k], w["lever"][k].get<double>(), robot + " lever");
    }
  }
}

TEST(SelfCollision, FkGolden) {
  LOAD_GOLDEN_OR_SKIP("self_collision.json", data);
  ASSERT_NO_FATAL_FAILURE(expect_golden_robots(data, {"model_path", "fk"}));
  for (auto it = data["robots"].begin(); it != data["robots"].end(); ++it) {
    const auto& r = it.value();
    const CollisionModel m = CollisionModel::load(golden::repo_path(r["model_path"].get<std::string>()));
    for (std::size_t c = 0; c < r["fk"].size(); ++c) {
      const auto& w = r["fk"][c];
      const std::string ctx = it.key() + " fk " + std::to_string(c);
      const CollisionFrames f = m.fk(jmap(w["pose"]));
      for (std::size_t b = 0; b < f.R.size(); ++b) {
        for (std::size_t k = 0; k < 9; ++k) EXPECT_CLOSE(f.R[b][k], w["R"][b][k].get<double>(), ctx + " R");
        expect_v3(f.p[b], w["p"][b], ctx + " p");
        expect_v3(f.axis[b], w["axis"][b], ctx + " axis");
        expect_v3(f.anchor[b], w["anchor"][b], ctx + " anchor");
      }
      std::vector<V3> A, B;
      m.capsules_world(f, A, B);
      for (std::size_t k = 0; k < w["caps"].size(); ++k) {
        const auto cap = w["caps"][k].get<std::size_t>();
        expect_v3(A[cap], w["A"][k], ctx + " A");
        expect_v3(B[cap], w["B"][k], ctx + " B");
      }
    }
  }
}

TEST(SelfCollision, ClearanceGolden) {
  LOAD_GOLDEN_OR_SKIP("self_collision.json", data);
  ASSERT_NO_FATAL_FAILURE(expect_golden_robots(data, {"model_path", "clearance"}));
  for (auto it = data["robots"].begin(); it != data["robots"].end(); ++it) {
    const auto& r = it.value();
    const CollisionModel m = CollisionModel::load(golden::repo_path(r["model_path"].get<std::string>()));
    for (std::size_t c = 0; c < r["clearance"].size(); ++c) {
      const auto& w = r["clearance"][c];
      const std::string ctx = it.key() + " clearance " + std::to_string(c);
      const JointMap pose = jmap(w["pose"]);
      const CollisionFrames f = m.fk(pose);
      const PairClearance pc = m.pair_clearance(f);
      const std::vector<int> sel = w["pairs"].get<std::vector<int>>();
      for (std::size_t k = 0; k < sel.size(); ++k)
        EXPECT_CLOSE(pc.c[static_cast<std::size_t>(sel[k])], w["c"][k].get<double>(), ctx + " c");
      for (std::size_t k = 0; k < w["near"].size(); ++k) {
        const auto p = w["near"][k].get<std::size_t>();
        expect_v3(pc.ci[p], w["ci"][k], ctx + " ci");
        expect_v3(pc.cj[p], w["cj"][k], ctx + " cj");
      }
      const PairClearance p0 = m.pair_clearance(f, &sel, 0.0);
      for (std::size_t k = 0; k < sel.size(); ++k) EXPECT_CLOSE(p0.c[k], w["c_near0"][k].get<double>(), ctx + " c0");
      for (const auto& [key, near_m] : {std::pair<const char*, double>{"state0", 0.0},
                                        std::pair<const char*, double>{"state_broad", kCollisionBroadPhaseM}}) {
        const PairState st = m.pair_state(f, sel, near_m);
        const auto& ws = w[key];
        for (std::size_t k = 0; k < sel.size(); ++k) {
          EXPECT_CLOSE(st.c[k], ws["c"][k].get<double>(), ctx + " " + key + " c");
          expect_v3(st.v[k], ws["v"][k], ctx + " " + key + " v");
          EXPECT_CLOSE(st.overlap[k], ws["overlap"][k].get<double>(), ctx + " " + key + " overlap");
        }
      }
      for (const auto& [g, v] : m.group_clearance(pose)) EXPECT_CLOSE(v, w["group"][g].get<double>(), ctx + " " + g);
      const auto lab = m.labelled_clearance(pose);
      ASSERT_EQ(lab.size(), w["labelled"].size()) << ctx;
      for (const auto& [k, v] : lab) EXPECT_CLOSE(v, w["labelled"][k].get<double>(), ctx + " " + k);
      EXPECT_CLOSE(m.min_clearance(pose), w["min"].get<double>(), ctx + " min");
    }
  }
}

TEST(SelfCollision, GateCheckGolden) {
  LOAD_GOLDEN_OR_SKIP("self_collision.json", data);
  ASSERT_NO_FATAL_FAILURE(expect_golden_robots(data, {"model_path", "gate"}));
  int held = 0;
  for (auto it = data["robots"].begin(); it != data["robots"].end(); ++it) {  // all at kTol
    const auto& r = it.value();
    const CollisionModel m = CollisionModel::load(golden::repo_path(r["model_path"].get<std::string>()));
    for (std::size_t c = 0; c < r["gate"].size(); ++c) {
      const auto& w = r["gate"][c];
      const std::string ctx = it.key() + " gate " + std::to_string(c);
      const GateResult g = gate_check(m, jmap(w["prev"]), jmap(w["cand"]), w["tol"].get<double>());
      EXPECT_EQ(g.held, w["held"].get<std::vector<std::string>>()) << ctx;
      held += !g.held.empty();
      expect_jmap(g.pose, w["pose"], ctx + " pose");
      EXPECT_EQ(g.substeps, w["substeps"].get<int>()) << ctx;
      ASSERT_EQ(g.worst.size(), w["worst"].size()) << ctx;
      for (const auto& [grp, wst] : g.worst) {
        const auto& ww = w["worst"][grp];
        EXPECT_EQ(wst.label, ww[0].get<std::string>()) << ctx << " " << grp;
        EXPECT_CLOSE(wst.c_prev, golden::num(ww[1]), ctx + " c_prev");
        EXPECT_CLOSE(wst.c_cand, golden::num(ww[2]), ctx + " c_cand");
      }
    }
  }
  EXPECT_GE(held, 10);
}

TEST(SelfCollision, AvoidanceGolden) {
  LOAD_GOLDEN_OR_SKIP("self_collision.json", data);
  ASSERT_NO_FATAL_FAILURE(expect_golden_robots(data, {"model_path", "limits", "avoid_cfg", "push", "track", "avoid_arms"}));
  for (auto it = data["robots"].begin(); it != data["robots"].end(); ++it) {
    const auto& r = it.value();
    const CollisionModel m = CollisionModel::load(golden::repo_path(r["model_path"].get<std::string>()));
    const LimitMap lim = limits_of(r["limits"]);
    std::vector<AvoidanceConfig> cfgs;
    for (const auto& c : r["avoid_cfg"]) cfgs.push_back(avoid_cfg_of(c));
    for (std::size_t c = 0; c < r["push"].size(); ++c) {
      const auto& w = r["push"][c];
      const std::string ctx = it.key() + " push " + std::to_string(c);
      const auto [q, info] = push_arm_clear(m, jmap(w["pose"]), w["side"].get<std::string>(),
                                            cfgs[w["cfg"].get<std::size_t>()], lim);
      expect_avoid_jmap(q, w["q"], ctx);
      expect_info(info, w["info"], ctx);
    }
    for (std::size_t c = 0; c < r["track"].size(); ++c) {
      const auto& w = r["track"][c];
      const std::string ctx = it.key() + " track " + std::to_string(c);
      std::optional<JointMap> prev;
      if (!w["prev"].is_null()) prev = jmap(w["prev"]);
      std::vector<JointMap> other;
      for (const auto& o : w["other"]) other.push_back(jmap(o));
      const auto [q, info] = track_arm_clear(m, jmap(w["pose"]), w["side"].get<std::string>(),
                                             prev ? &*prev : nullptr, cfgs[w["cfg"].get<std::size_t>()],
                                             lim, other, w["report"].get<bool>());
      expect_avoid_jmap(q, w["q"], ctx);
      expect_info(info, w["info"], ctx);
    }
    for (std::size_t s = 0; s < r["avoid_arms"].size(); ++s) {
      for (std::size_t t = 0; t < r["avoid_arms"][s].size(); ++t) {
        const auto& w = r["avoid_arms"][s][t];
        const std::string ctx = it.key() + " avoid_arms " + std::to_string(s) + "/" + std::to_string(t);
        const auto [out, stalled] = avoid_arms(m, jmap(w["targets"]), jmap(w["prev"]),
                                               cfgs[w["cfg"].get<std::size_t>()], lim);
        expect_avoid_jmap(out, w["out"], ctx);
        EXPECT_EQ(stalled, (w["stalled"].get<std::map<std::string, std::string>>())) << ctx;
      }
    }
  }
  std::cout << "[ INFO ] avoidance max |C++ - Python| = " << g_avoid_max_diff << " (tol " << kAvoidTol << ")\n";
}

// The canonical capsule sort: the same capsules in another JSON order give the
// same pairs and the same gate result (Python test_results_do_not_depend_on_
// the_capsule_order_in_the_json).
TEST(SelfCollision, CapsuleOrderInTheJsonDoesNotMatter) {
  for (const char* robot : {"ubp", "upperbody_sim"}) {
    const std::string path = golden::repo_path(std::string("models/collision/") + robot + ".json");
    golden::json j = golden::json::parse(read_file(path));
    const CollisionModel a = CollisionModel::from_json_text(j.dump());
    std::vector<golden::json> caps(j["capsules"].begin(), j["capsules"].end());
    std::mt19937 rng(3);
    std::shuffle(caps.begin(), caps.end(), rng);
    j["capsules"] = caps;
    const CollisionModel b = CollisionModel::from_json_text(j.dump());
    EXPECT_EQ(a.pair_i, b.pair_i) << robot;
    EXPECT_EQ(a.pair_j, b.pair_j) << robot;
    EXPECT_EQ(a.cap_label, b.cap_label) << robot;
    JointMap prev, cand;
    for (const auto& n : a.joints()) {
      prev[n] = 0.3;
      cand[n] = n.rfind("r_", 0) == 0 ? 1.4 : 0.3;
    }
    const GateResult ga = gate_check(a, prev, cand, 0.005), gb = gate_check(b, prev, cand, 0.005);
    EXPECT_EQ(ga.held, gb.held);
    EXPECT_EQ(ga.pose, gb.pose);
  }
}

TEST(SelfCollision, ModelValidation) {
  const std::string path = golden::repo_path("models/collision/ubp.json");
  const golden::json good = golden::json::parse(read_file(path));
  auto expect_bad = [&](golden::json j, const std::string& what) {
    EXPECT_THROW(CollisionModel::from_json_text(j.dump()), std::invalid_argument) << what;
  };
  golden::json j = good;
  j["format"] = "other/1";
  expect_bad(j, "format");
  j = good;
  j["capsules"][0]["radius"] = -0.01;
  expect_bad(j, "radius");
  j = good;
  j["capsules"][0]["group"] = "tail";
  expect_bad(j, "group");
  j = good;
  j["arms"].erase("left");
  expect_bad(j, "one arm");
  j = good;
  j["bodies"][1]["joint"]["axis"] = {0.0, 0.0, 2.0};
  expect_bad(j, "axis");
  j = good;
  j["arms"]["right"]["self_pairs"].push_back({"r_hand_link", "r_hand_link"});
  expect_bad(j, "self pair");
  EXPECT_THROW(CollisionModel::from_json_text(good.dump(), -1.0), std::invalid_argument);
  EXPECT_THROW(CollisionModel::load(path + ".missing"), std::runtime_error);
}

TEST(SelfCollision, StaleSourceIsRefused) {
  const std::string path = golden::repo_path("models/collision/ubp.json");
  golden::json j = golden::json::parse(read_file(path));
  j["source"]["sha256_lf"] = std::string(64, '0');
  EXPECT_THROW(check_model_source(CollisionModel::from_json_text(j.dump())), std::invalid_argument);
  j["source"].erase("sha256_lf");
  EXPECT_THROW(check_model_source(CollisionModel::from_json_text(j.dump())), std::invalid_argument);
  j = golden::json::parse(read_file(path));
  j["source"]["model"] = "models/does_not_exist.xml";
  EXPECT_THROW(check_model_source(CollisionModel::from_json_text(j.dump())), std::invalid_argument);
}

TEST(SelfCollision, NonFiniteInputNeverThrows) {
  const CollisionModel m = CollisionModel::load(golden::repo_path("models/collision/ubp.json"));
  AvoidanceConfig cfg;
  JointMap pose;
  for (const auto& n : m.joints()) pose[n] = 0.2;
  JointMap bad = pose;
  bad["r_elbow"] = kNaN;
  const auto [q, info] = track_arm_clear(m, bad, "right", &pose, cfg, {});
  EXPECT_TRUE(std::isnan(q.at("r_elbow")));
  EXPECT_TRUE(std::isnan(info.clearance_in));
  EXPECT_FALSE(info.changed);
  const auto [q2, info2] = push_arm_clear(m, bad, "right", cfg, {});
  EXPECT_EQ(info2.evaluations, 0);
  // A non-finite previous command counts as none.
  EXPECT_NO_THROW(track_arm_clear(m, pose, "right", &bad, cfg, {}));
  const auto [out, stalled] = avoid_arms(m, bad, pose, cfg, {});
  EXPECT_TRUE(std::isnan(out.at("r_elbow")));
  EXPECT_TRUE(stalled.empty());
  const GateResult g = gate_check(m, pose, bad, 0.005);
  EXPECT_EQ(g.held, m.groups);
  EXPECT_EQ(g.worst.at("right").label, "non-finite pose");
  EXPECT_TRUE(std::isnan(g.worst.at("right").c_prev));
}

TEST(SelfCollision, ConfigValidation) {
  SelfCollisionGateConfig g;
  g.tolerance_m = -0.001;
  EXPECT_THROW(g.validate(), std::invalid_argument);
  g.tolerance_m = 0.005;
  g.inflation_m = kNaN;
  EXPECT_THROW(g.validate(), std::invalid_argument);
  AvoidanceConfig a;
  EXPECT_NO_THROW(a.validate());
  a.margin_m = kCollisionBroadPhaseM;
  EXPECT_THROW(a.validate(), std::invalid_argument);
  a = AvoidanceConfig{};
  a.margin_m = -0.031;
  EXPECT_THROW(a.validate(), std::invalid_argument);
  a = AvoidanceConfig{};
  a.max_iters = 51;
  EXPECT_THROW(a.validate(), std::invalid_argument);
  a = AvoidanceConfig{};
  a.damping_m = 0.0;
  EXPECT_THROW(a.validate(), std::invalid_argument);
  a = AvoidanceConfig{};
  a.max_step_rad = 3.2;
  EXPECT_THROW(a.validate(), std::invalid_argument);
}

// ---------------------------------------------------------------- SafetyLayer backstop

namespace {

class ScHotkey : public HotkeyBackend {
 public:
  bool is_pressed(const std::string& k) override { return held.count(k) > 0; }
  void start() override {}
  void stop() override {}
  std::set<std::string> held;
};

class ScPublisher : public Publisher {
 public:
  explicit ScPublisher(JointMap pose) : pose_(std::move(pose)) {}
  void start() override {}
  void stop() override {}
  void set_target(const JointCommand& c) override { sent.push_back(c.positions); }
  void on_estop() override { ++estop_calls; }
  std::optional<JointMap> joint_state_feedback() override { return pose_; }
  std::vector<JointMap> sent;
  int estop_calls = 0;

 private:
  JointMap pose_;
};

std::optional<std::string> opt_str(const golden::json& j) {
  if (j.is_null()) return std::nullopt;
  return j.get<std::string>();
}

}  // namespace

TEST(SelfCollision, SafetyScenarioGolden) {
  LOAD_GOLDEN_OR_SKIP("self_collision.json", data);
  ASSERT_FALSE(data["safety"]["scenarios"].empty());
  for (const auto& sc : data["safety"]["scenarios"]) {
    const std::string name = sc["name"].get<std::string>();
    const auto& c = sc["config"];
    SafetyConfig cfg;
    cfg.confidence_threshold = c["confidence_threshold"].get<double>();
    cfg.loss_grace_period_s = c["loss_grace_period_s"].get<double>();
    cfg.ramp_to_safe_s = c["ramp_to_safe_s"].get<double>();
    cfg.watchdog_factor = c["watchdog_factor"].get<int>();
    cfg.cycle_dt_s = c["cycle_dt_s"].get<double>();
    cfg.max_output_velocity_rad_s = c["max_output_velocity_rad_s"].get<double>();
    cfg.require_reference = c["require_reference"].get<bool>();
    cfg.allow_without_deadman = c["allow_without_deadman"].get<bool>();
    cfg.ramp_blocked_estop_s = c["ramp_blocked_estop_s"].get<double>();
    cfg.safe_pose = jmap(c["safe_pose"]);
    cfg.watchdog_thread = false;
    SelfCollisionGateConfig gate;
    gate.robot = "ubp";
    gate.model_path = "models/collision/ubp.json";
    gate.tolerance_m = 0.005;
    gate.check_first_pose = c["check_first_pose"].get<bool>();
    cfg.self_collision = gate;

    ScPublisher pub(sc["pose"].is_null() ? JointMap{} : jmap(sc["pose"]));
    ScHotkey hot;
    double t = 0.0;
    SafetyLayer s(&pub, cfg, sc["hotkey"].get<bool>() ? &hot : nullptr, [&t] { return t; });
    std::size_t n_sent = 0;
    const auto& steps = sc["steps"];
    for (std::size_t i = 0; i < steps.size(); ++i) {
      const auto& st = steps[i];
      const std::string ctx = name + " step " + std::to_string(i);
      t = st["t"].get<double>();
      std::vector<bool> resets, tracked;
      for (const auto& op : st["ops"]) {
        const auto kind = op[0].get<std::string>();
        if (kind == "press") {
          hot.held.insert(op[1].get<std::string>());
        } else if (kind == "release") {
          hot.held.erase(op[1].get<std::string>());
        } else if (kind == "start") {
          s.start();
        } else if (kind == "update") {
          JointCommand cmd;
          cmd.timestamp = cmd.source_frame_ts = t;
          cmd.positions = jmap(op[1]);
          tracked.push_back(s.update(cmd, golden::num(op[2])));
        } else if (kind == "reset") {
          resets.push_back(s.reset_estop());
        } else {
          FAIL() << ctx << " unknown op " << kind;
        }
      }
      ASSERT_EQ(pub.sent.size() - n_sent, st["sent"].size()) << ctx;
      for (std::size_t k = 0; k < st["sent"].size(); ++k) expect_jmap(pub.sent[n_sent + k], st["sent"][k], ctx);
      n_sent = pub.sent.size();
      EXPECT_EQ(tracked, st["tracked"].get<std::vector<bool>>()) << ctx;
      EXPECT_EQ(resets, st["resets"].get<std::vector<bool>>()) << ctx;
      const SafetyLayer::Status status = s.status();
      EXPECT_EQ(status.estopped, st["estopped"].get<bool>()) << ctx;
      EXPECT_EQ(pub.estop_calls, st["estop_calls"].get<int>()) << ctx;
      EXPECT_EQ(status.estop_reason, opt_str(st["estop_reason"])) << ctx;
      EXPECT_EQ(status.hold_latched, opt_str(st["hold_latched"])) << ctx;
      EXPECT_EQ(status.collision_held, st["collision_held"].get<std::vector<std::string>>()) << ctx;
      EXPECT_EQ(s.collision_held(), status.collision_held) << ctx;
      EXPECT_EQ(status.arm_refused, opt_str(st["arm_refused"])) << ctx;
    }
    s.stop();
  }
}

namespace {
SafetyConfig gate_cfg(const std::string& model_path = "models/collision/ubp.json",
                      const std::string& robot = "ubp") {
  SafetyConfig c;
  c.watchdog_thread = false;
  c.allow_without_deadman = true;
  for (const char* j : {"r_shoulder_pitch", "l_shoulder_pitch", "r_shoulder_roll", "l_shoulder_roll",
                        "r_shoulder_yaw", "l_shoulder_yaw", "r_wrist_yaw", "l_wrist_yaw",
                        "r_wrist_pitch", "l_wrist_pitch", "neck_yaw", "head_pitch"})
    c.safe_pose[j] = 0.0;
  c.safe_pose["r_elbow"] = c.safe_pose["l_elbow"] = 0.6;
  SelfCollisionGateConfig g;
  g.robot = robot;
  g.model_path = model_path;
  g.tolerance_m = 0.005;
  c.self_collision = g;
  return c;
}
}  // namespace

TEST(SelfCollision, SafetyLayerRefusals) {
  ScPublisher pub({});
  EXPECT_NO_THROW(SafetyLayer(&pub, gate_cfg()));
  EXPECT_EQ(SafetyLayer(&pub, gate_cfg()).self_collision_robot(), std::optional<std::string>("ubp"));
  // A model of another robot.
  EXPECT_THROW(SafetyLayer(&pub, gate_cfg("models/collision/upperbody_sim.json")), std::invalid_argument);
  // ramp_blocked_estop_s must be finite > 0.
  for (double bad : {0.0, -1.0, kNaN}) {
    SafetyConfig c = gate_cfg();
    c.ramp_blocked_estop_s = bad;
    EXPECT_THROW(SafetyLayer(&pub, c), std::invalid_argument) << bad;
  }
  // A penetrating safe_pose is refused (the ramp would drive into the body).
  {
    const CollisionModel m = CollisionModel::load(golden::repo_path("models/collision/ubp.json"));
    SafetyConfig c = gate_cfg();
    std::mt19937 rng(11);
    std::uniform_real_distribution<double> u(-1.6, 1.6);
    bool found = false;
    for (int k = 0; k < 2000 && !found; ++k) {
      JointMap p = c.safe_pose;
      for (const char* j : {"r_shoulder_pitch", "r_shoulder_roll", "r_shoulder_yaw", "r_elbow"}) p[j] = u(rng);
      if (m.group_clearance(p).at("right") < -0.02) {
        c.safe_pose = p;
        found = true;
      }
    }
    ASSERT_TRUE(found);
    try {
      SafetyLayer s(&pub, c);
      FAIL() << "penetrating safe_pose accepted";
    } catch (const std::invalid_argument& e) {
      EXPECT_NE(std::string(e.what()).find("safety.safe_pose penetrates the ubp self-collision model"),
                std::string::npos)
          << e.what();
    }
  }
  // verify_source with a stale model file.
  {
    const std::string tmp = (std::filesystem::temp_directory_path() / "itu_stale_ubp.json").string();
    golden::json j = golden::json::parse(read_file(golden::repo_path("models/collision/ubp.json")));
    j["source"]["sha256_lf"] = std::string(64, 'f');
    std::ofstream(tmp, std::ios::binary) << j.dump();
    SafetyConfig c = gate_cfg(tmp);
    EXPECT_NO_THROW(SafetyLayer(&pub, c));  // sim: not verified
    c.self_collision->verify_source = true;
    EXPECT_THROW(SafetyLayer(&pub, c), std::invalid_argument);
    std::filesystem::remove(tmp);
  }
}

// Non-sim publishers (Python self_collision_gate_config / build_safety_config):
// model required, robot match, tolerance <= 0.02, avoidance enabled; the
// SafetyLayer then verifies the model's source.
TEST(SelfCollision, HardwarePublisherRequiresTheBackstop) {
  const std::string repo = GOLDEN_REPO_ROOT;
  const YAML::Node cfg = load_config(repo + "/config/default.yaml");
  for (const char* kind : {"udp", "dynamixel"}) {
    const SafetyConfig c = build_safety_config(cfg, 1.0 / 60.0, true, kind);
    ASSERT_TRUE(c.self_collision.has_value()) << kind;
    EXPECT_EQ(c.self_collision->robot, "ubp");
    EXPECT_TRUE(c.self_collision->verify_source);
    EXPECT_TRUE(c.self_collision->check_first_pose);
    EXPECT_EQ(c.ramp_blocked_estop_s, source_loss_limits(cfg, c.cycle_dt_s).second);
    ScPublisher pub({});
    EXPECT_NO_THROW(SafetyLayer(&pub, c)) << kind;  // loaded, ubp, sha verified
  }
  // Sim publishers: mock without a mode has no backstop; with a mode it checks
  // the command model; mujoco drives its model file's robot.
  EXPECT_FALSE(build_safety_config(cfg, 1.0 / 60.0, false, "mock").self_collision.has_value());
  const auto mock_a = build_safety_config(cfg, 1.0 / 60.0, false, "mock", std::string("analytic"));
  ASSERT_TRUE(mock_a.self_collision.has_value());
  EXPECT_FALSE(mock_a.self_collision->verify_source);
  EXPECT_TRUE(build_safety_config(cfg, 1.0 / 60.0, false, "mujoco").self_collision.has_value());

  auto with = [&](const std::function<void(YAML::Node&)>& edit) {
    YAML::Node c = YAML::Clone(cfg);
    edit(c);
    return c;
  };
  // No model for the robot.
  EXPECT_THROW(build_safety_config(with([](YAML::Node& c) { c["self_collision"]["models"].remove("ubp"); }),
                                   1.0 / 60.0, true, "udp"),
               std::invalid_argument);
  EXPECT_THROW(build_safety_config(with([](YAML::Node& c) { c.remove("self_collision"); }), 1.0 / 60.0, true,
                                   "udp"),
               std::invalid_argument);
  // The same config is fine for a sim publisher (no backstop).
  EXPECT_NO_THROW(build_safety_config(with([](YAML::Node& c) { c.remove("self_collision"); }), 1.0 / 60.0,
                                      false, "mock", std::string("analytic")));
  // Tolerance above the hardware cap; avoidance disabled; tolerance missing.
  try {  // F3: key, value, allowed range and publisher kind in the message.
    build_safety_config(with([](YAML::Node& c) { c["self_collision"]["gate"]["tolerance_m"] = 0.021; }),
                        1.0 / 60.0, true, "udp");
    ADD_FAILURE() << "tolerance_m 0.021 accepted";
  } catch (const std::invalid_argument& e) {
    const std::string what = e.what();
    EXPECT_NE(what.find("self_collision.gate.tolerance_m 0.021"), std::string::npos) << what;
    EXPECT_NE(what.find(" is outside the allowed range <= 0.02 m for publisher 'udp' (not a sim)"),
              std::string::npos)
        << what;
  }
  EXPECT_NO_THROW(build_safety_config(
      with([](YAML::Node& c) { c["self_collision"]["gate"]["tolerance_m"] = 0.021; }), 1.0 / 60.0, false, "mujoco"));
  EXPECT_THROW(build_safety_config(with([](YAML::Node& c) { c["self_collision"]["avoidance"]["enabled"] = false; }),
                                   1.0 / 60.0, true, "udp"),
               std::invalid_argument);
  EXPECT_THROW(build_safety_config(with([](YAML::Node& c) { c["self_collision"]["gate"].remove("tolerance_m"); }),
                                   1.0 / 60.0, true, "udp"),
               std::invalid_argument);
  // avoidance.max_iters in [1, kMaxHwAvoidIters (20)] for non-sim publishers
  // only (Python test_hardware_caps_avoidance_max_iters): > 20 unbounded cost,
  // < 1 avoidance silently off (F2).
  ASSERT_EQ(kMaxHwAvoidIters, 20);
  for (int ok : {1, 20})
    EXPECT_NO_THROW(build_safety_config(
        with([ok](YAML::Node& c) { c["self_collision"]["avoidance"]["max_iters"] = ok; }), 1.0 / 60.0, true, "udp"))
        << ok;
  for (const char* kind : {"udp", "dynamixel"}) {
    for (int bad : {21, 0, -1}) {
      try {
        build_safety_config(with([bad](YAML::Node& c) { c["self_collision"]["avoidance"]["max_iters"] = bad; }),
                            1.0 / 60.0, true, kind);
        ADD_FAILURE() << kind << ": max_iters " << bad << " accepted";
      } catch (const std::invalid_argument& e) {
        const std::string expect = "self_collision.avoidance.max_iters " + std::to_string(bad) +
                                   " is outside the allowed range [1, 20] for publisher '" + kind +
                                   "' (not a sim)";
        EXPECT_NE(std::string(e.what()).find(expect), std::string::npos) << e.what();
      }
    }
  }
  for (int sim_ok : {21, 0})
    EXPECT_NO_THROW(build_safety_config(
        with([sim_ok](YAML::Node& c) { c["self_collision"]["avoidance"]["max_iters"] = sim_ok; }), 1.0 / 60.0, false,
        "mock", std::string("analytic")))
        << sim_ok;
  EXPECT_EQ(build_avoidance(with([](YAML::Node& c) { c["self_collision"]["avoidance"]["max_iters"] = 21; }), "ubp")
                ->second.max_iters,
            21);
  EXPECT_THROW(build_safety_config(with([](YAML::Node& c) { c["self_collision"]["avoidance"].remove("max_iters"); }),
                                   1.0 / 60.0, true, "udp"),
               std::runtime_error);
  // A model of another robot listed under ubp: the SafetyLayer refuses it.
  {
    const SafetyConfig c = build_safety_config(
        with([](YAML::Node& c) { c["self_collision"]["models"]["ubp"] = "models/collision/upperbody_sim.json"; }),
        1.0 / 60.0, true, "udp");
    ScPublisher pub({});
    EXPECT_THROW(SafetyLayer(&pub, c), std::invalid_argument);
  }
  // build_avoidance refuses a model file of another robot.
  EXPECT_THROW(build_avoidance(with([](YAML::Node& c) {
                                 c["self_collision"]["models"]["ubp"] = "models/collision/upperbody_sim.json";
                               }),
                               "ubp"),
               std::invalid_argument);
  EXPECT_FALSE(build_avoidance(with([](YAML::Node& c) { c["self_collision"]["avoidance"]["enabled"] = false; }),
                               "ubp")
                   .has_value());
  EXPECT_TRUE(build_avoidance(cfg, "ubp").has_value());
  EXPECT_FALSE(build_avoidance(cfg, "no_such_robot").has_value());
}

// TeleopStep: the backstop and the command must be the same robot.
TEST(SelfCollision, PipelineRefusesABackstopOnAnotherRobot) {
  const std::string repo = GOLDEN_REPO_ROOT;
  YAML::Node cfg = load_config(repo + "/config/default.yaml");
  SafetyConfig c = build_safety_config(cfg, 1.0 / 60.0, false, "mock", std::string("analytic"));
  c.watchdog_thread = false;
  ScPublisher pub({});
  SafetyLayer ok(&pub, c);
  EXPECT_NO_THROW({ ControlPipeline p(cfg, ok); });
  c.self_collision->robot = "upperbody_sim";
  c.self_collision->model_path = "models/collision/upperbody_sim.json";
  SafetyLayer other(&pub, c);
  EXPECT_THROW({ ControlPipeline p(cfg, other); }, std::invalid_argument);
}

// The YAML constructor applies the same backstop-needs-avoidance check as the
// ControlPipelineConfig one (check_backstop_avoidance; Python
// test_teleop_step_refuses_a_backstop_without_avoidance): a backstop with
// self_collision.avoidance.enabled false is refused, even for a sim.
TEST(SelfCollision, YamlPipelineRefusesABackstopWithoutAvoidance) {
  const std::string repo = GOLDEN_REPO_ROOT;
  const YAML::Node cfg = load_config(repo + "/config/default.yaml");
  YAML::Node off = YAML::Clone(cfg);
  off["self_collision"]["avoidance"]["enabled"] = false;
  SafetyConfig c = build_safety_config(off, 1.0 / 60.0, false, "mock", std::string("analytic"));
  ASSERT_TRUE(c.self_collision.has_value());  // the sim config itself is accepted
  c.watchdog_thread = false;
  ScPublisher pub({});
  SafetyLayer gated(&pub, c);
  try {
    ControlPipeline p(off, gated);
    ADD_FAILURE() << "backstop without avoidance accepted";
  } catch (const std::invalid_argument& e) {
    EXPECT_NE(std::string(e.what()).find("no self-collision avoidance is set"), std::string::npos) << e.what();
  }
  EXPECT_NO_THROW({ ControlPipeline p(cfg, gated); });
  // No backstop: no avoidance needed.
  SafetyConfig none = c;
  none.self_collision.reset();
  SafetyLayer ungated(&pub, none);
  EXPECT_NO_THROW({ ControlPipeline p(off, ungated); });
}

// The ControlPipelineConfig constructor (tests) applies the same checks: a
// backstop needs an avoidance (avoid_model or avoid_fn) on the same robot.
TEST(SelfCollision, ConfigPipelineRefusesABackstopWithoutMatchingAvoidance) {
  const std::string repo = GOLDEN_REPO_ROOT;
  const YAML::Node cfg = load_config(repo + "/config/default.yaml");
  SafetyConfig c = build_safety_config(cfg, 1.0 / 60.0, false, "mock", std::string("analytic"));
  c.watchdog_thread = false;
  ScPublisher pub({});
  SafetyLayer gated(&pub, c);  // backstop on ubp
  const ControlPipelineConfig base = ControlPipelineConfig::from_yaml(cfg);
  ASSERT_FALSE(base.avoid_model);
  SafetyLayerCalls calls(gated);
  EXPECT_THROW({ ControlPipeline p(base, calls); }, std::invalid_argument);
  ControlPipelineConfig ok = base;
  auto avoid = build_avoidance(cfg, "ubp");
  ASSERT_TRUE(avoid.has_value());
  ok.avoid_model = avoid->first;
  ok.avoid_cfg = avoid->second;
  EXPECT_NO_THROW({ ControlPipeline p(ok, calls); });
  ControlPipelineConfig other = base;
  other.avoid_model = std::make_shared<const CollisionModel>(
      CollisionModel::load(resolve_collision_path("models/collision/upperbody_sim.json")));
  EXPECT_THROW({ ControlPipeline p(other, calls); }, std::invalid_argument);
  ControlPipelineConfig seam = base;
  seam.avoid_fn = [](const JointMap& t, const JointMap&) {
    return std::make_pair(t, std::map<std::string, std::string>{});
  };
  EXPECT_NO_THROW({ ControlPipeline p(seam, calls); });

  // No backstop: no avoidance needed (unchanged).
  SafetyConfig none = c;
  none.self_collision.reset();
  SafetyLayer ungated(&pub, none);
  SafetyLayerCalls ungated_calls(ungated);
  EXPECT_NO_THROW({ ControlPipeline p(base, ungated_calls); });
}

// m2: app/main.py _safety_status (C1c) on the AppRunner periodic status line.
TEST(SelfCollision, SafetyStatusSuffixMatchesPython) {
  SafetyLayer::Status st;
  EXPECT_EQ(safety_status_suffix(st, {}), "");
  st.estopped = true;
  st.estop_reason = "D8 ramp blocked by the self-collision backstop (right) for 3.00 s";
  EXPECT_EQ(safety_status_suffix(st, {}),
            " | E-STOP: D8 ramp blocked by the self-collision backstop (right) for 3.00 s");
  st.estop_reason.reset();
  EXPECT_EQ(safety_status_suffix(st, {}), " | E-STOP: ?");
  st.arm_refused = "self-collision start reference: x";  // shown instead of the E-stop
  st.hold_latched = "operator re-acquired";
  st.collision_held = {"left", "right"};
  EXPECT_EQ(safety_status_suffix(st, {{"right", kStallClear}, {"left", kStallInside}}),
            " | ARM REFUSED: self-collision start reference: x | HOLD: operator re-acquired"
            " | self-collision held: left,right"
            " | avoidance stalled: left (target inside the margin), right (target clear)");
  SafetyLayer::Status only_stall;
  EXPECT_EQ(safety_status_suffix(only_stall, {{"left", kStallClear}}),
            " | avoidance stalled: left (target clear)");
}
// m3: the lazy caches (moved_bodies / arm_layout) are shared by a model's
// copies behind a mutex: concurrent pipelines on one model give the
// single-threaded results.
TEST(SelfCollision, ConcurrentUseOfOneModelMatchesSerial) {
  const CollisionModel cold = CollisionModel::load(golden::repo_path("models/collision/ubp.json"));
  const CollisionModel warm = CollisionModel::load(golden::repo_path("models/collision/ubp.json"));
  AvoidanceConfig cfg;
  auto run = [&](const CollisionModel& m, int seed) {
    std::mt19937 rng(static_cast<unsigned>(seed));
    std::uniform_real_distribution<double> u(-1.4, 1.4);
    std::vector<JointMap> outs;
    JointMap prev;
    for (int k = 0; k < 20; ++k) {
      JointMap t;
      for (const auto& j : m.joints()) t[j] = u(rng);
      auto [out, stalled] = avoid_arms(m, t, prev, cfg, {});
      outs.push_back(out);
      outs.push_back(gate_check(m, prev.empty() ? out : prev, out, 0.005).pose);
      prev = out;
    }
    return outs;
  };
  const auto want1 = run(warm, 1), want2 = run(warm, 2);
  std::vector<JointMap> got1, got2;
  std::thread a([&] { got1 = run(cold, 1); });
  std::thread b([&] { got2 = run(cold, 2); });
  a.join();
  b.join();
  EXPECT_EQ(got1, want1);
  EXPECT_EQ(got2, want2);
}