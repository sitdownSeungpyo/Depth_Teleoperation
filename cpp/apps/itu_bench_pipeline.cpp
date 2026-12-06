// itu_bench_pipeline — control-step perf baseline (APP_LOOP_AND_IPC.md §7 P4.4):
// ControlPipeline::on_frame (smoother -> align -> retarget -> filter ->
// safety.update) timed per frame over N lockstep frames (no I/O in the loop).
//
//   itu_bench_pipeline --config config/default.yaml \
//       --replay tests/fixtures/arm_circle.jsonl [--frames 10000]
//
// The replay's frames are tiled (re-stamped at 1/fps spacing) up to --frames.
//
//   itu_bench_pipeline --self-collision ubp|upperbody_sim|g1_upperbody [--frames 300] [--stress]
//       [--max-iters N]
//
// Self-collision cost per frame: avoid_arms (config/self_collision.yaml
// avoidance values) then the SafetyLayer backstop gate_check (tolerance
// 0.005) on a deterministic mean-reverting walk of both arms' position joints
// (LCG noise; the same walk as the scratch Python bench, so the numbers are
// comparable). --stress: worst case — the walk is centred on a pose with BOTH
// arms in deep contact (each arm's clearance < -0.03 m) and max_iters is 50
// unless --max-iters overrides it
// (the AvoidanceConfig maximum). Prints per-frame avoid / gate / total
// microseconds (mean, p50, p95, p99, max) and heap allocations per frame
// (operator new calls, counted in this executable).
#include "itu/config.hpp"
#include "itu/self_collision.hpp"
#include "itu/log.hpp"
#include "itu/replay_runner.hpp"
#include "itu/replay_source.hpp"
#ifdef ITU_HAVE_NUMIK
#include "itu/robot_model.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
std::atomic<std::uint64_t> g_allocs{0};  // operator new calls (allocation count per frame)
}  // namespace

void* operator new(std::size_t n) {
  g_allocs.fetch_add(1, std::memory_order_relaxed);
  if (void* p = std::malloc(n ? n : 1)) return p;
  throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

namespace {

void print_us(const char* what, std::vector<double> s) {
  std::sort(s.begin(), s.end());
  double sum = 0.0;
  for (double x : s) sum += x;
  auto pct = [&](double p) {
    return s[static_cast<std::size_t>(p * static_cast<double>(s.size() - 1) + 0.5)] * 1e6;
  };
  std::printf("  %-6s us: mean=%.1f p50=%.1f p95=%.1f p99=%.1f max=%.1f\n", what,
              sum / static_cast<double>(s.size()) * 1e6, pct(0.5), pct(0.95), pct(0.99), s.back() * 1e6);
}

int bench_self_collision(const std::string& robot, std::size_t frames, bool stress, int max_iters) {
  if (frames == 0) throw std::invalid_argument("--frames must be > 0");
  const itu::CollisionModel m =
      itu::CollisionModel::load(itu::resolve_collision_path("models/collision/" + robot + ".json"));
  itu::AvoidanceConfig cfg;  // margin 0.015, max_iters 6, damping 0.05, max_step 0.3
  if (stress) cfg.max_iters = 50;
  if (max_iters >= 0) cfg.max_iters = max_iters;  // --max-iters override
  cfg.validate();
  itu::LimitMap lim;
  itu::JointMap base;
  for (const auto& j : m.joints()) {
    lim[j] = {-2.6, 2.6};
    base[j] = 0.0;
  }
  for (const char* p : {"r", "l"}) {
    lim[std::string(p) + "_elbow"] = {-0.2, 2.6};
    base[std::string(p) + "_elbow"] = 1.2;
    base[std::string(p) + "_shoulder_pitch"] = -0.4;
  }
  auto is_ik = [](const std::string& j) {
    return j.find("shoulder") != std::string::npos || j.find("elbow") != std::string::npos;
  };
  std::uint64_t state = 12345;
  auto uniform = [&state] {  // 64-bit LCG (Knuth MMIX), top 53 bits
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<double>(state >> 11) * (1.0 / 9007199254740992.0);
  };
  double noise = 0.6;
  if (stress) {  // centre the walk on a pose with both arms in deep contact
    bool found = false;
    for (int k = 0; k < 200000 && !found; ++k) {
      itu::JointMap c = base;
      for (const auto& j : m.joints())
        if (is_ik(j)) c[j] = -1.6 + 3.2 * uniform();
      const auto g = m.group_clearance(c);
      if (g.at("right") < -0.03 && g.at("left") < -0.03) {
        base = c;
        found = true;
      }
    }
    if (!found) throw std::runtime_error("no deep two-arm contact pose found");
    noise = 0.1;
  }
  itu::JointMap tgt = base, prev, sent;
  std::vector<double> t_avoid, t_gate, t_total;
  std::vector<double> allocs;
  std::size_t changed = 0, held = 0;
  using clk = std::chrono::steady_clock;
  for (std::size_t n = 0; n < frames; ++n) {
    for (const auto& j : m.joints()) {
      if (!is_ik(j)) continue;
      const double v = base[j] + 0.85 * (tgt[j] - base[j]) + noise * (uniform() - 0.5);
      tgt[j] = std::min(std::max(v, lim[j].first), lim[j].second);
    }
    const std::uint64_t a0 = g_allocs.load();
    const auto t0 = clk::now();
    const auto [out, stalled] = itu::avoid_arms(m, tgt, prev, cfg, lim);
    const auto t1 = clk::now();
    const itu::JointMap& from = sent.empty() ? out : sent;
    itu::JointMap cand = from;
    for (const auto& [j, v] : out) cand[j] = v;
    const itu::GateResult g = itu::gate_check(m, from, cand, 0.005);
    const auto t2 = clk::now();
    allocs.push_back(static_cast<double>(g_allocs.load() - a0) * 1e-6);  // print_us scales by 1e6
    changed += out != tgt;
    held += !g.held.empty();
    for (const auto& [j, v] : out) prev[j] = v;
    sent = g.pose;
    t_avoid.push_back(std::chrono::duration<double>(t1 - t0).count());
    t_gate.push_back(std::chrono::duration<double>(t2 - t1).count());
    t_total.push_back(std::chrono::duration<double>(t2 - t0).count());
  }
  std::printf("self-collision robot=%s%s frames=%zu max_iters=%d avoided=%zu gate_held=%zu\n", robot.c_str(),
              stress ? " STRESS(both arms deep)" : "", frames, cfg.max_iters, changed, held);
  print_us("avoid", t_avoid);
  print_us("gate", t_gate);
  print_us("total", t_total);
  print_us("allocs", allocs);  // operator new calls per frame (avoid + gate), not microseconds
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  std::string config, replay, mode = "analytic", sc_robot;
  std::size_t frames = 10000;
  bool frames_set = false, stress = false;
  int max_iters = -1;
  for (int k = 1; k < argc; ++k) {
    const std::string a = argv[k];
    if (a == "--self-collision" && k + 1 < argc) {
      sc_robot = argv[++k];
    } else if (a == "--stress") {
      stress = true;
    } else if (a == "--max-iters" && k + 1 < argc) {
      max_iters = std::stoi(argv[++k]);
    } else if (a == "--config" && k + 1 < argc) {
      config = argv[++k];
    } else if (a == "--replay" && k + 1 < argc) {
      replay = argv[++k];
    } else if (a == "--frames" && k + 1 < argc) {
      frames = std::stoul(argv[++k]);
      frames_set = true;
    } else if (a == "--mode" && k + 1 < argc) {
      mode = argv[++k];
    } else {
      std::cerr << "usage: itu_bench_pipeline --config CFG --replay REPLAY.jsonl [--frames N]"
                   " [--mode analytic|numik] | --self-collision ROBOT [--frames N] [--stress] [--max-iters N]\n";
      return 2;
    }
  }
  if (!sc_robot.empty()) {
    if (frames_set && frames == 0) {
      std::cerr << "error: --frames must be > 0\n";
      return 2;
    }
    try {
      return bench_self_collision(sc_robot, frames_set ? frames : 300, stress, max_iters);
    } catch (const std::exception& e) {
      std::cerr << "error: " << e.what() << "\n";
      return 1;
    }
  }
  if (config.empty() || replay.empty() || frames == 0) {
    std::cerr << "usage: itu_bench_pipeline --config CFG --replay REPLAY.jsonl [--frames N]"
                 " [--mode analytic|numik]\n";
    return 2;
  }
  itu::set_log_sink([](itu::LogLevel, std::string_view) {});  // no I/O in the timed loop
  try {
    const YAML::Node cfg = itu::load_config(config);
    const itu::ReplayData src = itu::load_replay(replay);
    std::vector<const itu::ReplayItem*> pool;
    for (const auto& it : src.items)
      if (it.kind == itu::ReplayItem::Kind::Frame) pool.push_back(&it);
    if (pool.empty()) {
      std::cerr << "error: " << replay << " has no frames\n";
      return 2;
    }
    const double dt = 1.0 / 30.0;
    itu::ReplayData data;
    data.items.reserve(frames);
    for (std::size_t n = 0; n < frames; ++n) {
      itu::ReplayItem it = *pool[n % pool.size()];
      it.t = it.raw_t = static_cast<double>(n) * dt;
      it.frame.frame.timestamp = it.t;
      it.frame.frame_id = n;
      data.items.push_back(std::move(it));
    }
    std::vector<double> step_s;
    step_s.reserve(frames);
    itu::ReplayRunOptions opt;
    opt.publisher_kind = "mock";  // offline benchmark: CapturePublisher, nothing driven
    opt.frame_step_seconds = &step_s;
#ifdef ITU_HAVE_NUMIK
    std::unique_ptr<itu::RobotModel> robot;
    if (mode == "numik") {
      robot = std::make_unique<itu::RobotModel>(itu::robot_config_from_yaml(cfg["robot"]));
      opt.ik_solver = robot.get();
    }
#endif
    if (mode != "analytic" && opt.ik_solver == nullptr) {
      std::cerr << "error: --mode " << mode << " needs a build with ITU_BUILD_NUMIK\n";
      return 2;
    }
    const auto records = itu::run_lockstep_replay(cfg, data, opt);
    std::size_t cmd = 0;
    for (const auto& r : records) cmd += r.stage == "cmd";

    const auto max_it = std::max_element(step_s.begin(), step_s.end());
    std::vector<double> s = step_s;
    std::sort(s.begin(), s.end());
    auto pct = [&](double p) {
      const auto idx = static_cast<std::size_t>(p * static_cast<double>(s.size() - 1) + 0.5);
      return s[idx] * 1e6;
    };
    double sum = 0.0;
    for (double x : s) sum += x;
    std::printf(
        "mode=%s frames=%zu cmd=%zu  on_frame us: p50=%.1f p95=%.1f p99=%.1f max=%.1f (frame %td) mean=%.1f\n",
        mode.c_str(), s.size(), cmd, pct(0.50), pct(0.95), pct(0.99), s.back() * 1e6, max_it - step_s.begin(),
        sum / static_cast<double>(s.size()) * 1e6);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
}
