// itu_bench_pipeline — control-step perf baseline (APP_LOOP_AND_IPC.md §7 P4.4):
// ControlPipeline::on_frame (smoother -> align -> retarget -> filter ->
// safety.update) timed per frame over N lockstep frames (no I/O in the loop).
//
//   itu_bench_pipeline --config config/default.yaml \
//       --replay tests/fixtures/arm_circle.jsonl [--frames 10000]
//
// The replay's frames are tiled (re-stamped at 1/fps spacing) up to --frames.
#include "itu/config.hpp"
#include "itu/log.hpp"
#include "itu/replay_runner.hpp"
#include "itu/replay_source.hpp"
#ifdef ITU_HAVE_NUMIK
#include "itu/robot_model.hpp"
#endif

#include <algorithm>
#include <cstdio>
#include <exception>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

int main(int argc, char** argv) {
  std::string config, replay, mode = "analytic";
  std::size_t frames = 10000;
  for (int k = 1; k < argc; ++k) {
    const std::string a = argv[k];
    if (a == "--config" && k + 1 < argc) config = argv[++k];
    else if (a == "--replay" && k + 1 < argc) replay = argv[++k];
    else if (a == "--frames" && k + 1 < argc) frames = std::stoul(argv[++k]);
    else if (a == "--mode" && k + 1 < argc) mode = argv[++k];
    else {
      std::cerr << "usage: itu_bench_pipeline --config CFG --replay REPLAY.jsonl [--frames N]"
                   " [--mode analytic|numik]\n";
      return 2;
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
