// itu_replay — C++ E2E runner (APP_LOOP_AND_IPC.md §3.1, §5.7). Same flags and
// output format as cpp/tools/e2e/run_reference.py:
//
//   itu_replay --lockstep --config config/default.yaml \
//       --replay tests/fixtures/arm_circle.jsonl --out build/e2e/arm_circle.cpp.jsonl \
//       [--mode analytic] [--publisher-kind mock] [--feedback none|zeros] \
//       [--deadman-script] [--proc-delay 0.0] [--log-level ERROR]
//
// Lockstep (deterministic, single thread, virtual clock) is the only mode in
// P4.4; the threaded --realtime runner is P4.5. Compare the output with
// `python cpp/tools/e2e/compare.py ref.jsonl cpp.jsonl`.
//
// Exit codes: 0 ok; 2 usage / bad config / bad replay (file missing, bad
// header, no frames) or more than 1 % malformed replay lines (§6, reported after
// the output is written); 1 any other error.
#include "itu/config.hpp"
#include "itu/log.hpp"
#include "itu/replay_runner.hpp"
#include "itu/replay_source.hpp"

#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

namespace {

void usage(std::ostream& o) {
  o << "usage: itu_replay [--lockstep] --config CFG --replay REPLAY.jsonl --out OUT.jsonl\n"
       "                  [--mode analytic] [--publisher-kind KIND] [--feedback none|zeros]\n"
       "                  [--deadman-script] [--proc-delay S] [--log-level DEBUG|INFO|WARNING|ERROR]\n";
}

bool parse_level(const std::string& s, itu::LogLevel& out) {
  if (s == "DEBUG") out = itu::LogLevel::Debug;
  else if (s == "INFO") out = itu::LogLevel::Info;
  else if (s == "WARNING" || s == "WARN") out = itu::LogLevel::Warn;
  else if (s == "ERROR") out = itu::LogLevel::Error;
  else return false;
  return true;
}

const char* level_name(itu::LogLevel l) {
  switch (l) {
    case itu::LogLevel::Debug: return "DEBUG";
    case itu::LogLevel::Info: return "INFO";
    case itu::LogLevel::Warn: return "WARNING";
    case itu::LogLevel::Error: return "ERROR";
  }
  return "?";
}

}  // namespace

int main(int argc, char** argv) {
  std::string config, replay, out, mode = "analytic", feedback = "none", log_level = "ERROR";
  itu::ReplayRunOptions opt;
  const std::vector<std::string> args(argv + 1, argv + argc);
  for (std::size_t k = 0; k < args.size(); ++k) {
    const std::string& a = args[k];
    auto value = [&](std::string& dst) -> bool {
      if (k + 1 >= args.size()) return false;
      dst = args[++k];
      return true;
    };
    std::string v;
    bool ok = true;
    if (a == "--lockstep") {
    } else if (a == "--config") ok = value(config);
    else if (a == "--replay") ok = value(replay);
    else if (a == "--out") ok = value(out);
    else if (a == "--mode") ok = value(mode);
    else if (a == "--publisher-kind") ok = value(opt.publisher_kind);
    else if (a == "--feedback") ok = value(feedback);
    else if (a == "--deadman-script") opt.deadman_script = true;
    else if (a == "--log-level") ok = value(log_level);
    else if (a == "--proc-delay") {
      ok = value(v);
      if (ok) {
        try {
          std::size_t used = 0;
          opt.proc_delay = std::stod(v, &used);
          ok = used == v.size();
        } catch (const std::exception&) {
          ok = false;
        }
      }
    } else if (a == "-h" || a == "--help") {
      usage(std::cout);
      return 0;
    } else {
      ok = false;
    }
    if (!ok) {
      std::cerr << "itu_replay: bad argument: " << a << "\n";
      usage(std::cerr);
      return 2;
    }
  }
  itu::LogLevel min_level{};
  if (config.empty() || replay.empty() || out.empty() || mode != "analytic" ||
      (feedback != "none" && feedback != "zeros") || !parse_level(log_level, min_level)) {
    usage(std::cerr);
    return 2;
  }
  opt.feedback_zeros = feedback == "zeros";
  itu::set_log_sink([min_level](itu::LogLevel l, std::string_view msg) {
    if (static_cast<int>(l) >= static_cast<int>(min_level))
      std::cerr << level_name(l) << " itu: " << msg << "\n";
  });

  try {
    YAML::Node cfg;
    try {
      cfg = itu::load_config(config);
    } catch (const std::exception& e) {
      std::cerr << "error: config: " << e.what() << "\n";
      return 2;
    }
    itu::ReplayData data;
    try {
      data = itu::load_replay(replay);
    } catch (const itu::ReplayError& e) {
      std::cerr << "error: " << e.what() << "\n";
      return 2;
    }
    std::vector<itu::E2ERecord> records;
    try {
      records = itu::run_lockstep_replay(cfg, data, opt);
    } catch (const std::invalid_argument& e) {
      std::cerr << "error: " << e.what() << "\n";
      return 2;
    } catch (const std::runtime_error& e) {
      std::cerr << "error: " << e.what() << "\n";
      return 2;
    }

    const std::filesystem::path out_path(out);
    if (out_path.has_parent_path()) std::filesystem::create_directories(out_path.parent_path());
    std::ofstream f(out_path, std::ios::binary);
    if (!f) {
      std::cerr << "error: cannot write " << out << "\n";
      return 1;
    }
    for (const auto& r : records) f << itu::render_record(r) << '\n';
    f.close();
    if (!f) {
      std::cerr << "error: write failed: " << out << "\n";
      return 1;
    }
    std::cout << out << ": " << records.size() << " records\n";
    if (data.stats.malformed_exceeds_limit()) {
      std::cerr << "error: " << data.stats.malformed << " of " << data.stats.data_lines
                << " replay lines malformed (> 1 %)\n";
      return 2;
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
}
