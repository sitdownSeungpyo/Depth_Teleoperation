// itu_replay — C++ E2E runner (APP_LOOP_AND_IPC.md §3.1, §5.7). Same flags and
// output format as cpp/tools/e2e/run_reference.py:
//
//   itu_replay --lockstep --config config/default.yaml \
//       --replay tests/fixtures/arm_circle.jsonl --out build/e2e/arm_circle.cpp.jsonl \
//       [--mode analytic] [--publisher-kind mock] [--feedback none|zeros] \
//       [--deadman-script] [--proc-delay 0.0] [--log-level ERROR]
//
// Compare the lockstep output with `python cpp/tools/e2e/compare.py ref.jsonl cpp.jsonl`.
//
// Threaded mode (§5.4/§5.6, AppRunner; the output is not compared, no --out):
//
//   itu_replay --realtime --config CFG --replay REPLAY.jsonl
//       [--publisher mock|udp|mujoco] [--udp-host H] [--udp-port P]
//       [--duration S] [--loop] [--deadman-script] [--allow-no-deadman] [--log-level L]
//
//   The replay is paced on the wall clock (ReplaySource Realtime; --loop
//   repeats it, for soaks), the watchdog runs on its own thread, and the run
//   ends at the end of the replay, after --duration, or on Ctrl+C / Ctrl+Break
//   (SetConsoleCtrlHandler on Windows, SIGINT/SIGTERM elsewhere; the handler
//   only sets an atomic flag). Closing the console window / logoff / shutdown
//   (Windows) also set the flag, and the handler then blocks <= 4 s until the
//   ordered shutdown is done (Windows kills the process when it returns).
//   Prints one summary line to stdout (..., deadman=required|off).
//   Deadman: a replay with deadman/estop/reset events, or --deadman-script,
//   needs the deadman (scripted by those events). Without them, sim publishers
//   (mock, mujoco) run without a deadman (loud warning); a non-sim publisher
//   (udp) still requires it — nothing moves — unless --allow-no-deadman is
//   given (bench only; loud warning).
//   --publisher udp needs an explicit --udp-host (the config default may be a
//   robot address); --udp-port defaults to publisher.udp.port (else 9000).
//   --publisher mujoco only when built with ITU_BUILD_NUMIK (model:
//   publisher.mujoco.model_path, default ./models/ubp.xml).
//
// Exit codes:
//   0  ok. Realtime: end of replay, --duration or Ctrl+C — also when the safety
//      layer latched an E-stop on the way (the summary line says estopped=...).
//   1  any other error (e.g. the publisher failed to start).
//   2  usage / bad config / bad replay (file missing, bad header, no frames), or
//      more than 1 % malformed replay lines (§6, reported after the run).
//   3  realtime only: the control thread threw; E-stop("control error: ...")
//      was latched and the shutdown still ran in order.
#include "itu/app_runner.hpp"
#include "itu/config.hpp"
#include "itu/log.hpp"
#include "itu/mock_publisher.hpp"
#include "itu/replay_runner.hpp"
#include "itu/replay_source.hpp"
#include "itu/stop_signal.hpp"
#include "itu/udp_publisher.hpp"
#ifdef ITU_HAVE_NUMIK
#include "itu/mujoco_publisher.hpp"
#endif

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <csignal>
#endif

#include <atomic>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace {

void usage(std::ostream& o) {
  o << "usage: itu_replay [--lockstep] --config CFG --replay REPLAY.jsonl --out OUT.jsonl\n"
       "                  [--mode analytic] [--publisher-kind KIND] [--feedback none|zeros]\n"
       "                  [--deadman-script] [--proc-delay S] [--log-level DEBUG|INFO|WARNING|ERROR]\n"
       "       itu_replay --realtime --config CFG --replay REPLAY.jsonl\n"
       "                  [--publisher mock|udp|mujoco] [--udp-host H] [--udp-port P]\n"
       "                  [--duration S] [--loop] [--deadman-script] [--log-level L]\n";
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

bool parse_double(const std::string& v, double& out) {
  try {
    std::size_t used = 0;
    out = std::stod(v, &used);
    return used == v.size();
  } catch (const std::exception&) {
    return false;
  }
}

bool parse_int(const std::string& v, int& out) {
  try {
    std::size_t used = 0;
    out = std::stoi(v, &used);
    return used == v.size();
  } catch (const std::exception&) {
    return false;
  }
}

// Set by the console/signal handler; AppRunner::run polls flag() every 10 ms.
// main() marks the shutdown done once the runner is destroyed (console close).
itu::StopSignal g_stop;

#ifdef _WIN32
BOOL WINAPI on_console_ctrl(DWORD type) {
  // C / BREAK: set the flag only. CLOSE / LOGOFF / SHUTDOWN: set it and wait
  // (<= 4 s) for the ordered shutdown, since returning lets Windows kill us.
  return itu::handle_console_ctrl(type, g_stop) ? TRUE : FALSE;
}
void install_stop_handler() { SetConsoleCtrlHandler(on_console_ctrl, TRUE); }
#else
extern "C" void on_stop_signal(int) { g_stop.request(); }  // async-signal-safe store only
void install_stop_handler() {
  std::signal(SIGINT, on_stop_signal);
  std::signal(SIGTERM, on_stop_signal);
}
#endif

// Marks the shutdown done on every exit path of a realtime main(), after the
// runner (declared in a narrower scope) is gone.
struct ShutdownDoneGuard {
  bool active = false;
  ~ShutdownDoneGuard() {
    if (active) {
      std::cout.flush();
      std::cerr.flush();
      g_stop.mark_shutdown_done();
    }
  }
};

struct RealtimeArgs {
  std::string publisher = "mock";
  std::string udp_host;
  std::optional<int> udp_port;
  std::optional<double> duration_s;
  bool loop = false;
  bool allow_no_deadman = false;
};

// cfg["publisher"][a][b]; an undefined node when any level is missing.
YAML::Node pub_node(const YAML::Node& cfg, const char* a, const char* b = nullptr) {
  const YAML::Node p = cfg["publisher"];
  if (!p || !p.IsMap()) return YAML::Node(YAML::NodeType::Undefined);
  const YAML::Node n = p[a];
  if (b == nullptr) return n;
  if (!n || !n.IsMap()) return YAML::Node(YAML::NodeType::Undefined);
  return n[b];
}

// app/main.py::_build_publisher for mock / udp / mujoco.
std::unique_ptr<itu::Publisher> build_publisher(const YAML::Node& cfg, const RealtimeArgs& ra) {
  int rate_hz = 100;
  if (const YAML::Node r = pub_node(cfg, "rate_hz"); r && !r.IsNull()) rate_hz = r.as<int>();
  if (rate_hz <= 0) throw std::invalid_argument("publisher.rate_hz must be > 0");
  if (ra.publisher == "mock") {
    std::optional<std::string> log_path;
    if (const YAML::Node lp = pub_node(cfg, "log_path"); lp && lp.IsScalar() && !lp.as<std::string>().empty())
      log_path = lp.as<std::string>();
    // Bounded history: a long realtime soak must not grow without limit.
    return std::make_unique<itu::MockPublisher>(rate_hz, 1000, log_path);
  }
  if (ra.publisher == "udp") {
    int port = 9000;
    if (const YAML::Node p = pub_node(cfg, "udp", "port"); p && !p.IsNull()) port = p.as<int>();
    if (ra.udp_port) port = *ra.udp_port;
    return std::make_unique<itu::UdpPublisher>(ra.udp_host, port, rate_hz);
  }
#ifdef ITU_HAVE_NUMIK
  if (ra.publisher == "mujoco") {
    std::string model = "./models/ubp.xml";
    if (const YAML::Node m = pub_node(cfg, "mujoco", "model_path"); m && m.IsScalar())
      model = m.as<std::string>();
    return std::make_unique<itu::MuJoCoPublisher>(model, rate_hz, false);
  }
#endif
  throw std::invalid_argument("unknown publisher: " + ra.publisher);
}

int run_realtime(const YAML::Node& cfg, itu::ReplayData data, const RealtimeArgs& ra,
                 bool deadman_script) {
  bool has_events = false;
  for (const auto& it : data.items)
    if (it.kind == itu::ReplayItem::Kind::Event) has_events = true;
  const itu::ReplayStats stats = data.stats;

  itu::AppConfig ac;
  ac.cfg = cfg;
  ac.publisher_kind = ra.publisher;
  ac.with_hotkey = has_events || deadman_script;  // the lockstep runner's rule
  ac.allow_no_deadman = ra.allow_no_deadman;  // non-sim publishers only (AppConfig)
  ac.stop_at_end_of_source = true;

  std::unique_ptr<itu::Publisher> pub;
  try {
    pub = build_publisher(cfg, ra);
  } catch (const std::invalid_argument& e) {
    std::cerr << "error: publisher: " << e.what() << "\n";
    return 2;
  } catch (const YAML::Exception& e) {
    std::cerr << "error: config: " << e.what() << "\n";
    return 2;
  }
  itu::ReplaySource* replay = nullptr;
  std::unique_ptr<itu::AppRunner> runner;
  try {
    runner = std::make_unique<itu::AppRunner>(
        std::move(ac), std::move(pub), [&](std::function<void()> on_overflow) {
          auto src = std::make_unique<itu::ReplaySource>(
              std::move(data), itu::ReplaySource::Pacing::Realtime, std::move(on_overflow),
              ra.loop);
          replay = src.get();
          return src;
        });
  } catch (const std::invalid_argument& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 2;
  } catch (const std::runtime_error& e) {
    std::cerr << "error: config: " << e.what() << "\n";
    return 2;
  }

  const bool deadman = runner->deadman_required();
  const itu::AppRunResult r = runner->run(&g_stop.flag(), ra.duration_s);
  const std::uint64_t dropped = replay->frames_dropped();
  runner.reset();  // every thread is joined before main's log sink goes away
  std::cout << "realtime: stop=" << itu::to_string(r.reason) << " frames=" << r.stats.frames
            << " cmds=" << r.stats.cmds << " events=" << r.stats.events << " dropped=" << dropped
            << " source_timeouts=" << r.stats.source_timeouts << " wakeups=" << r.stats.wakeups
            << " estopped=" << (r.estopped ? "true" : "false")
            << " deadman=" << (deadman ? "required" : "off") << std::endl;
  if (r.reason == itu::StopReason::ControlError) {
    std::cerr << "error: control thread: " << r.error << "\n";
    return 3;
  }
  if (stats.malformed_exceeds_limit()) {
    std::cerr << "error: " << stats.malformed << " of " << stats.data_lines
              << " replay lines malformed (> 1 %)\n";
    return 2;
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  std::string config, replay, out, mode = "analytic", feedback = "none", log_level = "ERROR";
  itu::ReplayRunOptions opt;
  RealtimeArgs ra;
  bool realtime = false, lockstep_flag = false, lockstep_only = false, realtime_only = false;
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
      lockstep_flag = true;
    } else if (a == "--realtime") {
      realtime = true;
    } else if (a == "--config") {
      ok = value(config);
    } else if (a == "--replay") {
      ok = value(replay);
    } else if (a == "--out") {
      ok = value(out);
      lockstep_only = true;
    } else if (a == "--mode") {
      ok = value(mode);
    } else if (a == "--publisher-kind") {
      ok = value(opt.publisher_kind);
      lockstep_only = true;
    } else if (a == "--feedback") {
      ok = value(feedback);
      lockstep_only = true;
    } else if (a == "--deadman-script") {
      opt.deadman_script = true;
    } else if (a == "--log-level") {
      ok = value(log_level);
    } else if (a == "--proc-delay") {
      ok = value(v) && parse_double(v, opt.proc_delay);
      lockstep_only = true;
    } else if (a == "--publisher") {
      ok = value(ra.publisher);
      realtime_only = true;
    } else if (a == "--udp-host") {
      ok = value(ra.udp_host);
      realtime_only = true;
    } else if (a == "--udp-port") {
      int p = 0;
      ok = value(v) && parse_int(v, p);
      ra.udp_port = p;
      realtime_only = true;
    } else if (a == "--duration") {
      double d = 0.0;
      ok = value(v) && parse_double(v, d) && d > 0.0;
      ra.duration_s = d;
      realtime_only = true;
    } else if (a == "--loop") {
      ra.loop = true;
      realtime_only = true;
    } else if (a == "--allow-no-deadman") {
      ra.allow_no_deadman = true;
      realtime_only = true;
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
  bool bad = config.empty() || replay.empty() || mode != "analytic" ||
             (feedback != "none" && feedback != "zeros") || !parse_level(log_level, min_level);
  if (realtime) {
    if (lockstep_flag || lockstep_only) {
      std::cerr << "itu_replay: --lockstep/--out/--publisher-kind/--feedback/--proc-delay are "
                   "lockstep-only\n";
      bad = true;
    }
    bool known = ra.publisher == "mock" || ra.publisher == "udp";
#ifdef ITU_HAVE_NUMIK
    known = known || ra.publisher == "mujoco";
#endif
    if (!known) {
      std::cerr << "itu_replay: --publisher " << ra.publisher << " is not available"
#ifndef ITU_HAVE_NUMIK
                << " (mujoco needs ITU_BUILD_NUMIK)"
#endif
                << "\n";
      bad = true;
    }
    if (ra.publisher == "udp" && ra.udp_host.empty()) {
      std::cerr << "itu_replay: --publisher udp needs an explicit --udp-host\n";
      bad = true;
    }
  } else {
    if (realtime_only) {
      std::cerr << "itu_replay: --publisher/--udp-*/--duration/--loop need --realtime\n";
      bad = true;
    }
    bad = bad || out.empty();
  }
  if (bad) {
    usage(std::cerr);
    return 2;
  }
  // Realtime: install the Ctrl+C handler before any loading, so an early Ctrl+C
  // also ends in the ordered shutdown (run() sees the flag at once).
  ShutdownDoneGuard shutdown_done;
  if (realtime) {
    install_stop_handler();
    shutdown_done.active = true;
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
    if (realtime) return run_realtime(cfg, std::move(data), ra, opt.deadman_script);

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
