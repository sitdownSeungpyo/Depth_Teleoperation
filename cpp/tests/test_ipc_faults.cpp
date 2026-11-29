// IpcFrameSource vs the fake Python sidecar (APP_LOOP_AND_IPC.md §4.6-§4.9, §7
// P5.2). Every test spawns `python -m itu_sidecar --fake-from <fixture> --fault ...`
// on 127.0.0.1 and checks: state transitions, session loss -> handler (E-stop in
// AppRunner) or not, detection within the §4.6 bounds, no automatic respawn, and
// that no sidecar process (spawned launcher or the interpreter pid from HELLO)
// outlives its session.
//
// Python: ITU_IPC_PYTHON (CMake: the E2E interpreter, ITU_E2E_PYTHON); stdlib only.
#include "itu/app_runner.hpp"
#include "itu/config.hpp"
#include "itu/interpolating_publisher.hpp"
#include "itu/ipc_frame_source.hpp"
#include "itu/ipc_protocol.hpp"
#include "itu/mock_publisher.hpp"

#include "log_capture.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#else
#include <signal.h>
#endif

namespace {

using itu::IpcFrameSource;
using itu::IpcSourceConfig;
using itu::LogLevel;
using itu::SourceState;
using itu::test_support::LogCapture;

const std::string kRepo = GOLDEN_REPO_ROOT;
#ifdef ITU_IPC_PYTHON
const std::string kPython = ITU_IPC_PYTHON;
#else
const std::string kPython;
#endif
const std::string kFixture = kRepo + "/tests/fixtures/arm_circle.jsonl";

double now_s() { return itu::perf_now_seconds(); }

bool wait_for(const std::function<bool()>& pred, double timeout_s) {
  const double end = now_s() + timeout_s;
  while (now_s() < end) {
    if (pred()) return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  return pred();
}

bool process_gone(std::uint32_t pid) {
  if (pid == 0) return true;
#ifdef _WIN32
  HANDLE h = OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
  if (h == nullptr) return true;  // no such process
  const bool gone = WaitForSingleObject(h, 0) == WAIT_OBJECT_0;
  CloseHandle(h);
  return gone;
#else
  return ::kill(static_cast<pid_t>(pid), 0) != 0;
#endif
}

std::string sidecar_cmd(const std::vector<std::string>& faults,
                        const std::string& fixture = kFixture) {
  std::string c = "\"" + kPython + "\" -m itu_sidecar --fake-from \"" + fixture + "\"";
  for (const auto& f : faults) c += " --fault " + f;
  return c;
}

IpcSourceConfig test_config(const std::vector<std::string>& faults) {
  IpcSourceConfig c;
  c.sidecar_cmd = sidecar_cmd(faults);
  c.working_dir = kRepo;
  c.ready_timeout_s = 20.0;  // python start-up on a loaded CI box
  c.heartbeat_timeout_s = 1.0;
  c.image_w = 8;
  c.image_h = 6;
  c.capture_fps = 30.0;
  return c;
}

struct LossLog {
  std::mutex m;
  std::vector<std::pair<double, std::string>> v;
  void add(const std::string& r) {
    std::lock_guard<std::mutex> lk(m);
    v.emplace_back(now_s(), r);
  }
  std::size_t size() {
    std::lock_guard<std::mutex> lk(m);
    return v.size();
  }
  std::pair<double, std::string> first() {
    std::lock_guard<std::mutex> lk(m);
    return v.empty() ? std::pair<double, std::string>{0.0, ""} : v.front();
  }
};

bool contains(const std::string& s, const std::string& needle) {
  return s.find(needle) != std::string::npos;
}

class IpcFaults : public ::testing::Test {
 protected:
  void SetUp() override {
    if (kPython.empty()) {
      const char* req = std::getenv("ITU_REQUIRE_GOLDEN");
      if (req != nullptr && std::string(req) == "1")
        FAIL() << "no Python for the sidecar (configure with ITU_E2E_PYTHON)";
      GTEST_SKIP() << "no Python for the sidecar (ITU_IPC_PYTHON)";
    }
  }
  void TearDown() override {
    if (src_) {
      const auto spawn = src_->sidecar_pid(), hello = src_->hello_pid();
      const double t0 = now_s();
      src_.reset();
      EXPECT_LT(now_s() - t0, 4.0) << "stop() must be bounded (BYE + drain + exit wait)";
      EXPECT_TRUE(process_gone(spawn)) << "orphan sidecar launcher pid " << spawn;
      EXPECT_TRUE(process_gone(hello)) << "orphan sidecar interpreter pid " << hello;
    }
  }

  IpcFrameSource& make(const std::vector<std::string>& faults,
                       const std::function<void(IpcSourceConfig&)>& tweak = {}) {
    IpcSourceConfig c = test_config(faults);
    if (tweak) tweak(c);
    src_ = std::make_unique<IpcFrameSource>(c);
    src_->set_session_loss_handler([this](const std::string& r) { losses_.add(r); });
    src_->start();
    return *src_;
  }

  // Frames delivered within `seconds`.
  std::vector<itu::FrameItem> collect(double seconds) {
    std::vector<itu::FrameItem> out;
    const double end = now_s() + seconds;
    while (now_s() < end) {
      if (auto f = src_->next_frame(0.02)) out.push_back(std::move(*f));
    }
    return out;
  }

  // Load-tolerant collection: frames until `done(frames)` holds or `timeout_s` passes
  // (a fixed window under-counts when the box is busy, e.g. a parallel build).
  std::vector<itu::FrameItem> collect_until(
      const std::function<bool(const std::vector<itu::FrameItem>&)>& done,
      double timeout_s = kCollectTimeoutS) {
    std::vector<itu::FrameItem> out;
    const double end = now_s() + timeout_s;
    while (!done(out) && now_s() < end) {
      if (auto f = src_->next_frame(0.02)) out.push_back(std::move(*f));
    }
    return out;
  }
  std::vector<itu::FrameItem> collect_n(std::size_t n, double timeout_s = kCollectTimeoutS) {
    return collect_until([n](const auto& v) { return v.size() >= n; }, timeout_s);
  }
  static constexpr double kCollectTimeoutS = 15.0;

  // Lost + handler once + the process (both pids) gone.
  void expect_session_loss(IpcFrameSource& s, const std::string& reason_part, double timeout_s) {
    ASSERT_TRUE(s.wait_state(SourceState::Lost, timeout_s))
        << "state " << static_cast<int>(s.state()) << ", loss: " << s.stats().last_loss_reason;
    ASSERT_EQ(losses_.size(), 1u);
    EXPECT_TRUE(contains(losses_.first().second, reason_part)) << losses_.first().second;
    // Lost is published at the loss; the process cleanup follows (bounded).
    EXPECT_TRUE(wait_for([&] { return process_gone(s.sidecar_pid()); }, 3.0));
    EXPECT_TRUE(wait_for([&] { return process_gone(s.hello_pid()); }, 3.0));
    EXPECT_EQ(s.stats().in_flight, 0u) << "session end clears every credit";
    EXPECT_FALSE(s.next_frame(0.0).has_value()) << "no frame of a dead session reaches control";
  }

  LogCapture log_;  // first: outlives the source's threads
  LossLog losses_;
  std::unique_ptr<IpcFrameSource> src_;
};

TEST_F(IpcFaults, HappyPathDeliversSkeletonsAndShutsDownInOrder) {
  auto& s = make({});
  ASSERT_TRUE(s.wait_state(SourceState::Ready, 20.0)) << s.stats().last_loss_reason;
  EXPECT_EQ(s.session_id(), 1u);
  EXPECT_NE(s.hello_pid(), 0u);
  const double t0 = now_s();
  const auto frames = collect_until(
      [&](const auto& v) { return v.size() >= 20 && s.stats().heartbeats_rx > 3; });
  ASSERT_GE(frames.size(), 20u);
  std::uint64_t prev = 0;
  for (const auto& f : frames) {
    ASSERT_FALSE(f.no_body);
    EXPECT_GT(f.frame_id, prev) << "no reordering";
    prev = f.frame_id;
    ASSERT_EQ(f.frame.keypoints.count("right_wrist"), 1u);
    EXPECT_DOUBLE_EQ(f.frame.confidence.at("right_wrist"), 0.95);
    EXPECT_LE(t0 - f.frame.timestamp, 1.0) << "timestamp = our capture time";
  }
  const auto st = s.stats();
  EXPECT_LE(st.max_in_flight_seen, 2u);
  EXPECT_EQ(st.stale, 0u);
  EXPECT_GT(st.heartbeats_rx, 3u);
  EXPECT_EQ(losses_.size(), 0u);
  const auto spawn = s.sidecar_pid(), hello = s.hello_pid();
  s.stop();
  EXPECT_EQ(s.state(), SourceState::Stopped);
  EXPECT_TRUE(process_gone(spawn));
  EXPECT_TRUE(process_gone(hello));
  EXPECT_EQ(losses_.size(), 0u) << "an ordered shutdown is not a session loss";
  EXPECT_EQ(log_.count(LogLevel::Info, "session closed (sidecar BYE: yes)"), 1);
}

TEST_F(IpcFaults, CrashIsSessionLossAtOnceAndNotRespawned) {
  auto& s = make({"crash_after=20"});
  ASSERT_TRUE(s.wait_state(SourceState::Ready, 20.0));
  double last_frame = 0.0;
  const double deadline = now_s() + 10.0;
  while (losses_.size() == 0 && now_s() < deadline) {
    if (s.next_frame(0.02)) last_frame = now_s();
  }
  ASSERT_TRUE(wait_for([&] { return losses_.size() > 0; }, 2.0));
  EXPECT_LT(losses_.first().first - last_frame, 0.3) << "EOF detection is immediate";
  expect_session_loss(s, "sidecar", 3.0);
  // No automatic respawn (§4.9).
  std::this_thread::sleep_for(std::chrono::milliseconds(1500));
  EXPECT_EQ(s.state(), SourceState::Lost);
  EXPECT_EQ(s.session_id(), 1u);
  EXPECT_EQ(s.stats().sessions, 1u);
}

TEST_F(IpcFaults, HangAfterReadyIsKilledByTheHeartbeatWatchdog) {
  auto& s = make({"hang_after=15"});
  ASSERT_TRUE(s.wait_state(SourceState::Ready, 20.0));
  double last_frame = 0.0;
  const double deadline = now_s() + 10.0;
  while (losses_.size() == 0 && now_s() < deadline) {
    if (s.next_frame(0.02)) last_frame = now_s();
  }
  ASSERT_GT(losses_.size(), 0u);
  const double dt = losses_.first().first - last_frame;
  // The last heartbeat came <= 200 ms before the last result; timeout 1.0 s, poll 20 ms.
  EXPECT_GE(dt, 0.75);
  EXPECT_LE(dt, 1.5);
  expect_session_loss(s, "heartbeat timeout", 3.0);
}

TEST_F(IpcFaults, NoReadyBeforeTheDeadlineIsLostWithoutEstop) {
  const double t0 = now_s();
  auto& s = make({"no_ready"}, [](IpcSourceConfig& c) { c.ready_timeout_s = 2.5; });
  ASSERT_TRUE(s.wait_state(SourceState::Loading, 20.0));
  ASSERT_TRUE(s.wait_state(SourceState::Lost, 6.0));
  const double dt = now_s() - t0;
  EXPECT_GE(dt, 2.4);
  EXPECT_LE(dt, 4.5);
  EXPECT_EQ(losses_.size(), 0u) << "nothing was commanded from this session (§4.8)";
  EXPECT_TRUE(contains(s.stats().last_loss_reason, "no READY"));
  EXPECT_TRUE(wait_for([&] { return process_gone(s.sidecar_pid()); }, 3.0));
  EXPECT_TRUE(wait_for([&] { return process_gone(s.hello_pid()); }, 3.0));
}

TEST_F(IpcFaults, NoHeartbeatTimeoutBeforeReady) {
  // A GIL-blocking load: no heartbeats for 2.5 s, 5x the heartbeat timeout.
  auto& s = make({"no_heartbeat_during_load", "load_ms=2500"},
                 [](IpcSourceConfig& c) { c.heartbeat_timeout_s = 0.5; });
  ASSERT_TRUE(s.wait_state(SourceState::Ready, 20.0)) << s.stats().last_loss_reason;
  EXPECT_EQ(losses_.size(), 0u);
  EXPECT_GE(collect_n(5).size(), 5u);
}

TEST_F(IpcFaults, ExitDuringLoadIsSessionLoss) {
  auto& s = make({"exit_during_load"});
  expect_session_loss(s, "sidecar", 20.0);
}

TEST_F(IpcFaults, FatalErrorIsSessionLoss) {
  auto& s = make({"error_after=10"});
  ASSERT_TRUE(s.wait_state(SourceState::Ready, 20.0));
  expect_session_loss(s, "fatal ERROR injected", 15.0);
}

TEST_F(IpcFaults, BadMagicIsSessionLoss) {
  auto& s = make({"bad_magic_after=10"});
  ASSERT_TRUE(s.wait_state(SourceState::Ready, 20.0));
  expect_session_loss(s, "bad_magic", 15.0);
}

TEST_F(IpcFaults, SeqGapIsSessionLoss) {
  auto& s = make({"seq_gap_after=10"});
  ASSERT_TRUE(s.wait_state(SourceState::Ready, 20.0));
  expect_session_loss(s, "seq_gap", 15.0);
}

TEST_F(IpcFaults, NoBodyResultsAreUnusableFramesNotSessionLoss) {
  auto& s = make({"no_body_after=5"});
  ASSERT_TRUE(s.wait_state(SourceState::Ready, 20.0));
  const auto frames = collect_n(15);
  ASSERT_GE(frames.size(), 15u);
  EXPECT_TRUE(frames.back().no_body);
  EXPECT_EQ(s.state(), SourceState::Ready);
  EXPECT_EQ(losses_.size(), 0u);
  EXPECT_GT(s.stats().results_no_body, 5u);
}

TEST_F(IpcFaults, NonFatalErrorResultsAreUnusableFramesNotSessionLoss) {
  auto& s = make({"result_error_after=5"});
  ASSERT_TRUE(s.wait_state(SourceState::Ready, 20.0));
  const auto frames = collect_n(15);
  ASSERT_GE(frames.size(), 15u);
  EXPECT_TRUE(frames.back().no_body);
  EXPECT_EQ(s.state(), SourceState::Ready);
  EXPECT_EQ(losses_.size(), 0u);
  EXPECT_GT(s.stats().results_error, 5u);
  EXPECT_GE(log_.count(LogLevel::Warn, "sidecar frame error"), 1);
}

TEST_F(IpcFaults, NanKeypointsGetConfidenceZero) {
  auto& s = make({"nan_after=5"});
  ASSERT_TRUE(s.wait_state(SourceState::Ready, 20.0));
  const double t_ready = now_s();
  const auto frames = collect_n(15);
  const double elapsed = now_s() - t_ready;
  ASSERT_GE(frames.size(), 15u);
  const auto& f = frames.back();
  ASSERT_FALSE(f.no_body);
  EXPECT_FALSE(f.frame.keypoints.at("left_wrist").allFinite());
  EXPECT_EQ(f.frame.confidence.at("left_wrist"), 0.0);
  EXPECT_DOUBLE_EQ(f.frame.confidence.at("right_wrist"), 0.95);
  EXPECT_GT(s.stats().nonfinite_keypoints, 0u);
  EXPECT_EQ(losses_.size(), 0u);
  EXPECT_GE(log_.count(LogLevel::Warn, "non-finite keypoint 'left_wrist'"), 1);
  // Rate-limited to 1/s: at most 1 + ceil(elapsed) warnings (2 for the usual ~0.5 s).
  EXPECT_LE(log_.count(LogLevel::Warn, "non-finite keypoint"), 1 + static_cast<int>(std::ceil(elapsed)))
      << "rate-limited to 1/s over " << elapsed << " s";
}

TEST_F(IpcFaults, BadTokenIsRejectedAsConfigErrorWithoutEstop) {
  auto& s = make({"bad_token"});
  ASSERT_TRUE(s.wait_state(SourceState::Stopped, 20.0)) << static_cast<int>(s.state());
  EXPECT_GE(s.stats().rejected_hellos, 1u);
  EXPECT_EQ(losses_.size(), 0u);
  EXPECT_TRUE(process_gone(s.sidecar_pid()));
  s.request_respawn();  // config bug: no respawn
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  EXPECT_EQ(s.session_id(), 1u);
  EXPECT_GE(log_.count(LogLevel::Warn, "rejected connection: bad token"), 1);
}

TEST_F(IpcFaults, MajorMismatchIsRejectedAsConfigErrorWithoutEstop) {
  auto& s = make({"bad_version"});
  ASSERT_TRUE(s.wait_state(SourceState::Stopped, 20.0));
  EXPECT_GE(s.stats().rejected_hellos, 1u);
  EXPECT_EQ(losses_.size(), 0u);
  EXPECT_GE(log_.count(LogLevel::Warn, "rejected connection: major mismatch"), 1);
}

#ifdef _WIN32
// Raw loopback client for the stray-connection test.
SOCKET connect_to(int port) {
  SOCKET c = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons(static_cast<u_short>(port));
  a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  if (::connect(c, reinterpret_cast<sockaddr*>(&a), sizeof(a)) != 0) {
    closesocket(c);
    return INVALID_SOCKET;
  }
  return c;
}

TEST_F(IpcFaults, StrayClientsDoNotBlockTheRealSidecar) {
  auto& s = make({"connect_delay_ms=1500"});
  ASSERT_TRUE(wait_for([&] { return s.port() != 0; }, 5.0));
  const int port = s.port();
  // (1) a bad-token HELLO: rejected with HELLO_ACK{accepted:false}, then closed.
  SOCKET bad = connect_to(port);
  ASSERT_NE(bad, INVALID_SOCKET);
  const nlohmann::json hello = {{"proto", "itu-ipc"},         {"major", 1},
                                {"minor", 0},                 {"token", std::string(32, 'a')},
                                {"sidecar_version", "stray"}, {"pid", 1},
                                {"python", "x"},              {"body_backend", "x"},
                                {"hand_backend", "x"},        {"body_kind", "camera3d_model"},
                                {"caps", nlohmann::json::array()}};
  const auto hb = itu::ipc::encode_json(itu::ipc::MsgType::Hello, 0, hello);
  ASSERT_EQ(::send(bad, reinterpret_cast<const char*>(hb.data()), static_cast<int>(hb.size()), 0),
            static_cast<int>(hb.size()));
  std::vector<std::uint8_t> reply(512);
  DWORD tmo = 3000;
  setsockopt(bad, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&tmo), sizeof(tmo));
  int got = 0;
  for (int k; (k = ::recv(bad, reinterpret_cast<char*>(reply.data()) + got,
                          static_cast<int>(reply.size()) - got, 0)) > 0;)
    got += k;
  ASSERT_GT(got, 16);
  const auto ack = itu::ipc::decode_message(reply.data(), static_cast<std::size_t>(got));
  EXPECT_EQ(ack.type, itu::ipc::MsgType::HelloAck);
  EXPECT_FALSE(ack.body.at("accepted").get<bool>());
  closesocket(bad);
  // (2) a silent connection that never sends anything, held open.
  SOCKET silent = connect_to(port);
  ASSERT_NE(silent, INVALID_SOCKET);
  // (3) garbage instead of a HELLO.
  SOCKET junk = connect_to(port);
  ASSERT_NE(junk, INVALID_SOCKET);
  const char garbage[32] = "GET / HTTP/1.1\r\n\r\nxxxxxxxxxxxx";
  ::send(junk, garbage, sizeof(garbage), 0);
  // The real sidecar (connecting 1.5 s after spawn) still gets in.
  ASSERT_TRUE(s.wait_state(SourceState::Ready, 20.0)) << s.stats().last_loss_reason;
  EXPECT_GE(s.stats().rejected_hellos, 2u);
  EXPECT_EQ(losses_.size(), 0u);
  EXPECT_GE(collect_n(5).size(), 5u);
  closesocket(silent);
  closesocket(junk);
}
#endif

TEST_F(IpcFaults, SlowSidecarResultsAreStaleAndDiscarded) {
  auto& s = make({"slow_ms=150"});
  ASSERT_TRUE(s.wait_state(SourceState::Ready, 20.0));
  const auto frames = collect_until([&](const auto& v) {
    return !v.empty() || (s.stats().stale >= 8 && log_.count(LogLevel::Warn, "sidecar too slow") >= 1);
  });
  EXPECT_EQ(frames.size(), 0u) << "every result is older than max_result_age_s = 0.1 s";
  const auto st = s.stats();
  EXPECT_GE(st.stale, 8u);
  EXPECT_EQ(st.delivered, 0u);
  EXPECT_EQ(s.state(), SourceState::Ready) << "slow is not a session loss";
  EXPECT_EQ(losses_.size(), 0u);
  EXPECT_GE(log_.count(LogLevel::Warn, "sidecar too slow"), 1);
}

TEST_F(IpcFaults, StaleAfterNStopsDelivery) {
  auto& s = make({"stale_after=10"});
  ASSERT_TRUE(s.wait_state(SourceState::Ready, 20.0));
  auto frames = collect_until([&](const auto&) { return s.stats().stale >= 3; });
  for (auto& f : collect(0.2)) frames.push_back(std::move(f));
  EXPECT_GE(frames.size(), 8u);
  EXPECT_LE(frames.size(), 10u);
  EXPECT_GE(s.stats().stale, 3u);
}

TEST_F(IpcFaults, CreditsNeverLeakUnderAFloodWithDroppedResults) {
  // max_in_flight 4 + a slow sidecar: the sidecar inbox gets overwritten, so
  // "dropped" RESULTs arrive (and may overtake older results on the wire).
  auto& s = make({"slow_ms=20"}, [](IpcSourceConfig& c) {
    c.max_in_flight = 4;
    c.capture_fps = 0.0;  // the test floods instead
    c.max_result_age_s = 10.0;
  });
  ASSERT_TRUE(s.wait_state(SourceState::Ready, 20.0));
  std::atomic<bool> drain{true};
  std::thread consumer([&] {
    while (drain.load()) (void)s.next_frame(0.01);
  });
  const double end = now_s() + 5.0;
  std::uint64_t submitted = 0;
  while (now_s() < end) {
    ASSERT_TRUE(s.submit_frame(8, 6, std::vector<std::uint8_t>(8 * 6 * 3, 7)));
    ++submitted;
    // ~1 kHz without relying on the OS timer resolution (sleep_for may be 15.6 ms).
    const double next = now_s() + 0.001;
    while (now_s() < next) std::this_thread::yield();
  }
  // Flood over: every sent FRAME gets exactly one RESULT and in_flight returns to 0.
  EXPECT_TRUE(wait_for([&] { return s.stats().in_flight == 0; }, 10.0)) << s.stats().in_flight;
  EXPECT_TRUE(wait_for([&] {
    const auto st = s.stats();
    return st.results == st.frames_sent;
  }, 10.0));
  drain.store(false);
  consumer.join();
  const auto st = s.stats();
  EXPECT_GT(st.results_dropped, 0u) << "the inbox was never overwritten";
  EXPECT_GT(st.results_ok, 50u);
  // Credits were the limit: <= max_in_flight. (A "dropped" RESULT for frame k also
  // releases the frame still in inference, so 4 is rarely reached.)
  EXPECT_LE(st.max_in_flight_seen, 4u);
  EXPECT_GE(st.max_in_flight_seen, 2u);
  EXPECT_EQ(st.frames_submitted, submitted);
  EXPECT_EQ(st.results, st.results_ok + st.results_dropped);
  EXPECT_EQ(losses_.size(), 0u);
}

TEST_F(IpcFaults, CaptureToTxIsDropOldestWhenOutOfCredit) {
  auto& s = make({"slow_ms=100"}, [](IpcSourceConfig& c) {
    c.max_in_flight = 1;
    c.capture_fps = 0.0;
    c.max_result_age_s = 10.0;
  });
  ASSERT_TRUE(s.wait_state(SourceState::Ready, 20.0));
  for (int i = 0; i < 50; ++i) {
    ASSERT_TRUE(s.submit_frame(8, 6, std::vector<std::uint8_t>(8 * 6 * 3, 1)));
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  ASSERT_TRUE(wait_for([&] { return s.stats().in_flight == 0; }, 10.0));
  const auto st = s.stats();
  EXPECT_GT(st.drop_tx, 30u) << "frames replaced while waiting for the one credit";
  EXPECT_EQ(st.frames_sent + st.drop_tx, 50u);
  EXPECT_EQ(st.max_in_flight_seen, 1u);
  EXPECT_EQ(st.results, st.frames_sent);
}

TEST_F(IpcFaults, RespawnOnlyWhenRequestedAfterLoss) {
  auto& s = make({"crash_after=10"});
  ASSERT_TRUE(s.wait_state(SourceState::Ready, 20.0));
  s.request_respawn();  // Ready: no-op
  expect_session_loss(s, "sidecar", 15.0);
  const auto old_spawn = s.sidecar_pid(), old_hello = s.hello_pid();
  EXPECT_EQ(s.session_id(), 1u);
  s.request_respawn();
  ASSERT_TRUE(wait_for([&] { return s.session_id() == 2; }, 2.0));
  ASSERT_TRUE(s.wait_state(SourceState::Ready, 20.0));
  EXPECT_NE(s.sidecar_pid(), old_spawn);
  EXPECT_TRUE(process_gone(old_spawn));
  EXPECT_TRUE(process_gone(old_hello));
  EXPECT_GE(collect_n(2).size(), 2u);
  EXPECT_EQ(s.stats().sessions, 2u);
}

TEST_F(IpcFaults, DestructorWithoutStopLeavesNoOrphan) {
  auto& s = make({});
  ASSERT_TRUE(s.wait_state(SourceState::Ready, 20.0));
  // TearDown destroys it without stop() and checks both pids.
}

TEST_F(IpcFaults, LostIsPublishedAtTheLossAndAResetDuringCleanupIsQueued) {
  auto& s = make({"hang_after=10"});
  ASSERT_TRUE(s.wait_state(SourceState::Ready, 20.0));
  ASSERT_TRUE(s.wait_state(SourceState::Lost, 10.0)) << s.stats().last_loss_reason;
  const double t_lost = now_s();
  const auto old_spawn = s.sidecar_pid(), old_hello = s.hello_pid();
  s.request_respawn();  // right at the loss, i.e. (typically) during the cleanup
  ASSERT_EQ(losses_.size(), 1u);
  EXPECT_LT(t_lost - losses_.first().first, 0.1) << "Lost is not delayed by the process kill";
  // The queued respawn starts once the old process is gone, never before.
  ASSERT_TRUE(wait_for([&] { return s.session_id() == 2; }, 8.0));
  EXPECT_TRUE(process_gone(old_spawn));
  EXPECT_TRUE(process_gone(old_hello));
  ASSERT_TRUE(s.wait_state(SourceState::Ready, 20.0)) << s.stats().last_loss_reason;
  EXPECT_GE(collect_n(3).size(), 3u);
}

// N1 (trust boundary): a RESULT template with an absurd confidence and an
// absurd coordinate. Written next to the build's temp dir, fed via --fake-from.
TEST_F(IpcFaults, AbsurdConfidenceAndCoordinatesAreSanitised) {
  std::ifstream f(kFixture, std::ios::binary);
  std::string line;
  ASSERT_TRUE(static_cast<bool>(std::getline(f, line)));
  const nlohmann::json frame = nlohmann::json::parse(line);
  nlohmann::json kps = frame.at("keypoints"), conf = frame.at("confidence");
  conf["right_wrist"] = 1e6;                         // would mask zeroed keypoints
  kps["left_elbow"] = nlohmann::json::array({100.0, 1.4, 0.0});  // 100 m: not a body
  const nlohmann::json res = {
      {"status", "ok"},
      {"infer_ms", 0.0},
      {"body", {{"kind", "camera3d_model"}, {"keypoints", kps}, {"confidence", conf}}},
      {"hands", nlohmann::json::array()},
      {"error", nullptr}};
  const auto path = std::filesystem::temp_directory_path() /
                    ("itu_ipc_absurd_" + std::to_string(::testing::UnitTest::GetInstance()->random_seed()) +
                     "_" + std::to_string(static_cast<long long>(now_s() * 1e6)) + ".jsonl");
  {
    std::ofstream out(path, std::ios::binary);
    out << res.dump() << "\n";
  }
  auto& s = make({}, [&](IpcSourceConfig& c) { c.sidecar_cmd = sidecar_cmd({}, path.string()); });
  ASSERT_TRUE(s.wait_state(SourceState::Ready, 20.0)) << s.stats().last_loss_reason;
  const auto frames = collect_n(15);
  ASSERT_GE(frames.size(), 15u);
  for (const auto& fi : frames) {
    ASSERT_FALSE(fi.no_body);
    for (const auto& [name, c] : fi.frame.confidence) {
      EXPECT_GE(c, 0.0) << name;
      EXPECT_LE(c, 1.0) << name;
    }
    EXPECT_EQ(fi.frame.confidence.at("right_wrist"), 1.0);
    EXPECT_EQ(fi.frame.confidence.at("left_elbow"), 0.0);
    EXPECT_FALSE(fi.frame.keypoints.at("left_elbow").allFinite());
    EXPECT_LE(itu::numpy_mean_confidence(fi.frame), 1.0);
  }
  const auto st = s.stats();
  EXPECT_GE(st.out_of_range_keypoints, frames.size());
  EXPECT_GE(st.clamped_confidences, frames.size());
  EXPECT_EQ(losses_.size(), 0u);
  EXPECT_GE(log_.count(LogLevel::Warn, "keypoint 'left_elbow' in frame"), 1);
  EXPECT_LE(log_.count(LogLevel::Warn, "beyond 10 m"), 2) << "rate-limited to 1/s";
  EXPECT_LE(log_.count(LogLevel::Warn, "outside [0, 1]: clamped"), 2) << "rate-limited to 1/s";
  s.stop();
  std::error_code ec;
  std::filesystem::remove(path, ec);
}

#ifdef _WIN32
namespace {
SOCKET connect_loopback(int port) {
  SOCKET c = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons(static_cast<u_short>(port));
  a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  if (::connect(c, reinterpret_cast<sockaddr*>(&a), sizeof(a)) != 0) {
    closesocket(c);
    return INVALID_SOCKET;
  }
  return c;
}
// A HELLO with a wrong token from pid 1 (not our sidecar).
void send_stray_bad_hello(SOCKET c) {
  const nlohmann::json hello = {{"proto", "itu-ipc"},         {"major", 1},
                                {"minor", 0},                 {"token", std::string(32, 'a')},
                                {"sidecar_version", "stray"}, {"pid", 1},
                                {"python", "x"},              {"body_backend", "x"},
                                {"hand_backend", "x"},        {"body_kind", "camera3d_model"},
                                {"caps", nlohmann::json::array()}};
  const auto hb = itu::ipc::encode_json(itu::ipc::MsgType::Hello, 0, hello);
  ::send(c, reinterpret_cast<const char*>(hb.data()), static_cast<int>(hb.size()), 0);
}
}  // namespace

// N4: one stray bad HELLO must not turn a late / dead real sidecar into a
// config error (Stopped, no respawn): the READY deadline ends it as Lost.
TEST_F(IpcFaults, StrayBadHelloIsNotAConfigError) {
  auto& s = make({"connect_delay_ms=15000"}, [](IpcSourceConfig& c) { c.ready_timeout_s = 2.5; });
  ASSERT_TRUE(wait_for([&] { return s.port() != 0; }, 5.0));
  SOCKET bad = connect_loopback(s.port());
  ASSERT_NE(bad, INVALID_SOCKET);
  send_stray_bad_hello(bad);
  ASSERT_TRUE(s.wait_state(SourceState::Lost, 8.0)) << static_cast<int>(s.state());
  closesocket(bad);
  EXPECT_GE(s.stats().rejected_hellos, 1u);
  EXPECT_TRUE(contains(s.stats().last_loss_reason, "stray connection(s) rejected"))
      << s.stats().last_loss_reason;
  EXPECT_GE(log_.count(LogLevel::Warn, "rejected connection: bad token (pid 1, not our sidecar)"), 1);
  EXPECT_EQ(log_.count(LogLevel::Error, "config error"), 0);
  EXPECT_EQ(losses_.size(), 0u) << "nothing was commanded from this session";
  s.request_respawn();  // Lost (not Stopped): an operator reset respawns
  EXPECT_TRUE(wait_for([&] { return s.session_id() == 2; }, 8.0));
}

// N4: a burst of silent stray connections (more than the 8 pending slots)
// before the real sidecar connects does not keep it out.
TEST_F(IpcFaults, SilentStrayFloodDoesNotEvictTheRealSidecar) {
  auto& s = make({"connect_delay_ms=1500"});
  ASSERT_TRUE(wait_for([&] { return s.port() != 0; }, 5.0));
  std::vector<SOCKET> strays;
  for (int i = 0; i < 20; ++i) {
    SOCKET c = connect_loopback(s.port());
    if (c != INVALID_SOCKET) strays.push_back(c);
  }
  EXPECT_EQ(strays.size(), 20u) << "listen backlog";
  ASSERT_TRUE(s.wait_state(SourceState::Ready, 20.0)) << s.stats().last_loss_reason;
  EXPECT_EQ(losses_.size(), 0u);
  for (SOCKET c : strays) closesocket(c);
}
#endif

// N1 unit level: the sanitising rule itself (no sidecar needed).
TEST(IpcSanitize, ClampsConfidenceAndRejectsAbsurdCoordinates) {
  const nlohmann::json body = {
      {"kind", "camera3d_model"},
      {"keypoints",
       {{"a", {0.1, 0.2, 1.0}},
        {"b", {100.0, 0.0, 1.0}},
        {"c", {nullptr, 0.0, 1.0}},
        {"d", {0.0, 0.0, 1.0}},
        {"e", {0.0, -10.0, 0.0}},
        {"f", {0.0, 0.0, 1.0}}}},
      {"confidence", {{"a", 1e6}, {"b", 0.9}, {"c", 0.9}, {"d", -3.0}, {"e", 0.5}}}};
  itu::SkeletonFrame fr;
  const itu::BodySanitizeStats st = itu::camera3d_body_to_frame(body, 10.0, fr);
  EXPECT_EQ(fr.confidence.at("a"), 1.0);                // clamped
  EXPECT_TRUE(fr.keypoints.at("a").allFinite());
  EXPECT_EQ(fr.confidence.at("b"), 0.0);                // 100 m -> non-finite
  EXPECT_FALSE(fr.keypoints.at("b").allFinite());
  EXPECT_EQ(fr.confidence.at("c"), 0.0);                // null coordinate
  EXPECT_EQ(fr.confidence.at("d"), 0.0);                // negative -> clamped to 0
  EXPECT_EQ(fr.confidence.at("e"), 0.5);                // exactly at the bound: kept
  EXPECT_TRUE(fr.keypoints.at("e").allFinite());
  EXPECT_EQ(fr.confidence.at("f"), 0.0);                // missing confidence
  EXPECT_EQ(st.nonfinite, 1u);
  EXPECT_EQ(st.out_of_range, 1u);
  EXPECT_EQ(st.conf_clamped, 2u);
  EXPECT_EQ(st.first_out_of_range, "b");
  EXPECT_LE(itu::numpy_mean_confidence(fr), 1.0);
}

TEST(IpcSanitize, ConfigKeyIsReadAndValidated) {
  YAML::Node cfg;
  cfg["ipc"]["max_keypoint_abs_m"] = 4.0;
  EXPECT_EQ(itu::ipc_source_config_from_yaml(cfg).max_keypoint_abs_m, 4.0);
  EXPECT_EQ(itu::ipc_source_config_from_yaml(YAML::Node()).max_keypoint_abs_m, 10.0);
  cfg["ipc"]["max_keypoint_abs_m"] = -1.0;
  EXPECT_THROW(itu::ipc_source_config_from_yaml(cfg), std::invalid_argument);
}

// ---- P5.5: RESULT -> KeypointFrame -> SkeletonAssembler -------------------

TEST(IpcSanitize, Pixel2DAndHandsAreSanitisedIntoAKeypointFrame) {
  nlohmann::json res = {
      {"status", "ok"},
      {"body",
       {{"kind", "pixel2d"},
        {"keypoints", {{"head", {10.4, 3.5}}, {"left_wrist", {nullptr, 2.0}}}},
        {"confidence", {{"head", 1.7}, {"left_wrist", 0.9}}},
        {"wrist_image_xy", {{"left", {0.25, 0.5}}}}}},
      {"hands",
       {{{"side", "left"}, {"kind", "wrist_rel_3d"}, {"confidence", 1.2},
         {"landmarks", {{"0", {0.0, 0.0, 0.0}}, {"5", {0.01, 0.0, 0.0}}, {"tip", {0, 0, 0}}}}},
        {{"side", "right"}, {"kind", "wrist_rel_3d"}, {"confidence", 0.8},
         {"landmarks", {{"0", {nullptr, 0.0, 0.0}}}}},
        {{"side", "right"}, {"kind", "wrist_rel_3d"}, {"confidence", nullptr},
         {"landmarks", {{"0", {0.0, 0.0, 0.0}}}}},
        {{"side", "right"}, {"kind", "wrist_rel_3d"}, {"confidence", 0.8},
         {"landmarks", {{"5", {0.5, 0.0, 0.0}}}}}}}};
  itu::KeypointFrame kf;
  const itu::BodySanitizeStats st = itu::result_to_keypoint_frame(res, 10.0, kf);
  EXPECT_EQ(kf.body_kind, itu::BodyKind::Pixel2D);
  EXPECT_EQ(kf.body.at("head"), Eigen::Vector3d(10.4, 3.5, 0.0));
  EXPECT_EQ(kf.body_conf.at("head"), 1.0);       // clamped (RTMPose scores may exceed 1)
  EXPECT_EQ(kf.body_conf.at("left_wrist"), 0.0);  // null pixel
  EXPECT_TRUE(std::isnan(kf.body.at("left_wrist").x()));
  ASSERT_TRUE(kf.wrist_image_xy[0]);
  EXPECT_FALSE(kf.wrist_image_xy[1]);
  ASSERT_EQ(kf.hands.size(), 1u);  // NaN landmark, null confidence, 0.5 m landmark: dropped
  EXPECT_EQ(kf.hands[0].side, itu::HandSide::Left);
  EXPECT_EQ(kf.hands[0].confidence, 1.0);
  EXPECT_EQ(kf.hands[0].landmarks.size(), 2u);  // "tip" ignored
  EXPECT_EQ(st.nonfinite, 1u);
  EXPECT_EQ(st.conf_clamped, 1u);
  EXPECT_EQ(st.dropped_hands, 3u);
  EXPECT_FALSE(kf.operator_reacquired);  // minor-1 field absent -> false
  res["body"]["operator_reacquired"] = true;
  itu::KeypointFrame kf2;
  itu::result_to_keypoint_frame(res, 10.0, kf2);
  EXPECT_TRUE(kf2.operator_reacquired);
  res["body"]["kind"] = "voxels";
  EXPECT_THROW(itu::result_to_keypoint_frame(res, 10.0, kf), std::invalid_argument);
}

// Hand landmarks are wrist-relative: bounded by max_hand_rel_m, not max_keypoint_abs_m.
TEST(IpcSanitize, HandLandmarkBoundIsWristRelative) {
  const nlohmann::json res = {
      {"status", "ok"},
      {"body", {{"kind", "camera3d_model"}, {"keypoints", nlohmann::json::object()},
                {"confidence", nlohmann::json::object()}}},
      {"hands",
       {{{"side", "left"}, {"kind", "wrist_rel_3d"}, {"confidence", 0.9},
         {"landmarks", {{"0", {0.0, 0.0, 0.0}}, {"9", {0.0, -0.29, 0.0}}}}},
        {{"side", "right"}, {"kind", "wrist_rel_3d"}, {"confidence", 0.9},
         {"landmarks", {{"0", {0.0, 0.0, 0.0}}, {"9", {0.5, 0.0, 0.0}}}}}}}};
  itu::KeypointFrame kf;
  const itu::BodySanitizeStats st = itu::result_to_keypoint_frame(res, 10.0, kf, 0.3);
  ASSERT_EQ(kf.hands.size(), 1u);  // 0.5 m from the wrist: dropped (was within 10 m)
  EXPECT_EQ(kf.hands[0].side, itu::HandSide::Left);
  EXPECT_EQ(st.dropped_hands, 1u);
  YAML::Node cfg;
  EXPECT_EQ(itu::ipc_source_config_from_yaml(cfg).max_hand_rel_m, 0.3);
  cfg["ipc"]["max_hand_rel_m"] = 0.25;
  EXPECT_EQ(itu::ipc_source_config_from_yaml(cfg).max_hand_rel_m, 0.25);
  cfg["ipc"]["max_hand_rel_m"] = 0.0;
  EXPECT_THROW(itu::ipc_source_config_from_yaml(cfg), std::invalid_argument);
}

namespace {

// RESULT JSONL templates for the fake sidecar (it replays them in order).
std::string write_templates(const std::string& name, const std::vector<nlohmann::json>& results) {
  const auto path = std::filesystem::temp_directory_path() / ("itu_p55_" + name + ".jsonl");
  std::ofstream f(path, std::ios::binary);
  for (const auto& r : results) f << r.dump() << '\n';
  return path.string();
}

nlohmann::json pixel2d_result() {
  // An 8x6 frame: pixel keypoints inside it, scores above min_visibility.
  return {{"frame_id", 0},
          {"capture_ns", 0},
          {"infer_ms", 1.0},
          {"status", "ok"},
          {"body",
           {{"kind", "pixel2d"},
            {"keypoints",
             {{"head", {4.0, 0.6}}, {"left_shoulder", {2.2, 1.9}}, {"right_shoulder", {5.6, 2.1}},
              {"left_elbow", {1.0, 3.0}}, {"right_elbow", {6.9, 3.0}}, {"left_wrist", {0.4, 4.4}},
              {"right_wrist", {7.4, 4.5}}, {"left_hip", {3.0, 5.0}}, {"right_hip", {5.0, 5.0}}}},
            {"confidence",
             {{"head", 0.9}, {"left_shoulder", 0.9}, {"right_shoulder", 0.9}, {"left_elbow", 0.9},
              {"right_elbow", 0.9}, {"left_wrist", 0.9}, {"right_wrist", 0.9}, {"left_hip", 0.9},
              {"right_hip", 0.9}}}}},
          {"hands",
           {{{"side", "left"}, {"kind", "wrist_rel_3d"}, {"confidence", 0.7},
             {"landmarks", {{"0", {0.0, 0.0, 0.0}}, {"5", {0.01, 0.02, 0.03}}}}}}},
          {"error", nullptr}};
}

}  // namespace

// No device layer: a pixel2d RESULT has no depth -> no_body, counted and logged.
TEST_F(IpcFaults, Pixel2DWithoutDepthIsNoBody) {
  const std::string tpl = write_templates("nodepth", {pixel2d_result()});
  auto& s = make({}, [&](IpcSourceConfig& c) { c.sidecar_cmd = sidecar_cmd({}, tpl); });
  ASSERT_TRUE(s.wait_state(SourceState::Ready, 20.0)) << s.stats().last_loss_reason;
  const auto frames = collect_n(10);
  ASSERT_GE(frames.size(), 10u);
  for (const auto& f : frames) EXPECT_TRUE(f.no_body);
  EXPECT_GE(s.stats().no_depth, frames.size());
  EXPECT_GE(log_.count(LogLevel::Warn, "needs its depth image (device layer, P6)"), 1);
  EXPECT_EQ(losses_.size(), 0u);
}

// With depth submitted alongside each frame and a deprojector: the assembler
// lifts the pixels, adds neck/torso and merges the hand onto the lifted wrist.
TEST_F(IpcFaults, Pixel2DWithDepthIsLiftedAndAssembled) {
  const std::string tpl = write_templates("depth", {pixel2d_result()});
  auto& s = make({}, [&](IpcSourceConfig& c) {
    c.sidecar_cmd = sidecar_cmd({}, tpl);
    c.capture_fps = 0.0;  // frames submitted below, with depth
    c.deproject = itu::pinhole_deprojector({10.0, 10.0, 3.5, 2.5});
    c.depth_scale = 0.001;
  });
  ASSERT_TRUE(s.wait_state(SourceState::Ready, 20.0)) << s.stats().last_loss_reason;
  std::vector<itu::FrameItem> frames;
  const double end = now_s() + kCollectTimeoutS;
  while (now_s() < end && frames.size() < 15) {
    auto d = std::make_shared<itu::DepthImage>();
    d->width = 8;
    d->height = 6;
    d->data.assign(48, 1500);  // 1.5 m everywhere
    ASSERT_TRUE(s.submit_frame(8, 6, std::vector<std::uint8_t>(8 * 6 * 3, 128), 0, d));
    if (auto f = s.next_frame(0.05)) frames.push_back(std::move(*f));
  }
  ASSERT_GE(frames.size(), 5u) << "delivered " << s.stats().delivered;
  for (const auto& f : frames) {
    ASSERT_FALSE(f.no_body);
    const auto& kp = f.frame.keypoints;
    // head (4.0, 0.6): depth sampled at pixel (4, 1), ray through the sub-pixel
    // (4.0, 0.6) -> ((4-3.5)/10*1.5, (0.6-2.5)/10*1.5, 1.5)
    EXPECT_TRUE(kp.at("head").isApprox(Eigen::Vector3d(0.075, -0.285, 1.5), 1e-12));
    EXPECT_EQ(f.frame.confidence.at("head"), 0.9);
    ASSERT_EQ(kp.count("neck"), 1u);
    ASSERT_EQ(kp.count("torso"), 1u);
    ASSERT_EQ(kp.count("left_hand_index_mcp"), 1u);
    EXPECT_TRUE(kp.at("left_hand_index_mcp")
                    .isApprox(kp.at("left_wrist") + Eigen::Vector3d(0.01, 0.02, 0.03), 1e-12));
    EXPECT_EQ(f.frame.confidence.at("left_hand_index_mcp"), 0.7);
  }
  EXPECT_EQ(s.stats().no_depth, 0u);
  EXPECT_EQ(losses_.size(), 0u);
}

// world3d_hip: copied (already gated by the sidecar), neck/torso synthesised.
TEST_F(IpcFaults, World3DHipIsAssembled) {
  nlohmann::json r = pixel2d_result();
  r["body"]["kind"] = "world3d_hip";
  r["body"]["keypoints"] = {{"left_shoulder", {-0.2, -0.4, 0.0}}, {"right_shoulder", {0.2, -0.4, 0.1}},
                            {"left_hip", {-0.1, 0.0, 0.0}},       {"right_hip", {0.1, 0.0, 0.0}},
                            {"head", {0.0, -0.6, 0.0}}};
  const std::string tpl = write_templates("world", {r});
  auto& s = make({}, [&](IpcSourceConfig& c) { c.sidecar_cmd = sidecar_cmd({}, tpl); });
  ASSERT_TRUE(s.wait_state(SourceState::Ready, 20.0)) << s.stats().last_loss_reason;
  const auto frames = collect_n(5);
  ASSERT_GE(frames.size(), 5u);
  for (const auto& f : frames) {
    ASSERT_FALSE(f.no_body);
    EXPECT_TRUE(f.frame.keypoints.at("neck").isApprox(Eigen::Vector3d(0.0, -0.4, 0.05), 1e-15));
    EXPECT_EQ(f.frame.keypoints.count("torso"), 1u);
    EXPECT_EQ(f.frame.keypoints.count("left_hand_wrist"), 0u);  // no body wrist: not merged
  }
}

// ---- through AppRunner (E-stop wiring, cmd stage, operator reset) ----------

class IpcApp : public IpcFaults {
 protected:
  std::unique_ptr<itu::AppRunner> make_runner(const std::vector<std::string>& faults,
                                              bool with_hotkey, double source_estop_s = 3.0) {
    itu::AppConfig ac;
    ac.cfg = itu::load_config(kRepo + "/config/default.yaml");
    ac.cfg["safety"]["source_estop_s"] = source_estop_s;
    ac.publisher_kind = "mock";
    ac.with_hotkey = with_hotkey;
    ac.stop_at_end_of_source = true;
    itu::AppHooks hooks;
    hooks.after_frame = [this](const itu::StepResult& r) {
      if (r.stage == itu::StepResult::Stage::Cmd) ++cmds_;
    };
    IpcSourceConfig c = test_config(faults);
    return std::make_unique<itu::AppRunner>(
        std::move(ac), std::make_unique<itu::MockPublisher>(100, 1000),
        [this, c](std::function<void()> on_overflow) {
          auto src = std::make_unique<IpcFrameSource>(c, std::move(on_overflow));
          ipc_ = src.get();
          return src;
        },
        std::move(hooks));
  }
  void push(const std::string& key, bool pressed) {
    ipc_->push_event({key, pressed, now_s()});
  }
  int estops(const std::string& reason_part) {
    return log_.count(LogLevel::Warn, "E-STOP triggered (sidecar session lost: " + reason_part);
  }

  std::atomic<int> cmds_{0};
  IpcFrameSource* ipc_ = nullptr;
};

TEST_F(IpcApp, HappyPathReachesTheCmdStage) {
  auto runner = make_runner({}, /*with_hotkey=*/false);
  runner->start();
  ASSERT_TRUE(ipc_->wait_state(SourceState::Ready, 20.0));
  ASSERT_TRUE(wait_for([&] { return cmds_.load() >= 30; }, 15.0)) << cmds_.load();
  EXPECT_FALSE(runner->safety().estopped());
  const auto spawn = ipc_->sidecar_pid(), hello = ipc_->hello_pid();
  runner->stop();
  EXPECT_EQ(log_.count(LogLevel::Warn, "E-STOP triggered"), 0);
  EXPECT_TRUE(process_gone(spawn));
  EXPECT_TRUE(process_gone(hello));
}

TEST_F(IpcApp, SessionLossLatchesEstopAndOnlyAnOperatorResetRespawns) {
  // source_estop_s large: this test is about the session-loss latch, not D8.
  auto runner = make_runner({"crash_after=40"}, /*with_hotkey=*/true, 60.0);
  runner->start();
  ASSERT_TRUE(ipc_->wait_state(SourceState::Ready, 20.0));
  push("deadman", true);
  ASSERT_TRUE(wait_for([&] { return cmds_.load() >= 10; }, 15.0));
  // Session 1 crashes -> E-stop latched at once, Lost, no respawn on its own.
  ASSERT_TRUE(wait_for([&] { return runner->safety().estopped(); }, 15.0));
  EXPECT_EQ(estops(""), 1);
  ASSERT_TRUE(ipc_->wait_state(SourceState::Lost, 3.0));
  std::this_thread::sleep_for(std::chrono::milliseconds(500));
  EXPECT_EQ(ipc_->session_id(), 1u);
  const auto pid1 = ipc_->hello_pid();
  EXPECT_TRUE(wait_for([&] { return process_gone(pid1); }, 3.0));
  // Reset while the deadman is held: refused (E-stop stays), but it respawns.
  push("reset", true);
  push("reset", false);
  ASSERT_TRUE(wait_for([&] { return ipc_->session_id() == 2; }, 2.0));
  ASSERT_TRUE(ipc_->wait_state(SourceState::Ready, 20.0));
  EXPECT_TRUE(runner->safety().estopped()) << "a new session never resumes motion by itself";
  EXPECT_GE(log_.count(LogLevel::Warn, "E-stop reset refused"), 1);
  // The control thread saw session 2's frames: smoother/filter reset, calibration kept.
  EXPECT_TRUE(wait_for([&] {
    return log_.count(LogLevel::Warn, "new source session: smoother/filter reset, calibration "
                                      "carried over") >= 1;
  }, 3.0));
  // Session 2 crashes too; release the deadman, reset -> cleared + session 3.
  ASSERT_TRUE(ipc_->wait_state(SourceState::Lost, 10.0));
  push("deadman", false);
  push("reset", true);
  push("reset", false);
  ASSERT_TRUE(wait_for([&] { return ipc_->session_id() == 3; }, 2.0));
  ASSERT_TRUE(wait_for([&] { return !runner->safety().estopped(); }, 1.0));
  ASSERT_TRUE(ipc_->wait_state(SourceState::Ready, 20.0));
  const int before = cmds_.load();
  push("deadman", true);
  ASSERT_TRUE(wait_for([&] { return cmds_.load() >= before + 10; }, 15.0));
  EXPECT_FALSE(runner->safety().estopped());
  runner->stop();
  EXPECT_TRUE(process_gone(ipc_->hello_pid()));
}

TEST_F(IpcApp, HangLatchesEstopViaTheHeartbeatWatchdog) {
  auto runner = make_runner({"hang_after=20"}, /*with_hotkey=*/false, 60.0);
  runner->start();
  ASSERT_TRUE(ipc_->wait_state(SourceState::Ready, 20.0));
  ASSERT_TRUE(wait_for([&] { return runner->safety().estopped(); }, 15.0));
  EXPECT_EQ(estops("heartbeat timeout"), 1);
  ASSERT_TRUE(ipc_->wait_state(SourceState::Lost, 3.0));
  EXPECT_TRUE(wait_for([&] { return process_gone(ipc_->hello_pid()); }, 3.0));
  runner->stop();
}

TEST_F(IpcApp, ProtocolErrorLatchesEstop) {
  auto runner = make_runner({"bad_magic_after=20"}, /*with_hotkey=*/false, 60.0);
  runner->start();
  ASSERT_TRUE(wait_for([&] { return runner->safety().estopped(); }, 20.0));
  EXPECT_EQ(estops("protocol error: bad_magic"), 1);
  runner->stop();
}

TEST_F(IpcApp, BadTokenEndsTheRunAsEndOfSourceWithoutEstop) {
  auto runner = make_runner({"bad_token"}, /*with_hotkey=*/false);
  const auto r = runner->run(nullptr, 25.0);
  EXPECT_EQ(r.reason, itu::StopReason::EndOfSource);
  EXPECT_FALSE(r.estopped);
  EXPECT_GE(ipc_->stats().rejected_hellos, 1u);
}

}  // namespace

// ---- hw-safety re-review #4 F2 / F3 ------------------------------------------
namespace {

// A wrapper around the fake sidecar (itu_sidecar is the Python side's code;
// the wrapper only patches it in-process): --x-minor0 sends HELLO minor 0 (an
// older sidecar), --x-stale-flagged delays every template whose body carries
// operator_reacquired by 250 ms (its RESULT is stale on arrival).
std::string fake_wrapper() {
  const auto path = std::filesystem::temp_directory_path() / "itu_rr4_fake_wrapper.py";
  std::ofstream f(path, std::ios::binary);
  f << "import sys, time, runpy\n"
    << "sys.path.insert(0, r'" << kRepo << "')\n"
    << "args = [a for a in sys.argv[1:] if not a.startswith('--x-')]\n"
    << "if '--x-minor0' in sys.argv:\n"
    << "    import itu_sidecar.protocol as P\n"
    << "    P.PROTO_MINOR = 0\n"
    << "if '--x-stale-flagged' in sys.argv:\n"
    << "    import itu_sidecar.fake as F\n"
    << "    _orig = F.FakeEngine.infer\n"
    << "    def infer(self, frame):\n"
    << "        t = self.results[frame.index % len(self.results)]\n"
    << "        if (t.get('body') or {}).get('operator_reacquired'):\n"
    << "            time.sleep(0.25)\n"
    << "        return _orig(self, frame)\n"
    << "    F.FakeEngine.infer = infer\n"
    << "sys.argv = ['itu_sidecar'] + args\n"
    << "runpy.run_module('itu_sidecar', run_name='__main__', alter_sys=True)\n";
  return path.string();
}

std::string wrapped_cmd(const std::string& fixture, const std::string& extra) {
  return "\"" + kPython + "\" \"" + fake_wrapper() + "\" --fake-from \"" + fixture + "\" " + extra;
}

nlohmann::json world3d_result(double head_x, bool flagged) {
  nlohmann::json r = pixel2d_result();
  r["body"]["kind"] = "world3d_hip";
  r["body"]["keypoints"] = {{"left_shoulder", {-0.2, -0.4, 0.0}}, {"right_shoulder", {0.2, -0.4, 0.1}},
                            {"left_hip", {-0.1, 0.0, 0.0}},       {"right_hip", {0.1, 0.0, 0.0}},
                            {"head", {head_x, -0.6, 0.0}}};
  if (flagged) r["body"]["operator_reacquired"] = true;
  return r;
}

}  // namespace

// F3: require_operator_reacquired (non-sim) refuses a minor-0 sidecar at the
// handshake (config error: Stopped, no respawn, no E-stop).
TEST_F(IpcFaults, Minor0SidecarIsRefusedWhenReacquisitionIsRequired) {
  auto& s = make({}, [&](IpcSourceConfig& c) {
    c.sidecar_cmd = wrapped_cmd(kFixture, "--x-minor0");
    c.require_operator_reacquired = true;
  });
  ASSERT_TRUE(s.wait_state(SourceState::Stopped, 20.0)) << static_cast<int>(s.state());
  EXPECT_GE(s.stats().rejected_hellos, 1u);
  EXPECT_EQ(losses_.size(), 0u);
  s.request_respawn();  // config error: no respawn
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  EXPECT_EQ(s.session_id(), 1u);
  EXPECT_GE(log_.count(LogLevel::Warn, "rejected connection: sidecar protocol minor 0 < 1 cannot "
                                       "report operator re-acquisition"),
            1);
}

// F3 (sim): accepted; the first ok RESULT of the session counts as reacquired.
TEST_F(IpcFaults, Minor0SidecarAcceptedForSimWithFirstResultReacquired) {
  const std::string tpl = write_templates("rr4_minor0", {world3d_result(0.0, false)});
  auto& s = make({}, [&](IpcSourceConfig& c) { c.sidecar_cmd = wrapped_cmd(tpl, "--x-minor0"); });
  ASSERT_TRUE(s.wait_state(SourceState::Ready, 20.0)) << s.stats().last_loss_reason;
  const auto frames = collect_n(5);
  ASSERT_GE(frames.size(), 5u);
  EXPECT_TRUE(frames[0].frame.operator_reacquired);
  for (std::size_t k = 1; k < frames.size(); ++k) EXPECT_FALSE(frames[k].frame.operator_reacquired) << k;
  EXPECT_GE(log_.count(LogLevel::Warn, "sidecar protocol minor 0 < 1 reports no operator re-acquisition"), 1);
}

// F2: a stale RESULT carrying operator_reacquired is not delivered, but its
// flag reaches the next delivered item (head x 0.5 marks the flagged template).
TEST_F(IpcFaults, StaleReacquiredFlagIsCarriedToTheNextDeliveredItem) {
  std::vector<nlohmann::json> tpls{world3d_result(0.5, true)};
  for (int k = 0; k < 9; ++k) tpls.push_back(world3d_result(0.0, false));
  const std::string tpl = write_templates("rr4_stale", tpls);
  auto& s = make({}, [&](IpcSourceConfig& c) { c.sidecar_cmd = wrapped_cmd(tpl, "--x-stale-flagged"); });
  ASSERT_TRUE(s.wait_state(SourceState::Ready, 20.0)) << s.stats().last_loss_reason;
  const auto frames = collect_until([&](const auto& v) {
    int flagged = 0;
    for (const auto& f : v) flagged += f.frame.operator_reacquired ? 1 : 0;
    return flagged >= 2 && s.stats().stale >= 2;
  });
  int flagged = 0;
  for (const auto& f : frames) {
    ASSERT_FALSE(f.no_body);
    EXPECT_NE(f.frame.keypoints.at("head").x(), 0.5) << "the flagged template is always stale";
    flagged += f.frame.operator_reacquired ? 1 : 0;
  }
  EXPECT_GE(s.stats().stale, 2u);
  EXPECT_GE(flagged, 2) << "every stale flagged RESULT's flag reached a delivered item";
}

// F2: a no-depth pixel2d RESULT with the flag -> a no_body item that carries it.
TEST_F(IpcFaults, NoDepthReacquiredFlagRidesOnTheNoBodyItem) {
  nlohmann::json px = pixel2d_result();
  px["body"]["operator_reacquired"] = true;
  const std::string tpl = write_templates("rr4_nodepth", {px, world3d_result(0.0, false)});
  auto& s = make({}, [&](IpcSourceConfig& c) { c.sidecar_cmd = sidecar_cmd({}, tpl); });
  ASSERT_TRUE(s.wait_state(SourceState::Ready, 20.0)) << s.stats().last_loss_reason;
  const auto frames = collect_n(6);
  ASSERT_GE(frames.size(), 6u);
  int flagged_no_body = 0;
  for (const auto& f : frames) {
    if (f.no_body) {
      EXPECT_TRUE(f.frame.operator_reacquired);
      ++flagged_no_body;
    }
  }
  EXPECT_GE(flagged_no_body, 1);
}

// F2 through AppRunner: the no_body item's flag latches the operator HOLD
// (ControlPipeline::on_operator_reacquired).
TEST_F(IpcApp, NoBodyItemWithReacquiredFlagLatchesTheHold) {
  nlohmann::json px = pixel2d_result();
  px["body"]["operator_reacquired"] = true;
  const std::string tpl = write_templates("rr4_nodepth_app", {px});
  itu::AppConfig ac;
  ac.cfg = itu::load_config(kRepo + "/config/default.yaml");
  ac.publisher_kind = "mock";
  ac.with_hotkey = true;  // HOLD is enforced only with a deadman backend
  IpcSourceConfig c = test_config({});
  c.sidecar_cmd = sidecar_cmd({}, tpl);
  auto runner = std::make_unique<itu::AppRunner>(
      std::move(ac), std::make_unique<itu::MockPublisher>(100, 1000),
      [this, c](std::function<void()> on_overflow) {
        auto src = std::make_unique<IpcFrameSource>(c, std::move(on_overflow));
        ipc_ = src.get();
        return src;
      });
  runner->start();
  ASSERT_TRUE(ipc_->wait_state(SourceState::Ready, 20.0));
  ASSERT_TRUE(wait_for([&] { return runner->safety().hold_latched().has_value(); }, 15.0));
  EXPECT_EQ(*runner->safety().hold_latched(), "operator re-acquired");
  runner->stop();
}
