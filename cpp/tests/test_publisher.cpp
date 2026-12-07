#include "itu/dynamixel.hpp"
#include "itu/mock_publisher.hpp"
#include "itu/pyround.hpp"
#include "itu/udp_publisher.hpp"

#include "log_capture.hpp"

#include "golden_common.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <optional>
#include <string>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <thread>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#endif

using namespace itu;

namespace {
JointCommand cmd_from_json(const golden::json& j) {
  JointCommand c;
  c.timestamp = j["timestamp"].get<double>();
  c.source_frame_ts = j["source_frame_ts"].get<double>();
  for (auto it = j["positions"].begin(); it != j["positions"].end(); ++it)
    c.positions[it.key()] = it.value().get<double>();
  return c;
}

void expect_cmd_eq(const JointCommand& got, const golden::json& exp, const std::string& ctx) {
  EXPECT_NEAR(got.timestamp, exp["timestamp"].get<double>(), 1e-12) << ctx << " ts";
  EXPECT_NEAR(got.source_frame_ts, exp["source_frame_ts"].get<double>(), 1e-12) << ctx << " sft";
  const auto& ep = exp["positions"];
  ASSERT_EQ(got.positions.size(), ep.size()) << ctx << " npos";
  for (auto it = ep.begin(); it != ep.end(); ++it) {
    ASSERT_TRUE(got.positions.count(it.key())) << ctx << " missing " << it.key();
    EXPECT_NEAR(got.positions.at(it.key()), it.value().get<double>(), 1e-12)
        << ctx << " pos " << it.key();
  }
}
}  // namespace

// The golden data records each set_target's arrival on the publisher clock;
// replay it through set_clock().
TEST(Publisher, InterpolateGolden) {
  LOAD_GOLDEN_OR_SKIP("publisher.json", data);
  double t = 0.0;
  MockPublisher mp;  // not started — interpolate() called directly
  mp.set_clock([&t] { return t; });
  t = data["arrivalA"].get<double>();
  mp.set_target(cmd_from_json(data["cmdA"]));
  auto w = mp.interpolate(data["warm"]["now"].get<double>());
  ASSERT_TRUE(w.has_value());
  expect_cmd_eq(*w, data["warm"]["expected"], "warm");
  t = data["arrivalB"].get<double>();
  mp.set_target(cmd_from_json(data["cmdB"]));
  const auto& nows = data["nows"];
  const auto& interp = data["interp"];
  for (std::size_t i = 0; i < nows.size(); ++i) {
    auto c = mp.interpolate(nows[i].get<double>());
    ASSERT_TRUE(c.has_value()) << "now " << i;
    expect_cmd_eq(*c, interp[i], "interp[" + std::to_string(i) + "]");
  }
}

TEST(Publisher, InterpolateSingleSetpointGolden) {
  LOAD_GOLDEN_OR_SKIP("publisher.json", data);
  const double arrival = data["single"]["arrival"].get<double>();
  MockPublisher mp;
  mp.set_clock([arrival] { return arrival; });
  mp.set_target(cmd_from_json(data["single"]["cmd"]));
  auto c = mp.interpolate(data["single"]["now"].get<double>());
  ASSERT_TRUE(c.has_value());
  expect_cmd_eq(*c, data["single"]["expected"], "single");
}

TEST(Publisher, DynamixelJointDirectionGolden) {
  LOAD_GOLDEN_OR_SKIP("publisher.json", data);
  ASSERT_TRUE(data.contains("dxl_dir"));
  for (const auto& d : data["dxl_dir"]) {
    JointDirection j{d["sign"].get<double>(), d["zero_offset_rad"].get<double>(),
                     d["min_rad"].get<double>(), d["max_rad"].get<double>()};
    EXPECT_NO_THROW(j.validate());
    const double a = d["angle"].get<double>();
    EXPECT_EQ(j.to_servo(a), d["servo"].get<double>());
    EXPECT_EQ(j.to_model(a), d["model"].get<double>());
    EXPECT_EQ(angle_rad_to_dxl_unit(j.to_servo(a)), d["unit"].get<int>());
  }
  EXPECT_THROW((JointDirection{2.0, 0.0, -1.0, 1.0}.validate()), std::invalid_argument);
}

TEST(Publisher, DynamixelUnitGolden) {
  LOAD_GOLDEN_OR_SKIP("publisher.json", data);
  for (const auto& d : data["dxl"])
    EXPECT_EQ(angle_rad_to_dxl_unit(d["angle"].get<double>()), d["unit"].get<int>())
        << "angle " << d["angle"].get<double>();
}

TEST(Publisher, MockThreadedEmitsAndRecords) {
  MockPublisher mp(/*rate_hz=*/100);
  JointCommand c;
  c.timestamp = perf_now_seconds();  // same clock as the loop, so not stale
  c.positions = {{"j1", 0.3}, {"j2", -0.2}};
  mp.set_target(c);
  mp.start();
  std::this_thread::sleep_for(std::chrono::milliseconds(60));
  mp.stop();
  EXPECT_FALSE(mp.history().empty());
  auto cur = mp.current();
  ASSERT_TRUE(cur.has_value());
  EXPECT_NEAR(cur->positions.at("j1"), 0.3, 1e-9);
  EXPECT_NEAR(cur->positions.at("j2"), -0.2, 1e-9);
}

TEST(Publisher, PyRoundIsBankersRounding) {
  using detail::py_round;
  EXPECT_EQ(py_round(2.5), 2.0);  // MuJoCo steps_per_emit: std::lround would give 3
  EXPECT_EQ(py_round(3.5), 4.0);
  EXPECT_EQ(py_round(-2.5), -2.0);
  EXPECT_EQ(py_round(1.4999999), 1.0);
  EXPECT_EQ(py_round(1.5000001), 2.0);
  EXPECT_EQ(py_round(0.5), 0.0);
  EXPECT_FALSE(std::signbit(py_round(0.5)));
  // Python round(-0.5, 0) == -0.0: the sign of zero is preserved.
  EXPECT_EQ(py_round(-0.5), 0.0);
  EXPECT_TRUE(std::signbit(py_round(-0.5)));
  EXPECT_TRUE(std::signbit(py_round(-0.4)));
  EXPECT_TRUE(std::isnan(py_round(std::nan(""))));
}

TEST(Publisher, DynamixelRejectsNonFinite) {
  EXPECT_THROW(angle_rad_to_dxl_unit(std::nan("")), std::invalid_argument);
  EXPECT_THROW(angle_rad_to_dxl_unit(std::numeric_limits<double>::infinity()),
               std::invalid_argument);
  EXPECT_THROW(angle_rad_to_dxl_unit(-std::numeric_limits<double>::infinity()),
               std::invalid_argument);
}

TEST(Publisher, DynamixelClampsHugeFiniteAngles) {
  EXPECT_EQ(angle_rad_to_dxl_unit(1e300), kDxlResolution - 1);
  EXPECT_EQ(angle_rad_to_dxl_unit(-1e300), 0);
  EXPECT_EQ(angle_rad_to_dxl_unit(0.0), kDxlCenter);
}

TEST(Publisher, PyFloatReprMatchesPython) {
  // Expected strings produced by CPython repr().
  EXPECT_EQ(py_float_repr(0.3), "0.3");
  EXPECT_EQ(py_float_repr(1.0), "1.0");
  EXPECT_EQ(py_float_repr(-2.0), "-2.0");
  EXPECT_EQ(py_float_repr(-0.0), "-0.0");
  EXPECT_EQ(py_float_repr(1e-05), "1e-05");
  EXPECT_EQ(py_float_repr(0.0001), "0.0001");
  EXPECT_EQ(py_float_repr(1e16), "1e+16");
  EXPECT_EQ(py_float_repr(1e22), "1e+22");
  EXPECT_EQ(py_float_repr(123456789012345.6), "123456789012345.6");
  EXPECT_EQ(py_float_repr(1.5e-7), "1.5e-07");
  EXPECT_EQ(py_float_repr(0.1 + 0.2), "0.30000000000000004");
  EXPECT_EQ(py_float_repr(2.5e-300), "2.5e-300");
  EXPECT_EQ(py_float_repr(3.141592653589793), "3.141592653589793");
  EXPECT_EQ(py_float_repr(1234.5), "1234.5");
  EXPECT_EQ(py_float_repr(std::nan("")), "nan");
  EXPECT_EQ(py_float_repr(std::numeric_limits<double>::infinity()), "inf");
  EXPECT_EQ(py_float_repr(-std::numeric_limits<double>::infinity()), "-inf");
}

TEST(Publisher, UdpPayloadMatchesPythonRepr) {
  JointCommand c;
  c.positions = {{"a", 0.3}, {"b", -1.0}};
  // Python: b"PLACEHOLDER:" + repr({'a': 0.3, 'b': -1.0}).encode()
  EXPECT_EQ(udp_placeholder_payload(c), "PLACEHOLDER:{'a': 0.3, 'b': -1.0}");
  EXPECT_EQ(udp_placeholder_payload(JointCommand{}), "PLACEHOLDER:{}");
}

TEST(Publisher, UdpBadHostThrows) {
  EXPECT_THROW(UdpPublisher("no-such-host.invalid", 9999), std::runtime_error);
  EXPECT_THROW(UdpPublisher("127.0.0.1", 70000), std::invalid_argument);
}

namespace {
// Minimal blocking UDP receiver on 127.0.0.1:<ephemeral> with a receive timeout.
class UdpReceiver {
 public:
  UdpReceiver() {
#ifdef _WIN32
    WSADATA wsa{};
    wsa_ok_ = (WSAStartup(MAKEWORD(2, 2), &wsa) == 0);
    if (!wsa_ok_) return;
#endif
    sock_ = ::socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    if (!valid()) return;
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = 0;  // ephemeral
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (::bind(sock_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
      close_();
      return;
    }
    socklen_t len = sizeof(addr);
    if (::getsockname(sock_, reinterpret_cast<sockaddr*>(&addr), &len) != 0) {
      close_();
      return;
    }
    port_ = ntohs(addr.sin_port);
#ifdef _WIN32
    const DWORD timeout_ms = 2000;
    const int rc = ::setsockopt(sock_, SOL_SOCKET, SO_RCVTIMEO,
                                reinterpret_cast<const char*>(&timeout_ms), sizeof(timeout_ms));
#else
    timeval tv{2, 0};
    const int rc = ::setsockopt(sock_, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
#endif
    if (rc != 0) close_();
  }
  ~UdpReceiver() {
    close_();
#ifdef _WIN32
    if (wsa_ok_) WSACleanup();
#endif
  }
  UdpReceiver(const UdpReceiver&) = delete;
  UdpReceiver& operator=(const UdpReceiver&) = delete;

  bool valid() const {
#ifdef _WIN32
    return sock_ != INVALID_SOCKET;
#else
    return sock_ >= 0;
#endif
  }
  int port() const { return port_; }

  // Receive one datagram; nullopt on timeout/error.
  std::optional<std::string> recv_one() {
    char buf[2048];
    const auto n = ::recv(sock_, buf, static_cast<int>(sizeof(buf)), 0);
    if (n <= 0) return std::nullopt;
    return std::string(buf, static_cast<std::size_t>(n));
  }

 private:
  void close_() {
    if (!valid()) return;
#ifdef _WIN32
    closesocket(sock_);
    sock_ = INVALID_SOCKET;
#else
    ::close(sock_);
    sock_ = -1;
#endif
  }
#ifdef _WIN32
  bool wsa_ok_ = false;
  SOCKET sock_ = INVALID_SOCKET;
#else
  int sock_ = -1;
#endif
  int port_ = 0;
};
}  // namespace

TEST(Publisher, UdpLocalhostDeliversPythonPayloadAndRestarts) {
  itu::test_support::LogCapture cap;  // declared first: outlives the publisher thread
  UdpReceiver rx;
  ASSERT_TRUE(rx.valid());
  ASSERT_GT(rx.port(), 0);
  const std::string expected = "PLACEHOLDER:{'j1': 0.1, 'j2': -0.25}";
  {
    UdpPublisher up("localhost", rx.port(), /*rate_hz=*/100);
    JointCommand c;
    c.timestamp = perf_now_seconds();
    c.positions = {{"j1", 0.1}, {"j2", -0.25}};
    up.set_target(c);  // single setpoint -> held exactly, so payload is deterministic

    up.start();
    auto got = rx.recv_one();
    up.stop();
    ASSERT_TRUE(got.has_value()) << "no datagram received";
    EXPECT_EQ(*got, expected);

    // start() after stop() must reopen the socket and send again. Use a new
    // value so datagrams queued from the first run cannot satisfy the check.
    const std::string expected2 = "PLACEHOLDER:{'j1': 0.5, 'j2': -0.25}";
    JointCommand c2;
    c2.positions = {{"j1", 0.5}, {"j2", -0.25}};
    up.set_target(c2);  // second setpoint: prev=c, next=c2
    c2.timestamp = perf_now_seconds();
    up.set_target(c2);  // first tick after start() emits the current target exactly
    up.start();
    bool restarted = false;
    for (int i = 0; i < 50 && !restarted; ++i) {
      got = rx.recv_one();
      if (!got.has_value()) break;  // timeout
      restarted = (*got == expected2);
    }
    up.stop();
    EXPECT_TRUE(restarted) << "no datagram with the new payload after restart";
  }
  EXPECT_EQ(cap.count(LogLevel::Warn, "UDP send failed"), 0);
  EXPECT_NO_THROW(UdpPublisher("127.0.0.1", 9));
}

namespace {
class ThrowingPublisher : public InterpolatingPublisherBase {
 public:
  ThrowingPublisher() : InterpolatingPublisherBase(200) {}
  ~ThrowingPublisher() override { stop_internal(); }
  std::atomic<int> calls{0};

 protected:
  void emit(const JointCommand&) override {
    ++calls;
    throw std::runtime_error("emit exploded");
  }
};
}  // namespace

TEST(Publisher, EmitExceptionStopsWorkerWithoutTerminate) {
  itu::test_support::LogCapture cap;
  ThrowingPublisher tp;
  JointCommand c;
  c.timestamp = perf_now_seconds();
  c.positions = {{"j", 0.0}};
  tp.set_target(c);
  EXPECT_FALSE(tp.faulted());
  tp.start();
  std::this_thread::sleep_for(std::chrono::milliseconds(60));
  EXPECT_TRUE(tp.faulted());  // dead worker is detectable while still "running"
  tp.stop();
  EXPECT_TRUE(tp.faulted());  // stays visible after stop()
  EXPECT_EQ(tp.calls.load(), 1);  // worker exited after the first failure
  EXPECT_FALSE(tp.current().has_value());
  EXPECT_EQ(cap.count(LogLevel::Error, "emit exploded"), 1);

  // Recovery path: stop() then start() runs a fresh worker (which faults again
  // here, since emit always throws).
  tp.start();
  std::this_thread::sleep_for(std::chrono::milliseconds(60));
  tp.stop();
  EXPECT_EQ(tp.calls.load(), 2);
  EXPECT_TRUE(tp.faulted());
  EXPECT_EQ(cap.count(LogLevel::Error, "emit exploded"), 2);
}

TEST(Publisher, StaleInputWarnsOncePerSetpoint) {
  itu::test_support::LogCapture cap;
  MockPublisher mp;
  JointCommand a, b;
  a.timestamp = 0.0;
  b.timestamp = 0.01;
  a.positions = b.positions = {{"j", 0.0}};
  mp.set_target(a);
  mp.set_target(b);
  mp.interpolate(1.0);
  mp.interpolate(2.0);
  EXPECT_EQ(cap.count(LogLevel::Warn, "publisher input is stale (>200ms)"), 1);
  // SafetyLayer hold: the SAME setpoint re-sent every cycle does not re-arm it
  // (C++ divergence: Python re-arms on every set_target and logs per hold).
  for (int i = 0; i < 30; ++i) {
    mp.set_target(b);
    mp.interpolate(3.0 + i);
  }
  EXPECT_EQ(cap.count(LogLevel::Warn, "publisher input is stale"), 1);
  JointCommand c = b;
  c.positions = {{"j", 0.5}};  // same timestamp, new positions -> new setpoint
  mp.set_target(c);
  mp.interpolate(40.0);
  EXPECT_EQ(cap.count(LogLevel::Warn, "publisher input is stale"), 2);
  JointCommand d = c;
  d.timestamp = 0.02;  // new timestamp, same positions -> new setpoint
  mp.set_target(d);
  mp.interpolate(41.0);
  EXPECT_EQ(cap.count(LogLevel::Warn, "publisher input is stale"), 3);
}

// Interleaved set_target (at the recorded arrival time) / interpolate sequence:
// none yet, first target exact, ramp + hold before arrival, mid-ramp retarget,
// joints dropped / carried, the snap cases (span 0, < 0, > stale threshold,
// re-sent target), stale on arrival / mid-ramp, clock step back.
TEST(Publisher, InterpolateTimingSequenceGolden) {
  LOAD_GOLDEN_OR_SKIP("publisher.json", data);
  double t = 0.0;
  MockPublisher mp;  // not started — interpolate() called directly
  mp.set_clock([&t] { return t; });
  int i = 0;
  for (const auto& op : data["ops"]) {
    const std::string ctx = "op " + std::to_string(i++);
    if (op["op"] == "set") {
      t = op["arrival"].get<double>();
      mp.set_target(cmd_from_json(op["cmd"]));
      continue;
    }
    auto c = mp.interpolate(op["now"].get<double>());
    if (op["expected"].is_null()) {
      EXPECT_FALSE(c.has_value()) << ctx;
    } else {
      ASSERT_TRUE(c.has_value()) << ctx;
      expect_cmd_eq(*c, op["expected"], ctx);
    }
  }
}

// Ramp semantics (mirrors tests/test_publisher_interpolation.py): ramp from the
// last emitted value to the newest target over one setpoint period, starting
// when the target arrives (set_target, on the injected publisher clock).
namespace {
struct RampRig {
  double t = 0.0;
  MockPublisher mp;
  RampRig() { mp.set_clock([this] { return t; }); }
  void send(double pos, double ts, double arrival) {
    JointCommand c;
    c.timestamp = ts;
    c.source_frame_ts = ts;
    c.positions = {{"j", pos}};
    t = arrival;
    mp.set_target(c);
  }
  double at(double now) {
    auto c = mp.interpolate(now);
    EXPECT_TRUE(c.has_value());
    if (!c.has_value()) return std::nan("");
    if (!std::isnan(now)) EXPECT_EQ(c->timestamp, now);
    return c->positions.at("j");
  }
};
}  // namespace

TEST(Publisher, RampReviewExampleInterpolatesInsteadOfStepping) {
  RampRig r;
  r.send(0.0, 10.000, 10.001);
  EXPECT_EQ(r.at(10.010), 0.0);  // first target: nothing emitted yet -> exact
  r.send(0.1, 10.033, 10.034);
  const double span = 10.033 - 10.000;
  const double v = r.at(10.036);  // old formula: u = 1.09 -> 0.1 at once
  EXPECT_NEAR(v, 0.1 * (10.036 - 10.034) / span, 1e-12);
  EXPECT_GT(v, 0.0);
  EXPECT_LT(v, 0.01);
  EXPECT_NEAR(r.at(10.050), 0.1 * (10.050 - 10.034) / span, 1e-12);
  EXPECT_EQ(r.at(10.034 + span), 0.1);  // reaches the target within one span
  EXPECT_EQ(r.at(10.150), 0.1);         // and stays (age 0.117 s: not stale)
}

TEST(Publisher, RampRetargetMidRampStartsFromLastEmitted) {
  RampRig r;
  r.send(0.0, 10.000, 10.001);
  r.at(10.010);
  r.send(0.1, 10.033, 10.034);
  const double last = r.at(10.050);
  EXPECT_NEAR(last, 0.1 * 0.016 / 0.033, 1e-12);
  r.send(-0.05, 10.052, 10.053);  // early frame reversing: span 0.019
  EXPECT_NEAR(r.at(10.053), last, 1e-15);  // no jump on arrival
  const double mid = r.at(10.053 + 0.0095);  // u = 0.5 from the last EMITTED value
  EXPECT_NEAR(mid, last + 0.5 * (-0.05 - last), 1e-12);
  EXPECT_GT(mid, -0.05);
  EXPECT_LT(mid, last);
  EXPECT_EQ(r.at(10.053 + 0.019), -0.05);
  EXPECT_EQ(r.at(10.100), -0.05);
}

TEST(Publisher, RampResendOfCurrentTargetSnaps) {
  // SafetyLayer hold / E-stop re-sends the last sent command: no added latency.
  RampRig r;
  r.send(0.0, 5.0, 5.001);
  r.at(5.002);
  r.send(1.0, 5.033, 5.034);
  const double v = r.at(5.040);
  EXPECT_GT(v, 0.0);
  EXPECT_LT(v, 1.0);
  r.send(1.0, 5.033, 5.041);  // same command again: span 0
  EXPECT_EQ(r.at(5.041), 1.0);
}

TEST(Publisher, RampDegenerateSpanSnapsToTarget) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  // span == 0 (new positions), span < 0, non-finite timestamp, span > stale threshold
  const double ts_b[] = {5.0, 4.9, nan, 5.0 + kStaleInputThresholdS + 0.05};
  for (double tb : ts_b) {
    RampRig r;
    r.send(0.0, 5.0, 5.001);
    r.at(5.002);
    const double arr = (std::isfinite(tb) && tb > 5.1) ? 5.3 : 5.01;
    r.send(1.0, tb, arr);
    EXPECT_EQ(r.at(arr + 0.001), 1.0) << "ts_b " << tb;
  }
}

TEST(Publisher, RampFirstTargetSnapsAndNoneBeforeAny) {
  RampRig r;
  EXPECT_FALSE(r.mp.interpolate(1.0).has_value());
  r.send(0.7, 1.0, 1.01);
  EXPECT_EQ(r.at(1.01), 0.7);
}

TEST(Publisher, RampClockBackwardsAndNanNowHoldLastEmitted) {
  RampRig r;
  r.send(0.0, 5.0, 5.001);
  r.at(5.002);
  r.send(1.0, 5.033, 5.034);
  const double v = r.at(5.0505);  // u = 0.5
  EXPECT_NEAR(v, 0.5, 1e-9);
  EXPECT_NEAR(r.at(5.0), v, 1e-12);  // before arrival: hold, no jump back
  auto c = r.mp.interpolate(std::numeric_limits<double>::quiet_NaN());
  ASSERT_TRUE(c.has_value());
  ASSERT_TRUE(std::isfinite(c->positions.at("j")));
  EXPECT_NEAR(c->positions.at("j"), v, 1e-12);
}

TEST(Publisher, RampLateTargetHeldExactly) {
  RampRig r;
  r.send(0.0, 5.0, 5.001);
  r.at(5.002);
  r.send(1.0, 5.033, 5.30);  // already older than the stale threshold
  EXPECT_EQ(r.at(5.301), 1.0);
}

TEST(Publisher, RampJointSetChangesCarryAndDrop) {
  RampRig r;
  JointCommand a, b;
  a.timestamp = 1.0;
  a.source_frame_ts = 0.9;
  a.positions = {{"a", 0.0}, {"b", 1.0}};
  b.timestamp = 1.1;
  b.source_frame_ts = 1.05;
  b.positions = {{"a", 1.0}, {"c", 0.5}};
  r.t = 1.0;
  r.mp.set_target(a);
  r.mp.interpolate(1.0);
  r.t = 1.1;
  r.mp.set_target(b);
  auto c = r.mp.interpolate(1.15);
  ASSERT_TRUE(c.has_value());
  ASSERT_EQ(c->positions.size(), 2u);  // b (only in the old target) dropped
  EXPECT_NEAR(c->positions.at("a"), 0.5, 1e-12);
  EXPECT_EQ(c->positions.at("c"), 0.5);  // only in the new target: carried
  EXPECT_EQ(c->source_frame_ts, 1.05);
}

TEST(Publisher, RampRestartDoesNotResumeStaleRamp) {
  RampRig r;
  r.send(0.0, 5.0, 5.001);
  r.at(5.002);
  r.send(1.0, 5.033, 5.034);
  const double v = r.at(5.040);
  EXPECT_GT(v, 0.0);
  EXPECT_LT(v, 1.0);
  r.t = 5.041;
  r.mp.start();
  r.mp.stop();
  EXPECT_EQ(r.at(5.041), 1.0);
}
