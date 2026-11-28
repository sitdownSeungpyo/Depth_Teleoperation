// Replay reader (APP_LOOP_AND_IPC.md §2.2 reader rules) and ReplaySource.
#include "itu/replay_source.hpp"

#include "log_capture.hpp"

#include <gtest/gtest.h>

#include <nlohmann/json.hpp>

#include <chrono>
#include <fstream>
#include <optional>
#include <cmath>
#include <cstdint>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace itu;
using Kind = ReplayItem::Kind;

namespace {

ReplayData parse(const std::string& text) {
  std::istringstream in(text);
  return parse_replay(in);
}

std::string frame_line(double ts) {
  std::ostringstream o;
  o.precision(17);
  o << R"({"timestamp": )" << ts << R"(, "keypoints": {}, "confidence": {}})" << "\n";
  return o.str();
}

const std::string kFrame0 =
    R"({"timestamp": 10.0, "keypoints": {"left_wrist": [0.1, 0.2, 0.3]}, "confidence": {"left_wrist": 0.9}})";

std::string fixture(const char* name) {
  return std::string(GOLDEN_REPO_ROOT) + "/tests/fixtures/" + name;
}

}  // namespace

TEST(Replay, ReadsRecordPyFixturesAsV0) {
  for (const char* name : {"tpose.jsonl", "arm_circle.jsonl"}) {
    SCOPED_TRACE(name);
    const ReplayData d = load_replay(fixture(name));
    EXPECT_EQ(d.header.version, 0);
    EXPECT_EQ(d.header.kind, "skeleton3d");
    EXPECT_EQ(d.stats.frames, 200u);
    EXPECT_EQ(d.stats.malformed, 0u);
    EXPECT_EQ(d.stats.nonmonotonic, 0u);
    ASSERT_EQ(d.items.size(), 200u);
    double prev = -1.0;
    for (std::size_t i = 0; i < d.items.size(); ++i) {
      const ReplayItem& it = d.items[i];
      ASSERT_EQ(it.kind, Kind::Frame);
      EXPECT_EQ(it.frame.frame_id, i);  // v0: 0-based line index
      EXPECT_EQ(it.t, it.raw_t - d.first_ts);
      EXPECT_EQ(it.frame.frame.timestamp, it.t);
      EXPECT_GT(it.t, prev);
      prev = it.t;
      EXPECT_EQ(it.frame.frame.keypoints.size(), 11u);  // fixtures carry no hand keys
      EXPECT_EQ(it.frame.frame.confidence.size(), 11u);
      EXPECT_FALSE(it.frame.gravity_up.has_value());
      EXPECT_FALSE(it.frame.no_body);
    }
    EXPECT_EQ(d.items.front().t, 0.0);
  }
}

TEST(Replay, FixtureFirstFrameValuesMatchFile) {
  // tpose.jsonl line 1: timestamp 0.0, head [0.0, 1.65, 0.0], right_wrist
  // [0.73, 1.4, 0.0], conf 0.95.
  const ReplayData d = load_replay(fixture("tpose.jsonl"));
  const SkeletonFrame& f = d.items.front().frame.frame;
  EXPECT_EQ(d.first_ts, 0.0);
  EXPECT_EQ(f.keypoints.at("head"), Eigen::Vector3d(0.0, 1.65, 0.0));
  EXPECT_EQ(f.keypoints.at("right_wrist"), Eigen::Vector3d(0.73, 1.4, 0.0));
  EXPECT_EQ(f.confidence.at("head"), 0.95);
}

TEST(Replay, V1HeaderFrameIdGravityAndEventsMerged) {
  const ReplayData d = parse(
      R"({"itu_replay": 1, "kind": "skeleton3d", "source": "record.py", "body_backend": "rtmpose", "hand_backend": "mediapipe", "fps": 30, "notes": "x", "future_key": [1]})"
      "\n"
      R"({"timestamp": 12.0, "frame_id": 371, "keypoints": {"a": [1, 2, 3]}, "confidence": {"a": 1}, "gravity_up": [0.0, -1.0, 0.0], "unknown": 5})"
      "\n"
      R"({"timestamp": 12.5, "keypoints": {}, "confidence": {}})"
      "\n"
      R"({"event": "deadman", "pressed": true, "t": 11.75})"
      "\n"
      R"({"event": "estop", "pressed": true, "t": 12.5})"
      "\n"
      R"({"event": "gap", "t": 12.25, "duration_s": 0.125})"
      "\n"
      R"({"event": "reset", "pressed": false, "t": 12.5, "extra": "ignored"})"
      "\n");
  EXPECT_EQ(d.header.version, 1);
  EXPECT_EQ(d.header.source, "record.py");
  EXPECT_EQ(d.header.body_backend, "rtmpose");
  EXPECT_EQ(d.header.hand_backend, "mediapipe");
  ASSERT_TRUE(d.header.fps.has_value());
  EXPECT_EQ(*d.header.fps, 30.0);
  EXPECT_EQ(d.first_ts, 12.0);
  EXPECT_EQ(d.stats.frames, 2u);
  EXPECT_EQ(d.stats.events, 3u);
  EXPECT_EQ(d.stats.gaps, 1u);
  EXPECT_EQ(d.stats.data_lines, 6u);
  ASSERT_EQ(d.items.size(), 6u);

  // Merged: deadman(-0.25), frame(0), gap(0.25), estop(0.5), reset(0.5), frame(0.5).
  EXPECT_EQ(d.items[0].kind, Kind::Event);
  EXPECT_EQ(d.items[0].event.key, "deadman");
  EXPECT_EQ(d.items[0].t, -0.25);
  EXPECT_EQ(d.items[0].event.t, -0.25);
  EXPECT_EQ(d.items[1].kind, Kind::Frame);
  EXPECT_EQ(d.items[1].frame.frame_id, 371u);
  ASSERT_TRUE(d.items[1].frame.gravity_up.has_value());
  EXPECT_EQ(*d.items[1].frame.gravity_up, Eigen::Vector3d(0.0, -1.0, 0.0));
  EXPECT_EQ(d.items[1].frame.frame.keypoints.at("a"), Eigen::Vector3d(1, 2, 3));
  EXPECT_EQ(d.items[2].kind, Kind::Gap);
  EXPECT_EQ(d.items[2].t, 0.25);
  EXPECT_EQ(d.items[2].gap_duration_s, 0.125);
  EXPECT_EQ(d.items[3].event.key, "estop");  // equal t: events first, file order kept
  EXPECT_EQ(d.items[4].event.key, "reset");
  EXPECT_FALSE(d.items[4].event.pressed);
  EXPECT_EQ(d.items[5].kind, Kind::Frame);
  EXPECT_EQ(d.items[5].t, 0.5);
  // No frame_id: index among frame lines (header and events do not count).
  EXPECT_EQ(d.items[5].frame.frame_id, 1u);
  EXPECT_FALSE(d.items[5].frame.gravity_up.has_value());
}

TEST(Replay, DefaultFrameIdIgnoresEventLinesButCountsRejectedFrames) {
  const ReplayData d = parse(
      R"({"event": "deadman", "pressed": true, "t": 0.0})"
      "\n"
      R"({"timestamp": 1.0, "keypoints": {}, "confidence": {}})"
      "\n"
      R"({"event": "deadman", "pressed": false, "t": 1.5})"
      "\n"
      R"({"timestamp": 0.5, "keypoints": {}, "confidence": {}})"  // nonmonotonic, id 1
      "\n"
      R"({"timestamp": 3.0, "keypoints": {"a": [1, 2]}, "confidence": {}})"  // malformed, id 2
      "\n\n"
      R"({"timestamp": 2.0, "keypoints": {}, "confidence": {}})"
      "\n");
  std::vector<std::uint64_t> ids;
  for (const auto& it : d.items)
    if (it.kind == Kind::Frame) ids.push_back(it.frame.frame_id);
  EXPECT_EQ(ids, (std::vector<std::uint64_t>{0, 3}));
  EXPECT_EQ(d.stats.nonmonotonic, 1u);
  EXPECT_EQ(d.stats.malformed, 1u);
}

TEST(Replay, NullMapsToNaNForCoordinatesAndZeroForConfidence) {
  const ReplayData d = parse(
      R"({"timestamp": 0.0, "keypoints": {"a": [null, 1.0, null], "b": [1, 2, 3]}, "confidence": {"a": null, "b": 0.5}, "gravity_up": [0, null, 0]})"
      "\n"
      R"({"timestamp": 0.1, "keypoints": {}, "confidence": {}, "gravity_up": null})"
      "\n");
  const FrameItem& f = d.items[0].frame;
  EXPECT_TRUE(std::isnan(f.frame.keypoints.at("a").x()));
  EXPECT_EQ(f.frame.keypoints.at("a").y(), 1.0);
  EXPECT_TRUE(std::isnan(f.frame.keypoints.at("a").z()));
  EXPECT_EQ(f.frame.confidence.at("a"), 0.0);
  EXPECT_EQ(f.frame.confidence.at("b"), 0.5);
  ASSERT_TRUE(f.gravity_up.has_value());
  EXPECT_TRUE(std::isnan(f.gravity_up->y()));
  EXPECT_FALSE(d.items[1].frame.gravity_up.has_value());  // whole null == absent
  EXPECT_EQ(d.stats.malformed, 0u);
}

TEST(Replay, NonmonotonicTimestampsRejectedNotReordered) {
  const ReplayData d = parse(frame_line(1.0) + frame_line(1.0) +  // equal: rejected
                             frame_line(0.5) +                    // decreasing: rejected
                             frame_line(1.25) +
                             frame_line(1.125) +  // below the last accepted: rejected
                             frame_line(2.0));
  EXPECT_EQ(d.stats.frames, 3u);
  EXPECT_EQ(d.stats.nonmonotonic, 3u);
  EXPECT_EQ(d.stats.malformed, 0u);
  ASSERT_EQ(d.items.size(), 3u);
  EXPECT_EQ(d.items[0].raw_t, 1.0);
  EXPECT_EQ(d.items[1].raw_t, 1.25);
  EXPECT_EQ(d.items[2].raw_t, 2.0);
  EXPECT_EQ(d.items[1].frame.frame_id, 3u);
}

TEST(Replay, RejectsBadHeader) {
  const std::string tail = "\n" + kFrame0 + "\n";
  EXPECT_THROW(parse(R"({"itu_replay": 2})" + tail), ReplayError);
  EXPECT_THROW(parse(R"({"itu_replay": 0})" + tail), ReplayError);
  EXPECT_THROW(parse(R"({"itu_replay": 1.5})" + tail), ReplayError);
  EXPECT_THROW(parse(R"({"itu_replay": "1"})" + tail), ReplayError);
  EXPECT_THROW(parse(R"({"itu_replay": null})" + tail), ReplayError);
  EXPECT_THROW(parse(R"({"itu_replay": 1, "kind": "keypoint_raw"})" + tail), ReplayError);
  EXPECT_THROW(parse(R"({"itu_replay": 1, "kind": 3})" + tail), ReplayError);
  EXPECT_NO_THROW(parse(R"({"itu_replay": 1})" + tail));
  EXPECT_NO_THROW(parse("\n\n" + std::string(R"({"itu_replay": 1, "kind": "skeleton3d"})") + tail));
}

TEST(Replay, HeaderAfterFirstLineIsMalformed) {
  const ReplayData d = parse(kFrame0 + "\n" + R"({"itu_replay": 1})" + "\n");
  EXPECT_EQ(d.header.version, 0);
  EXPECT_EQ(d.stats.malformed, 1u);
  EXPECT_EQ(d.stats.frames, 1u);
}

// Code review #3: event / gap times far outside the frames' range are malformed.
TEST(Replay, EventAndGapTimesOutsideTheFrameWindowAreMalformed) {
  test_support::LogCapture logs;
  std::string text = frame_line(0.0) + frame_line(1.0);
  text += R"({"event": "estop", "pressed": true, "t": 1e300})" "\n";
  text += R"({"event": "estop", "pressed": true, "t": 1.7e9})" "\n";   // epoch in a 0-based file
  text += R"({"event": "deadman", "pressed": true, "t": -60.5})" "\n";
  text += R"({"event": "gap", "t": 0.5, "duration_s": 1e300})" "\n";
  text += R"({"event": "deadman", "pressed": true, "t": -59.0})" "\n";  // inside: kept
  text += R"({"event": "reset", "pressed": true, "t": 61.0})" "\n";     // last + 60: kept
  text += R"({"event": "gap", "t": 2.0, "duration_s": 3.0})" "\n";      // kept
  const ReplayData d = parse(text);
  EXPECT_EQ(d.stats.malformed, 4u);
  EXPECT_EQ(d.stats.events, 2u);
  EXPECT_EQ(d.stats.gaps, 1u);
  EXPECT_EQ(d.stats.frames, 2u);
  std::size_t events = 0, gaps = 0;
  for (const auto& it : d.items) {
    if (it.kind == Kind::Event) ++events;
    if (it.kind == Kind::Gap) ++gaps;
    EXPECT_LE(std::abs(it.t), 61.0);
  }
  EXPECT_EQ(events, 2u);
  EXPECT_EQ(gaps, 1u);
  EXPECT_EQ(logs.count(LogLevel::Warn, "outside the frames' time range"), 1);
}

// Code review #6: unsigned JSON ids are read as unsigned (no wrapping signed
// read); the shared rule 0 <= frame_id < 2^63 (replay_io.py, replay_vectors.json
// explicit_frame_id_bad_is_malformed) still applies.
TEST(Replay, FrameIdUnsignedReadKeepsTheSharedInt64Bound) {
  std::string text =
      R"({"timestamp": 0.0, "frame_id": 9223372036854775807, "keypoints": {}, "confidence": {}})"
      "\n"
      R"({"timestamp": 1.0, "frame_id": 9223372036854775808, "keypoints": {}, "confidence": {}})"
      "\n"
      R"({"timestamp": 2.0, "frame_id": 18446744073709551615, "keypoints": {}, "confidence": {}})"
      "\n"
      R"({"timestamp": 3.0, "frame_id": -1, "keypoints": {}, "confidence": {}})"
      "\n";
  const ReplayData d = parse(text);
  EXPECT_EQ(d.stats.frames, 1u);
  EXPECT_EQ(d.stats.malformed, 3u);
  ASSERT_EQ(d.items.size(), 1u);
  EXPECT_EQ(d.items[0].frame.frame_id, 9223372036854775807ull);
}

TEST(Replay, MalformedLinesSkippedCountedAndLimited) {
  test_support::LogCapture logs;
  const std::vector<std::string> bad = {
      "not json",
      R"({"timestamp": NaN, "keypoints": {}, "confidence": {}})",  // NaN is not JSON
      R"([1, 2, 3])",
      R"({"timestamp": 11.0, "keypoints": {"a": [1, 2]}, "confidence": {}})",
      R"({"timestamp": 12.0, "keypoints": {}})",  // no confidence
      R"({"timestamp": null, "keypoints": {}, "confidence": {}})",
      R"({"timestamp": 13.0, "keypoints": {"a": ["x", 0, 0]}, "confidence": {}})",
      R"({"timestamp": 14.0, "keypoints": {}, "confidence": {"a": "high"}})",
      R"({"timestamp": 15.0, "frame_id": -1, "keypoints": {}, "confidence": {}})",
      R"({"event": "deadman", "t": 1.0})",  // no pressed
      R"({"event": "gap", "t": 1.0, "duration_s": -1})",
      R"({"event": 7, "t": 1.0})",
  };
  std::string text = kFrame0 + "\n";
  for (const auto& b : bad) text += b + "\n";
  text += R"({"event": "wave", "pressed": true, "t": 1.0})" + std::string("\n");  // ignored
  text += frame_line(20.0);
  const ReplayData d = parse(text);
  EXPECT_EQ(d.stats.malformed, bad.size());
  EXPECT_EQ(d.stats.ignored_events, 1u);
  EXPECT_EQ(d.stats.frames, 2u);
  EXPECT_EQ(d.stats.data_lines, bad.size() + 3);
  EXPECT_TRUE(d.stats.malformed_exceeds_limit());
  EXPECT_EQ(logs.count(LogLevel::Warn, "replay: malformed line"), 1);  // once per 100
}

TEST(Replay, MalformedWarnedOncePerHundredAndOnePercentLimit) {
  test_support::LogCapture logs;
  std::string text;
  for (int i = 0; i < 9900; ++i) text += frame_line(static_cast<double>(i));
  for (int i = 0; i < 99; ++i) text += "garbage\n";
  ReplayData d = parse(text);
  EXPECT_EQ(d.stats.malformed, 99u);
  EXPECT_FALSE(d.stats.malformed_exceeds_limit());  // 99 / 9999 < 1 %
  EXPECT_EQ(logs.count(LogLevel::Warn, "replay: malformed line"), 1);
  for (int i = 0; i < 110; ++i) text += "garbage\n";
  d = parse(text);
  EXPECT_EQ(d.stats.malformed, 209u);
  EXPECT_TRUE(d.stats.malformed_exceeds_limit());
  EXPECT_EQ(logs.count(LogLevel::Warn, "replay: malformed line"), 1 + 3);  // #1, #101, #201
}

TEST(Replay, EmptyOrFramelessOrMissingFileRejected) {
  EXPECT_THROW(parse(""), ReplayError);
  EXPECT_THROW(parse("\n\n"), ReplayError);
  EXPECT_THROW(parse(std::string(R"({"itu_replay": 1})") + "\n"), ReplayError);
  EXPECT_THROW(parse(std::string(R"({"event": "deadman", "pressed": true, "t": 0})") + "\n"),
               ReplayError);
  EXPECT_THROW(load_replay(fixture("does_not_exist.jsonl")), ReplayError);
}

TEST(Replay, CrlfLineEndingsAccepted) {
  const ReplayData d =
      parse(kFrame0 + "\r\n" + R"({"timestamp": 10.5, "keypoints": {}, "confidence": {}})" + "\r\n");
  EXPECT_EQ(d.stats.frames, 2u);
  EXPECT_EQ(d.stats.malformed, 0u);
}

// ---------------------------------------------------------------------------

TEST(ReplaySource, LockstepDrainThenFrameKeepsMergedOrder) {
  ReplaySource src(parse(frame_line(0.0) + frame_line(1.0) +
                         R"({"event": "deadman", "pressed": true, "t": 0.5})" "\n"
                         R"({"event": "gap", "t": 0.6, "duration_s": 0.1})" "\n"
                         R"({"event": "reset", "pressed": true, "t": 1.0})" "\n"
                         R"({"event": "estop", "pressed": true, "t": 2.0})" "\n"));
  EXPECT_TRUE(src.lockstep());
  EXPECT_EQ(src.state(), SourceState::Connecting);
  EXPECT_FALSE(src.next_frame(0.0).has_value());  // not started
  src.start();
  EXPECT_EQ(src.state(), SourceState::Ready);

  EXPECT_TRUE(src.drain_events().empty());
  auto f0 = src.next_frame(0.0);
  ASSERT_TRUE(f0.has_value());
  EXPECT_EQ(f0->frame_id, 0u);

  auto ev = src.drain_events();
  ASSERT_EQ(ev.size(), 2u);
  EXPECT_EQ(ev[0].key, "deadman");
  EXPECT_EQ(ev[1].key, "reset");  // equal t with frame 1: comes before it
  auto f1 = src.next_frame(0.0);
  ASSERT_TRUE(f1.has_value());
  EXPECT_EQ(f1->frame_id, 1u);

  // Past the last frame: the trailing event is kept for the next drain.
  EXPECT_FALSE(src.next_frame(0.0).has_value());
  EXPECT_EQ(src.state(), SourceState::Stopped);
  ev = src.drain_events();
  ASSERT_EQ(ev.size(), 1u);
  EXPECT_EQ(ev[0].key, "estop");
  src.stop();
  src.stop();
}

TEST(ReplaySource, LockstepNextFrameWithoutDrainKeepsSkippedEvents) {
  ReplaySource src(parse(frame_line(0.0) + frame_line(1.0) +
                         R"({"event": "deadman", "pressed": true, "t": 0.5})" "\n"));
  src.start();
  ASSERT_TRUE(src.next_frame(0.0).has_value());
  ASSERT_TRUE(src.next_frame(0.0).has_value());  // walks past the event
  const auto ev = src.drain_events();
  ASSERT_EQ(ev.size(), 1u);
  EXPECT_EQ(ev[0].key, "deadman");
}

TEST(ReplaySource, RealtimePacesFramesAndDeliversEveryEvent) {
  std::string text;
  for (int i = 0; i < 5; ++i) text += frame_line(0.01 * i);
  text += R"({"event": "deadman", "pressed": true, "t": 0.0})" "\n";
  text += R"({"event": "deadman", "pressed": false, "t": 0.025})" "\n";
  ReplaySource src(parse(text), ReplaySource::Pacing::Realtime);
  EXPECT_FALSE(src.lockstep());
  src.start();
  std::vector<std::uint64_t> ids;
  std::vector<OperatorEvent> events;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (std::chrono::steady_clock::now() < deadline) {
    auto ev = src.drain_events();
    events.insert(events.end(), ev.begin(), ev.end());
    if (auto f = src.next_frame(0.005)) ids.push_back(f->frame_id);
    if (!ids.empty() && ids.back() == 4u) break;
  }
  const auto t_end = std::chrono::steady_clock::now() + std::chrono::seconds(2);
  while (events.size() < 2 && std::chrono::steady_clock::now() < t_end) {
    auto ev = src.drain_events();
    events.insert(events.end(), ev.begin(), ev.end());
  }
  src.stop();
  ASSERT_FALSE(ids.empty());
  EXPECT_EQ(ids.back(), 4u);
  for (std::size_t i = 1; i < ids.size(); ++i) EXPECT_GT(ids[i], ids[i - 1]);
  EXPECT_EQ(ids.size() + src.frames_dropped(), 5u);
  ASSERT_EQ(events.size(), 2u);  // lossless, in order
  EXPECT_TRUE(events[0].pressed);
  EXPECT_FALSE(events[1].pressed);
  EXPECT_EQ(src.state(), SourceState::Stopped);
  EXPECT_FALSE(src.next_frame(0.0).has_value());  // after stop
}

TEST(ReplaySource, RealtimeStopUnblocksWaitingConsumerAndPacer) {
  ReplaySource src(parse(frame_line(0.0) + frame_line(100.0)), ReplaySource::Pacing::Realtime);
  src.start();
  ASSERT_TRUE(src.next_frame(2.0).has_value());
  std::thread stopper([&] {
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    src.stop();  // must not wait the 100 s for the next item
  });
  const auto t0 = std::chrono::steady_clock::now();
  EXPECT_FALSE(src.next_frame(10.0).has_value());
  stopper.join();
  EXPECT_LT(std::chrono::steady_clock::now() - t0, std::chrono::seconds(2));
  EXPECT_EQ(src.state(), SourceState::Stopped);
}

// ---- shared reader vectors (cpp/tools/e2e/replay_vectors.json, generated by
// make_fixtures.py from the Python twin replay_io.parse_replay) ----
namespace {

std::string error_code(const std::string& what) {
  if (what.rfind("replay: bad header", 0) == 0) return "bad_header";
  if (what.rfind("replay: unsupported replay version", 0) == 0) return "unsupported_version";
  if (what.rfind("replay: no frames", 0) == 0) return "no_frames";
  return "other: " + what;
}

// null = NaN in the expected values.
void expect_num(const nlohmann::json& want, double got, const std::string& what) {
  if (want.is_null())
    EXPECT_TRUE(std::isnan(got)) << what << " = " << got;
  else
    EXPECT_EQ(got, want.get<double>()) << what;
}

}  // namespace

TEST(Replay, SharedReaderVectors) {
  test_support::LogCapture logs;
  const std::string path = std::string(ITU_E2E_TOOLS_DIR) + "/replay_vectors.json";
  std::ifstream f(path);
  ASSERT_TRUE(f.good()) << "cannot open " << path;
  const nlohmann::json doc = nlohmann::json::parse(f);
  ASSERT_EQ(doc.at("schema").get<std::string>(), "itu-replay-reader");
  ASSERT_EQ(doc.at("version").get<int>(), 1);
  ASSERT_GE(doc.at("cases").size(), 20u);
  for (const auto& c : doc.at("cases")) {
    SCOPED_TRACE(c.at("name").get<std::string>());
    std::string text;
    for (const auto& l : c.at("lines")) text += l.get<std::string>() + "\n";
    const auto& want = c.at("expected");
    if (want.contains("error")) {
      try {
        parse(text);
        ADD_FAILURE() << "expected ReplayError " << want.at("error");
      } catch (const ReplayError& e) {
        EXPECT_EQ(error_code(e.what()), want.at("error").get<std::string>());
      }
      continue;
    }
    const ReplayData d = parse(text);
    const auto& h = want.at("header");
    EXPECT_EQ(d.header.version, h.at("version").get<int>());
    EXPECT_EQ(d.header.kind, h.at("kind").get<std::string>());
    EXPECT_EQ(d.header.source, h.at("source").get<std::string>());
    if (h.at("fps").is_null())
      EXPECT_FALSE(d.header.fps);
    else
      EXPECT_EQ(d.header.fps, std::optional<double>(h.at("fps").get<double>()));
    EXPECT_EQ(d.first_ts, want.at("first_ts").get<double>());
    const auto& s = want.at("stats");
    EXPECT_EQ(d.stats.data_lines, s.at("data_lines").get<std::size_t>());
    EXPECT_EQ(d.stats.frames, s.at("frames").get<std::size_t>());
    EXPECT_EQ(d.stats.events, s.at("events").get<std::size_t>());
    EXPECT_EQ(d.stats.gaps, s.at("gaps").get<std::size_t>());
    EXPECT_EQ(d.stats.malformed, s.at("malformed").get<std::size_t>());
    EXPECT_EQ(d.stats.nonmonotonic, s.at("nonmonotonic").get<std::size_t>());
    EXPECT_EQ(d.stats.ignored_events, s.at("ignored_events").get<std::size_t>());
    const auto& items = want.at("items");
    ASSERT_EQ(d.items.size(), items.size());
    for (std::size_t k = 0; k < items.size(); ++k) {
      SCOPED_TRACE("item " + std::to_string(k));
      const auto& w = items[k];
      const ReplayItem& it = d.items[k];
      const std::string kind = w.at("kind").get<std::string>();
      EXPECT_EQ(it.raw_t, w.at("raw_t").get<double>());
      EXPECT_EQ(it.t, w.at("t").get<double>());
      if (kind == "frame") {
        ASSERT_EQ(it.kind, Kind::Frame);
        EXPECT_EQ(it.frame.frame_id, w.at("frame_id").get<std::uint64_t>());
        EXPECT_EQ(it.frame.frame.timestamp, it.t);
        const auto& kp = w.at("keypoints");
        ASSERT_EQ(it.frame.frame.keypoints.size(), kp.size());
        for (const auto& [name, xyz] : kp.items()) {
          ASSERT_TRUE(it.frame.frame.keypoints.count(name)) << name;
          const Eigen::Vector3d& v = it.frame.frame.keypoints.at(name);
          for (int a = 0; a < 3; ++a) expect_num(xyz[static_cast<std::size_t>(a)], v[a], name);
        }
        const auto& cf = w.at("confidence");
        ASSERT_EQ(it.frame.frame.confidence.size(), cf.size());
        for (const auto& [name, cv] : cf.items())
          EXPECT_EQ(it.frame.frame.confidence.at(name), cv.get<double>()) << name;
        const auto& g = w.at("gravity_up");
        if (g.is_null()) {
          EXPECT_FALSE(it.frame.gravity_up);
        } else {
          ASSERT_TRUE(it.frame.gravity_up);
          for (int a = 0; a < 3; ++a)
            expect_num(g[static_cast<std::size_t>(a)], (*it.frame.gravity_up)[a], "gravity_up");
        }
      } else if (kind == "event") {
        ASSERT_EQ(it.kind, Kind::Event);
        EXPECT_EQ(it.event.key, w.at("key").get<std::string>());
        EXPECT_EQ(it.event.pressed, w.at("pressed").get<bool>());
        EXPECT_EQ(it.event.t, it.t);
      } else {
        ASSERT_EQ(kind, "gap");
        ASSERT_EQ(it.kind, Kind::Gap);
        EXPECT_EQ(it.gap_duration_s, w.at("duration_s").get<double>());
      }
    }
  }
}
