#include "itu/replay_source.hpp"

#include "itu/log.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <istream>
#include <limits>
#include <utility>

namespace itu {

namespace {

using nlohmann::json;

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

std::string trim(const std::string& s) {
  const auto b = s.find_first_not_of(" \t\r\n");
  if (b == std::string::npos) return {};
  const auto e = s.find_last_not_of(" \t\r\n");
  return s.substr(b, e - b + 1);
}

// number -> value, null -> NaN; anything else -> false.
bool coord(const json& v, double& out) {
  if (v.is_null()) {
    out = kNaN;
    return true;
  }
  if (!v.is_number()) return false;
  out = v.get<double>();
  return true;
}

bool vec3(const json& v, Eigen::Vector3d& out) {
  if (!v.is_array() || v.size() != 3) return false;
  for (int i = 0; i < 3; ++i)
    if (!coord(v[static_cast<std::size_t>(i)], out[i])) return false;
  return true;
}

std::string str_or_empty(const json& obj, const char* key) {
  const auto it = obj.find(key);
  return (it != obj.end() && it->is_string()) ? it->get<std::string>() : std::string();
}

ReplayHeader parse_header(const json& obj) {
  const json& v = obj.at("itu_replay");
  if (!v.is_number_integer()) throw ReplayError("replay: bad header: itu_replay must be an integer");
  const auto ver = v.get<long long>();
  if (ver < 1) throw ReplayError("replay: bad header: itu_replay must be >= 1");
  if (ver > 1)
    throw ReplayError("replay: unsupported replay version " + std::to_string(ver) +
                      " (this reader supports 1)");
  ReplayHeader h;
  h.version = static_cast<int>(ver);
  if (const auto it = obj.find("kind"); it != obj.end()) {
    if (!it->is_string() || it->get<std::string>() != "skeleton3d")
      throw ReplayError("replay: bad header: only kind \"skeleton3d\" is supported");
  }
  h.source = str_or_empty(obj, "source");
  h.body_backend = str_or_empty(obj, "body_backend");
  h.hand_backend = str_or_empty(obj, "hand_backend");
  if (const auto it = obj.find("fps"); it != obj.end() && it->is_number()) h.fps = it->get<double>();
  return h;
}

// Fills `item` from a frame object. false = malformed.
bool parse_frame(const json& obj, std::uint64_t default_id, ReplayItem& item) {
  const auto ts = obj.find("timestamp");
  const auto kp = obj.find("keypoints");
  const auto cf = obj.find("confidence");
  if (ts == obj.end() || !ts->is_number()) return false;
  if (kp == obj.end() || !kp->is_object()) return false;
  if (cf == obj.end() || !cf->is_object()) return false;

  item.kind = ReplayItem::Kind::Frame;
  item.raw_t = ts->get<double>();
  FrameItem& fi = item.frame;
  fi.frame_id = default_id;
  if (const auto it = obj.find("frame_id"); it != obj.end()) {
    // Shared reader rule (§2.2 vectors, replay_io.py): 0 <= frame_id < 2^63.
    // Unsigned first, so an id >= 2^63 is rejected explicitly instead of via a
    // wrapping signed read.
    if (it->is_number_unsigned()) {
      const std::uint64_t id = it->get<std::uint64_t>();
      if (id > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) return false;
      fi.frame_id = id;
    } else if (it->is_number_integer() && it->get<std::int64_t>() >= 0) {
      fi.frame_id = static_cast<std::uint64_t>(it->get<std::int64_t>());
    } else {
      return false;
    }
  }
  for (const auto& [name, v] : kp->items()) {
    Eigen::Vector3d p;
    if (!vec3(v, p)) return false;
    fi.frame.keypoints[name] = p;
  }
  for (const auto& [name, v] : cf->items()) {
    if (v.is_null()) {
      fi.frame.confidence[name] = 0.0;
    } else if (v.is_number()) {
      fi.frame.confidence[name] = v.get<double>();
    } else {
      return false;
    }
  }
  if (const auto it = obj.find("gravity_up"); it != obj.end() && !it->is_null()) {
    Eigen::Vector3d g;
    if (!vec3(*it, g)) return false;
    fi.gravity_up = g;
  }
  return true;
}

enum class EventParse { Ok, Malformed, Ignored };

EventParse parse_event(const json& obj, ReplayItem& item) {
  const json& name = obj.at("event");
  if (!name.is_string()) return EventParse::Malformed;
  const std::string key = name.get<std::string>();
  const auto t = obj.find("t");
  if (key == "gap") {
    const auto d = obj.find("duration_s");
    if (t == obj.end() || !t->is_number() || d == obj.end() || !d->is_number())
      return EventParse::Malformed;
    const double dur = d->get<double>();
    if (!(dur >= 0.0)) return EventParse::Malformed;
    item.kind = ReplayItem::Kind::Gap;
    item.raw_t = t->get<double>();
    item.gap_duration_s = dur;
    return EventParse::Ok;
  }
  if (key != "deadman" && key != "estop" && key != "reset") return EventParse::Ignored;
  const auto pressed = obj.find("pressed");
  if (t == obj.end() || !t->is_number() || pressed == obj.end() || !pressed->is_boolean())
    return EventParse::Malformed;
  item.kind = ReplayItem::Kind::Event;
  item.raw_t = t->get<double>();
  item.event.key = key;
  item.event.pressed = pressed->get<bool>();
  return EventParse::Ok;
}

}  // namespace

ReplayData parse_replay(std::istream& in) {
  ReplayData out;
  std::vector<ReplayItem> parsed;
  std::string line;
  std::size_t lineno = 0;
  bool first_nonblank = true;
  std::uint64_t frame_line_index = 0;
  std::optional<double> last_ts;

  auto malformed = [&](const char* why) {
    ++out.stats.malformed;
    if (out.stats.malformed % 100 == 1)
      log_message(LogLevel::Warn, "replay: malformed line " + std::to_string(lineno) + " (" + why +
                                      "); " + std::to_string(out.stats.malformed) + " so far");
  };

  while (std::getline(in, line)) {
    ++lineno;
    const std::string s = trim(line);
    if (s.empty()) continue;
    const bool is_first = first_nonblank;
    first_nonblank = false;

    const json obj = json::parse(s, nullptr, /*allow_exceptions=*/false);
    if (is_first && obj.is_object() && obj.contains("itu_replay")) {
      out.header = parse_header(obj);
      continue;
    }
    ++out.stats.data_lines;
    if (obj.is_discarded() || !obj.is_object()) {
      malformed("not a JSON object");
      continue;
    }
    if (obj.contains("itu_replay")) {
      malformed("header not on the first line");
      continue;
    }

    ReplayItem item;
    if (obj.contains("event")) {
      switch (parse_event(obj, item)) {
        case EventParse::Malformed: malformed("bad event"); continue;
        case EventParse::Ignored: ++out.stats.ignored_events; continue;
        case EventParse::Ok: break;
      }
      if (item.kind == ReplayItem::Kind::Gap) ++out.stats.gaps; else ++out.stats.events;
      parsed.push_back(std::move(item));
      continue;
    }

    const std::uint64_t id = frame_line_index++;
    if (!parse_frame(obj, id, item)) {
      malformed("bad frame");
      continue;
    }
    if (last_ts.has_value() && !(item.raw_t > *last_ts)) {
      ++out.stats.nonmonotonic;
      continue;
    }
    last_ts = item.raw_t;
    ++out.stats.frames;
    parsed.push_back(std::move(item));
  }

  if (out.stats.frames == 0) throw ReplayError("replay: no frames");

  double last_frame_ts = 0.0;
  bool first = true;
  for (const auto& it : parsed) {
    if (it.kind != ReplayItem::Kind::Frame) continue;
    if (first) out.first_ts = it.raw_t;
    first = false;
    last_frame_ts = it.raw_t;
  }
  // Event / gap time window (doc §2.2): an event or gap whose t lies more than
  // kReplayEventWindowS before the first or after the last accepted frame (or a
  // gap ending past that) is malformed (counted, dropped) — e.g. an epoch t in
  // a 0-based file, or 1e300, which would overflow the realtime pacing and
  // stall the lockstep tick loop.
  {
    const double lo = out.first_ts - kReplayEventWindowS;
    const double hi = last_frame_ts + kReplayEventWindowS;
    std::size_t dropped = 0;
    std::vector<ReplayItem> kept;
    kept.reserve(parsed.size());
    for (auto& it : parsed) {
      if (it.kind != ReplayItem::Kind::Frame) {
        const double end = it.raw_t + (it.kind == ReplayItem::Kind::Gap ? it.gap_duration_s : 0.0);
        if (!(it.raw_t >= lo && end <= hi)) {
          ++dropped;
          ++out.stats.malformed;
          if (it.kind == ReplayItem::Kind::Gap) --out.stats.gaps; else --out.stats.events;
          continue;
        }
      }
      kept.push_back(std::move(it));
    }
    if (dropped > 0)
      log_message(LogLevel::Warn, "replay: " + std::to_string(dropped) +
                                      " event/gap line(s) outside the frames' time range +- " +
                                      std::to_string(static_cast<int>(kReplayEventWindowS)) +
                                      " s (malformed, dropped)");
    parsed = std::move(kept);
  }
  // Time order; on equal raw time events/gaps before frames; else file order.
  std::stable_sort(parsed.begin(), parsed.end(), [](const ReplayItem& a, const ReplayItem& b) {
    if (a.raw_t != b.raw_t) return a.raw_t < b.raw_t;
    const int ra = a.kind == ReplayItem::Kind::Frame ? 1 : 0;
    const int rb = b.kind == ReplayItem::Kind::Frame ? 1 : 0;
    return ra < rb;
  });
  for (auto& it : parsed) {
    it.t = it.raw_t - out.first_ts;
    if (it.kind == ReplayItem::Kind::Frame) it.frame.frame.timestamp = it.t;
    if (it.kind == ReplayItem::Kind::Event) it.event.t = it.t;
  }
  out.items = std::move(parsed);
  return out;
}

ReplayData load_replay(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw ReplayError("replay: cannot open " + path);
  return parse_replay(f);
}

// ---------------------------------------------------------------------------

ReplaySource::ReplaySource(ReplayData data, Pacing pacing, std::function<void()> on_event_overflow,
                           bool loop)
    : data_(std::move(data)), pacing_(pacing), loop_(loop && pacing == Pacing::Realtime),
      fifo_(std::move(on_event_overflow)) {}

double ReplaySource::loop_period() const {
  double end = 0.0, first_frame = 0.0, last_frame = 0.0;
  std::size_t frames = 0;
  for (const ReplayItem& it : data_.items) {
    end = std::max(end, it.t + (it.kind == ReplayItem::Kind::Gap ? it.gap_duration_s : 0.0));
    if (it.kind != ReplayItem::Kind::Frame) continue;
    if (frames++ == 0) first_frame = it.t;
    last_frame = it.t;
  }
  double frame_dt = 1.0 / 30.0;
  if (data_.header.fps && *data_.header.fps > 0.0 && std::isfinite(*data_.header.fps))
    frame_dt = 1.0 / *data_.header.fps;
  else if (frames > 1 && last_frame > first_frame)
    frame_dt = (last_frame - first_frame) / static_cast<double>(frames - 1);
  return end + frame_dt;
}

ReplaySource::~ReplaySource() { stop(); }

void ReplaySource::start() {
  if (pacing_ == Pacing::Lockstep) {
    state_ = SourceState::Ready;
    return;
  }
  if (pace_thread_.joinable()) return;
  {
    std::lock_guard<std::mutex> lk(pace_mtx_);
    pace_stop_ = false;
  }
  state_ = SourceState::Ready;
  pace_thread_ = std::thread([this] { pace_loop(); });
}

void ReplaySource::stop() {
  {
    std::lock_guard<std::mutex> lk(pace_mtx_);
    pace_stop_ = true;
  }
  pace_cv_.notify_all();
  if (pace_thread_.joinable()) pace_thread_.join();
  slot_.stop();
  state_ = SourceState::Stopped;
}

void ReplaySource::pace_loop() {
  using clock = std::chrono::steady_clock;
  const auto base = clock::now();
  const double period = loop_ ? loop_period() : 0.0;
  try {
    for (std::uint64_t k = 0;; ++k) {
      const double shift = static_cast<double>(k) * period;
      for (const ReplayItem& it : data_.items) {
        const double t = it.t + shift;
        // Clamp before duration_cast (a huge double -> int64 ticks is UB). The
        // parser already bounds item times; this only guards the conversion.
        const double t_s = std::isfinite(t) ? std::clamp(t, 0.0, kMaxPaceOffsetS) : 0.0;
        const auto due = base + std::chrono::duration_cast<clock::duration>(
                                    std::chrono::duration<double>(t_s));
        {
          std::unique_lock<std::mutex> lk(pace_mtx_);
          if (pace_cv_.wait_until(lk, due, [this] { return pace_stop_; })) return;
        }
        switch (it.kind) {
          case ReplayItem::Kind::Frame: {
            FrameItem f = it.frame;
            f.frame.timestamp += shift;
            slot_.put(std::move(f));
            break;
          }
          case ReplayItem::Kind::Event: {
            OperatorEvent e = it.event;
            e.t += shift;
            fifo_.push(std::move(e));
            break;
          }
          case ReplayItem::Kind::Gap: break;  // silence comes from the item times
        }
      }
      if (!loop_) break;
    }
  } catch (const std::exception& e) {
    log_message(LogLevel::Error, std::string("replay pacing thread failed: ") + e.what());
    state_ = SourceState::Lost;
    return;
  }
  // End of file: the consumer can still take the last frame; then timeouts.
  state_ = SourceState::Stopped;
}

std::optional<FrameItem> ReplaySource::next_frame(double timeout_s) {
  if (pacing_ == Pacing::Realtime) return slot_.take(timeout_s);
  if (state_.load() != SourceState::Ready) return std::nullopt;
  while (cursor_ < data_.items.size()) {
    const ReplayItem& it = data_.items[cursor_++];
    if (it.kind == ReplayItem::Kind::Frame) return it.frame;
    if (it.kind == ReplayItem::Kind::Event) pending_events_.push_back(it.event);
  }
  state_ = SourceState::Stopped;
  return std::nullopt;
}

std::vector<OperatorEvent> ReplaySource::drain_events() {
  if (pacing_ == Pacing::Realtime) return fifo_.drain();
  if (state_.load() == SourceState::Ready) {
    while (cursor_ < data_.items.size() &&
           data_.items[cursor_].kind != ReplayItem::Kind::Frame) {
      const ReplayItem& it = data_.items[cursor_++];
      if (it.kind == ReplayItem::Kind::Event) pending_events_.push_back(it.event);
    }
  }
  std::vector<OperatorEvent> out = std::move(pending_events_);
  pending_events_.clear();
  return out;
}

}  // namespace itu
