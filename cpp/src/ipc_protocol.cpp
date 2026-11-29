// IPC v1 wire codec (APP_LOOP_AND_IPC.md §4.3-§4.5). Validation rules mirror
// itu_sidecar/protocol.py exactly; cpp/tools/ipc/ipc_vectors.json pins both.
#include "itu/ipc_protocol.hpp"

#include <cstring>
#include <limits>

namespace itu::ipc {

using json = nlohmann::json;

namespace {

// ---- explicit little-endian byte access (host order independent) ----
void put_u16(std::uint8_t* p, std::uint16_t v) {
  p[0] = static_cast<std::uint8_t>(v);
  p[1] = static_cast<std::uint8_t>(v >> 8);
}
void put_u32(std::uint8_t* p, std::uint32_t v) {
  for (int i = 0; i < 4; ++i) p[i] = static_cast<std::uint8_t>(v >> (8 * i));
}
void put_u64(std::uint8_t* p, std::uint64_t v) {
  for (int i = 0; i < 8; ++i) p[i] = static_cast<std::uint8_t>(v >> (8 * i));
}
std::uint16_t get_u16(const std::uint8_t* p) {
  return static_cast<std::uint16_t>(p[0] | (p[1] << 8));
}
std::uint32_t get_u32(const std::uint8_t* p) {
  std::uint32_t v = 0;
  for (int i = 3; i >= 0; --i) v = (v << 8) | p[i];
  return v;
}
std::uint64_t get_u64(const std::uint8_t* p) {
  std::uint64_t v = 0;
  for (int i = 7; i >= 0; --i) v = (v << 8) | p[i];
  return v;
}

[[noreturn]] void bad(const std::string& msg) { throw IpcError(Errc::MalformedPayload, msg); }

constexpr std::int64_t kI64Min = std::numeric_limits<std::int64_t>::min();
constexpr std::int64_t kI64Max = std::numeric_limits<std::int64_t>::max();

const json& get(const json& o, const char* key) {
  auto it = o.find(key);
  if (it == o.end()) bad(std::string("missing key '") + key + "'");
  return *it;
}

const std::string& get_str(const json& o, const char* key) {
  const json& v = get(o, key);
  if (!v.is_string()) bad(std::string("'") + key + "' must be a string");
  return v.get_ref<const std::string&>();
}

bool get_bool(const json& o, const char* key) {
  const json& v = get(o, key);
  if (!v.is_boolean()) bad(std::string("'") + key + "' must be a bool");
  return v.get<bool>();
}

// Signed range [lo, hi]; JSON integers only (no bool, no 1.0).
std::int64_t get_int(const json& o, const char* key, std::int64_t lo, std::int64_t hi) {
  const json& v = get(o, key);
  const std::string err = std::string("'") + key + "' must be an integer in [" +
                          std::to_string(lo) + ", " + std::to_string(hi) + "]";
  if (v.is_number_unsigned()) {
    const std::uint64_t u = v.get<std::uint64_t>();
    if (hi < 0 || u > static_cast<std::uint64_t>(hi)) bad(err);
    const auto s = static_cast<std::int64_t>(u);
    if (s < lo) bad(err);
    return s;
  }
  if (!v.is_number_integer()) bad(err);
  const std::int64_t s = v.get<std::int64_t>();
  if (s < lo || s > hi) bad(err);
  return s;
}

void get_u64_field(const json& o, const char* key) {
  const json& v = get(o, key);
  if (v.is_number_unsigned()) return;
  if (v.is_number_integer() && v.get<std::int64_t>() >= 0) return;
  bad(std::string("'") + key + "' must be an integer in [0, 2^64-1]");
}

void get_num(const json& o, const char* key, bool nullable = false) {
  const json& v = get(o, key);
  if (v.is_null() && nullable) return;
  if (!v.is_number()) bad(std::string("'") + key + "' must be a number");
}

std::string get_enum(const json& o, const char* key, std::initializer_list<const char*> allowed) {
  const std::string& v = get_str(o, key);
  for (const char* a : allowed)
    if (v == a) return v;
  bad(std::string("'") + key + "'='" + v + "' not allowed");
}

const json& get_obj(const json& o, const char* key) {
  const json& v = get(o, key);
  if (!v.is_object()) bad(std::string("'") + key + "' must be an object");
  return v;
}

void num_array(const json& v, std::size_t n, const std::string& what) {
  bool ok = v.is_array() && v.size() == n;
  if (ok)
    for (const json& x : v) ok = ok && (x.is_null() || x.is_number());
  if (!ok) bad(what + " must be an array of " + std::to_string(n) + " numbers/nulls");
}

void check_major(const json& o) {
  const std::int64_t major = get_int(o, "major", 0, kI64Max);
  if (major != kProtoMajor)
    throw IpcError(Errc::MajorMismatch, "peer major " + std::to_string(major) + ", ours " +
                                            std::to_string(kProtoMajor));
}

void validate_body(const json& b) {
  const std::string kind = get_enum(b, "kind", {"pixel2d", "world3d_hip", "camera3d_model"});
  const std::size_t dim = kind == "pixel2d" ? 2 : 3;
  for (const auto& [name, xy] : get_obj(b, "keypoints").items())
    num_array(xy, dim, "body.keypoints." + name);
  for (const auto& [name, c] : get_obj(b, "confidence").items())
    if (!(c.is_null() || c.is_number())) bad("body.confidence." + name + " must be a number/null");
  if (auto it = b.find("bbox_xyxy"); it != b.end() && !it->is_null())
    num_array(*it, 4, "body.bbox_xyxy");
  if (auto it = b.find("operator_reacquired"); it != b.end() && !it->is_boolean())
    bad("body.operator_reacquired must be a bool");  // minor 1
  if (auto it = b.find("wrist_image_xy"); it != b.end() && !it->is_null()) {
    if (!it->is_object()) bad("body.wrist_image_xy must be an object");
    for (const char* side : {"left", "right"})
      if (auto s = it->find(side); s != it->end() && !s->is_null())
        num_array(*s, 2, std::string("body.wrist_image_xy.") + side);
  }
}

void validate_hand(const json& h) {
  if (!h.is_object()) bad("hands[] entries must be objects");
  get_enum(h, "side", {"left", "right"});
  get_enum(h, "kind", {"wrist_rel_3d"});
  for (const auto& [idx, xyz] : get_obj(h, "landmarks").items())
    num_array(xyz, 3, "hands[].landmarks." + idx);
  get_num(h, "confidence", true);
}

void validate_result(const json& o) {
  get_u64_field(o, "frame_id");
  get_int(o, "capture_ns", kI64Min, kI64Max);
  const std::string status = get_enum(o, "status", {"ok", "no_body", "error", "dropped"});
  if (status == "dropped") return;  // carries only frame_id + capture_ns (§4.5)
  get_num(o, "infer_ms");
  const json& body = get(o, "body");
  if (body.is_null()) {
    if (status == "ok") bad("status 'ok' needs a body object");
  } else if (body.is_object()) {
    validate_body(body);
  } else {
    bad("'body' must be an object or null");
  }
  const json& hands = get(o, "hands");
  if (!hands.is_array()) bad("'hands' must be an array");
  for (const json& h : hands) validate_hand(h);
  const json& err = get(o, "error");
  if (status == "error") {
    if (!err.is_string()) bad("status 'error' needs an error string");
  } else if (!err.is_null() && !err.is_string()) {
    bad("'error' must be a string or null");
  }
}

// Container nesting pre-scan (outside strings) so a deep payload never reaches
// the parser. Same limit as Python's post-parse walk.
void check_depth(const std::uint8_t* d, std::size_t n) {
  int depth = 0;
  bool in_str = false, esc = false;
  for (std::size_t i = 0; i < n; ++i) {
    const std::uint8_t c = d[i];
    if (in_str) {
      if (esc) esc = false;
      else if (c == '\\') esc = true;
      else if (c == '"') in_str = false;
    } else if (c == '"') {
      in_str = true;
    } else if (c == '[' || c == '{') {
      if (++depth > kMaxJsonDepth) bad("nesting deeper than " + std::to_string(kMaxJsonDepth));
    } else if ((c == ']' || c == '}') && depth > 0) {
      --depth;
    }
  }
}

void check_frame_header(const FrameHeader& fh) {
  if (fh.format != kFrameFormatRgb8)
    bad("FRAME format " + std::to_string(fh.format) + " (only 1=rgb8)");
  if (fh.w == 0 || fh.h == 0) bad("FRAME w/h must be >= 1");
  if (fh.stride < static_cast<std::uint32_t>(fh.w) * 3u)
    bad("FRAME stride " + std::to_string(fh.stride) + " < w*3");
}

}  // namespace

// ---------------------------------------------------------------------------

const char* errc_name(Errc c) {
  switch (c) {
    case Errc::BadMagic: return "bad_magic";
    case Errc::ReservedNonzero: return "reserved_nonzero";
    case Errc::UnknownType: return "unknown_type";
    case Errc::PayloadTooLarge: return "payload_too_large";
    case Errc::Truncated: return "truncated";
    case Errc::TrailingData: return "trailing_data";
    case Errc::MajorMismatch: return "major_mismatch";
    case Errc::MalformedPayload: return "malformed_payload";
    case Errc::SeqGap: return "seq_gap";
  }
  return "unknown";
}

const char* msg_type_name(std::uint16_t t) {
  switch (t) {
    case 1: return "HELLO";
    case 2: return "HELLO_ACK";
    case 3: return "READY";
    case 4: return "FRAME";
    case 5: return "RESULT";
    case 6: return "HEARTBEAT";
    case 7: return "ERROR";
    case 8: return "BYE";
    default: return nullptr;
  }
}

bool is_known_msg_type(std::uint16_t t) { return msg_type_name(t) != nullptr; }

IpcError::IpcError(Errc code, const std::string& what)
    : std::runtime_error(std::string(errc_name(code)) + ": " + what), code_(code) {}

HeaderBytes pack_header(MsgType type, std::uint32_t seq, std::uint32_t payload_len) {
  const auto t = static_cast<std::uint16_t>(type);
  if (!is_known_msg_type(t)) throw IpcError(Errc::UnknownType, "msg_type " + std::to_string(t));
  if (payload_len > kMaxPayload)
    throw IpcError(Errc::PayloadTooLarge, std::to_string(payload_len) + " > cap");
  HeaderBytes b{};
  put_u32(&b[0], kMagic);
  put_u16(&b[4], t);
  put_u16(&b[6], 0);
  put_u32(&b[8], seq);
  put_u32(&b[12], payload_len);
  return b;
}

Header unpack_header(const std::uint8_t* data, std::size_t n) {
  if (n < kHeaderSize)
    throw IpcError(Errc::Truncated, "header needs 16 B, got " + std::to_string(n));
  const std::uint32_t magic = get_u32(data);
  if (magic != kMagic) throw IpcError(Errc::BadMagic, "magic " + std::to_string(magic));
  const std::uint16_t reserved = get_u16(data + 6);
  if (reserved != 0)
    throw IpcError(Errc::ReservedNonzero, "reserved " + std::to_string(reserved));
  const std::uint16_t t = get_u16(data + 4);
  if (!is_known_msg_type(t)) throw IpcError(Errc::UnknownType, "msg_type " + std::to_string(t));
  const std::uint32_t len = get_u32(data + 12);
  if (len > kMaxPayload) throw IpcError(Errc::PayloadTooLarge, std::to_string(len) + " > cap");
  return Header{static_cast<MsgType>(t), get_u32(data + 8), len};
}

void SeqTracker::check(std::uint32_t seq) {
  if (seq != expected_)
    throw IpcError(Errc::SeqGap,
                   "expected seq " + std::to_string(expected_) + ", got " + std::to_string(seq));
  ++expected_;  // wraps mod 2^32
}

// ---- JSON ----

std::string canonical_json(const json& j) {
  try {
    // nlohmann::json objects are std::map-backed (sorted keys); indent -1 = compact;
    // ensure_ascii=false = raw UTF-8; NaN/Inf serialise as null.
    return j.dump(-1, ' ', false, json::error_handler_t::strict);
  } catch (const json::exception& e) {
    bad(std::string("cannot serialise: ") + e.what());
  }
}

json parse_json_object(const std::uint8_t* data, std::size_t n) {
  // nlohmann silently skips a UTF-8 BOM; Python's json does not -> reject explicitly.
  if (n >= 3 && data[0] == 0xEF && data[1] == 0xBB && data[2] == 0xBF)
    bad("UTF-8 BOM not allowed");
  check_depth(data, n);
  json j = json::parse(data, data + n, nullptr, /*allow_exceptions=*/false);
  if (j.is_discarded()) bad("invalid JSON");
  if (!j.is_object()) bad("JSON payload must be an object");
  return j;
}

void validate_payload(MsgType type, const json& o) {
  if (!o.is_object()) bad("JSON payload must be an object");
  switch (type) {
    case MsgType::Hello: {
      if (get_str(o, "proto") != kProtoName) bad(std::string("proto must be '") + kProtoName + "'");
      check_major(o);
      get_int(o, "minor", 0, kI64Max);
      get_str(o, "token");
      get_str(o, "sidecar_version");
      get_int(o, "pid", 0, kI64Max);
      get_str(o, "python");
      get_str(o, "body_backend");
      get_str(o, "hand_backend");
      get_enum(o, "body_kind", {"pixel2d", "world3d_hip", "camera3d_model"});
      const json& caps = get(o, "caps");
      bool ok = caps.is_array();
      if (ok)
        for (const json& c : caps) ok = ok && c.is_string();
      if (!ok) bad("'caps' must be an array of strings");
      break;
    }
    case MsgType::HelloAck:
      if (get_bool(o, "accepted")) {
        check_major(o);
        get_int(o, "minor", 0, kI64Max);
        get_str(o, "session_id");
        get_int(o, "heartbeat_ms", 1, kI64Max);
        const json& img = get_obj(o, "image");
        get_int(img, "w", 1, 0xFFFF);
        get_int(img, "h", 1, 0xFFFF);
        get_enum(img, "format", {"rgb8"});
        get_int(o, "max_in_flight", 1, kI64Max);
      } else {
        get_str(o, "reason");
      }
      break;
    case MsgType::Ready:
      get_num(o, "load_ms");
      get_str(o, "device");
      get_int(o, "warmup_frames", 0, kI64Max);
      break;
    case MsgType::Result:
      validate_result(o);
      break;
    case MsgType::Heartbeat:
      get_enum(o, "state", {"loading", "ready", "busy", "draining"});
      get_int(o, "sent_ns", kI64Min, kI64Max);
      get_int(o, "frames_in", 0, kI64Max);
      get_int(o, "frames_out", 0, kI64Max);
      get_int(o, "dropped", 0, kI64Max);
      get_num(o, "last_infer_ms", true);
      break;
    case MsgType::Error:
      get_str(o, "code");
      get_str(o, "message");
      get_bool(o, "fatal");
      break;
    case MsgType::Bye:
      get_str(o, "reason");
      break;
    case MsgType::Frame:
      throw std::invalid_argument("FRAME has a binary payload, not JSON");
  }
}

// ---- FRAME ----

FrameView decode_frame_payload(const std::uint8_t* d, std::size_t n) {
  if (n < kFrameSubHeaderSize) bad("FRAME payload shorter than the 32 B sub-header");
  FrameView v;
  v.header.frame_id = get_u64(d);
  v.header.capture_ns = static_cast<std::int64_t>(get_u64(d + 8));
  v.header.w = get_u16(d + 16);
  v.header.h = get_u16(d + 18);
  v.header.stride = get_u32(d + 20);
  v.header.format = d[24];
  for (std::size_t i = 25; i < kFrameSubHeaderSize; ++i)
    if (d[i] != 0) bad("FRAME pad bytes must be 0");
  check_frame_header(v.header);
  const std::uint64_t want = static_cast<std::uint64_t>(v.header.stride) * v.header.h;
  if (n - kFrameSubHeaderSize != want)
    bad("FRAME pixel bytes " + std::to_string(n - kFrameSubHeaderSize) +
        " != stride*h = " + std::to_string(want));
  v.pixels = d + kFrameSubHeaderSize;
  v.pixel_bytes = n - kFrameSubHeaderSize;
  return v;
}

std::array<std::uint8_t, kHeaderSize + kFrameSubHeaderSize> encode_frame_prefix(
    std::uint32_t seq, const FrameHeader& fh) {
  check_frame_header(fh);
  const std::uint64_t px = static_cast<std::uint64_t>(fh.stride) * fh.h;
  if (px > kMaxPayload - kFrameSubHeaderSize)
    throw IpcError(Errc::PayloadTooLarge, "FRAME " + std::to_string(px) + " B of pixels");
  std::array<std::uint8_t, kHeaderSize + kFrameSubHeaderSize> b{};
  const HeaderBytes h =
      pack_header(MsgType::Frame, seq, static_cast<std::uint32_t>(kFrameSubHeaderSize + px));
  std::memcpy(b.data(), h.data(), kHeaderSize);
  std::uint8_t* s = b.data() + kHeaderSize;
  put_u64(s, fh.frame_id);
  put_u64(s + 8, static_cast<std::uint64_t>(fh.capture_ns));
  put_u16(s + 16, fh.w);
  put_u16(s + 18, fh.h);
  put_u32(s + 20, fh.stride);
  s[24] = fh.format;  // s[25..31] stay 0 (pad)
  return b;
}

std::vector<std::uint8_t> encode_frame(std::uint32_t seq, const FrameHeader& fh,
                                       const std::uint8_t* pixels, std::size_t n) {
  if (n != static_cast<std::uint64_t>(fh.stride) * fh.h)
    bad("pixels " + std::to_string(n) + " B != stride*h");
  const auto prefix = encode_frame_prefix(seq, fh);
  std::vector<std::uint8_t> out(prefix.begin(), prefix.end());
  out.insert(out.end(), pixels, pixels + n);
  return out;
}

// ---- messages ----

std::vector<std::uint8_t> encode_json(MsgType type, std::uint32_t seq, const json& body) {
  if (type == MsgType::Frame) throw std::invalid_argument("use encode_frame for FRAME");
  const std::string payload = canonical_json(body);
  const auto* p = reinterpret_cast<const std::uint8_t*>(payload.data());
  // Validate what goes on the wire (NaN already mapped to null), like Python.
  validate_payload(type, parse_json_object(p, payload.size()));
  if (payload.size() > kMaxPayload)
    throw IpcError(Errc::PayloadTooLarge, std::to_string(payload.size()) + " > cap");
  const HeaderBytes h = pack_header(type, seq, static_cast<std::uint32_t>(payload.size()));
  std::vector<std::uint8_t> out(h.begin(), h.end());
  out.insert(out.end(), p, p + payload.size());
  return out;
}

std::vector<std::uint8_t> encode_message(const Message& m) {
  if (m.type == MsgType::Frame) return encode_frame(m.seq, m.frame, m.pixels.data(), m.pixels.size());
  return encode_json(m.type, m.seq, m.body);
}

Message decode_payload(const Header& h, const std::uint8_t* payload, std::size_t n) {
  Message m;
  m.type = h.type;
  m.seq = h.seq;
  if (h.type == MsgType::Frame) {
    const FrameView v = decode_frame_payload(payload, n);
    m.frame = v.header;
    m.pixels.assign(v.pixels, v.pixels + v.pixel_bytes);
  } else {
    m.body = parse_json_object(payload, n);
    validate_payload(h.type, m.body);
  }
  return m;
}

Message decode_message(const std::uint8_t* data, std::size_t n) {
  const Header h = unpack_header(data, n);
  const std::size_t have = n - kHeaderSize;
  if (have < h.payload_len)
    throw IpcError(Errc::Truncated, "payload needs " + std::to_string(h.payload_len) +
                                        " B, got " + std::to_string(have));
  if (have > h.payload_len)
    throw IpcError(Errc::TrailingData, std::to_string(have - h.payload_len) + " B after payload");
  return decode_payload(h, data + kHeaderSize, h.payload_len);
}

std::vector<Message> decode_stream(const std::uint8_t* data, std::size_t n,
                                   std::uint32_t first_seq) {
  SeqTracker seqs(first_seq);
  std::vector<Message> out;
  std::size_t off = 0;
  while (off < n) {
    const Header h = unpack_header(data + off, n - off);
    if (n - off - kHeaderSize < h.payload_len)
      throw IpcError(Errc::Truncated, "message at offset " + std::to_string(off) + " is partial");
    seqs.check(h.seq);
    out.push_back(decode_payload(h, data + off + kHeaderSize, h.payload_len));
    off += kHeaderSize + h.payload_len;
  }
  return out;
}

// ---- token ----

bool token_equal(std::string_view expected, std::string_view got) {
  unsigned acc = expected.size() == got.size() ? 0u : 1u;
  for (std::size_t i = 0; i < expected.size(); ++i) {
    const unsigned char g = i < got.size() ? static_cast<unsigned char>(got[i]) : 0;
    acc |= static_cast<unsigned char>(expected[i]) ^ g;
  }
  return acc == 0;
}

}  // namespace itu::ipc
