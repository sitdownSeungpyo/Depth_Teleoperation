// IPC v1 wire codec (APP_LOOP_AND_IPC.md §4.3-§4.5). Pure encode/decode +
// validation: no sockets, no threads (those are P5.2). Mirror of
// itu_sidecar/protocol.py; both are pinned by cpp/tools/ipc/ipc_vectors.json.
//
// Wire format (all integers little-endian, packed byte-by-byte, so the host
// byte order does not matter):
//   header (16 B): u32 magic=0x31555449 ("ITU1") | u16 msg_type | u16 reserved=0
//                  | u32 seq | u32 payload_len (<= kMaxPayload = 8 MiB)
//   FRAME payload: 32 B sub-header u64 frame_id | i64 capture_ns | u16 w | u16 h
//                  | u32 stride | u8 format(1=rgb8) | u8[7] pad=0, then stride*h bytes
//   other payloads: one UTF-8 JSON object. Writers emit canonical JSON (sorted keys,
//                  compact, raw UTF-8, non-finite -> null); readers accept any valid
//                  JSON object and ignore unknown keys (minor-version rule).
//
// Check order: truncated (< 16 B) -> bad_magic -> reserved_nonzero -> unknown_type
// -> payload_too_large -> body length (truncated / trailing_data) -> payload
// (malformed_payload; major_mismatch for HELLO / accepted HELLO_ACK). Every failure
// throws IpcError carrying an Errc.
#pragma once

#include <nlohmann/json.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace itu::ipc {

inline constexpr std::uint32_t kMagic = 0x31555449u;  // bytes 'I','T','U','1'
inline constexpr std::size_t kHeaderSize = 16;
inline constexpr std::uint32_t kMaxPayload = 8u * 1024u * 1024u;
inline constexpr std::size_t kFrameSubHeaderSize = 32;
inline constexpr std::uint8_t kFrameFormatRgb8 = 1;
inline constexpr const char* kProtoName = "itu-ipc";
inline constexpr std::int64_t kProtoMajor = 1;
// minor 1: RESULT body.operator_reacquired (optional bool, default false).
inline constexpr std::int64_t kProtoMinor = 1;
inline constexpr int kMaxJsonDepth = 32;  // container nesting, root object = 1
inline constexpr std::size_t kTokenHexLen = 32;  // 128-bit token, lowercase hex

enum class MsgType : std::uint16_t {
  Hello = 1,
  HelloAck = 2,
  Ready = 3,
  Frame = 4,
  Result = 5,
  Heartbeat = 6,
  Error = 7,
  Bye = 8,
};

enum class Errc {
  BadMagic,
  ReservedNonzero,
  UnknownType,
  PayloadTooLarge,
  Truncated,
  TrailingData,
  MajorMismatch,
  MalformedPayload,
  SeqGap,
};

// Stable snake_case names shared with Python ("bad_magic", ...).
const char* errc_name(Errc c);
// "HELLO", "HELLO_ACK", ... ; nullptr for an unknown value.
const char* msg_type_name(std::uint16_t t);
bool is_known_msg_type(std::uint16_t t);

class IpcError : public std::runtime_error {
 public:
  IpcError(Errc code, const std::string& what);
  Errc code() const { return code_; }

 private:
  Errc code_;
};

struct Header {
  MsgType type = MsgType::Bye;
  std::uint32_t seq = 0;
  std::uint32_t payload_len = 0;
};

using HeaderBytes = std::array<std::uint8_t, kHeaderSize>;

// Throws PayloadTooLarge when payload_len > kMaxPayload.
HeaderBytes pack_header(MsgType type, std::uint32_t seq, std::uint32_t payload_len);
// Validates the first 16 bytes of data (bytes past 16 are ignored).
Header unpack_header(const std::uint8_t* data, std::size_t n);

// Per-direction sequence check (§4.3): first message carries `first`, then +1 mod 2^32.
class SeqTracker {
 public:
  explicit SeqTracker(std::uint32_t first = 0) : expected_(first) {}
  void check(std::uint32_t seq);  // throws SeqGap
  std::uint32_t expected() const { return expected_; }

 private:
  std::uint32_t expected_;
};

struct FrameHeader {
  std::uint64_t frame_id = 0;
  std::int64_t capture_ns = 0;
  std::uint16_t w = 0;
  std::uint16_t h = 0;
  std::uint32_t stride = 0;
  std::uint8_t format = kFrameFormatRgb8;
};

struct FrameView {
  FrameHeader header;
  const std::uint8_t* pixels = nullptr;  // stride * h bytes, points into the payload
  std::size_t pixel_bytes = 0;
};

struct Message {
  MsgType type = MsgType::Bye;
  std::uint32_t seq = 0;
  nlohmann::json body;  // JSON messages
  FrameHeader frame;    // FRAME only
  std::vector<std::uint8_t> pixels;  // FRAME only
};

// ---- JSON ----
// Canonical encoding shared with Python (sorted keys, compact, raw UTF-8, NaN/Inf -> null).
std::string canonical_json(const nlohmann::json& j);
// Strict parse of a JSON object payload (no BOM, depth <= kMaxJsonDepth). MalformedPayload.
nlohmann::json parse_json_object(const std::uint8_t* data, std::size_t n);
// Typed v1 schema check of a JSON payload. MalformedPayload / MajorMismatch.
void validate_payload(MsgType type, const nlohmann::json& body);

// ---- FRAME ----
// Zero-copy decode of a FRAME payload (sub-header + pixels). MalformedPayload.
FrameView decode_frame_payload(const std::uint8_t* data, std::size_t n);
// 16 B header + 32 B sub-header, for scatter/gather sends of the pixel buffer.
std::array<std::uint8_t, kHeaderSize + kFrameSubHeaderSize> encode_frame_prefix(
    std::uint32_t seq, const FrameHeader& fh);
std::vector<std::uint8_t> encode_frame(std::uint32_t seq, const FrameHeader& fh,
                                       const std::uint8_t* pixels, std::size_t n);

// ---- messages ----
// Validates body against the v1 schema, then frames it canonically.
std::vector<std::uint8_t> encode_json(MsgType type, std::uint32_t seq, const nlohmann::json& body);
std::vector<std::uint8_t> encode_message(const Message& m);
// Decodes a payload whose header was already validated by unpack_header.
Message decode_payload(const Header& h, const std::uint8_t* payload, std::size_t n);
// Exactly one complete message: Truncated if short, TrailingData if long.
Message decode_message(const std::uint8_t* data, std::size_t n);
// Back-to-back messages of one direction with seq continuity; partial tail -> Truncated.
std::vector<Message> decode_stream(const std::uint8_t* data, std::size_t n,
                                   std::uint32_t first_seq = 0);

// ---- token ----
// Constant-time compare (§4.2): XOR-accumulates over every byte of `expected`
// without an early exit; a length difference is folded into the result.
bool token_equal(std::string_view expected, std::string_view got);

}  // namespace itu::ipc
