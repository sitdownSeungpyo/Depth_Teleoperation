// IPC v1 codec (APP_LOOP_AND_IPC.md §4.3-§4.5, §7 P5.1): Python-generated
// cpp/tools/ipc/ipc_vectors.json decoded + re-encoded byte-identically, every
// invalid vector rejected with its error code, seq continuity, constant-time token.
#include "itu/ipc_protocol.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

using namespace itu::ipc;
using json = nlohmann::json;

namespace {

json load_vectors() {
  std::ifstream f(ITU_IPC_VECTORS_PATH);
  if (!f.is_open()) return json();
  json j;
  f >> j;
  return j;
}

const json& vectors() {
  static const json v = load_vectors();
  return v;
}

std::vector<std::uint8_t> unhex(const std::string& s) {
  std::vector<std::uint8_t> out(s.size() / 2);
  for (std::size_t i = 0; i < out.size(); ++i)
    out[i] = static_cast<std::uint8_t>(std::stoi(s.substr(2 * i, 2), nullptr, 16));
  return out;
}

std::string hex(const std::vector<std::uint8_t>& b) {
  static const char* d = "0123456789abcdef";
  std::string s;
  for (std::uint8_t c : b) {
    s += d[c >> 4];
    s += d[c & 15];
  }
  return s;
}

// Returns the error name, or "" when decoding succeeded.
template <class F>
std::string error_of(F&& f) {
  try {
    f();
  } catch (const IpcError& e) {
    return errc_name(e.code());
  }
  return "";
}

#define REQUIRE_VECTORS()                                                              \
  ASSERT_TRUE(vectors().is_object())                                                   \
      << "missing " << ITU_IPC_VECTORS_PATH                                            \
      << " — it is committed; regenerate with python cpp/tools/ipc/gen_ipc_vectors.py"

json small_hello() {
  return {{"proto", "itu-ipc"}, {"major", 1},          {"minor", 0},
          {"token", "00112233445566778899aabbccddeeff"}, {"sidecar_version", "t"},
          {"pid", 1},           {"python", "3.11"},    {"body_backend", "fake"},
          {"hand_backend", "fake"}, {"body_kind", "pixel2d"}, {"caps", json::array()}};
}

}  // namespace

TEST(IpcProtocol, ConstantsMatchVectors) {
  REQUIRE_VECTORS();
  const json& c = vectors()["constants"];
  EXPECT_EQ(c["magic"].get<std::uint32_t>(), kMagic);
  EXPECT_EQ(c["header_size"].get<std::size_t>(), kHeaderSize);
  EXPECT_EQ(c["max_payload"].get<std::uint32_t>(), kMaxPayload);
  EXPECT_EQ(c["frame_subheader_size"].get<std::size_t>(), kFrameSubHeaderSize);
  EXPECT_EQ(c["proto"].get<std::string>(), kProtoName);
  EXPECT_EQ(c["major"].get<std::int64_t>(), kProtoMajor);
  EXPECT_EQ(c["minor"].get<std::int64_t>(), kProtoMinor);
  EXPECT_EQ(c["max_json_depth"].get<int>(), kMaxJsonDepth);
  for (const auto& [name, val] : c["msg_types"].items()) {
    const char* n = msg_type_name(val.get<std::uint16_t>());
    ASSERT_NE(n, nullptr) << name;
    EXPECT_EQ(name, n);
  }
  std::vector<std::string> codes;
  for (int i = 0; i <= static_cast<int>(Errc::SeqGap); ++i)
    codes.emplace_back(errc_name(static_cast<Errc>(i)));
  EXPECT_EQ(c["error_codes"].get<std::vector<std::string>>(), codes);
}

TEST(IpcProtocol, ValidVectorsDecodeAndReencodeByteIdentical) {
  REQUIRE_VECTORS();
  const json& valid = vectors()["valid"];
  ASSERT_GE(valid.size(), 10u);
  for (const json& v : valid) {
    const std::string name = v["name"];
    SCOPED_TRACE(name);
    const std::vector<std::uint8_t> bytes = unhex(v["hex"]);
    Message m;
    ASSERT_NO_THROW(m = decode_message(bytes.data(), bytes.size()));
    EXPECT_EQ(static_cast<int>(m.type), v["msg_type"].get<int>());
    EXPECT_STREQ(msg_type_name(static_cast<std::uint16_t>(m.type)),
                 v["type_name"].get<std::string>().c_str());
    EXPECT_EQ(m.seq, v["seq"].get<std::uint32_t>());
    if (m.type == MsgType::Frame) {
      const json& f = v["frame"];
      EXPECT_EQ(m.frame.frame_id, f["frame_id"].get<std::uint64_t>());
      EXPECT_EQ(m.frame.capture_ns, f["capture_ns"].get<std::int64_t>());
      EXPECT_EQ(m.frame.w, f["w"].get<std::uint16_t>());
      EXPECT_EQ(m.frame.h, f["h"].get<std::uint16_t>());
      EXPECT_EQ(m.frame.stride, f["stride"].get<std::uint32_t>());
      EXPECT_EQ(m.frame.format, f["format"].get<std::uint8_t>());
      EXPECT_EQ(hex(m.pixels), f["pixels_hex"].get<std::string>());
    } else {
      EXPECT_EQ(m.body, v["payload"]);
      // Encoding the vector's decoded structure (not just our own decode) gives the same bytes.
      EXPECT_EQ(hex(encode_json(m.type, m.seq, v["payload"])), v["hex"].get<std::string>());
    }
    EXPECT_EQ(hex(encode_message(m)), v["hex"].get<std::string>());
  }
}

TEST(IpcProtocol, InvalidVectorsRejectedWithExpectedCode) {
  REQUIRE_VECTORS();
  const json& invalid = vectors()["invalid"];
  ASSERT_GE(invalid.size(), 20u);
  for (const json& v : invalid) {
    SCOPED_TRACE(v["name"].get<std::string>());
    const std::vector<std::uint8_t> bytes = unhex(v["hex"]);
    EXPECT_EQ(error_of([&] { decode_message(bytes.data(), bytes.size()); }),
              v["error"].get<std::string>());
  }
}

TEST(IpcProtocol, StreamVectorsSeqContinuityAndPartialTail) {
  REQUIRE_VECTORS();
  for (const json& s : vectors()["streams"]) {
    SCOPED_TRACE(s["name"].get<std::string>());
    const std::vector<std::uint8_t> bytes = unhex(s["hex"]);
    const auto first = s["first_seq"].get<std::uint32_t>();
    std::vector<Message> msgs;
    const std::string err = error_of([&] { msgs = decode_stream(bytes.data(), bytes.size(), first); });
    if (s.contains("error")) {
      EXPECT_EQ(err, s["error"].get<std::string>());
    } else {
      ASSERT_EQ(err, "");
      std::vector<std::uint32_t> seqs;
      for (const Message& m : msgs) seqs.push_back(m.seq);
      EXPECT_EQ(seqs, s["seqs"].get<std::vector<std::uint32_t>>());
    }
  }
}

TEST(IpcProtocol, HeaderIsLittleEndianRegardlessOfHost) {
  const HeaderBytes b = pack_header(MsgType::Result, 0x04030201u, 0x00080706u);
  const std::vector<std::uint8_t> want = {'I', 'T', 'U', '1', 5, 0, 0, 0,
                                          1,   2,   3,   4,   6, 7, 8, 0};
  EXPECT_EQ(std::vector<std::uint8_t>(b.begin(), b.end()), want);
  const Header h = unpack_header(b.data(), b.size());
  EXPECT_EQ(h.type, MsgType::Result);
  EXPECT_EQ(h.seq, 0x04030201u);
  EXPECT_EQ(h.payload_len, 0x00080706u);
}

TEST(IpcProtocol, EncodeRefusesOversizeAndUnknownType) {
  EXPECT_EQ(error_of([] { pack_header(MsgType::Frame, 0, kMaxPayload + 1); }), "payload_too_large");
  EXPECT_NO_THROW(pack_header(MsgType::Frame, 0, kMaxPayload));
  EXPECT_EQ(error_of([] { pack_header(static_cast<MsgType>(9), 0, 0); }), "unknown_type");
  // 8 MiB cap applies to the FRAME payload (sub-header + pixels).
  FrameHeader big{1, 0, 4096, 683, 4096 * 3, kFrameFormatRgb8};  // 8,392,704 B > cap - 32
  EXPECT_EQ(error_of([&] { encode_frame_prefix(0, big); }), "payload_too_large");
  FrameHeader vga{1, 0, 640, 480, 640 * 3, kFrameFormatRgb8};
  const auto prefix = encode_frame_prefix(7, vga);
  const Header h = unpack_header(prefix.data(), prefix.size());
  EXPECT_EQ(h.payload_len, 32u + 921600u);
}

TEST(IpcProtocol, EncodeValidatesSchemaAndMapsNonFiniteToNull) {
  EXPECT_EQ(error_of([] { encode_json(MsgType::Bye, 0, json{{"why", "x"}}); }), "malformed_payload");
  json hb = {{"state", "ready"},  {"sent_ns", 1},  {"frames_in", 0},
             {"frames_out", 0},   {"dropped", 0},
             {"last_infer_ms", std::numeric_limits<double>::quiet_NaN()}};
  const auto bytes = encode_json(MsgType::Heartbeat, 3, hb);
  const Message m = decode_message(bytes.data(), bytes.size());
  EXPECT_TRUE(m.body["last_infer_ms"].is_null());
  json bad_major = small_hello();
  bad_major["major"] = 2;
  EXPECT_EQ(error_of([&] { encode_json(MsgType::Hello, 0, bad_major); }), "major_mismatch");
  // Integers built in C++ are number_integer (signed) in nlohmann; still accepted.
  EXPECT_NO_THROW(encode_json(MsgType::Hello, 0, small_hello()));
  json r = {{"frame_id", 5}, {"capture_ns", -5}, {"status", "dropped"}};
  EXPECT_NO_THROW(encode_json(MsgType::Result, 0, r));
  r["frame_id"] = -1;
  EXPECT_EQ(error_of([&] { encode_json(MsgType::Result, 0, r); }), "malformed_payload");
}

TEST(IpcProtocol, FrameRoundTripZeroCopyView) {
  const FrameHeader fh{0x0102030405060708ull, -42, 3, 2, 12, kFrameFormatRgb8};
  std::vector<std::uint8_t> px(24);
  for (std::size_t i = 0; i < px.size(); ++i) px[i] = static_cast<std::uint8_t>(i * 7);
  const auto bytes = encode_frame(1, fh, px.data(), px.size());
  ASSERT_EQ(bytes.size(), kHeaderSize + kFrameSubHeaderSize + px.size());
  // frame_id little-endian at payload offset 0.
  EXPECT_EQ(bytes[16], 0x08);
  EXPECT_EQ(bytes[23], 0x01);
  const FrameView v = decode_frame_payload(bytes.data() + kHeaderSize, bytes.size() - kHeaderSize);
  EXPECT_EQ(v.header.frame_id, fh.frame_id);
  EXPECT_EQ(v.header.capture_ns, -42);
  EXPECT_EQ(v.pixels, bytes.data() + kHeaderSize + kFrameSubHeaderSize);
  EXPECT_EQ(std::vector<std::uint8_t>(v.pixels, v.pixels + v.pixel_bytes), px);
  EXPECT_EQ(error_of([&] { encode_frame(1, fh, px.data(), px.size() - 1); }), "malformed_payload");
}

TEST(IpcProtocol, SeqTrackerWrapsAndRejectsGaps) {
  SeqTracker t(0xFFFFFFFFu);
  EXPECT_NO_THROW(t.check(0xFFFFFFFFu));
  EXPECT_NO_THROW(t.check(0));
  EXPECT_EQ(error_of([&] { t.check(2); }), "seq_gap");
}

TEST(IpcProtocol, TokenEqualConstantTimeEveryBytePosition) {
  const std::string tok = "00112233445566778899aabbccddeeff";
  ASSERT_EQ(tok.size(), kTokenHexLen);
  EXPECT_TRUE(token_equal(tok, tok));
  for (std::size_t i = 0; i < tok.size(); ++i) {
    std::string t = tok;
    t[i] = t[i] == '0' ? '1' : '0';
    EXPECT_FALSE(token_equal(tok, t)) << "differs at " << i;
  }
  EXPECT_FALSE(token_equal(tok, ""));
  EXPECT_FALSE(token_equal(tok, tok.substr(0, 31)));
  EXPECT_FALSE(token_equal(tok, tok + "0"));
  EXPECT_FALSE(token_equal("", tok));
  EXPECT_TRUE(token_equal("", ""));
}
