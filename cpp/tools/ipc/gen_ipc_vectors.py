"""Generate the IPC v1 cross-language test vectors (APP_LOOP_AND_IPC.md §4.3-§4.5).

    python cpp/tools/ipc/gen_ipc_vectors.py           # (re)write ipc_vectors.json
    python cpp/tools/ipc/gen_ipc_vectors.py --check   # regenerate in memory, diff, exit 1 on drift

Encodings come from itu_sidecar.protocol (the Python codec). Consumers:
cpp/tests/test_ipc_protocol.cpp and tests/test_ipc_protocol.py both decode every
`valid` vector, compare with the decoded structure, re-encode and require identical
bytes; every `invalid` vector must fail with its `error` code; every `stream` must
decode to `seqs` or fail with `error`.

Stdlib only.
"""

from __future__ import annotations

import argparse
import difflib
import json
import struct
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from itu_sidecar import protocol as P  # noqa: E402
from itu_sidecar.protocol import MsgType as T  # noqa: E402

OUT = Path(__file__).resolve().parent / "ipc_vectors.json"
TOKEN = "00112233445566778899aabbccddeeff"


def raw_header(magic: int, msg_type: int, reserved: int, seq: int, payload_len: int) -> bytes:
    return struct.pack("<IHHII", magic, msg_type, reserved, seq, payload_len)


def raw_json(msg_type: int, payload: bytes, seq: int = 0) -> bytes:
    """Frame an arbitrary (possibly invalid) payload with a valid header."""
    return raw_header(P.MAGIC, msg_type, 0, seq, len(payload)) + payload


def raw_frame(frame_id: int, capture_ns: int, w: int, h: int, stride: int, fmt: int,
              pad: bytes, pixels: bytes, seq: int = 0) -> bytes:
    sub = struct.pack("<QqHHIB7s", frame_id, capture_ns, w, h, stride, fmt, pad)
    return raw_json(T.FRAME, sub + pixels, seq)


# ---------------------------------------------------------------------------
# Valid message bodies
# ---------------------------------------------------------------------------

HELLO = {"proto": "itu-ipc", "major": 1, "minor": 0, "token": TOKEN,
         "sidecar_version": "0.1.0", "pid": 4242, "python": "3.11.9",
         "body_backend": "rtmpose", "hand_backend": "mediapipe", "body_kind": "pixel2d",
         "caps": ["hands", "wrist_xy"]}

RESULT_OK = {
    "frame_id": 371, "capture_ns": 123456789000, "infer_ms": 18.2, "status": "ok",
    "body": {"kind": "pixel2d",
             "keypoints": {"left_wrist": [312.4, 201.7], "right_wrist": [float("nan"), 0.0],
                           "nose": [320.0, 88.25]},
             "confidence": {"left_wrist": 0.91, "right_wrist": None, "nose": 0.5},
             "bbox_xyxy": [100, 40, 520, 470],
             "wrist_image_xy": {"left": [0.49, 0.42], "right": [0.61, 0.44]}},
    "hands": [{"side": "left", "kind": "wrist_rel_3d",
               "landmarks": {"0": [0, 0, 0], "5": [0.012, -0.034, 0.005],
                             "9": [0.01, -0.041, 0.004], "17": [-0.015, -0.03, 0.002]},
               "confidence": 0.88}],
    "error": None}


def nested(depth: int) -> dict[str, Any]:
    """An object whose total container depth (root included) is `depth`."""
    inner: Any = []
    for _ in range(depth - 2):
        inner = [inner]
    return {"reason": "deep", "x": inner}


def valid_messages() -> list[tuple[str, int, int, Any]]:
    """(name, type, seq, body). FRAME bodies are (FrameHeader, pixels)."""
    px_2x2 = bytes(range(1, 7)) + b"\xee\xee" + bytes(range(7, 13)) + b"\xff\xff"
    return [
        ("hello", T.HELLO, 0, HELLO),
        ("hello_minor3_unknown_keys", T.HELLO, 1,
         {**HELLO, "minor": 3, "x_future": {"b": [1, 2], "a": None}}),
        ("hello_ack_accepted", T.HELLO_ACK, 0,
         {"accepted": True, "major": 1, "minor": 0, "session_id": "s-0001",
          "heartbeat_ms": 200, "image": {"w": 640, "h": 480, "format": "rgb8"},
          "max_in_flight": 2}),
        ("hello_ack_rejected", T.HELLO_ACK, 0, {"accepted": False, "reason": "major mismatch"}),
        ("ready", T.READY, 2, {"load_ms": 9876.5, "device": "cuda:0", "warmup_frames": 3}),
        ("frame_2x2_stride8", T.FRAME, 5,
         (P.FrameHeader(frame_id=371, capture_ns=123456789000, w=2, h=2, stride=8), px_2x2)),
        ("frame_extremes", T.FRAME, 0xFFFFFFFF,
         (P.FrameHeader(frame_id=2**64 - 1, capture_ns=-(2**63), w=1, h=1, stride=3),
          b"\x00\x80\xff")),
        ("result_ok_pixel2d", T.RESULT, 0xFFFFFFFF, RESULT_OK),
        ("result_ok_world3d", T.RESULT, 7,
         {"frame_id": 372, "capture_ns": 123489000000, "infer_ms": 21, "status": "ok",
          "body": {"kind": "world3d_hip", "keypoints": {"left_wrist": [0.1, -0.2, 0.3]},
                   "confidence": {"left_wrist": 1}},
          "hands": [], "error": None}),
        ("result_ok_operator_reacquired", T.RESULT, 12,
         {**RESULT_OK, "body": {**RESULT_OK["body"], "operator_reacquired": True}}),
        ("result_no_body", T.RESULT, 8,
         {"frame_id": 373, "capture_ns": 0, "infer_ms": 4.5, "status": "no_body",
          "body": None, "hands": [], "error": None}),
        ("result_error", T.RESULT, 9,
         {"frame_id": 374, "capture_ns": 1, "infer_ms": 0.0, "status": "error",
          "body": None, "hands": [], "error": "CUDA out of memory"}),
        ("result_dropped", T.RESULT, 10, {"frame_id": 375, "capture_ns": 2, "status": "dropped"}),
        ("heartbeat_loading", T.HEARTBEAT, 0,
         {"state": "loading", "sent_ns": 5, "frames_in": 0, "frames_out": 0, "dropped": 0,
          "last_infer_ms": None}),
        ("heartbeat_floats", T.HEARTBEAT, 11,
         {"state": "busy", "sent_ns": -7, "frames_in": 2**63 - 1, "frames_out": 10,
          "dropped": 1, "last_infer_ms": 18.25,
          "x_floats": [0.1, 0.0001, 1e-05, 1e16, 1.5e300, 5e-324, -0.0, 0.30000000000000004,
                       2.5, 100.0, 123456789.125, 999999999999999.9, -1e-07]}),
        ("error_fatal", T.ERROR, 3, {"code": "cuda_abort", "message": "device lost", "fatal": True}),
        ("bye", T.BYE, 4, {"reason": "shutdown"}),
        ("bye_escapes_unicode", T.BYE, 5,
         {"reason": "q\"b\\s/ \n\t\r\b\f \u0001\u001f\u007f é — ✓ 😀"}),
        ("bye_depth_32", T.BYE, 6, nested(32)),
    ]


def encode_valid(t: int, seq: int, body: Any) -> bytes:
    if t == T.FRAME:
        fh, px = body
        return P.encode_frame(seq, fh, px)
    return P.encode_json(t, seq, body)


def describe_valid(name: str, t: int, seq: int, data: bytes) -> dict[str, Any]:
    m = P.decode_message(data)
    entry: dict[str, Any] = {"name": name, "hex": data.hex(), "msg_type": int(t),
                             "type_name": T(t).name, "seq": seq,
                             "payload_len": len(data) - P.HEADER_SIZE}
    if t == T.FRAME:
        f = m.frame
        assert f is not None
        entry["frame"] = {"frame_id": f.frame_id, "capture_ns": f.capture_ns, "w": f.w,
                          "h": f.h, "stride": f.stride, "format": f.format,
                          "pixels_hex": m.pixels.hex()}
    else:
        entry["payload"] = m.body
    return entry


# ---------------------------------------------------------------------------
# Invalid byte strings
# ---------------------------------------------------------------------------


def j(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def invalid_messages() -> list[tuple[str, bytes, str]]:
    hello = P.encode_json(T.HELLO, 0, HELLO)
    bye = P.encode_json(T.BYE, 0, {"reason": "x"})
    M = P.MAGIC

    def hello_with(**kv: Any) -> bytes:
        body = {**HELLO, **kv}
        return raw_json(T.HELLO, j({k: v for k, v in body.items() if v is not ...}))

    def ack_with(**kv: Any) -> bytes:
        body = {"accepted": True, "major": 1, "minor": 0, "session_id": "s",
                "heartbeat_ms": 200, "image": {"w": 640, "h": 480, "format": "rgb8"},
                "max_in_flight": 2, **kv}
        return raw_json(T.HELLO_ACK, j(body))

    def result_with(**kv: Any) -> bytes:
        body = {**RESULT_OK, **kv}
        return raw_json(T.RESULT, j(P._sanitize(body)))

    def body_with(**kv: Any) -> bytes:
        return result_with(body={**RESULT_OK["body"], **kv})

    def hb_with(**kv: Any) -> bytes:
        body = {"state": "ready", "sent_ns": 1, "frames_in": 1, "frames_out": 1,
                "dropped": 0, "last_infer_ms": 1.0, **kv}
        return raw_json(T.HEARTBEAT, j(body))

    px_ok = b"\x01" * 6
    return [
        # ---- header ----
        ("empty", b"", "truncated"),
        ("header_15_bytes", hello[:15], "truncated"),
        ("bad_magic_itu2", b"ITU2" + hello[4:], "bad_magic"),
        ("bad_magic_big_endian", struct.pack(">I", M) + hello[4:], "bad_magic"),
        ("reserved_0001", raw_header(M, T.BYE, 1, 0, 0), "reserved_nonzero"),
        ("reserved_8000", raw_header(M, T.BYE, 0x8000, 0, 0), "reserved_nonzero"),
        ("unknown_type_0", raw_header(M, 0, 0, 0, 0), "unknown_type"),
        ("unknown_type_9", raw_header(M, 9, 0, 0, 0), "unknown_type"),
        ("unknown_type_ffff", raw_header(M, 0xFFFF, 0, 0, 0), "unknown_type"),
        ("payload_cap_plus_1", raw_header(M, T.FRAME, 0, 0, P.MAX_PAYLOAD + 1), "payload_too_large"),
        ("payload_u32_max", raw_header(M, T.BYE, 0, 0, 0xFFFFFFFF), "payload_too_large"),
        ("payload_at_cap_no_body", raw_header(M, T.FRAME, 0, 0, P.MAX_PAYLOAD), "truncated"),
        ("order_magic_before_reserved", raw_header(M ^ 1, T.BYE, 1, 0, 0), "bad_magic"),
        ("order_reserved_before_type", raw_header(M, 0, 1, 0, 0), "reserved_nonzero"),
        ("order_type_before_size", raw_header(M, 99, 0, 0, P.MAX_PAYLOAD + 1), "unknown_type"),
        ("payload_truncated_1", hello[:-1], "truncated"),
        ("trailing_byte", hello + b"\x00", "trailing_data"),
        # ---- JSON syntax ----
        ("json_garbage", raw_json(T.BYE, b"{not json"), "malformed_payload"),
        ("json_empty_payload", raw_json(T.BYE, b""), "malformed_payload"),
        ("json_top_level_array", raw_json(T.BYE, b'["reason"]'), "malformed_payload"),
        ("json_top_level_string", raw_json(T.BYE, b'"x"'), "malformed_payload"),
        ("json_utf8_bom", raw_json(T.BYE, b"\xef\xbb\xbf" + bye[16:]), "malformed_payload"),
        ("json_nan_token", raw_json(T.BYE, b'{"reason":"x","v":NaN}'), "malformed_payload"),
        ("json_infinity_token", raw_json(T.BYE, b'{"reason":"x","v":-Infinity}'), "malformed_payload"),
        ("json_number_overflow", raw_json(T.BYE, b'{"reason":"x","v":1e400}'), "malformed_payload"),
        ("json_invalid_utf8", raw_json(T.BYE, b'{"reason":"\xc3\x28"}'), "malformed_payload"),
        ("json_lone_surrogate", raw_json(T.BYE, b'{"reason":"\\ud800"}'), "malformed_payload"),
        ("json_raw_control_char", raw_json(T.BYE, b'{"reason":"a\x01b"}'), "malformed_payload"),
        ("json_trailing_garbage", raw_json(T.BYE, b'{"reason":"x"} x'), "malformed_payload"),
        ("json_two_objects", raw_json(T.BYE, b'{"reason":"x"}{}'), "malformed_payload"),
        ("json_depth_33", raw_json(T.BYE, j(nested(33))), "malformed_payload"),
        ("json_depth_10000", raw_json(T.BYE, b'{"reason":"x","v":' + b"[" * 10000 + b"]" * 10000 + b"}"),
         "malformed_payload"),
        # ---- HELLO ----
        ("hello_major_2", hello_with(major=2), "major_mismatch"),
        ("hello_major_0", hello_with(major=0), "major_mismatch"),
        ("hello_major_2_missing_token", hello_with(major=2, token=...), "major_mismatch"),
        ("hello_major_string", hello_with(major="1"), "malformed_payload"),
        ("hello_major_float", hello_with(major=1.0), "malformed_payload"),
        ("hello_major_missing", hello_with(major=...), "malformed_payload"),
        ("hello_bad_proto_before_major", hello_with(proto="other", major=2), "malformed_payload"),
        ("hello_missing_token", hello_with(token=...), "malformed_payload"),
        ("hello_token_int", hello_with(token=1234), "malformed_payload"),
        ("hello_pid_negative", hello_with(pid=-1), "malformed_payload"),
        ("hello_pid_bool", hello_with(pid=True), "malformed_payload"),
        ("hello_body_kind_unknown", hello_with(body_kind="pixel3d"), "malformed_payload"),
        ("hello_caps_not_strings", hello_with(caps=["hands", 1]), "malformed_payload"),
        # ---- HELLO_ACK ----
        ("ack_major_2", ack_with(major=2), "major_mismatch"),
        ("ack_accepted_string", ack_with(accepted="true"), "malformed_payload"),
        ("ack_rejected_no_reason", raw_json(T.HELLO_ACK, b'{"accepted":false}'), "malformed_payload"),
        ("ack_image_w_0", ack_with(image={"w": 0, "h": 480, "format": "rgb8"}), "malformed_payload"),
        ("ack_image_w_65536", ack_with(image={"w": 65536, "h": 480, "format": "rgb8"}),
         "malformed_payload"),
        ("ack_image_bgr8", ack_with(image={"w": 640, "h": 480, "format": "bgr8"}), "malformed_payload"),
        ("ack_max_in_flight_0", ack_with(max_in_flight=0), "malformed_payload"),
        ("ack_heartbeat_ms_0", ack_with(heartbeat_ms=0), "malformed_payload"),
        # ---- READY ----
        ("ready_warmup_float", raw_json(T.READY, b'{"device":"cpu","load_ms":1,"warmup_frames":1.0}'),
         "malformed_payload"),
        ("ready_load_ms_string", raw_json(T.READY, b'{"device":"cpu","load_ms":"1","warmup_frames":1}'),
         "malformed_payload"),
        # ---- RESULT ----
        ("result_status_unknown", result_with(status="late"), "malformed_payload"),
        ("result_frame_id_negative", result_with(frame_id=-1), "malformed_payload"),
        ("result_frame_id_2p64", result_with(frame_id=2**64), "malformed_payload"),
        ("result_capture_ns_2p63", result_with(capture_ns=2**63), "malformed_payload"),
        ("result_capture_ns_min_minus_1", result_with(capture_ns=-(2**63) - 1), "malformed_payload"),
        ("result_ok_body_null", result_with(body=None), "malformed_payload"),
        ("result_ok_missing_hands", raw_json(T.RESULT, j({k: v for k, v in P._sanitize(RESULT_OK).items()
                                                          if k != "hands"})), "malformed_payload"),
        ("result_ok_missing_infer_ms", raw_json(T.RESULT, j({k: v for k, v in P._sanitize(RESULT_OK).items()
                                                             if k != "infer_ms"})), "malformed_payload"),
        ("result_error_without_message", result_with(status="error", body=None, error=None),
         "malformed_payload"),
        ("result_error_not_string", result_with(error=5), "malformed_payload"),
        ("result_hands_not_array", result_with(hands={}), "malformed_payload"),
        ("result_hand_side_middle", result_with(hands=[{**RESULT_OK["hands"][0], "side": "middle"}]),
         "malformed_payload"),
        ("result_hand_landmark_2d", result_with(hands=[{**RESULT_OK["hands"][0],
                                                        "landmarks": {"0": [0, 0]}}]),
         "malformed_payload"),
        ("result_pixel2d_3_values", body_with(keypoints={"nose": [1, 2, 3]}), "malformed_payload"),
        ("result_world3d_2_values", body_with(kind="world3d_hip", keypoints={"nose": [1, 2]}),
         "malformed_payload"),
        ("result_keypoint_string", body_with(keypoints={"nose": ["1", 2]}), "malformed_payload"),
        ("result_body_kind_unknown", body_with(kind="pixel3d"), "malformed_payload"),
        ("result_operator_reacquired_not_bool", body_with(operator_reacquired=1), "malformed_payload"),
        ("result_bbox_3_values", body_with(bbox_xyxy=[1, 2, 3]), "malformed_payload"),
        ("result_confidence_string", body_with(confidence={"nose": "high"}), "malformed_payload"),
        ("result_dropped_missing_capture_ns", raw_json(T.RESULT, b'{"frame_id":1,"status":"dropped"}'),
         "malformed_payload"),
        # ---- HEARTBEAT / ERROR / BYE ----
        ("heartbeat_state_unknown", hb_with(state="sleeping"), "malformed_payload"),
        ("heartbeat_dropped_negative", hb_with(dropped=-1), "malformed_payload"),
        ("error_missing_fatal", raw_json(T.ERROR, b'{"code":"x","message":"y"}'), "malformed_payload"),
        ("error_fatal_int", raw_json(T.ERROR, b'{"code":"x","fatal":1,"message":"y"}'), "malformed_payload"),
        ("bye_reason_null", raw_json(T.BYE, b'{"reason":null}'), "malformed_payload"),
        # ---- FRAME ----
        ("frame_short_subheader", raw_json(T.FRAME, b"\x00" * 31), "malformed_payload"),
        ("frame_pad_nonzero", raw_frame(1, 0, 2, 1, 6, 1, b"\x00" * 6 + b"\x01", px_ok), "malformed_payload"),
        ("frame_format_2", raw_frame(1, 0, 2, 1, 6, 2, b"\x00" * 7, px_ok), "malformed_payload"),
        ("frame_format_0", raw_frame(1, 0, 2, 1, 6, 0, b"\x00" * 7, px_ok), "malformed_payload"),
        ("frame_w_0", raw_frame(1, 0, 0, 1, 6, 1, b"\x00" * 7, px_ok), "malformed_payload"),
        ("frame_h_0", raw_frame(1, 0, 2, 0, 6, 1, b"\x00" * 7, b""), "malformed_payload"),
        ("frame_stride_lt_w3", raw_frame(1, 0, 2, 1, 5, 1, b"\x00" * 7, px_ok[:5]), "malformed_payload"),
        ("frame_pixels_short", raw_frame(1, 0, 2, 1, 6, 1, b"\x00" * 7, px_ok[:5]), "malformed_payload"),
        ("frame_pixels_long", raw_frame(1, 0, 2, 1, 6, 1, b"\x00" * 7, px_ok + b"\x00"), "malformed_payload"),
    ]


# ---------------------------------------------------------------------------
# Streams (seq continuity, partial tail)
# ---------------------------------------------------------------------------


def streams() -> list[dict[str, Any]]:
    def hb(seq: int) -> bytes:
        return P.encode_json(T.HEARTBEAT, seq, {"state": "ready", "sent_ns": seq, "frames_in": 0,
                                                "frames_out": 0, "dropped": 0, "last_infer_ms": None})

    def bye(seq: int) -> bytes:
        return P.encode_json(T.BYE, seq, {"reason": "s"})

    frame = P.encode_frame(2, P.FrameHeader(frame_id=9, capture_ns=9, w=1, h=1, stride=3), b"abc")
    items: list[tuple[str, int, bytes, list[int] | str]] = [
        ("empty", 0, b"", []),
        ("seq_0_1_2", 0, hb(0) + hb(1) + frame, [0, 1, 2]),
        ("seq_wrap", 0xFFFFFFFE, hb(0xFFFFFFFE) + hb(0xFFFFFFFF) + bye(0), [0xFFFFFFFE, 0xFFFFFFFF, 0]),
        ("first_seq_mismatch", 0, hb(1), "seq_gap"),
        ("seq_gap", 0, hb(0) + hb(2), "seq_gap"),
        ("seq_repeat", 0, hb(0) + hb(0), "seq_gap"),
        ("seq_backwards", 5, hb(5) + hb(4), "seq_gap"),
        ("partial_header_tail", 0, hb(0) + hb(1)[:10], "truncated"),
        ("partial_payload_tail", 0, hb(0) + hb(1)[:-1], "truncated"),
        ("bad_magic_mid_stream", 0, hb(0) + b"XXXX" + hb(1)[4:], "bad_magic"),
        ("malformed_mid_stream", 0, hb(0) + raw_json(T.BYE, b"{", seq=1), "malformed_payload"),
    ]
    out = []
    for name, first, data, expect in items:
        e: dict[str, Any] = {"name": name, "first_seq": first, "hex": data.hex()}
        if isinstance(expect, str):
            e["error"] = expect
        else:
            e["seqs"] = expect
        out.append(e)
    return out


# ---------------------------------------------------------------------------


def build() -> str:
    valid = []
    for name, t, seq, body in valid_messages():
        valid.append(describe_valid(name, t, seq, encode_valid(t, seq, body)))
    invalid = []
    for name, data, code in invalid_messages():
        assert code in P.ERROR_CODES, (name, code)
        try:
            P.decode_message(data)
        except P.IpcError as e:
            assert e.code == code, f"{name}: generator expected {code}, Python codec says {e.code}"
        else:
            raise AssertionError(f"{name}: Python codec accepted an invalid vector")
        invalid.append({"name": name, "hex": data.hex(), "error": code})
    stream_vectors = streams()
    for s in stream_vectors:
        data = bytes.fromhex(s["hex"])
        try:
            got = [m.seq for m in P.decode_stream(data, s["first_seq"])]
        except P.IpcError as e:
            assert s.get("error") == e.code, f"stream {s['name']}: {e.code}"
        else:
            assert s.get("seqs") == got, f"stream {s['name']}: {got}"
    doc = {
        "comment": "Generated by cpp/tools/ipc/gen_ipc_vectors.py; do not edit. "
                   "APP_LOOP_AND_IPC.md §4.3-§4.5.",
        "constants": {"magic": P.MAGIC, "header_size": P.HEADER_SIZE, "max_payload": P.MAX_PAYLOAD,
                      "frame_subheader_size": P.FRAME_SUBHEADER_SIZE, "proto": P.PROTO_NAME,
                      "major": P.PROTO_MAJOR, "minor": P.PROTO_MINOR,
                      "max_json_depth": P.MAX_JSON_DEPTH,
                      "msg_types": {m.name: int(m) for m in T},
                      "error_codes": list(P.ERROR_CODES)},
        "valid": valid,
        "invalid": invalid,
        "streams": stream_vectors,
    }
    return json.dumps(doc, indent=1, ensure_ascii=True) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="regenerate in memory and diff against the file")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    text = build()
    counts = json.loads(text)
    summary = (f"{len(counts['valid'])} valid, {len(counts['invalid'])} invalid, "
               f"{len(counts['streams'])} streams")
    if args.check:
        if not args.out.exists():
            print(f"IPC VECTORS CHECK FAILED: {args.out} missing")
            return 1
        old = args.out.read_text(encoding="utf-8")
        if old != text:
            diff = difflib.unified_diff(old.splitlines(), text.splitlines(), "committed", "regenerated",
                                        lineterm="", n=1)
            print("\n".join(list(diff)[:60]))
            print(f"IPC VECTORS CHECK FAILED: {args.out} differs from the generator")
            return 1
        print(f"ipc vectors OK: {summary} ({args.out})")
        return 0
    args.out.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {args.out}: {summary}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
