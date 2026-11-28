"""IPC v1 codec (cpp/docs/APP_LOOP_AND_IPC.md §4.3-§4.5, §7 P5.1).

Same vectors as cpp/tests/test_ipc_protocol.cpp: decode + byte-identical re-encode,
invalid vectors rejected with their code, seq continuity, constant-time token compare.
"""

from __future__ import annotations

import json
import math
import struct
import subprocess
import sys
from pathlib import Path

import pytest

from itu_sidecar import protocol as P
from itu_sidecar.protocol import MsgType as T

REPO_ROOT = Path(__file__).resolve().parent.parent
GEN = REPO_ROOT / "cpp" / "tools" / "ipc" / "gen_ipc_vectors.py"
VECTORS_PATH = REPO_ROOT / "cpp" / "tools" / "ipc" / "ipc_vectors.json"
VECTORS = json.loads(VECTORS_PATH.read_text(encoding="utf-8"))
TOKEN = "00112233445566778899aabbccddeeff"


def _ids(items: list[dict]) -> list[str]:
    return [v["name"] for v in items]


def test_vectors_file_matches_generator() -> None:
    r = subprocess.run([sys.executable, str(GEN), "--check"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_constants_match_vectors() -> None:
    c = VECTORS["constants"]
    assert c["magic"] == P.MAGIC and struct.pack("<I", P.MAGIC) == b"ITU1"
    assert c["header_size"] == P.HEADER_SIZE == 16
    assert c["max_payload"] == P.MAX_PAYLOAD == 8 * 1024 * 1024
    assert c["frame_subheader_size"] == P.FRAME_SUBHEADER_SIZE == 32
    assert (c["proto"], c["major"], c["minor"]) == (P.PROTO_NAME, P.PROTO_MAJOR, P.PROTO_MINOR)
    assert c["msg_types"] == {m.name: int(m) for m in T}
    assert c["error_codes"] == list(P.ERROR_CODES)


@pytest.mark.parametrize("v", VECTORS["valid"], ids=_ids(VECTORS["valid"]))
def test_valid_vector_roundtrip(v: dict) -> None:
    data = bytes.fromhex(v["hex"])
    m = P.decode_message(data)
    assert int(m.msg_type) == v["msg_type"] and m.msg_type.name == v["type_name"]
    assert m.seq == v["seq"]
    if m.msg_type == T.FRAME:
        f = v["frame"]
        assert m.frame == P.FrameHeader(frame_id=f["frame_id"], capture_ns=f["capture_ns"], w=f["w"],
                                        h=f["h"], stride=f["stride"], format=f["format"])
        assert m.pixels.hex() == f["pixels_hex"]
    else:
        assert m.body == v["payload"]
        assert P.encode_json(m.msg_type, m.seq, v["payload"]) == data
    assert P.encode_message(m) == data


@pytest.mark.parametrize("v", VECTORS["invalid"], ids=_ids(VECTORS["invalid"]))
def test_invalid_vector_rejected(v: dict) -> None:
    with pytest.raises(P.IpcError) as e:
        P.decode_message(bytes.fromhex(v["hex"]))
    assert e.value.code == v["error"]


@pytest.mark.parametrize("s", VECTORS["streams"], ids=_ids(VECTORS["streams"]))
def test_stream_vector(s: dict) -> None:
    data = bytes.fromhex(s["hex"])
    if "error" in s:
        with pytest.raises(P.IpcError) as e:
            P.decode_stream(data, s["first_seq"])
        assert e.value.code == s["error"]
    else:
        assert [m.seq for m in P.decode_stream(data, s["first_seq"])] == s["seqs"]


def test_vector_coverage() -> None:
    assert {v["error"] for v in VECTORS["invalid"]} >= set(P.ERROR_CODES) - {"seq_gap"}
    assert "seq_gap" in {s.get("error") for s in VECTORS["streams"]}
    assert {v["msg_type"] for v in VECTORS["valid"]} == {int(m) for m in T}
    statuses = {v["payload"]["status"] for v in VECTORS["valid"] if v["msg_type"] == T.RESULT}
    assert statuses == set(P.RESULT_STATUSES)


def test_header_little_endian() -> None:
    b = P.pack_header(T.RESULT, 0x04030201, 0x00080706)
    assert b == b"ITU1\x05\x00\x00\x00\x01\x02\x03\x04\x06\x07\x08\x00"
    h = P.unpack_header(b)
    assert (h.msg_type, h.seq, h.payload_len, h.reserved) == (T.RESULT, 0x04030201, 0x00080706, 0)


def test_encode_refuses_oversize_and_unknown_type() -> None:
    with pytest.raises(P.IpcError) as e:
        P.pack_header(T.FRAME, 0, P.MAX_PAYLOAD + 1)
    assert e.value.code == "payload_too_large"
    P.pack_header(T.FRAME, 0, P.MAX_PAYLOAD)
    with pytest.raises(P.IpcError) as e:
        P.pack_header(9, 0, 0)
    assert e.value.code == "unknown_type"


def test_encode_validates_and_maps_nonfinite_to_null() -> None:
    with pytest.raises(P.IpcError) as e:
        P.encode_json(T.BYE, 0, {"why": "x"})
    assert e.value.code == "malformed_payload"
    data = P.encode_json(T.HEARTBEAT, 3, {"state": "ready", "sent_ns": 1, "frames_in": 0,
                                          "frames_out": 0, "dropped": 0,
                                          "last_infer_ms": math.inf})
    assert P.decode_message(data).body["last_infer_ms"] is None
    assert P.canonical_json({"b": [math.nan, (1, 2)], "a": "é"}) == '{"a":"é","b":[null,[1,2]]}'.encode()


def test_frame_zero_copy_view() -> None:
    fh = P.FrameHeader(frame_id=0x0102030405060708, capture_ns=-42, w=3, h=2, stride=12)
    px = bytes(i * 7 % 256 for i in range(24))
    data = P.encode_frame(1, fh, px)
    assert data[16] == 0x08 and data[23] == 0x01  # frame_id little-endian
    got, view = P.decode_frame_payload(memoryview(data)[P.HEADER_SIZE:])
    assert got == fh and isinstance(view, memoryview) and bytes(view) == px
    with pytest.raises(P.IpcError):
        P.encode_frame(1, fh, px[:-1])


def test_seq_tracker_wraps_and_rejects_gaps() -> None:
    t = P.SeqTracker(0xFFFFFFFF)
    t.check(0xFFFFFFFF)
    t.check(0)
    with pytest.raises(P.IpcError) as e:
        t.check(2)
    assert e.value.code == "seq_gap"


def test_token_equal_every_byte_position() -> None:
    assert len(TOKEN) == P.TOKEN_HEX_LEN
    assert P.token_equal(TOKEN, TOKEN)
    for i in range(len(TOKEN)):
        t = TOKEN[:i] + ("1" if TOKEN[i] == "0" else "0") + TOKEN[i + 1 :]
        assert not P.token_equal(TOKEN, t), i
    for other in ("", TOKEN[:31], TOKEN + "0"):
        assert not P.token_equal(TOKEN, other)
    assert not P.token_equal("", TOKEN)
    assert P.token_equal("", "")
