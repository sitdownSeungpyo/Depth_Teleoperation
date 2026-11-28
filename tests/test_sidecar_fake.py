"""itu_sidecar.fake + connection.Inbox units (cpp/docs/APP_LOOP_AND_IPC.md §4.7, §4.10)."""

from __future__ import annotations

import json
import math
import threading
import time
from pathlib import Path

import pytest

from itu_sidecar import protocol as P
from itu_sidecar.connection import Inbox, InFrame
from itu_sidecar.fake import FakeEngine, Faults, load_results

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURE = REPO_ROOT / "tests" / "fixtures" / "arm_circle.jsonl"
NAN_FIXTURE = REPO_ROOT / "cpp" / "tools" / "e2e" / "fixtures" / "nan_frame.jsonl"
OPERATOR_FIXTURE = REPO_ROOT / "cpp" / "tools" / "e2e" / "fixtures" / "operator.jsonl"


def _frame(fid: int, index: int) -> InFrame:
    return InFrame(P.FrameHeader(fid, fid * 10, 1, 1, 3), b"\0\0\0", index)


def _valid(res: dict) -> None:
    P.validate_payload(P.MsgType.RESULT, P.parse_json_object(P.canonical_json(res)))


def test_replay_lines_become_camera3d_results() -> None:
    results = load_results(FIXTURE)
    lines = [json.loads(x) for x in FIXTURE.read_text(encoding="utf-8").splitlines() if x.strip()]
    assert len(results) == len(lines)
    r0 = results[0]
    assert r0["status"] == "ok" and r0["body"]["kind"] == "camera3d_model"
    assert r0["body"]["keypoints"]["right_wrist"] == lines[0]["keypoints"]["right_wrist"]
    assert r0["body"]["confidence"] == lines[0]["confidence"]


def test_header_and_event_lines_are_skipped() -> None:
    results = load_results(OPERATOR_FIXTURE)
    n_frames = 0
    for x in OPERATOR_FIXTURE.read_text(encoding="utf-8").splitlines():
        if x.strip():
            o = json.loads(x)
            n_frames += int("itu_replay" not in o and "event" not in o)
    assert len(results) == n_frames > 0


def test_null_coordinates_survive_as_null_on_the_wire() -> None:
    results = load_results(NAN_FIXTURE)
    nulls = [r for r in results if any(c is None for v in r["body"]["keypoints"].values() for c in v)]
    assert nulls, "nan_frame fixture should contain null coordinates"
    for r in nulls:
        _valid(r)


def test_result_jsonl_templates(tmp_path: Path) -> None:
    p = tmp_path / "r.jsonl"
    p.write_text(
        json.dumps({"frame_id": 9, "capture_ns": 1, "status": "no_body", "infer_ms": 1.0,
                    "body": None, "hands": [], "error": None}) + "\n",
        encoding="utf-8",
    )
    res = load_results(p)
    eng = FakeEngine(res)
    out = eng.infer(_frame(5, 0))
    assert out["frame_id"] == 5 and out["capture_ns"] == 50 and out["status"] == "no_body"
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"status": "ok", "frame_id": 1, "capture_ns": 0}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_results(bad)


def test_engine_answers_by_frame_order_and_wraps() -> None:
    results = load_results(FIXTURE)
    eng = FakeEngine(results)
    a = eng.infer(_frame(100, 0))
    b = eng.infer(_frame(101, len(results)))  # wraps to line 0
    assert a["body"] == b["body"]
    c = eng.infer(_frame(102, 1))
    assert c["body"] == results[1]["body"]
    for r in (a, b, c):
        _valid(r)


def test_engine_faults_shape_results() -> None:
    results = load_results(FIXTURE)
    eng = FakeEngine(results, Faults.parse(["nan_after=1"]))
    assert all(math.isfinite(v) for v in eng.infer(_frame(1, 0))["body"]["keypoints"]["left_wrist"])
    r = eng.infer(_frame(2, 1))
    assert all(math.isnan(v) for v in r["body"]["keypoints"]["left_wrist"])
    _valid(r)  # NaN -> null on the wire
    eng = FakeEngine(results, Faults.parse(["no_body_after=0"]))
    assert eng.infer(_frame(1, 0))["status"] == "no_body"
    eng = FakeEngine(results, Faults.parse(["result_error_after=1"]))
    assert eng.infer(_frame(1, 0))["status"] == "ok"
    r = eng.infer(_frame(2, 1))
    assert r["status"] == "error" and isinstance(r["error"], str)
    _valid(r)
    eng = FakeEngine(results, Faults.parse(["slow_ms=50"]))
    t0 = time.perf_counter()
    r = eng.infer(_frame(1, 0))
    assert time.perf_counter() - t0 >= 0.045 and r["infer_ms"] >= 45.0


def test_fault_parsing() -> None:
    f = Faults.parse(["crash_after=3", "bad_token", "slow_ms=20", "connect_delay_ms=500"])
    assert f.crash_after == 3 and f.bad_token and f.slow_ms == 20
    assert f.connect_delay_s == 0.5 and f.heartbeats_during_load
    assert not Faults.parse(["no_heartbeat_during_load"]).heartbeats_during_load
    for bad in (["crash_after"], ["bad_token=1"], ["nope"], ["slow_ms=x"], ["hang_after=-1"]):
        with pytest.raises(ValueError):
            Faults.parse(bad)
    h = Faults.parse(["bad_version", "bad_token"]).hello({"major": 1, "token": "a" * 32})
    assert h["major"] == 2 and h["token"] != "a" * 32


def test_inbox_latest_wins() -> None:
    box = Inbox()
    assert box.put(_frame(1, 0)) is None
    old = box.put(_frame(2, 1))
    assert old is not None and old.header.frame_id == 1
    got = box.get(0.0)
    assert got is not None and got.header.frame_id == 2
    assert box.get(0.01) is None


def test_inbox_close_wakes_getter_and_returns_queued() -> None:
    box = Inbox()
    out: list = []
    t = threading.Thread(target=lambda: out.append(box.get(5.0)))
    t.start()
    time.sleep(0.05)
    assert box.close() is None
    t.join(1.0)
    assert not t.is_alive() and out == [None]
    box2 = Inbox()
    box2.put(_frame(7, 0))
    q = box2.close()
    assert q is not None and q.header.frame_id == 7
    assert box2.put(_frame(8, 1)) is None and box2.get(0.0) is None
