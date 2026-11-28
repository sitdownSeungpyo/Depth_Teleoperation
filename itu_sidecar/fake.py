"""Fake sidecar backend for GPU-free tests (cpp/docs/APP_LOOP_AND_IPC.md §4.10, §7 P5.2).

`FakeEngine` ignores the pixels and answers the k-th FRAME of a session (k counts
every FRAME received, dropped ones included) with line k mod n of a recording:

  * a replay JSONL (app/record.py v0/v1: SkeletonFrame lines; header and event
    lines are skipped) -> RESULT status "ok", body kind "camera3d_model" with the
    frame's camera-frame 3D keypoints and confidences (null coordinates stay
    null), no hands; or
  * RESULT JSONL (objects with a "status" key) -> used as templates; frame_id and
    capture_ns are replaced by the FRAME's.

`Faults` (``--fault name[=value]``, repeatable) injects the §4.8 failure modes.
"after=N" counts RESULTs sent (dropped ones excluded): the fault starts after
the N-th one.

  crash_after=N        os._exit(13) after N results (no BYE: EOF on the C++ side)
  hang_after=N         stop heartbeats, reads and results (C++ must kill us)
  slow_ms=M            every inference takes M ms longer
  stale_after=N        from result N on, every inference takes 250 ms longer
  bad_magic_after=N    send a header with a bad magic after N results
  seq_gap_after=N      skip one tx seq number after N results
  error_after=N        send ERROR fatal=true, BYE, exit(0) after N results
  result_error_after=N results after N have status "error" (fatal=false semantics)
  no_body_after=N      results after N have status "no_body"
  nan_after=N          results after N carry NaN (-> null) for left_wrist
  bad_version          HELLO with major=2
  bad_token            HELLO with a wrong token
  exit_during_load     exit(1) after HELLO_ACK, before READY
  no_ready             never send READY (heartbeats continue, state=loading)
  no_heartbeat_during_load   no heartbeats while loading (a GIL-blocking load)
  connect_delay_ms=M   wait M ms before connecting
  load_ms=M            simulated model load time (default 0)
"""

from __future__ import annotations

import copy
import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import protocol as P
from .connection import Hooks, InFrame, Session

log = logging.getLogger("itu_sidecar")

STALE_EXTRA_S = 0.25

_COUNT_FAULTS = (
    "crash_after",
    "hang_after",
    "stale_after",
    "bad_magic_after",
    "seq_gap_after",
    "error_after",
    "result_error_after",
    "no_body_after",
    "nan_after",
)
_MS_FAULTS = ("slow_ms", "connect_delay_ms", "load_ms")
_FLAG_FAULTS = (
    "bad_version",
    "bad_token",
    "exit_during_load",
    "no_ready",
    "no_heartbeat_during_load",
)


def _replay_line_to_result(obj: dict[str, Any]) -> dict[str, Any]:
    kps = obj.get("keypoints")
    conf = obj.get("confidence", {})
    if not isinstance(kps, dict) or not isinstance(conf, dict):
        raise ValueError("replay frame needs keypoints/confidence objects")
    return {
        "frame_id": 0,
        "capture_ns": 0,
        "infer_ms": 0.0,
        "status": "ok",
        "body": {
            "kind": "camera3d_model",
            "keypoints": {k: list(v) for k, v in kps.items()},
            "confidence": dict(conf),
        },
        "hands": [],
        "error": None,
    }


def load_results(path: str | Path) -> list[dict[str, Any]]:
    """RESULT templates from a replay JSONL or a RESULT JSONL. Raises ValueError."""
    out: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{lineno}: bad JSON: {e}") from e
            if not isinstance(obj, dict) or "itu_replay" in obj or "event" in obj:
                continue
            res = dict(obj) if "status" in obj else _replay_line_to_result(obj)
            res.setdefault("frame_id", 0)
            res.setdefault("capture_ns", 0)
            # Validate through the codec (canonical JSON maps NaN -> null first).
            try:
                P.validate_payload(P.MsgType.RESULT, P.parse_json_object(P.canonical_json(res)))
            except P.IpcError as e:
                raise ValueError(f"{path}:{lineno}: not a valid RESULT: {e}") from e
            out.append(res)
    if not out:
        raise ValueError(f"{path}: no frames / results")
    return out


@dataclass
class Faults(Hooks):
    crash_after: int | None = None
    hang_after: int | None = None
    stale_after: int | None = None
    bad_magic_after: int | None = None
    seq_gap_after: int | None = None
    error_after: int | None = None
    result_error_after: int | None = None
    no_body_after: int | None = None
    nan_after: int | None = None
    slow_ms: int = 0
    connect_delay_ms: int = 0
    load_ms: int = 0
    bad_version: bool = False
    bad_token: bool = False
    exit_during_load: bool = False
    no_ready: bool = False
    no_heartbeat_during_load: bool = False

    @classmethod
    def parse(cls, specs: list[str]) -> "Faults":
        f = cls()
        for spec in specs:
            name, sep, value = spec.partition("=")
            name = name.strip()
            if name in _FLAG_FAULTS:
                if sep:
                    raise ValueError(f"fault {name} takes no value")
                setattr(f, name, True)
            elif name in _COUNT_FAULTS or name in _MS_FAULTS:
                if not sep:
                    raise ValueError(f"fault {name} needs =N")
                try:
                    n = int(value)
                except ValueError as e:
                    raise ValueError(f"fault {name}: {value!r} is not an integer") from e
                if n < 0:
                    raise ValueError(f"fault {name}: must be >= 0")
                setattr(f, name, n)
            else:
                raise ValueError(f"unknown fault {name!r}")
        return f

    # ---- Hooks -----------------------------------------------------------

    @property
    def connect_delay_s(self) -> float:  # type: ignore[override]
        return self.connect_delay_ms / 1000.0

    @property
    def heartbeats_during_load(self) -> bool:  # type: ignore[override]
        return not self.no_heartbeat_during_load

    def hello(self, hello: dict[str, Any]) -> dict[str, Any]:
        if self.bad_version:
            hello["major"] = P.PROTO_MAJOR + 1
        if self.bad_token:
            wrong = "0" * P.TOKEN_HEX_LEN
            hello["token"] = wrong if hello["token"] != wrong else "f" * P.TOKEN_HEX_LEN
        return hello

    def before_ready(self, session: Session) -> bool:
        if self.exit_during_load:
            log.warning("fault: exit during load")
            os._exit(1)
        return not self.no_ready

    def after_result(self, session: Session, n: int) -> None:
        if self.crash_after is not None and n >= self.crash_after:
            log.warning("fault: crash after %d results", n)
            os._exit(13)
        if self.hang_after is not None and n >= self.hang_after:
            session.hang()
        if self.bad_magic_after is not None and n == self.bad_magic_after:
            log.warning("fault: bad magic after %d results", n)
            hdr = bytearray(P.pack_header(P.MsgType.HEARTBEAT, session.next_tx_seq(), 0))
            hdr[0:4] = b"XXXX"
            session.send_raw(bytes(hdr), consume_seq=True)
        if self.seq_gap_after is not None and n == self.seq_gap_after:
            log.warning("fault: seq gap after %d results", n)
            session.skip_tx_seq()
        if self.error_after is not None and n >= self.error_after:
            log.warning("fault: fatal ERROR after %d results", n)
            session.send(
                P.MsgType.ERROR,
                {"code": "injected", "message": "fault injection: fatal error", "fatal": True},
            )
            session.send(P.MsgType.BYE, {"reason": "fatal error"})
            os._exit(0)

    def extra_delay_s(self, n_done: int) -> float:
        d = self.slow_ms / 1000.0
        if self.stale_after is not None and n_done >= self.stale_after:
            d += STALE_EXTRA_S
        return d


class FakeEngine:
    body_backend = "fake"
    hand_backend = "none"
    body_kind = "camera3d_model"

    def __init__(self, results: list[dict[str, Any]], faults: Faults | None = None) -> None:
        self.results = results
        self.faults = faults or Faults()
        self.n_done = 0  # inferences finished (= RESULTs sent, dropped excluded)

    def load(self) -> dict[str, Any]:
        t0 = time.perf_counter()
        if self.faults.load_ms > 0:
            time.sleep(self.faults.load_ms / 1000.0)
        return {
            "load_ms": (time.perf_counter() - t0) * 1000.0,
            "device": "cpu:fake",
            "warmup_frames": 0,
        }

    def infer(self, frame: InFrame) -> dict[str, Any]:
        f = self.faults
        t0 = time.perf_counter()
        delay = f.extra_delay_s(self.n_done)
        if delay > 0:
            time.sleep(delay)
        res = copy.deepcopy(self.results[frame.index % len(self.results)])
        res["frame_id"] = frame.header.frame_id
        res["capture_ns"] = frame.header.capture_ns
        n = self.n_done
        if f.result_error_after is not None and n >= f.result_error_after:
            res.update(status="error", body=None, hands=[], error="fault injection: frame error")
        elif f.no_body_after is not None and n >= f.no_body_after:
            res.update(status="no_body", body=None, hands=[], error=None)
        elif f.nan_after is not None and n >= f.nan_after and res.get("body"):
            kps = res["body"].setdefault("keypoints", {})
            dim = 2 if res["body"].get("kind") == "pixel2d" else 3
            kps["left_wrist"] = [float("nan")] * dim
        res["infer_ms"] = (time.perf_counter() - t0) * 1000.0
        self.n_done += 1
        return res
