"""Sidecar process vs a Python stand-in for the C++ server (cpp/docs/APP_LOOP_AND_IPC.md
§4.6-§4.8, §7 P5.2). Runs `python -m itu_sidecar --fake-from ...` as a real child
process on 127.0.0.1; stdlib + itu_sidecar only.

The C++ side (IpcFrameSource vs this sidecar) is covered by cpp/tests/test_ipc_faults.cpp.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from itu_sidecar import protocol as P
from itu_sidecar.protocol import MsgType as T

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURE = REPO_ROOT / "tests" / "fixtures" / "arm_circle.jsonl"
TOKEN = "0123456789abcdef0123456789abcdef"


class Server:
    """Minimal C++ stand-in: listen, spawn, accept, handshake, frames."""

    def __init__(self) -> None:
        self.lsock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.lsock.bind(("127.0.0.1", 0))
        self.lsock.listen(4)
        self.port = self.lsock.getsockname()[1]
        self.proc: subprocess.Popen[bytes] | None = None
        self.conn: socket.socket | None = None
        self.tx_seq = 0
        self.rx = P.SeqTracker(0)

    def spawn(self, *faults: str, token: str = TOKEN, fake_from: Path = FIXTURE) -> None:
        env = dict(os.environ, ITU_SIDECAR_TOKEN=token)
        cmd = [sys.executable, "-m", "itu_sidecar", "--port", str(self.port)]
        cmd += ["--fake-from", str(fake_from)]
        for f in faults:
            cmd += ["--fault", f]
        self.proc = subprocess.Popen(cmd, cwd=REPO_ROOT, env=env, stderr=subprocess.PIPE)

    def accept(self, timeout: float = 10.0) -> None:
        self.lsock.settimeout(timeout)
        self.conn, _ = self.lsock.accept()
        self.conn.settimeout(timeout)

    def recv(self) -> P.Message:
        assert self.conn is not None
        hdr = self._exact(P.HEADER_SIZE)
        h = P.unpack_header(hdr)
        payload = self._exact(h.payload_len)
        self.rx.check(h.seq)
        return P.decode_payload(h, payload)

    def recv_until(self, t: int, timeout: float = 5.0) -> P.Message:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            m = self.recv()
            if m.msg_type == t:
                return m
        raise AssertionError(f"no {T(t).name} within {timeout} s")

    def _exact(self, n: int) -> bytes:
        assert self.conn is not None
        buf = b""
        while len(buf) < n:
            chunk = self.conn.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("sidecar closed")
            buf += chunk
        return buf

    def send(self, t: int, body: dict) -> None:
        assert self.conn is not None
        self.conn.sendall(P.encode_json(t, self.tx_seq, body))
        self.tx_seq += 1

    def send_frame(self, frame_id: int) -> None:
        assert self.conn is not None
        fh = P.FrameHeader(frame_id=frame_id, capture_ns=frame_id * 1000, w=4, h=2, stride=12)
        self.conn.sendall(P.encode_frame(self.tx_seq, fh, bytes(24)))
        self.tx_seq += 1

    def ack(self, accepted: bool = True, max_in_flight: int = 2) -> None:
        if accepted:
            self.send(
                T.HELLO_ACK,
                {
                    "accepted": True,
                    "major": 1,
                    "minor": 0,
                    "session_id": "s1",
                    "heartbeat_ms": 100,
                    "image": {"w": 4, "h": 2, "format": "rgb8"},
                    "max_in_flight": max_in_flight,
                },
            )
        else:
            self.send(T.HELLO_ACK, {"accepted": False, "reason": "bad token"})

    def heartbeat(self) -> None:
        self.send(
            T.HEARTBEAT,
            {
                "state": "ready",
                "sent_ns": 0,
                "frames_in": 0,
                "frames_out": 0,
                "dropped": 0,
                "last_infer_ms": None,
            },
        )

    def wait_exit(self, timeout: float = 10.0) -> int:
        assert self.proc is not None
        return self.proc.wait(timeout=timeout)

    def close(self) -> None:
        if self.conn is not None:
            self.conn.close()
        self.lsock.close()
        if self.proc is not None and self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait(timeout=5)
        if self.proc is not None and self.proc.stderr is not None:
            self.proc.stderr.close()


@pytest.fixture
def server():
    s = Server()
    yield s
    s.close()


def _handshake(s: Server, *faults: str, max_in_flight: int = 2) -> dict:
    s.spawn(*faults)
    s.accept()
    hello = s.recv()
    assert hello.msg_type == T.HELLO
    s.ack(max_in_flight=max_in_flight)
    return hello.body or {}


def test_handshake_ready_results_and_graceful_bye(server: Server) -> None:
    hello = _handshake(server)
    assert hello["token"] == TOKEN
    assert hello["body_kind"] == "camera3d_model"
    assert hello["proto"] == "itu-ipc" and hello["major"] == 1
    ready = server.recv_until(T.READY)
    assert ready.body is not None and ready.body["warmup_frames"] == 0
    results = []
    for fid in (1, 2, 3):
        server.send_frame(fid)
        r = server.recv_until(T.RESULT)
        results.append(r.body)
    assert [r["frame_id"] for r in results] == [1, 2, 3]
    assert all(r["status"] == "ok" for r in results)
    assert results[0]["capture_ns"] == 1000
    # frame k answered with fixture line k (keypoints of the recording, 3D)
    assert len(results[0]["body"]["keypoints"]["right_wrist"]) == 3
    server.send(T.BYE, {"reason": "shutdown"})
    bye = server.recv_until(T.BYE)
    assert bye.body is not None
    assert server.wait_exit() == 0


def test_heartbeats_report_loading_then_ready(server: Server) -> None:
    _handshake(server, "load_ms=400")
    first = server.recv()
    assert first.msg_type == T.HEARTBEAT and first.body["state"] == "loading"
    server.heartbeat()
    server.recv_until(T.READY)
    hb = server.recv_until(T.HEARTBEAT)
    assert hb.body["state"] == "ready"


def test_inbox_overwrite_sends_dropped_and_every_frame_gets_one_result(server: Server) -> None:
    _handshake(server, "slow_ms=150", max_in_flight=8)
    server.recv_until(T.READY)
    n = 6
    for fid in range(1, n + 1):
        server.send_frame(fid)
    got: dict[int, str] = {}
    end = time.monotonic() + 5.0
    while len(got) < n and time.monotonic() < end:
        m = server.recv()
        if m.msg_type == T.RESULT:
            assert m.body["frame_id"] not in got, "two RESULTs for one frame"
            got[m.body["frame_id"]] = m.body["status"]
        elif m.msg_type == T.HEARTBEAT:
            server.heartbeat()
    assert sorted(got) == list(range(1, n + 1))
    assert "dropped" in got.values()
    assert got[n] == "ok"  # the newest frame is never the one dropped


def test_rejected_hello_ack_exits_3(server: Server) -> None:
    server.spawn()
    server.accept()
    server.recv()
    server.ack(accepted=False)
    assert server.wait_exit() == 3


def test_bad_token_and_bad_version_faults(server: Server) -> None:
    server.spawn("bad_token")
    server.accept()
    h = server.recv()
    assert h.body["token"] != TOKEN
    server.close()
    s2 = Server()
    try:
        s2.spawn("bad_version")
        s2.accept()
        hdr = s2._exact(P.HEADER_SIZE)
        payload = s2._exact(P.unpack_header(hdr).payload_len)
        with pytest.raises(P.IpcError) as ei:
            P.decode_message(hdr + payload)
        assert ei.value.code == "major_mismatch"
    finally:
        s2.close()


def test_peer_heartbeat_loss_exits_4_within_bound(server: Server) -> None:
    _handshake(server)
    server.recv_until(T.READY)
    t0 = time.monotonic()  # the server goes silent from here (no C->S heartbeats)
    assert server.wait_exit(timeout=10.0) == 4
    dt = time.monotonic() - t0
    assert 1.5 <= dt <= 3.5, dt


def test_eof_exits_1(server: Server) -> None:
    _handshake(server)
    server.recv_until(T.READY)
    assert server.conn is not None
    server.conn.close()
    server.conn = None
    assert server.wait_exit() == 1


def test_crash_after_n_closes_connection(server: Server) -> None:
    _handshake(server, "crash_after=2")
    server.recv_until(T.READY)
    server.send_frame(1)
    server.recv_until(T.RESULT)
    server.send_frame(2)
    server.recv_until(T.RESULT)
    with pytest.raises((ConnectionError, OSError)):
        while True:
            server.recv()
    assert server.wait_exit() == 13


def test_protocol_faults_on_the_wire(server: Server) -> None:
    _handshake(server, "bad_magic_after=1")
    server.recv_until(T.READY)
    server.send_frame(1)
    server.recv_until(T.RESULT)
    with pytest.raises(P.IpcError) as ei:
        while True:
            server.recv()
    assert ei.value.code == "bad_magic"


def test_seq_gap_fault(server: Server) -> None:
    _handshake(server, "seq_gap_after=1")
    server.recv_until(T.READY)
    server.send_frame(1)
    server.recv_until(T.RESULT)
    with pytest.raises(P.IpcError) as ei:
        while True:
            server.recv()
    assert ei.value.code == "seq_gap"


def test_fatal_error_fault_sends_error_then_bye(server: Server) -> None:
    _handshake(server, "error_after=1")
    server.recv_until(T.READY)
    server.send_frame(1)
    server.recv_until(T.RESULT)
    err = server.recv_until(T.ERROR)
    assert err.body["fatal"] is True
    server.recv_until(T.BYE)
    assert server.wait_exit() == 0


def test_nan_no_body_and_error_results(server: Server) -> None:
    _handshake(server, "nan_after=1")
    server.recv_until(T.READY)
    server.send_frame(1)
    assert server.recv_until(T.RESULT).body["body"]["keypoints"]["left_wrist"][0] is not None
    server.send_frame(2)
    r = server.recv_until(T.RESULT).body
    assert r["status"] == "ok" and r["body"]["keypoints"]["left_wrist"] == [None, None, None]
    server.close()
    for fault, status in (("no_body_after=0", "no_body"), ("result_error_after=0", "error")):
        s = Server()
        try:
            _handshake(s, fault)
            s.recv_until(T.READY)
            s.send_frame(1)
            r = s.recv_until(T.RESULT).body
            assert r["status"] == status and r["body"] is None
            if status == "error":
                assert isinstance(r["error"], str)
        finally:
            s.close()


def test_exit_during_load(server: Server) -> None:
    _handshake(server, "exit_during_load")
    assert server.wait_exit() == 1


def test_slow_load_with_silent_peer_still_sends_ready_then_peer_timeout_applies(
    server: Server,
) -> None:
    # A model load longer than PEER_TIMEOUT_S (2 s) while C++ sends nothing (a GIL-holding
    # load leaves C++ heartbeats unread, so the sidecar cannot judge C++ silence then):
    # the sidecar must not exit 4 during load. Orphan protection resumes after load.
    _handshake(server, "load_ms=2600")
    server.recv_until(T.READY, timeout=10.0)
    t0 = time.monotonic()
    assert server.wait_exit(timeout=10.0) == 4
    assert 1.5 <= time.monotonic() - t0 <= 3.5


def test_slow_load_failure_sends_fatal_error_and_bye_and_exits_5() -> None:
    # Regression: under CPU load a failing real-engine load took > 2 s; the peer-silence
    # rule fired mid-load, shut the socket and ERROR load_failed was never sent (exit 4).
    from itu_sidecar.connection import EXIT_LOAD_FAILED, Session

    class SlowFailingEngine:
        body_backend, hand_backend, body_kind = "mediapipe", "none", "world3d_hip"

        def load(self) -> dict:
            time.sleep(2.6)
            raise FileNotFoundError("missing.task")

        def infer(self, frame: object) -> dict:
            raise AssertionError("no inference after a failed load")

    s = Server()
    try:
        session = Session("127.0.0.1", s.port, TOKEN, SlowFailingEngine())
        out: list[int] = []
        th = threading.Thread(target=lambda: out.append(session.run()), daemon=True)
        th.start()
        s.accept()
        assert s.recv().msg_type == T.HELLO
        s.ack()  # then silent: no C->S heartbeats during the load
        seen = []
        while True:
            m = s.recv()
            seen.append(m.msg_type)
            if m.msg_type == T.ERROR:
                assert m.body["code"] == "load_failed" and m.body["fatal"] is True
            if m.msg_type == T.BYE:
                break
        assert T.ERROR in seen and T.READY not in seen
        th.join(timeout=10.0)
        assert out == [EXIT_LOAD_FAILED]
    finally:
        s.close()


def test_send_failure_with_queued_frame_does_not_deadlock() -> None:
    # Regression: a failed sendall (peer reset) called _fail() while _send_lock was held;
    # _fail() sends the queued frame's "dropped" RESULT through send(), which re-acquired
    # the same non-reentrant lock on the same thread -> self-deadlock, and every later
    # send (the main thread's next RESULT) blocked forever, so run() never returned.
    from itu_sidecar.connection import EXIT_LOST, InFrame, Session

    class ResetSocket:
        def __init__(self) -> None:
            self.sendall_calls = 0
            self.shutdowns = 0

        def sendall(self, data: bytes) -> None:
            self.sendall_calls += 1
            raise ConnectionResetError(10054, "connection reset by peer")

        def shutdown(self, how: int) -> None:
            self.shutdowns += 1

    session = Session("127.0.0.1", 1, TOKEN, engine=None)  # type: ignore[arg-type]
    sock = ResetSocket()
    session.sock = sock  # type: ignore[assignment]
    session.inbox.put(InFrame(P.FrameHeader(7, 7000, 4, 2, 12), bytes(24), 0))

    def heartbeat() -> bool:
        return session.send(
            T.HEARTBEAT,
            {
                "state": "ready",
                "sent_ns": 0,
                "frames_in": 1,
                "frames_out": 0,
                "dropped": 0,
                "last_infer_ms": None,
            },
        )

    for _ in range(2):  # the failing send, then a later send from another thread
        out: list[bool] = []
        th = threading.Thread(target=lambda out=out: out.append(heartbeat()), daemon=True)
        th.start()
        th.join(timeout=2.0)
        assert not th.is_alive(), "send() deadlocked after a send failure"
        assert out == [False]
    assert session.stop.is_set() and session.exit_code == EXIT_LOST
    assert sock.shutdowns >= 1
    # the queued frame's "dropped" RESULT was attempted (and failed on the dead socket)
    assert sock.sendall_calls == 3 and session.dropped == 0


def test_usage_errors_exit_2(tmp_path: Path) -> None:
    def run(*args: str, token: str | None = TOKEN) -> int:
        env = dict(os.environ)
        env.pop("ITU_SIDECAR_TOKEN", None)
        if token is not None:
            env["ITU_SIDECAR_TOKEN"] = token
        return subprocess.run(
            [sys.executable, "-m", "itu_sidecar", *args],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            timeout=30,
        ).returncode

    assert run("--port", "1", "--fake-from", str(FIXTURE), token=None) == 2  # no token
    assert run("--port", "1") == 2  # no backend
    assert run("--port", "1", "--fake-from", str(FIXTURE), "--fault", "nope") == 2
    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n", encoding="utf-8")
    assert run("--port", "1", "--fake-from", str(empty)) == 2
    assert run("--port", "1", "--host", "0.0.0.0", "--fake-from", str(FIXTURE)) == 2
