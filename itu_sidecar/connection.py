"""Sidecar side of one IPC v1 session (cpp/docs/APP_LOOP_AND_IPC.md §4.2, §4.6, §4.7).

Stdlib only. The C++ app is the server: it listens on 127.0.0.1, spawns this
process with the port in argv and the per-spawn token in the env var
ITU_SIDECAR_TOKEN, and supervises it. One `Session` = one TCP connection:

    connect -> HELLO -> HELLO_ACK (accepted) -> heartbeats (state=loading)
    -> engine.load() -> READY -> FRAME/RESULT + HEARTBEAT both ways
    -> C++ BYE -> drain the frame in progress (<= 500 ms) -> BYE -> close

Threads:
  * rx (`_rx_main`): always drains the socket. A FRAME goes into the `Inbox`
    (capacity 1, latest wins); a frame it overwrites gets an immediate
    RESULT status "dropped" (§4.7), so every FRAME gets exactly one RESULT and
    the TCP buffer never backs up while inference holds the GIL.
  * heartbeat (`_hb_main`): HEARTBEAT every heartbeat_ms (from HELLO_ACK); exits
    the session when no message came from C++ for PEER_TIMEOUT_S = 2 s (orphan
    protection, §4.6). Not applied during engine.load(): the window starts when
    load returns (mirrors C++, which applies no heartbeat timeout before READY).
  * caller (`run`): load, READY, then the inference loop (inbox -> engine -> RESULT).

Sends from all three threads are serialised by one lock (each message is
written whole, so the per-direction seq stays continuous).

Exit codes returned by `run` (and used by `python -m itu_sidecar`):
  0 graceful (C++ BYE), 1 connection lost / protocol error / fatal ERROR from
  C++, 3 handshake rejected (bad token, major mismatch, closed before HELLO_ACK),
  4 no message from C++ for PEER_TIMEOUT_S, 5 engine.load() failed (ERROR
  fatal=true + BYE were sent).
"""

from __future__ import annotations

import logging
import os
import platform
import socket
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Protocol

from . import protocol as P
from .protocol import MsgType as T

log = logging.getLogger("itu_sidecar")

SIDECAR_VERSION = "0.2.0"
TOKEN_ENV = "ITU_SIDECAR_TOKEN"
SOCK_BUF = 4 * 1024 * 1024  # SO_SNDBUF = SO_RCVBUF = 4 MiB (§4.2)
CONNECT_TIMEOUT_S = 10.0
HELLO_ACK_TIMEOUT_S = 10.0
PEER_TIMEOUT_S = 2.0  # C->S heartbeat loss -> exit (§4.6)
DRAIN_S = 0.5  # finish the frame in progress after C++ BYE (§4.6)

EXIT_OK = 0
EXIT_LOST = 1
EXIT_REJECTED = 3
EXIT_PEER_TIMEOUT = 4
EXIT_LOAD_FAILED = 5


class HandshakeRejected(Exception):
    pass


@dataclass
class InFrame:
    header: P.FrameHeader
    pixels: bytes
    index: int  # 0-based count of FRAMEs received in this session (dropped ones included)


class Inbox:
    """Capacity 1, latest wins. put() returns the frame it replaced (or None)."""

    def __init__(self) -> None:
        self._cv = threading.Condition()
        self._item: InFrame | None = None
        self._closed = False

    def put(self, item: InFrame) -> InFrame | None:
        with self._cv:
            if self._closed:
                return None
            old, self._item = self._item, item
            self._cv.notify()
            return old

    def get(self, timeout: float) -> InFrame | None:
        with self._cv:
            if self._item is None and not self._closed:
                self._cv.wait(timeout)
            item, self._item = self._item, None
            return item

    def close(self) -> InFrame | None:
        """Wakes get(); returns a frame still queued (it must still get a RESULT)."""
        with self._cv:
            self._closed = True
            item, self._item = self._item, None
            self._cv.notify_all()
            return item


class Engine(Protocol):
    body_backend: str
    hand_backend: str
    body_kind: str
    # Optional: `caps: list[str]` for HELLO (missing -> []).

    def load(self) -> dict[str, Any]:
        """Load models; returns the READY body ({load_ms, device, warmup_frames})."""

    def infer(self, frame: InFrame) -> dict[str, Any]:
        """One RESULT body (status ok | no_body | error) for `frame`."""


class Hooks:
    """Fault-injection points (itu_sidecar.fake.Faults overrides them). Defaults: no-op."""

    connect_delay_s: float = 0.0
    heartbeats_during_load: bool = True

    def hello(self, hello: dict[str, Any]) -> dict[str, Any]:
        return hello

    def before_ready(self, session: "Session") -> bool:
        """False: never send READY (the session idles, heartbeats continue)."""
        return True

    def after_result(self, session: "Session", n_results: int) -> None:
        """Called after the n-th RESULT (1-based, dropped ones excluded) was sent."""


def _set_socket_options(s: socket.socket) -> None:
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, SOCK_BUF)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, SOCK_BUF)


class Session:
    def __init__(
        self, host: str, port: int, token: str, engine: Engine, hooks: Hooks | None = None
    ) -> None:
        self.host, self.port, self.token = host, port, token
        self.engine = engine
        self.hooks = hooks or Hooks()
        self.sock: socket.socket | None = None
        self._send_lock = threading.Lock()
        self._tx_seq = 0
        self._rx_seq = P.SeqTracker(0)
        self.inbox = Inbox()
        self.stop = threading.Event()  # session over (BYE, loss, peer timeout)
        self.hung = threading.Event()  # fault injection: every thread stops working
        self.exit_code = EXIT_OK
        self._exit_lock = threading.Lock()
        self.state = "loading"
        self.heartbeat_s = 0.2
        self.max_in_flight = 2
        self.session_id = ""
        self.frames_in = 0
        self.frames_out = 0  # RESULTs sent, dropped included
        self.dropped = 0
        self.last_infer_ms: float | None = None
        self._last_peer = time.monotonic()
        self._suppress_hb = False
        # True during engine.load() (and its ERROR + BYE on failure): no peer-silence exit
        # then. A load may hold the GIL for seconds, so C++ heartbeats sit unread in the
        # socket and "silence" cannot be judged; C++ dying still shows up as EOF (§4.6).
        self._loading = False
        self._threads: list[threading.Thread] = []
        self._infer_idle = threading.Event()  # set while no inference is in progress
        self._infer_idle.set()

    # ---- low level -------------------------------------------------------

    def _fail(self, code: int, why: str) -> None:
        with self._exit_lock:
            if not self.stop.is_set():
                if code != EXIT_OK:
                    log.error("session ends: %s", why)
                else:
                    log.info("session ends: %s", why)
                self.exit_code = code
                self.stop.set()
        queued = self.inbox.close()
        if queued is not None:
            self._send_dropped(queued)
        try:
            if self.sock is not None:
                self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass

    def send(self, msg_type: int, body: dict[str, Any]) -> bool:
        with self._send_lock:
            data = P.encode_json(msg_type, self._tx_seq, body)
            err = self._send_locked(data)
        return self._sent(err)

    def send_raw(self, data: bytes, consume_seq: bool = False) -> bool:
        """Fault injection: write bytes as they are (consume_seq: count as one message)."""
        with self._send_lock:
            err = self._send_locked(data, count=consume_seq)
        return self._sent(err)

    def next_tx_seq(self) -> int:
        return self._tx_seq

    def skip_tx_seq(self) -> None:
        """Fault injection: the next message carries seq + 1 (a seq gap)."""
        with self._send_lock:
            self._tx_seq = (self._tx_seq + 1) & 0xFFFFFFFF

    def _send_locked(self, data: bytes, count: bool = True) -> OSError | None:
        """Writes `data` (caller holds _send_lock); returns the send error, if any.
        Never calls _fail(): that sends the queued frame's "dropped" RESULT through
        send(), and _send_lock is not reentrant (self-deadlock)."""
        if self.sock is None:
            return OSError("not connected")
        try:
            self.sock.sendall(data)
        except OSError as e:
            return e
        if count:
            self._tx_seq = (self._tx_seq + 1) & 0xFFFFFFFF
        return None

    def _sent(self, err: OSError | None) -> bool:
        """After _send_lock is released: a send error ends the session."""
        if err is None:
            return True
        if not self.stop.is_set():
            self._fail(EXIT_LOST, f"send failed: {err}")
        return False

    def _recv_exact(self, n: int) -> bytes:
        assert self.sock is not None
        buf = bytearray(n)
        view = memoryview(buf)
        got = 0
        while got < n:
            k = self.sock.recv_into(view[got:], n - got)
            if k == 0:
                raise ConnectionError("connection closed by C++")
            got += k
        return bytes(buf)

    def recv_message(self) -> P.Message:
        h = P.unpack_header(self._recv_exact(P.HEADER_SIZE))
        payload = self._recv_exact(h.payload_len) if h.payload_len else b""
        self._rx_seq.check(h.seq)
        return P.decode_payload(h, payload)

    def _send_dropped(self, f: InFrame) -> None:
        if self.send(
            T.RESULT,
            {"frame_id": f.header.frame_id, "capture_ns": f.header.capture_ns, "status": "dropped"},
        ):
            self.dropped += 1
            self.frames_out += 1

    # ---- fault helpers ---------------------------------------------------

    def hang(self) -> None:
        """Simulate a hung interpreter: no more heartbeats, reads or results."""
        log.warning("fault: hang")
        self.hung.set()
        while True:  # the C++ supervisor kills us
            time.sleep(1.0)

    # ---- threads ---------------------------------------------------------

    def _hb_main(self) -> None:
        while not self.stop.wait(self.heartbeat_s):
            if self.hung.is_set():
                return
            if not self._loading and time.monotonic() - self._last_peer > PEER_TIMEOUT_S:
                self._fail(EXIT_PEER_TIMEOUT, f"no message from C++ for {PEER_TIMEOUT_S} s")
                return
            if self._suppress_hb:
                continue
            self.send(
                T.HEARTBEAT,
                {
                    "state": self.state,
                    "sent_ns": time.monotonic_ns(),
                    "frames_in": self.frames_in,
                    "frames_out": self.frames_out,
                    "dropped": self.dropped,
                    "last_infer_ms": self.last_infer_ms,
                },
            )

    def _rx_main(self) -> None:
        try:
            while not self.stop.is_set():
                m = self.recv_message()
                if self.hung.is_set():
                    return
                self._last_peer = time.monotonic()
                if m.msg_type == T.FRAME:
                    assert m.frame is not None
                    f = InFrame(m.frame, m.pixels, self.frames_in)
                    self.frames_in += 1
                    old = self.inbox.put(f)
                    if old is not None:
                        self._send_dropped(old)
                elif m.msg_type == T.HEARTBEAT:
                    pass
                elif m.msg_type == T.BYE:
                    assert m.body is not None
                    log.info("C++ BYE: %s", m.body.get("reason"))
                    self.state = "draining"
                    self._drain_and_bye()
                    return
                elif m.msg_type == T.ERROR:
                    assert m.body is not None
                    log.error("C++ ERROR %s: %s", m.body["code"], m.body["message"])
                    if m.body["fatal"]:
                        self._fail(EXIT_LOST, "fatal ERROR from C++")
                        return
                else:
                    self._fail(EXIT_LOST, f"protocol error: unexpected {T(m.msg_type).name}")
                    return
        except P.IpcError as e:
            self._fail(EXIT_LOST, f"protocol error: {e}")
        except (OSError, ConnectionError) as e:
            if not self.stop.is_set() and not self.hung.is_set():
                self._fail(EXIT_LOST, f"connection lost: {e}")

    def _drain_and_bye(self) -> None:
        # The inference loop finishes the frame in progress (bounded by DRAIN_S);
        # a queued, never-started frame still gets its "dropped" RESULT.
        queued = self.inbox.close()
        if queued is not None:
            self._send_dropped(queued)
        self._infer_idle.wait(DRAIN_S)
        self.send(T.BYE, {"reason": "drained"})
        self._fail(EXIT_OK, "BYE")

    # ---- main ------------------------------------------------------------

    def _connect(self) -> None:
        if self.hooks.connect_delay_s > 0:
            time.sleep(self.hooks.connect_delay_s)
        s = socket.create_connection((self.host, self.port), timeout=CONNECT_TIMEOUT_S)
        _set_socket_options(s)
        self.sock = s

    def _handshake(self) -> None:
        assert self.sock is not None
        hello = {
            "proto": P.PROTO_NAME,
            "major": P.PROTO_MAJOR,
            "minor": P.PROTO_MINOR,
            "token": self.token,
            "sidecar_version": SIDECAR_VERSION,
            "pid": os.getpid(),
            "python": platform.python_version(),
            "body_backend": self.engine.body_backend,
            "hand_backend": self.engine.hand_backend,
            "body_kind": self.engine.body_kind,
            "caps": list(getattr(self.engine, "caps", [])),
        }
        hello = self.hooks.hello(hello)
        # Encoded without schema validation so fault hooks can send a bad version.
        payload = P.canonical_json(hello)
        self.send_raw(P.pack_header(T.HELLO, self._tx_seq, len(payload)) + payload, consume_seq=True)
        self.sock.settimeout(HELLO_ACK_TIMEOUT_S)
        try:
            m = self.recv_message()
        except (OSError, ConnectionError, P.IpcError) as e:
            raise HandshakeRejected(f"no HELLO_ACK: {e}") from e
        if m.msg_type != T.HELLO_ACK:
            raise HandshakeRejected(f"expected HELLO_ACK, got {T(m.msg_type).name}")
        assert m.body is not None
        if not m.body["accepted"]:
            raise HandshakeRejected(f"rejected: {m.body['reason']}")
        self.sock.settimeout(None)
        self.session_id = m.body["session_id"]
        self.heartbeat_s = m.body["heartbeat_ms"] / 1000.0
        self.max_in_flight = m.body["max_in_flight"]
        self._last_peer = time.monotonic()
        log.info("session %s accepted (heartbeat %d ms)", self.session_id, m.body["heartbeat_ms"])

    def _start_thread(self, target: Callable[[], None], name: str) -> None:
        t = threading.Thread(target=target, name=name, daemon=True)
        t.start()
        self._threads.append(t)

    def run(self) -> int:
        try:
            self._connect()
            self._handshake()
        except HandshakeRejected as e:
            log.error("%s", e)
            self._close()
            return EXIT_REJECTED
        except OSError as e:
            log.error("cannot connect to %s:%d: %s", self.host, self.port, e)
            self._close()
            return EXIT_LOST
        self._suppress_hb = not self.hooks.heartbeats_during_load
        self._loading = True
        self._start_thread(self._hb_main, "itu-sidecar-hb")
        self._start_thread(self._rx_main, "itu-sidecar-rx")
        try:
            ready = self.engine.load()
        except Exception as e:  # noqa: BLE001 - any model-load failure ends the session
            log.exception("engine load failed")
            self._suppress_hb = False
            self.send(
                T.ERROR,
                {"code": "load_failed", "message": f"{type(e).__name__}: {e}", "fatal": True},
            )
            self.send(T.BYE, {"reason": "load failed"})
            self._fail(EXIT_LOAD_FAILED, "engine load failed")
            for t in self._threads:
                t.join(timeout=1.0)
            self._close()
            return self.exit_code
        self._suppress_hb = False
        self._last_peer = time.monotonic()  # the 2 s window restarts after load
        self._loading = False
        if self.hooks.before_ready(self):
            self.state = "ready"
            self.send(T.READY, ready)
        n_results = 0
        while not self.stop.is_set():
            f = self.inbox.get(0.1)
            if f is None:
                continue
            self._infer_idle.clear()
            try:
                if self.state == "draining":
                    self._send_dropped(f)
                    continue
                t0 = time.perf_counter()
                res = self.engine.infer(f)
                self.last_infer_ms = (time.perf_counter() - t0) * 1000.0
                res.setdefault("infer_ms", self.last_infer_ms)
                if self.send(T.RESULT, res):
                    self.frames_out += 1
                    n_results += 1
            finally:
                self._infer_idle.set()
            self.hooks.after_result(self, n_results)
        for t in self._threads:
            t.join(timeout=1.0)
        self._close()
        return self.exit_code

    def _close(self) -> None:
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass
