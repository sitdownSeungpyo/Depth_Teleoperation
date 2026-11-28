"""python -m itu_sidecar --port N [--host 127.0.0.1] --fake-from FILE [--fault ...]

Spawned and supervised by the C++ app (cpp/docs/APP_LOOP_AND_IPC.md §4.6). The
per-spawn token comes from the env var ITU_SIDECAR_TOKEN (not argv: argv is
visible to other users); it is removed from the environment after reading, so
grandchildren do not inherit it. --token exists for manual debugging only.

Only the fake backend exists so far (--fake-from); the real body/hand backends
(--config) arrive in P5.4. Ctrl+C / Ctrl+Break are ignored: the C++ supervisor
ends the session (BYE, EOF, or kills the process).

Exit codes: 0 graceful, 1 connection lost / protocol error, 2 usage / bad input,
3 handshake rejected, 4 C++ heartbeat lost; 13 = injected crash.
"""

from __future__ import annotations

import argparse
import logging
import os
import signal
import sys

from .connection import TOKEN_ENV, Session


def _ignore_console_signals() -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, signal.SIG_IGN)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m itu_sidecar", description=__doc__.split("\n")[0])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--token", help="debug only; normally read from $" + TOKEN_ENV)
    ap.add_argument("--config", help="real backends (P5.4); not implemented yet")
    ap.add_argument("--fake-from", help="replay JSONL or RESULT JSONL to answer frames with")
    ap.add_argument("--fault", action="append", default=[], help="name[=value], repeatable")
    ap.add_argument("--log-level", default="WARNING")
    args = ap.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.WARNING),
        format="%(levelname)s itu_sidecar[%(process)d]: %(message)s",
        stream=sys.stderr,
    )
    log = logging.getLogger("itu_sidecar")
    token = os.environ.pop(TOKEN_ENV, None)
    if args.token:
        token = args.token
    if not token:
        log.error("no token: set %s", TOKEN_ENV)
        return 2
    if args.host != "127.0.0.1":
        log.error("--host must be 127.0.0.1 (IPC v1 is loopback only)")
        return 2
    if not args.fake_from:
        log.error("only the fake backend exists so far: pass --fake-from (real backends: P5.4)")
        return 2

    from .fake import FakeEngine, Faults, load_results

    try:
        faults = Faults.parse(args.fault)
        results = load_results(args.fake_from)
    except (OSError, ValueError) as e:
        log.error("%s", e)
        return 2
    _ignore_console_signals()
    session = Session(args.host, args.port, token, FakeEngine(results, faults), faults)
    return session.run()


if __name__ == "__main__":
    sys.exit(main())
