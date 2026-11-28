"""python -m itu_sidecar --port N [--host 127.0.0.1] (--fake-from FILE | --config CFG
[--engine rtmpose|mediapipe|hmr2] [--hand mediapipe|hamer|none]) [--fault ...]

Spawned and supervised by the C++ app (cpp/docs/APP_LOOP_AND_IPC.md §4.6). The
per-spawn token comes from the env var ITU_SIDECAR_TOKEN (not argv: argv is
visible to other users); it is removed from the environment after reading, so
grandchildren do not inherit it. --token exists for manual debugging only.

Engines: --fake-from (or --engine fake) replays recorded results (itu_sidecar.fake,
GPU-free); otherwise --config (an app config, e.g. config/ubp.yaml) selects the
real body/hand backends from tracker.realsense.{body_backend,hand_backend}, which
--engine / --hand override (itu_sidecar.pipeline). With a real engine only the
session-level faults apply (connection / handshake / crash / hang); the fake's
per-inference faults are rejected. Ctrl+C / Ctrl+Break are ignored: the C++
supervisor ends the session (BYE, EOF, or kills the process).

Exit codes: 0 graceful, 1 connection lost / protocol error, 2 usage / bad input,
3 handshake rejected, 4 C++ heartbeat lost, 5 model load failed; 13 = injected crash.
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
    ap.add_argument("--config", help="app config for the real backends (tracker.realsense.*)")
    ap.add_argument("--engine", choices=("fake", "rtmpose", "mediapipe", "hmr2"),
                    help="body engine (default: fake with --fake-from, else the config's)")
    ap.add_argument("--hand", choices=("mediapipe", "hamer", "none"),
                    help="hand engine override (default: the config's)")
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
    from .fake import FakeEngine, Faults, load_results

    try:
        faults = Faults.parse(args.fault)
    except ValueError as e:
        log.error("%s", e)
        return 2
    fake = args.engine == "fake" or (args.engine is None and args.fake_from)
    if fake:
        if not args.fake_from:
            log.error("--engine fake needs --fake-from")
            return 2
        try:
            results = load_results(args.fake_from)
        except (OSError, ValueError) as e:
            log.error("%s", e)
            return 2
        engine = FakeEngine(results, faults)
    else:
        if args.fake_from:
            log.error("--fake-from only works with --engine fake")
            return 2
        if not args.config:
            log.error("pass --fake-from (fake engine) or --config (real backends)")
            return 2
        bad = [n for n in _FAKE_ONLY_FAULTS if getattr(faults, n)]
        if bad:
            log.error("faults %s need the fake engine", ", ".join(bad))
            return 2
        try:
            from core.config import load_config

            from .pipeline import build_engine

            engine = build_engine(load_config(args.config), args.engine, args.hand)
        except (OSError, ValueError, KeyError, TypeError) as e:
            log.error("cannot build the engine: %s", e)
            return 2
    _ignore_console_signals()
    session = Session(args.host, args.port, token, engine, faults)
    return session.run()


# Faults implemented by FakeEngine.infer / load (not by the session hooks).
_FAKE_ONLY_FAULTS = (
    "slow_ms",
    "stale_after",
    "result_error_after",
    "no_body_after",
    "nan_after",
    "load_ms",
)


if __name__ == "__main__":
    sys.exit(main())
