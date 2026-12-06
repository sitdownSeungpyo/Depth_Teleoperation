"""Python E2E reference: replay JSONL -> per-item records (APP_LOOP_AND_IPC.md §3).

Deterministic: virtual clock, ``watchdog_thread=False``, the fixed §3.3 tick
schedule (``replay_io.lockstep_schedule``) and a synchronous CapturePublisher
that records every ``set_target``. Running it twice gives byte-identical output.

    python cpp/tools/e2e/run_reference.py --config config/default.yaml \\
        --replay tests/fixtures/arm_circle.jsonl --out build/e2e/arm_circle.ref.jsonl \\
        --mode analytic|numik --publisher-kind mock [--deadman-script] [--feedback zeros] \\
        [--proc-delay 0.0]

Output: one JSON object per replay item (frame, event or gap), §3.4 schema plus
``source_lost`` (number of ticks since the previous record at which the D8
rule fired, i.e. ``on_source_timeout`` returned source_lost)::

    {"i": 37, "t": 1.2333333333333334, "stage": "cmd", "mean_conf": 0.95,
     "raw": {...} | null, "filtered": {...} | null, "sent": [{...}, ...],
     "estopped": false, "ramping": false, "source_lost": 0}

``stage`` is the TeleopStep stage for frames, ``"event"`` / ``"gap"`` for the
other items (``mean_conf`` 0.0). ``sent`` holds every set_target since the
previous record (tick-driven ones land in the NEXT item's record). Joint dicts
are key-sorted; non-finite numbers are written as null. Floats use Python repr
(shortest round trip).

Hotkey: with deadman/estop/reset events in the replay, or ``--deadman-script``,
a ScriptedHotkey is used and ``allow_without_deadman=False``; otherwise no
hotkey and ``allow_without_deadman=True`` (main.py without ``--deadman``).
``--mode numik`` = TeleopStep Mode N (needs mujoco and a ``robot:`` config
section, e.g. config/ubp.yaml; model_path is resolved against the cwd).
Imports only core/*, app.main-free builders in core.teleop_step, and this dir.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
for p in (str(REPO_ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402

import replay_io  # noqa: E402
from core.config import load_config  # noqa: E402
from core.safety import SafetyLayer  # noqa: E402
from core.teleop_step import (  # noqa: E402
    StepResult,
    TeleopStep,
    build_safety_config,
    cycle_dt_from_cfg,
    default_loop_dt,
)
from core.types import JointCommand  # noqa: E402


def _positions(cmd: JointCommand | None) -> dict[str, float] | None:
    return None if cmd is None else replay_io.json_value(dict(cmd.positions))


class _StepAdapter:
    """LockstepStep over TeleopStep; remembers what the record needs."""

    def __init__(
        self,
        step: TeleopStep,
        gravity_cfg: np.ndarray | None,
        on_tick: Callable[[float, StepResult | None], None] | None = None,
    ) -> None:
        self._step = step
        self._gravity_cfg = gravity_cfg
        self._on_tick = on_tick
        self.last: StepResult | None = None
        self.lost_ticks = 0

    def on_frame(self, item: replay_io.ReplayItem, now: float) -> None:
        g = item.gravity_up if item.gravity_up is not None else self._gravity_cfg
        self.last = self._step.on_frame(item.frame, now=now, gravity_up=g)

    def on_source_timeout(self, now: float) -> None:
        res = self._step.on_source_timeout(now)
        if res is not None:
            self.lost_ticks += 1
        if self._on_tick is not None:
            self._on_tick(now, res)


def run_reference(
    config: Path | str,
    replay: Path | str,
    publisher_kind: str,
    feedback: str | None = None,
    deadman_script: bool = False,
    proc_delay: float = 0.0,
    on_tick: Callable[[float, StepResult | None, dict[str, Any]], None] | None = None,
    mode: str = "analytic",
) -> list[dict[str, Any]]:
    """Records per item (see module doc). ``publisher_kind`` is required (no
    default: a forgotten kind must not silently get the sim rules; C++
    ReplayRunOptions::publisher_kind). ``on_tick(t, on_source_timeout result,
    safety.debug_state())`` is called after every tick's D8 call (tests only)."""
    cfg = load_config(Path(config))
    data = replay_io.load_replay(replay)

    loop_dt = default_loop_dt(cfg)
    cycle_dt = cycle_dt_from_cfg(cfg, loop_dt)
    has_events = any(it.kind == "event" for it in data.items)
    with_hotkey = has_events or deadman_script
    safety_cfg = replace(
        build_safety_config(cfg, loop_dt, with_hotkey, publisher_kind), watchdog_thread=False
    )
    hotkey = (
        replay_io.ScriptedHotkey(safety_cfg.deadman_key, safety_cfg.estop_key)
        if with_hotkey
        else None
    )
    fb = {j: 0.0 for j in cfg["safety"]["safe_pose"]} if feedback == "zeros" else None
    vclock = replay_io.VirtualClock(0.0)
    pub = replay_io.CapturePublisher(fb)
    safety = SafetyLayer(publisher=pub, config=safety_cfg, hotkey=hotkey, clock=vclock.now)
    step = TeleopStep(cfg, safety, cycle_dt=cycle_dt, mode=mode, publisher_kind=publisher_kind)
    gravity_cfg_v = cfg.get("tracker", {}).get("realsense", {}).get("gravity_up")
    gravity_cfg = np.asarray(gravity_cfg_v, dtype=np.float64) if gravity_cfg_v else None
    adapter = _StepAdapter(
        step, gravity_cfg,
        None if on_tick is None else (lambda t, r: on_tick(t, r, safety.debug_state())),
    )

    records: list[dict[str, Any]] = []
    sent_cursor = 0

    def on_item_done(i: int, item: replay_io.ReplayItem) -> None:
        nonlocal sent_cursor
        if item.kind == "frame":
            res = adapter.last
            assert res is not None
            stage, mean_conf = res.stage, float(res.mean_confidence)
            raw = replay_io.json_value(dict(res.raw_targets)) if res.raw_targets else None
            filtered = _positions(res.filtered)
        else:
            stage, mean_conf, raw, filtered = item.kind, 0.0, None, None
        sent = [_positions(c) for c in pub.sent[sent_cursor:]]
        sent_cursor = len(pub.sent)
        dbg = safety.debug_state()
        records.append({
            "i": i,
            "t": item.t,
            "stage": stage,
            "mean_conf": replay_io.json_value(mean_conf),
            "raw": raw,
            "filtered": filtered,
            "sent": sent,
            "estopped": bool(dbg["estopped"]),
            "ramping": bool(dbg["ramping"]),
            "source_lost": adapter.lost_ticks,
        })
        adapter.lost_ticks = 0
        adapter.last = None

    safety.start()
    step.start(vclock.t)
    try:
        replay_io.lockstep_schedule(
            data.items, clock=vclock, safety=safety, step=adapter, hotkey=hotkey,
            cycle_dt=cycle_dt, proc_delay=proc_delay, on_item_done=on_item_done,
        )
    finally:
        safety.stop()
    return records


def render(records: list[dict[str, Any]]) -> bytes:
    return "".join(replay_io.dumps_line(r) + "\n" for r in records).encode("utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Python E2E reference (lockstep, deterministic)")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--replay", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mode", choices=("analytic", "numik"), default="analytic")
    ap.add_argument("--publisher-kind", default="mock")
    ap.add_argument("--feedback", choices=("none", "zeros"), default="none")
    ap.add_argument("--deadman-script", action="store_true")
    ap.add_argument("--proc-delay", type=float, default=0.0)
    ap.add_argument("--log-level", default="ERROR")
    args = ap.parse_args(argv)
    logging.basicConfig(level=args.log_level, format="%(levelname)s %(name)s: %(message)s")
    try:
        records = run_reference(
            args.config, args.replay, args.publisher_kind,
            None if args.feedback == "none" else args.feedback,
            args.deadman_script, args.proc_delay, mode=args.mode,
        )
    except replay_io.ReplayError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except ValueError as exc:  # config error, e.g. Mode N IK model != publisher robot
        print(f"error: config: {exc}", file=sys.stderr)
        return 2
    data = render(records)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(data)
    print(f"{args.out}: {len(records)} records sha256={hashlib.sha256(data).hexdigest()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
