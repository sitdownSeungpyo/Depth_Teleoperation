"""WP1 A1-1: recording never changes the command stream.

The same replay (fixture frames, injected clock, scripted deadman) is driven
through TeleopStep + SafetyLayer + a MockPublisher exactly as app/main.py's loop
does (on_source_timeout / on_frame / RecordingController.tick / watchdog_tick),
once without the recorder and once with it: normal, slow writer, full queue
(writer blocked, queue_frames 1) and a writer that raises on every item. Every
command passed to the publisher's set_target must be bit-identical (float.hex),
and so must the publisher's setpoint state. Run for Mode A (the app/main.py
recording profile) and Mode N on Unitree G1 (config/record_g1.yaml).

Also: the set_target hook is inert when unset (same lock acquisitions and the
same traced allocations as the pre-hook set_target), and an observer that
raises never reaches the caller.
"""

from __future__ import annotations

import dataclasses
import threading
import time
import tracemalloc
from pathlib import Path
from typing import Any

import pytest

from core.config import load_config
from core.safety import SafetyLayer
from core.teleop_step import TeleopStep, build_safety_config
from core.types import JointCommand
from publisher.base import InterpolatingPublisherBase
from publisher.mock_publisher import MockPublisher
from recorder.session import parse_recorder_config, setup_recording
from tracker.mock_tracker import MockTracker

REPO = Path(__file__).resolve().parent.parent
FIXTURE = REPO / "tests" / "fixtures" / "arm_circle.jsonl"
PROFILES = {
    "mode_a_upperbody_sim": (REPO / "config" / "record_upperbody_sim.yaml", "analytic"),
    "mode_n_g1": (REPO / "config" / "record_g1.yaml", "numik"),
    # WP4(a) gripper on (TALOS, sim): gripper joints recorded, commands still identical.
    "mode_n_talos_gripper": (REPO / "tests" / "fixtures" / "record_talos_gripper.yaml", "numik"),
}
WAKE_DT = 1.0 / 60.0  # main.loop_rate_hz


class SpyPublisher(MockPublisher):
    """MockPublisher whose worker never runs; records every set_target."""

    def __init__(self) -> None:
        super().__init__()
        self.sent: list[tuple[Any, ...]] = []

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def set_target(self, command: JointCommand) -> None:
        self.sent.append((command.timestamp.hex(), command.source_frame_ts.hex(),
                          tuple((j, float(v).hex()) for j, v in sorted(command.positions.items()))))
        super().set_target(command)


class ScriptedDeadman:
    """Hotkey backend: the deadman is held except inside ``released`` intervals
    of the injected clock."""

    def __init__(self, clock: list[float], released: list[tuple[float, float]]) -> None:
        self.clock, self.released = clock, released

    def is_pressed(self, key: str) -> bool:
        if key != "space":
            return False
        t = self.clock[0]
        return not any(a <= t < b for a, b in self.released)

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass


class NoCamera:
    """Tracker stand-in without a bundle sink (as the mock replay tracker)."""


def _frames() -> list[Any]:
    m = MockTracker(FIXTURE, loop=False)
    m._load()
    frames = list(m._frames)
    # A 0.7 s gap after frame 120: D8 source loss -> HOLD (>= hold_after_loss_s).
    return frames[:120] + frames[141:]


def drive(profile: str, record: str | None, tmp: Path) -> dict[str, Any]:
    cfg_path, mode = PROFILES[profile]
    cfg = load_config(cfg_path)
    frames = _frames()
    t0 = frames[0].timestamp
    clock = [t0]
    # Deadman released twice: once mid-run, once after the gap (clears the HOLD).
    hotkey = ScriptedDeadman(clock, [(t0 + 2.0, t0 + 2.3), (t0 + 5.2, t0 + 5.4)])
    pub = SpyPublisher()
    loop_dt = WAKE_DT
    scfg = build_safety_config(cfg, loop_dt, with_hotkey=True, publisher_kind="mock", mode=mode)
    safety = SafetyLayer(pub, dataclasses.replace(scfg, watchdog_thread=False), hotkey=hotkey,
                         clock=lambda: clock[0])
    step = TeleopStep(cfg, safety, cycle_dt=1.0 / 30.0, mode=mode, publisher_kind="mock")
    rec = None
    gate = threading.Event()
    if record is not None:
        rcfg = dataclasses.replace(parse_recorder_config(cfg), arm="auto")
        if record == "full_queue":
            rcfg = dataclasses.replace(rcfg, queue_frames=1)
        rec = setup_recording(cfg, rcfg, cfg_path, tracker_kind="mock", tracker=NoCamera(),
                              publisher_kind="mock", publisher=pub, safety=safety, step=step,
                              hotkey=None, mode=mode, session_dir=tmp / f"{profile}_{record}",
                              clock=lambda: clock[0])

        def hook(item: tuple[Any, ...]) -> None:
            if record == "slow_writer":
                time.sleep(0.002)
            elif record == "full_queue":
                gate.wait(10.0)
            elif record == "writer_raises":
                raise OSError("disk full (injected)")

        rec.recorder._item_hook = hook
        rec.recorder.start()
    safety.start()
    step.start(t0)
    i = 0
    now = t0
    t_end = frames[-1].timestamp + 0.05
    while now <= t_end:
        clock[0] = now
        frame = None
        if i < len(frames) and frames[i].timestamp <= now:
            frame = frames[i]
            i += 1
        lost = step.on_source_timeout(now)
        if rec is not None and (lost is not None or frame is None):
            rec.tick(now, lost, None)
        if frame is not None:
            res = step.on_frame(frame, now=now, gravity_up=None)
            if rec is not None:
                rec.tick(now, res, frame)
            if res.stage == "cmd":
                safety.watchdog_tick()
        now += loop_dt / 2.0
    safety.stop()
    out: dict[str, Any] = {"sent": pub.sent, "next": pub._next, "seq": pub._seq,
                           "debug": safety.debug_state(), "status": safety.status()}
    if rec is not None:
        gate.set()
        out["summary"] = rec.close(now)
        out["rec"] = rec
    return out


@pytest.mark.parametrize("profile", sorted(PROFILES))
@pytest.mark.parametrize("record", ["normal", "slow_writer", "full_queue", "writer_raises"])
def test_command_stream_is_bit_identical_with_recording(profile: str, record: str,
                                                         tmp_path: Path) -> None:
    off = drive(profile, None, tmp_path)
    on = drive(profile, record, tmp_path)
    assert len(off["sent"]) > 100
    assert on["sent"] == off["sent"]
    assert on["seq"] == off["seq"] and on["next"] == off["next"]
    assert on["debug"] == off["debug"] and on["status"] == off["status"]
    rec = on["rec"]
    assert rec.recorder.observer_errors == 0
    reasons = [b.reason for b in rec.boundaries]
    if record == "writer_raises":
        # Recording stops at the first failed write; control carries on unchanged.
        assert rec.recorder.failed is not None and rec.disabled
        assert reasons == ["recorder_error"]
        return
    # The scenario ends episodes on the deadman release and on the source loss.
    assert "deadman_released" in reasons and "source_lost" in reasons, reasons
    if record == "full_queue":
        assert rec.recorder.dropped_total() > 0
    if record == "normal":
        assert rec.recorder.dropped_total() == 0 and rec.recorder.failed is None
        assert on["summary"]["rec_flushed"] == 1.0


# ------------------------------------------------------------- hook is inert
def _pre_hook_set_target(self: InterpolatingPublisherBase, command: JointCommand) -> None:
    """publisher/base.py set_target before the WP1 hook (develop 749a4a2)."""
    arrival = self._clock()
    with self._lock:
        self._prev = self._next if self._next is not None else command
        self._next = command
        self._next_arrival = arrival
        self._seq += 1
        self._stale_warned = False


class _CountingLock:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.acquired = 0

    def __enter__(self) -> None:
        self.acquired += 1
        self._lock.acquire()

    def __exit__(self, *exc: Any) -> None:
        self._lock.release()


def _calls(set_target: Any, n: int) -> tuple[int, int, Any]:
    pub = MockPublisher()
    pub._lock = _CountingLock()  # type: ignore[assignment]
    pub._clock = lambda: 1.0
    cmds = [JointCommand(timestamp=float(k), positions={"a": 0.1}) for k in range(n)]
    set_target(pub, cmds[0])  # warm-up
    # Only allocations made by the set_target code itself (publisher/base.py, or
    # this file for the pre-hook copy): other tests' daemon threads may still run.
    only = [tracemalloc.Filter(True, InterpolatingPublisherBase.set_target.__code__.co_filename),
            tracemalloc.Filter(True, __file__)]
    tracemalloc.start()
    try:
        before = tracemalloc.take_snapshot().filter_traces(only)
        for c in cmds[1:]:
            set_target(pub, c)
        after = tracemalloc.take_snapshot().filter_traces(only)
        grown = sum(s.size_diff for s in after.compare_to(before, "filename"))
    finally:
        tracemalloc.stop()
    return pub._lock.acquired, grown, (pub._seq, pub._next is cmds[-1], pub._prev is cmds[-2])


def test_unset_observer_takes_no_extra_lock_and_allocates_nothing_extra() -> None:
    new = _calls(InterpolatingPublisherBase.set_target, 2000)
    old = _calls(_pre_hook_set_target, 2000)
    assert new[0] == old[0] == 2000  # one acquisition of the publisher lock per call
    assert new[2] == old[2]
    assert new[1] == old[1]  # same traced allocation growth as before the hook


def test_observer_exception_is_counted_and_never_raised() -> None:
    pub = MockPublisher()
    seen: list[JointCommand] = []

    def bad(cmd: JointCommand) -> None:
        seen.append(cmd)
        raise RuntimeError("observer bug")

    pub.set_observer(bad)
    cmd = JointCommand(timestamp=1.0, positions={"a": 0.5})
    pub.set_target(cmd)
    pub.set_target(cmd)
    assert pub.observer_errors == 2 and seen == [cmd, cmd]
    assert pub._next is cmd and pub._seq == 2
    pub.set_observer(None)
    pub.set_target(cmd)
    assert pub.observer_errors == 2 and len(seen) == 2


def test_observer_runs_after_the_setpoint_state_is_updated() -> None:
    pub = MockPublisher()
    states: list[tuple[int, Any]] = []
    pub.set_observer(lambda c: states.append((pub._seq, pub._next, pub._lock.locked())))
    cmd = JointCommand(timestamp=1.0, positions={"a": 0.5})
    pub.set_target(cmd)
    assert states == [(1, cmd, False)]  # after the update, outside the publisher lock
