"""hw-safety re-review #7 (HEAD 896b29e) regressions. F1: the operator reset
key, as C++ AppRunner::poll_human — a latch anywhere in the poll window that saw
the reset press refuses it (ESC + R inside one main-loop wait), and an edge
older than 2 control cycles is ignored (scratchpad rr7 probe_reset_window).
F3: when update() does not track although the pipeline's deadman sample said
held, the next commanding frame is reseeded (probe_release_blip). F4: a reset
is refused while the E-stop key is held (or its tap is unread). F2 (hand
orientation gate after a dropout) is in test_hand_backend_crop.py."""

from __future__ import annotations

import logging
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_hw_safety_rr5 as T  # noqa: E402
import test_hw_safety_rr6 as R6  # noqa: E402
import app.main as app_main  # noqa: E402
from core.types import JointCommand  # noqa: E402

CYCLE = T.CYCLE


@pytest.fixture(autouse=True)
def _quiet() -> Any:
    logging.disable(logging.WARNING)
    yield
    logging.disable(logging.NOTSET)


# ------------------------------------------------------------------- F1
def test_f1_esc_and_reset_inside_one_poll_window_keep_the_latch() -> None:
    hk, s, _pub, t = R6._running()
    hk._on_release("space")
    was = app_main._poll_reset_key(s, hk, "r", False)  # main poll at t=0
    t[0] = 0.005
    hk._on_press("esc")
    hk._on_release("esc")
    t[0] = 0.010
    s.watchdog_tick()  # the watchdog thread latches the ESC edge
    assert s.estopped
    t[0] = 0.015
    hk._on_press("r")  # R 5 ms AFTER the latch, same poll window
    hk._on_release("r")
    t[0] = CYCLE
    was = app_main._poll_reset_key(s, hk, "r", was)
    assert s.estopped  # before: cleared (press time 0.015 >= latch 0.010)
    # a press in the next window is the operator's answer
    t[0] = 1.5 * CYCLE
    hk._on_press("r")
    hk._on_release("r")
    t[0] = 2 * CYCLE
    app_main._poll_reset_key(s, hk, "r", was)
    assert not s.estopped


def test_f1_reset_edge_older_than_two_cycles_is_ignored() -> None:
    hk, s, _pub, t = R6._running()
    hk._on_release("space")
    s.trigger_estop("estop hotkey")  # latch at 0
    t[0] = 1.0
    was = app_main._poll_reset_key(s, hk, "r", False)
    t[0] = 1.01
    hk._on_press("r")
    hk._on_release("r")
    t[0] = 4.0  # main loop blocked 3 s
    was = app_main._poll_reset_key(s, hk, "r", was)
    assert s.estopped  # before: cleared by the 3 s old edge
    # within the 2-cycle limit it is still fresh
    hk._on_press("r")
    hk._on_release("r")
    t[0] = 4.0 + 1.9 * CYCLE
    app_main._poll_reset_key(s, hk, "r", was)
    assert not s.estopped


def test_f1_press_edge_window_starts_at_the_previous_poll() -> None:
    hk, s, _pub, t = R6._running()
    assert hk.take_press_edge("r") is None  # poll at t=0 opens the window
    t[0] = 0.5
    hk._on_press("r")
    t[0] = 0.6
    assert hk.take_press_edge("r") == (0.0, 0.5, 0.6)
    assert hk.take_press_edge("r") is None  # a poll without an edge moves the window
    hk._on_release("r")
    t[0] = 0.7
    hk._on_press("r")
    t[0] = 0.8
    assert hk.take_press_edge("R") == (0.6, 0.7, 0.8)
    assert hk.take_press_edge("esc") is None


# ------------------------------------------------------------------- F3
def test_f3_update_reports_whether_it_tracked() -> None:
    hk = T._LevelHK()
    s, _pub, t = T._layer(hk)
    assert s.update(JointCommand(0.0, {"a": 0.0}, 0.0), 1.0)
    t[0] = CYCLE
    assert not s.update(JointCommand(t[0], {"a": 0.1}, t[0]), 1.0, deadman=False)
    hk.held["space"] = False
    t[0] = 2 * CYCLE
    assert not s.update(JointCommand(t[0], {"a": 0.1}, t[0]), 1.0, deadman=True)
    hk.held["space"] = True
    t[0] = 3 * CYCLE
    assert not s.update(JointCommand(t[0], {"a": float("nan")}, t[0]), 1.0)
    t[0] = 4 * CYCLE
    assert s.update(JointCommand(t[0], {"a": 0.1}, t[0]), 1.0, deadman=True)
    s.trigger_estop("x")
    t[0] = 5 * CYCLE
    assert not s.update(JointCommand(t[0], {"a": 0.1}, t[0]), 1.0)


class _BlipHK:
    """Deadman level; ``blip``: on the next frame only the first deadman read
    (the pipeline's sample) says held, update()'s own read says released."""

    def __init__(self) -> None:
        self.held = {"space": True, "esc": False}
        self.blip = False
        self.n = 0

    def is_pressed(self, k: str) -> bool:
        if k == "space" and self.blip:
            self.n += 1
            return self.n == 1
        return self.held.get(k, False)

    def start(self) -> None: ...
    def stop(self) -> None: ...


def test_f3_release_between_the_two_reads_reseeds_the_next_frame() -> None:
    # Violation factor 50 (ubp.yaml): see test_hw_safety_rr6 item 2 (re-review #8).
    step, safety, _hk, clock, frames, reseeds = R6._rig("arm_circle.jsonl", velocity_violation_factor=50.0)
    hk = _BlipHK()
    safety._hotkey = hk  # noqa: SLF001
    ts: list[float] = []
    sent: list[dict[str, float]] = []
    filt: list[dict[str, float]] = []
    try:
        t = 0.0
        for i, f in enumerate(frames[:70]):
            clock[0] = t
            ts.append(t)
            hk.held["space"] = not (45 <= i < 60)
            hk.blip, hk.n = i == 60, 0
            res = step.on_frame(replace(f, timestamp=t), now=t, gravity_up=None)
            filt.append(dict(res.filtered.positions) if res.filtered is not None else {})
            sent.append(safety.sent_pose())
            t += CYCLE
    finally:
        safety.stop()
    assert sent[60] == sent[59]  # the blip frame commands nothing
    assert ts[60] in reseeds  # the pipeline's sample said held: reseeded ...
    assert ts[61] in reseeds  # ... and, not tracked, again on the next frame (before: not)
    assert any(abs(sent[61][j] - sent[60][j]) > 1e-6 for j in sent[60])
    # reseeded at rest: the filter's first step is acceleration-limited
    # (30 rad/s^2 x one cycle^2 = 0.033 rad; before: 0.10 rad, from frame 60's velocity)
    assert abs(filt[61]["r_shoulder_roll"] - sent[60]["r_shoulder_roll"]) <= 30.0 * CYCLE**2 + 1e-6


# ------------------------------------------------------------------- F4
def test_f4_reset_refused_while_the_estop_key_is_held() -> None:
    hk, s, _pub, t = R6._running()
    hk._on_release("space")
    hk._on_press("esc")
    t[0] = CYCLE
    s.watchdog_tick()
    assert s.estopped
    assert not s.reset_estop()  # before: True, re-latched by the next check
    assert s.estopped
    hk._on_release("esc")
    assert s.reset_estop()
    t[0] = 2 * CYCLE
    s.watchdog_tick()
    assert not s.estopped


def test_f4_reset_refused_while_an_estop_tap_is_unread() -> None:
    hk, s, _pub, _t = R6._running()
    hk._on_release("space")
    s.trigger_estop("publisher fault")
    hk._on_press("esc")
    hk._on_release("esc")  # tapped, no check since
    assert not s.reset_estop()
    assert s.estopped
    assert s.reset_estop()  # the edge was consumed while latched
