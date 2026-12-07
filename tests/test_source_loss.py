"""P4.2: D8 source-loss rule — TeleopStep.on_source_timeout (§5.5) and its
back-port into app/main.py::run (timeout-based frame wait)."""

from __future__ import annotations

import copy
import threading
import time
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import app.main as app_main
from core.config import load_config
from core.safety import SafetyLayer
from core.teleop_step import TeleopStep, build_safety_config, source_loss_limits
from core.types import JointCommand
from tracker.mock_tracker import MockTracker

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG = REPO_ROOT / "config" / "default.yaml"
CYCLE = 1.0 / 30.0


class SpySafety:
    """Records the safety call sequence TeleopStep makes."""

    def __init__(self) -> None:
        self.calls: list[tuple[Any, ...]] = []
        self.holds: list[str] = []

    def note_alive(self) -> None:
        self.calls.append(("note_alive",))

    def update(self, command: JointCommand, mean_confidence: float = 1.0,
               deadman: bool | None = None) -> None:
        self.calls.append(("update", command.timestamp, dict(command.positions), mean_confidence))

    def trigger_estop(self, reason: str = "manual") -> None:
        self.calls.append(("trigger_estop", reason))

    def debug_state(self) -> dict[str, Any]:  # TeleopStep's interruption check
        return {"estopped": False, "ramping": False, "loss_started_at": None, "armed": True}

    def sent_pose(self) -> dict[str, float]:
        return {}

    def deadman_held(self) -> bool:
        return True

    def hold_latched(self) -> str | None:
        return None

    def hold_pending(self, deadman: bool | None = None) -> bool:
        return False

    def initial_reference_pose(self) -> dict[str, float]:
        return {}

    def latch_hold(self, reason: str) -> None:
        self.holds.append(reason)  # recorded apart from the call sequence


@pytest.fixture
def cfg() -> dict[str, Any]:
    return load_config(CONFIG)


def test_config_defaults_and_validation(cfg: dict[str, Any]) -> None:
    assert cfg["safety"]["source_timeout_s"] is None
    assert source_loss_limits(cfg, CYCLE) == (2.0 * CYCLE, 3.0)
    c = copy.deepcopy(cfg)
    c["safety"]["source_timeout_s"] = 0.2
    c["safety"]["source_estop_s"] = 1.0
    assert source_loss_limits(c, CYCLE) == (0.2, 1.0)
    for t, e in ((0.0, 3.0), (-1.0, 3.0), (float("nan"), 3.0), (0.5, 0.4), (0.1, float("inf"))):
        c["safety"]["source_timeout_s"], c["safety"]["source_estop_s"] = t, e
        with pytest.raises(ValueError):
            source_loss_limits(c, CYCLE)
    step = TeleopStep(cfg, SpySafety(), publisher_kind="mock")  # type: ignore[arg-type]
    assert step.cycle_dt == CYCLE and step.source_timeout_s == 2.0 * CYCLE


def test_on_source_timeout_rule(cfg: dict[str, Any]) -> None:
    spy = SpySafety()
    step = TeleopStep(cfg, spy, cycle_dt=CYCLE, publisher_kind="mock")  # type: ignore[arg-type]
    step.start(10.0)
    # not timed out: no call at all
    assert step.on_source_timeout(10.0 + 2.0 * CYCLE - 1e-9) is None
    assert spy.calls == []
    # timed out before the first cmd: note_alive only, never ramps / E-stops
    r = step.on_source_timeout(10.0 + 2.0 * CYCLE + 1e-9)
    assert r is not None and r.stage == "source_lost" and r.filtered is None
    assert step.on_source_timeout(10.0 + 100.0).stage == "source_lost"
    assert spy.calls == [("note_alive",), ("note_alive",)]

    # after a cmd: conf-0 update of the last filtered command, stamped `now`
    step._last_filtered = JointCommand(timestamp=11.0, positions={"r_elbow": 0.4}, source_frame_ts=11.0)
    step._last_usable_t = 11.0
    step._loss_commanding = True  # as after a tracked, sent cmd frame
    spy.calls.clear()
    assert step.on_source_timeout(11.05) is None
    step.on_source_timeout(11.1)
    assert spy.calls == [("update", 11.1, {"r_elbow": 0.4}, 0.0)]
    spy.calls.clear()
    step.on_source_timeout(13.999)
    assert spy.calls == [("update", 13.999, {"r_elbow": 0.4}, 0.0)]
    spy.calls.clear()
    step.on_source_timeout(14.0)  # >= source_estop_s: update THEN trigger_estop
    assert spy.calls == [("update", 14.0, {"r_elbow": 0.4}, 0.0), ("trigger_estop", "source lost")]


def _real_step(cfg: dict[str, Any]) -> tuple[TeleopStep, SafetyLayer, Any, list]:
    clock = type("C", (), {"t": 0.0})()
    sent: list[JointCommand] = []
    pub = type("P", (), {"start": lambda s: None, "stop": lambda s: None,
                         "set_target": lambda s, c: sent.append(c), "current": lambda s: None})()
    safety = SafetyLayer(pub, replace(build_safety_config(cfg, 1 / 60, False, "mock"), watchdog_thread=False),
                         clock=lambda: clock.t)
    return TeleopStep(cfg, safety, cycle_dt=CYCLE, publisher_kind="mock"), safety, clock, sent


def test_usable_stages_reset_the_timer_unusable_do_not(cfg: dict[str, Any]) -> None:
    frames = MockTracker(REPO_ROOT / "tests" / "fixtures" / "tpose.jsonl", loop=False)
    frames._load()
    step, safety, clock, _sent = _real_step(cfg)
    safety.start()
    t = 0.0
    for f in frames._frames[:40]:  # 29 calib + cmd frames
        clock.t = t
        res = step.on_frame(replace(f, timestamp=t), now=t, gravity_up=None)
        t += CYCLE
    assert res.stage == "cmd"
    last_good = t - CYCLE
    # align_err frames (head missing) do not reset the timer
    bad = frames._frames[40]
    bad = replace(bad, keypoints={k: v for k, v in bad.keypoints.items() if k != "head"}, timestamp=t)
    clock.t = t
    assert step.on_frame(bad, now=t, gravity_up=None).stage == "align_err"
    tick = last_good + 2.0 * CYCLE + 1e-3
    clock.t = tick
    assert step.on_source_timeout(tick).stage == "source_lost"
    # no_body (None) does not either
    assert step.on_frame(None, now=tick, gravity_up=None).stage == "no_body"
    assert step.on_source_timeout(tick + 1e-3) is not None
    # a good frame does
    good = replace(frames._frames[41], timestamp=tick + 2e-3)
    clock.t = tick + 2e-3
    assert step.on_frame(good, now=tick + 2e-3, gravity_up=None).stage == "cmd"
    assert step.on_source_timeout(tick + 3e-3) is None
    assert not safety.estopped


# --------------------------------------------------------------- main.run
class StallingTracker(MockTracker):
    """Yields the first `n` frames paced at 30 Hz, then goes silent until stop()."""

    def __init__(self, path: Path, n: int) -> None:
        super().__init__(path, loop=True)
        self._n = n
        self.last_yield_t: float | None = None

    def stream(self) -> Iterator[Any]:
        for k, f in enumerate(super().stream()):
            if k >= self._n:
                break
            self.last_yield_t = time.perf_counter()
            yield f
        self._stop.wait()


def test_main_run_stalling_tracker_ramps_then_estops_at_3s(
    monkeypatch: pytest.MonkeyPatch, arm_circle_jsonl: Path
) -> None:
    tracker = StallingTracker(arm_circle_jsonl, n=40)  # 30 calib frames + ~10 cmd
    updates: list[tuple[float, float, bool]] = []
    estops: list[tuple[float, str]] = []
    lock = threading.Lock()

    class RecordingSafety(SafetyLayer):
        def update(self, command: JointCommand, mean_confidence: float = 1.0,
                   deadman: bool | None = None) -> None:
            super().update(command, mean_confidence, deadman)
            with lock:
                updates.append((time.perf_counter(), mean_confidence, self.debug_state()["ramping"]))

        def trigger_estop(self, reason: str = "manual") -> None:
            with lock:
                estops.append((time.perf_counter(), reason))
            super().trigger_estop(reason)
            tracker.stop()  # end the run promptly once E-stopped

    monkeypatch.setattr(app_main, "_build_tracker", lambda cfg, kind, replay: tracker)
    monkeypatch.setattr(app_main, "SafetyLayer", RecordingSafety)

    t0 = time.perf_counter()
    app_main.run(CONFIG, "mock", "mock", replay=arm_circle_jsonl, duration_s=8.0)
    wall = time.perf_counter() - t0

    good = [u for u in updates if u[1] >= 0.5]
    lost = [u for u in updates if u[1] == 0.0]
    assert good and lost, (len(good), len(lost))
    t_good = good[-1][0]  # last usable frame's update (stall begins)
    assert estops and estops[0][1] == "source lost", estops  # not "watchdog"
    dt_estop = estops[0][0] - t_good
    assert abs(dt_estop - 3.0) <= CYCLE, dt_estop  # 3 s +/- 1 cycle (wall clock)
    dt_lost = lost[0][0] - t_good
    assert 2.0 * CYCLE - CYCLE <= dt_lost <= 2.0 * CYCLE + CYCLE, dt_lost
    first_ramp = next(u[0] for u in lost if u[2])
    assert 0.5 - CYCLE <= first_ramp - lost[0][0] <= 0.5 + CYCLE
    assert first_ramp < estops[0][0]
    assert wall < 7.0  # run() returned promptly after the E-stop
    assert not any(t.name == "tracker-pump" and t.is_alive() for t in threading.enumerate())


def test_main_run_exits_when_non_looping_stream_ends(
    monkeypatch: pytest.MonkeyPatch, tpose_jsonl: Path
) -> None:
    tracker = MockTracker(tpose_jsonl, loop=False)
    monkeypatch.setattr(app_main, "_build_tracker", lambda cfg, kind, replay: tracker)
    t0 = time.perf_counter()
    summary = app_main.run(CONFIG, "mock", "mock", replay=tpose_jsonl, duration_s=None)
    assert summary["frames"] > 100
    assert time.perf_counter() - t0 < 200 / 30 + 2.0
    assert not any(t.name == "tracker-pump" and t.is_alive() for t in threading.enumerate())


def test_main_run_tracker_exception_estops_and_raises(
    monkeypatch: pytest.MonkeyPatch, tpose_jsonl: Path
) -> None:
    class Boom(MockTracker):
        def stream(self) -> Iterator[Any]:
            yield from ()
            raise RuntimeError("camera unplugged")

    estops: list[str] = []

    class RecordingSafety(SafetyLayer):
        def trigger_estop(self, reason: str = "manual") -> None:
            estops.append(reason)
            super().trigger_estop(reason)

    monkeypatch.setattr(app_main, "_build_tracker", lambda cfg, kind, replay: Boom(tpose_jsonl))
    monkeypatch.setattr(app_main, "SafetyLayer", RecordingSafety)
    with pytest.raises(RuntimeError, match="camera unplugged"):
        app_main.run(CONFIG, "mock", "mock", replay=tpose_jsonl, duration_s=5.0)
    assert estops == ["source lost (tracker error)"]


def test_main_run_control_exception_latches_estop_raises_and_stops(
    monkeypatch: pytest.MonkeyPatch, tpose_jsonl: Path
) -> None:
    calls = {"n": 0}
    real_on_frame = TeleopStep.on_frame

    def flaky_on_frame(self: TeleopStep, *a: Any, **kw: Any) -> Any:
        calls["n"] += 1
        if calls["n"] == 5:
            raise np.linalg.LinAlgError("singular")
        return real_on_frame(self, *a, **kw)

    events: list[str] = []
    safeties: list[SafetyLayer] = []

    class RecordingSafety(SafetyLayer):
        def __init__(self, *a: Any, **kw: Any) -> None:
            super().__init__(*a, **kw)
            safeties.append(self)

        def trigger_estop(self, reason: str = "manual") -> None:
            events.append(f"estop:{reason}")
            super().trigger_estop(reason)

        def stop(self) -> None:
            events.append("stop")
            super().stop()

    monkeypatch.setattr(TeleopStep, "on_frame", flaky_on_frame)
    monkeypatch.setattr(app_main, "_build_tracker", lambda cfg, kind, replay: MockTracker(tpose_jsonl, loop=False))
    monkeypatch.setattr(app_main, "SafetyLayer", RecordingSafety)
    with pytest.raises(np.linalg.LinAlgError):
        app_main.run(CONFIG, "mock", "mock", replay=tpose_jsonl, duration_s=5.0)
    assert len(safeties) == 1 and safeties[0].estopped
    assert events == ["estop:control error: LinAlgError", "stop"], events  # latch before stop
    assert not any(t.name == "tracker-pump" and t.is_alive() for t in threading.enumerate())


# ------------------------------------------------ non-finite keypoints (NaN)
def _tpose_frames() -> list[Any]:
    m = MockTracker(REPO_ROOT / "tests" / "fixtures" / "tpose.jsonl", loop=False)
    m._load()
    return m._frames


def _with(frame: Any, t: float, **kp: Any) -> Any:
    k = dict(frame.keypoints)
    k.update({n: np.asarray(v, dtype=np.float64) for n, v in kp.items()})
    return replace(frame, keypoints=k, timestamp=t)


def test_aligner_torso_nan_is_alignment_error_not_crash() -> None:
    from core.aligner import AlignmentError, align_to_torso

    f = _tpose_frames()[0]
    for name in ("head", "left_shoulder", "right_shoulder"):
        with pytest.raises(AlignmentError, match="non-finite"):
            align_to_torso(_with(f, 0.0, **{name: [np.nan, 1.0, 0.0]}))
    with pytest.raises(AlignmentError, match="non-finite"):  # NaN hip with conf > 0
        align_to_torso(_with(f, 0.0, left_hip=[0.0, np.inf, 0.0]))
    with pytest.raises(AlignmentError, match="non-finite"):
        align_to_torso(f, gravity_up=np.array([0.0, np.nan, 0.0]))


def test_keypoint_smoother_nan_does_not_poison_state() -> None:
    from core.filter import KeypointSmoother, OneEuroParams

    frames = _tpose_frames()
    p = OneEuroParams(min_cutoff=0.5, beta=0.005, d_cutoff=1.0)
    sm = KeypointSmoother(p)
    for i in range(5):
        sm.smooth(replace(frames[i], timestamp=i * CYCLE))
    bad = sm.smooth(_with(frames[5], 5 * CYCLE, right_wrist=[np.nan, 1.4, 0.0]))
    assert np.isnan(bad.keypoints["right_wrist"][0])  # passed through, not filtered
    good = sm.smooth(replace(frames[6], timestamp=6 * CYCLE))
    assert np.all(np.isfinite(good.keypoints["right_wrist"]))
    # reset semantics: identical to a fresh filter seeing that sample first
    fresh = KeypointSmoother(p).smooth(replace(frames[6], timestamp=6 * CYCLE))
    assert np.array_equal(good.keypoints["right_wrist"], fresh.keypoints["right_wrist"])


def test_persistent_nan_is_nan_hold_then_d8_ramp_and_estop(cfg: dict[str, Any]) -> None:
    frames = _tpose_frames()
    step, safety, clock, sent = _real_step(cfg)
    safety.start()
    t = 0.0
    for f in frames[:40]:
        clock.t = t
        res = step.on_frame(replace(f, timestamp=t), now=t, gravity_up=None)
        t += CYCLE
    assert res.stage == "cmd"
    last_good, n_sent = t - CYCLE, len(sent)
    ramp_at = estop_at = None
    k = 40
    while t < last_good + 3.5:
        clock.t = t
        step.on_source_timeout(t)
        f = _with(frames[k % len(frames)], t, right_wrist=[np.nan, 1.4, 0.0])
        assert step.on_frame(f, now=t, gravity_up=None).stage == "nan_hold"
        st = safety.debug_state()
        if st["ramping"] and ramp_at is None:
            ramp_at = t
        if st["estopped"] and estop_at is None:
            estop_at = t
        t += CYCLE
        k += 1
    assert len(sent) > n_sent  # D8 conf-0 updates flowed (ramp toward safe pose)
    assert ramp_at is not None and 0.5 < ramp_at - last_good < 0.5 + 3 * CYCLE
    assert estop_at is not None and 3.0 <= estop_at - last_good < 3.0 + CYCLE


def test_next_source_deadline_fires_exactly_at_deadline(cfg: dict[str, Any]) -> None:
    """last + limit - last < limit in floating point must not make the live loop
    wake at the deadline and miss it (one cycle late); mirrors the C++ twin."""
    hits = 0
    for last in (0.1, 1.7, 12.3456789, 1234.5678, 98765.4321, 1.0e6 + 0.3):
        for limit in (2.0 * CYCLE, 0.2, 0.7, 3.0):
            step = TeleopStep(cfg, SpySafety(), cycle_dt=CYCLE, publisher_kind="mock")  # type: ignore[arg-type]
            step.source_timeout_s, step.source_estop_s = limit, limit + 1.0
            step.start(last)
            naive = last + limit
            hits += (naive - last) < limit
            d = step.next_source_deadline(last)
            assert d is not None and d >= naive and d - last >= limit
            assert step.on_source_timeout(d) is not None
            assert step.on_source_timeout(np.nextafter(d, -np.inf)) is None
            e = step.next_source_deadline(d)
            assert e is not None and e - last >= limit + 1.0
            assert step.next_source_deadline(e) is None
    assert hits > 0  # the sweep really exercises the rounding case


def test_next_source_deadline_non_finite(cfg: dict[str, Any]) -> None:
    step = TeleopStep(cfg, SpySafety(), cycle_dt=CYCLE, publisher_kind="mock")  # type: ignore[arg-type]
    step.start(10.0)
    assert step.next_source_deadline(float("nan")) is None
    assert step.next_source_deadline(float("inf")) is None
    step.start(float("inf"))
    assert step.next_source_deadline(0.0) is None
