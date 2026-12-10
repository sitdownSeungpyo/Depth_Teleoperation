"""Publisher Protocol and an interpolating base class shared by all backends (spec §4.5)."""

from __future__ import annotations

import logging
import sys
import threading
import time
from typing import Callable, Protocol, runtime_checkable

from core.types import JointCommand


def _raise_windows_timer_resolution() -> None:
    if sys.platform != "win32":
        return
    try:
        import ctypes

        ctypes.windll.winmm.timeBeginPeriod(1)
    except Exception:  # noqa: BLE001
        pass

log = logging.getLogger(__name__)

STALE_INPUT_THRESHOLD_S = 0.2


@runtime_checkable
class Publisher(Protocol):
    def start(self) -> None: ...
    def stop(self) -> None: ...
    def set_target(self, command: JointCommand) -> None: ...
    def current(self) -> JointCommand | None: ...


def _blend(a: float, b: float, u: float) -> float:
    """a at u <= 0, b at u >= 1 (exactly), linear in between."""
    if u <= 0.0:
        return a
    if u >= 1.0:
        return b
    return a * (1.0 - u) + b * u


class InterpolatingPublisherBase:
    """Linear-interpolation publisher running at a fixed rate.

    On a worker thread, ramps from what it last emitted to the newest setpoint.
    The ramp starts when the setpoint ARRIVES (set_target, on ``_clock``) and
    lasts one setpoint period (``nxt.timestamp - prev.timestamp``), so the output
    always lies between the last emitted value and the newest target and reaches
    the target one period after it arrived (normal motion lags up to one period).
    No ramp — the target is emitted exactly on the next tick, as before — for
    the first target after start(), a re-sent current target (SafetyLayer hold
    / E-stop: no added latency), a period <= 0, non-finite or above
    STALE_INPUT_THRESHOLD_S, and a stale target. Subclasses override
    :meth:`_emit` to send the interpolated command elsewhere (UDP, ROS, mock log).
    Mirrors InterpolatingPublisherBase in cpp/src/interpolating_publisher.cpp.
    """

    # WP1 recorder: only simulator publishers (mock / mujoco / pybullet) set
    # this True. Every other subclass (DynamixelPublisher, the UDP publisher,
    # anything new) refuses an observer: recording on hardware is not validated.
    ALLOWS_OBSERVER = False

    def __init__(
        self,
        rate_hz: int = 100,
        observer: Callable[[JointCommand], None] | None = None,
    ) -> None:
        self._check_observer_allowed(observer)
        # WP1 recorder hook (EXTENSION_SPEC R1-1): called by set_target with the
        # command it was given, after the setpoint state is updated and outside
        # self._lock. None (default): set_target does exactly what it did before
        # (one attribute read and a None check). The observer runs on the
        # caller's thread, i.e. under the SafetyLayer lock: it must only do an
        # O(1) non-blocking hand-off. Its exceptions are swallowed and counted
        # in observer_errors; they never reach the control path.
        self._observer = observer
        self.observer_errors = 0
        self._dt = 1.0 / rate_hz
        self._rate_hz = rate_hz
        self._lock = threading.Lock()
        self._prev: JointCommand | None = None
        self._next: JointCommand | None = None
        self._latest_emit: JointCommand | None = None
        self._stop = threading.Event()
        self._stale_warned = False
        self._thread: threading.Thread | None = None
        self._faulted = False
        # Monotonic clock for set_target arrival times and the worker's `now`
        # (tests inject a fake one before start()).
        self._clock: Callable[[], float] = time.perf_counter
        self._next_arrival = 0.0  # _clock() at the set_target of _next (lock)
        self._seq = 0  # bumped by every set_target (lock)
        # Ramp state, touched only by _interpolate (the worker, or a test while
        # the worker is not running). _ramp_to is None: nothing emitted yet.
        self._ramp_seq = -1
        self._ramp_from: dict[str, float] = {}
        self._ramp_to: dict[str, float] | None = None
        self._ramp_t0 = 0.0
        self._ramp_dur = 0.0
        self._ramp_u = 1.0  # u of the last emitted value

    def start(self) -> None:
        if self._thread is not None:
            return
        _raise_windows_timer_resolution()
        self._stop.clear()
        self._faulted = False
        # A new session never continues the previous one's ramp (the robot may
        # have moved meanwhile): its first tick emits the current target exactly.
        self._ramp_seq = -1
        self._ramp_to = None
        self._thread = threading.Thread(target=self._loop, name="publisher", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None

    def set_target(self, command: JointCommand) -> None:
        arrival = self._clock()
        with self._lock:
            self._prev = self._next if self._next is not None else command
            self._next = command
            self._next_arrival = arrival
            self._seq += 1
            self._stale_warned = False
        observer = self._observer
        if observer is not None:
            try:
                observer(command)
            except Exception:  # noqa: BLE001 - an observer never affects the command path
                self.observer_errors += 1

    def set_observer(self, observer: Callable[[JointCommand], None] | None) -> None:
        """Install (or clear with None) the set_target observer (R1-1). Call it
        before start(), from the thread that will call set_target. Refused
        (TypeError) on a class whose ALLOWS_OBSERVER is False (hardware)."""
        self._check_observer_allowed(observer)
        self._observer = observer

    @classmethod
    def _check_observer_allowed(cls, observer: object) -> None:
        if observer is not None and not cls.ALLOWS_OBSERVER:
            raise TypeError(f"{cls.__name__} does not accept a set_target observer: recording "
                            "is simulator-only (ALLOWS_OBSERVER is False)")

    def current(self) -> JointCommand | None:
        with self._lock:
            return self._latest_emit

    @property
    def faulted(self) -> bool:
        """True once _emit has raised and the worker thread has exited (no further
        commands are sent). Stays true after stop(). To recover: stop(), then
        start() (start() alone is a no-op while the dead thread is still
        referenced; start() clears the flag). Mirrors InterpolatingPublisherBase::faulted() in the C++ port."""
        return self._faulted

    @property
    def rate_hz(self) -> int:
        return self._rate_hz

    def _emit(self, command: JointCommand) -> None:
        raise NotImplementedError

    def _idle(self) -> None:
        """Worker tick with no command yet (nothing set_target'ed). Default:
        nothing. An exception faults the worker like a failed _emit."""

    def _interpolate(self, now: float) -> JointCommand | None:
        with self._lock:
            prev = self._prev
            nxt = self._next
            seq = self._seq
            arrival = self._next_arrival
            stale_warned = self._stale_warned
        if nxt is None:
            return None
        if seq != self._ramp_seq:
            # New target: ramp from the value last emitted (no jump), over one
            # setpoint period, starting at its arrival.
            old_to = self._ramp_to
            if old_to is None:
                self._ramp_from = {}  # nothing emitted yet: the target exactly
            else:
                u0 = self._ramp_u
                self._ramp_from = {
                    j: _blend(self._ramp_from.get(j, v), v, u0) for j, v in old_to.items()
                }
            self._ramp_to = nxt.positions
            self._ramp_seq = seq
            self._ramp_u = 0.0
            self._ramp_t0 = arrival
            span = nxt.timestamp - prev.timestamp if prev is not None else 0.0
            # Not (0 < span <= threshold), NaN included: no ramp. Covers a
            # re-sent target (span 0: SafetyLayer hold / E-stop, immediate).
            ok = span > 0.0 and span <= STALE_INPUT_THRESHOLD_S
            self._ramp_dur = span if ok else 0.0
        if now - nxt.timestamp > STALE_INPUT_THRESHOLD_S:
            if not stale_warned:
                log.warning(
                    "publisher input is stale (>%dms), holding last value",
                    int(STALE_INPUT_THRESHOLD_S * 1000),
                )
                with self._lock:
                    self._stale_warned = True
            u = 1.0
        elif self._ramp_dur > 0.0:
            u = (now - self._ramp_t0) / self._ramp_dur
            # Within [last u, 1]: a clock that steps back or a NaN `now` holds
            # the last emitted value (never moves back toward the ramp start).
            if not u >= self._ramp_u:
                u = self._ramp_u
            elif not u < 1.0:
                u = 1.0
        else:
            u = 1.0
        self._ramp_u = u
        ramp_from = self._ramp_from
        # Joints only in the target are carried unchanged; joints no longer in
        # it are dropped.
        positions = {j: _blend(ramp_from.get(j, v), v, u) for j, v in nxt.positions.items()}
        return JointCommand(
            timestamp=now,
            positions=positions,
            source_frame_ts=nxt.source_frame_ts,
        )

    def _loop(self) -> None:
        next_tick = time.perf_counter()
        while not self._stop.is_set():
            now = self._clock()
            cmd = self._interpolate(now)
            try:
                if cmd is not None:
                    self._emit(cmd)
                else:
                    self._idle()
            except Exception:  # noqa: BLE001
                self._faulted = True
                log.exception("publisher emit failed, stopping worker")
                return
            if cmd is not None:
                with self._lock:
                    self._latest_emit = cmd
            next_tick += self._dt
            sleep_for = next_tick - time.perf_counter()
            if sleep_for > 0:
                time.sleep(sleep_for)
            else:
                # Behind schedule; reset baseline so we don't busy-loop forever.
                next_tick = time.perf_counter()
