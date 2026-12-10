"""Episode boundaries tied to the safety state (EXTENSION_SPEC WP1 §2). Pure:
no I/O, no clock; the caller passes one :class:`Tick` per control-loop wake-up.

Start: after the operator armed recording (start key, or ``arm: auto``), the
first ``cmd`` tick with the deadman held, no E-stop, no HOLD latch, no D8 ramp
running and the calibration done.

End (outcome ``ended``): the operator stop key (the start key again), or the
deadman released.

Abort (outcome ``aborted``), checked before the normal end on the same tick,
in this order: E-stop latched (``estop``), operator re-acquired
(``operator_reacquired``), a ``source_lost`` step (``source_lost``), HOLD
latched (``hold: <reason>``), the D8 ramp to safe_pose running (``ramping``,
e.g. confidence below the threshold past the grace period), the self-collision backstop holding an arm for
longer than ``collision_hold_abort_s`` (``collision_hold``).

After an end the machine is idle; ``arm: key`` needs the key again, ``auto``
re-arms at once (the next start still needs every start condition).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Tick:
    t: float  # host perf_counter of the control-loop wake-up
    stage: str | None  # StepResult.stage of this wake-up; None: no step ran
    deadman: bool
    estopped: bool
    hold_latched: str | None
    collision_held: tuple[str, ...]
    calibrated: bool  # Mode A calibration done (always True for Mode N)
    reacquired: bool = False  # the frame of this tick had operator_reacquired
    ramping: bool = False  # SafetyLayer D8 ramp toward safe_pose running (debug_state)


@dataclass(frozen=True)
class Boundary:
    kind: str  # "start" | "end"
    t: float
    outcome: str | None  # end: "ended" | "aborted"; start: None
    reason: str


class EpisodeStateMachine:
    def __init__(self, collision_hold_abort_s: float = 1.0, auto_arm: bool = False) -> None:
        if not collision_hold_abort_s > 0.0:
            raise ValueError(f"collision_hold_abort_s must be > 0, got {collision_hold_abort_s!r}")
        self.collision_hold_abort_s = float(collision_hold_abort_s)
        self.auto_arm = bool(auto_arm)
        self.armed = self.auto_arm
        self.active = False
        self.t_start: float | None = None
        self._stop_requested = False
        self._collision_since: float | None = None

    def toggle(self) -> None:
        """Operator start/stop key: idle -> armed, armed -> idle (cancel),
        recording -> stop at the next tick."""
        if self.active:
            self._stop_requested = True
        else:
            self.armed = not self.armed

    def disarm(self) -> None:
        self.armed = False
        self.auto_arm = False

    def update(self, tick: Tick) -> Boundary | None:
        if not self.active:
            if (self.armed and tick.stage == "cmd" and tick.deadman and not tick.estopped
                    and tick.hold_latched is None and tick.calibrated and not tick.reacquired
                    and not tick.ramping):
                self.active = True
                self.armed = False
                self.t_start = tick.t
                self._stop_requested = False
                self._collision_since = None
                return Boundary("start", tick.t, None, "auto" if self.auto_arm else "operator_key")
            return None
        reason = self._abort_reason(tick)
        if reason is not None:
            return self._end(tick.t, "aborted", reason)
        if self._stop_requested:
            return self._end(tick.t, "ended", "operator_stop")
        if not tick.deadman:
            return self._end(tick.t, "ended", "deadman_released")
        return None

    def force_end(self, t: float, outcome: str, reason: str) -> Boundary | None:
        """End an active episode from outside the tick rules (shutdown, recorder
        error). None when idle."""
        if not self.active:
            return None
        return self._end(t, outcome, reason)

    def _abort_reason(self, tick: Tick) -> str | None:
        if tick.estopped:
            return "estop"
        if tick.reacquired:
            return "operator_reacquired"
        if tick.stage == "source_lost":
            return "source_lost"
        if tick.hold_latched is not None:
            return f"hold: {tick.hold_latched}"
        if tick.ramping:
            # The SafetyLayer is moving the robot toward safe_pose: not a demonstration.
            return "ramping"
        if tick.collision_held:
            if self._collision_since is None:
                self._collision_since = tick.t
            elif tick.t - self._collision_since > self.collision_hold_abort_s:
                return "collision_hold"
        else:
            self._collision_since = None
        return None

    def _end(self, t: float, outcome: str, reason: str) -> Boundary:
        self.active = False
        self.armed = self.auto_arm
        self._stop_requested = False
        self._collision_since = None
        return Boundary("end", t, outcome, reason)
