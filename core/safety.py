"""M6 — Safety Layer (spec §4.6).

Wraps a Publisher with:
- Dead-man switch (pynput global hotkey on Windows; commands flow only when held).
  Fail-closed: with no hotkey backend the deadman is NOT held unless
  ``allow_without_deadman`` is set explicitly.
- E-stop latch (hotkey / watchdog / publisher fault): holds the last command
  actually sent (never a synthesised pose) and calls the publisher's optional
  ``on_estop()`` hook once per latch.
- Watchdog thread (E-stop if the main loop misses > N cycles or the publisher
  reports a fault).
- Tracking-loss policy (ramp to a configured safe pose when confidence drops).
- Output slew limiter (no step jumps on state transitions), then the
  self-collision backstop (hold every arm / head group whose step makes a
  capsule pair's penetration of the body or the other arm worse than in the
  last sent pose; a D8 ramp it keeps blocking ends in an E-stop) as the last
  stages.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from core.self_collision import (
    CollisionModel,
    SelfCollisionGateConfig,
    check_model_source,
    gate_check,
    resolve_model_path,
)
from core.types import ARM_GROUPS, JointCommand
from publisher.base import Publisher

log = logging.getLogger(__name__)


class HotkeyBackend(Protocol):
    """Level backend. Optionally also ``consume_press(key) -> bool``: True once
    per press edge of ``key`` since the last call, so a tap shorter than the
    safety layer's sampling interval is not lost (PynputHotkey has it; a
    level-only backend is sampled on every update / note_alive / watchdog_tick),
    and ``set_clock(clock)``: SafetyLayer hands it its own clock so press
    timestamps and the E-stop latch time share one time base."""

    def is_pressed(self, key: str) -> bool: ...
    def start(self) -> None: ...
    def stop(self) -> None: ...


class PynputHotkey:
    """Global hotkey state via pynput. Listener runs on a background thread.

    Level (``is_pressed``) plus a press-edge latch (``consume_press``): a key
    pressed and released between two samples of the safety layer (an ESC tap)
    is still seen once (hw-safety re-review #5 item 1; C++ Win32HotkeyBackend
    keeps its estop edge "unread" the same way). Each edge carries the clock
    time of the listener's press event (``take_press_time``): the reset key's
    edge must not clear an E-stop that latched after it (re-review #6 item 1).
    ``clock`` is replaced by the SafetyLayer's own (``set_clock``)."""

    def __init__(self, keys: list[str], clock: Callable[[], float] = time.perf_counter) -> None:
        self._wanted = {k.lower() for k in keys}
        self._held: set[str] = set()
        self._pressed: dict[str, float] = {}  # press edges not consumed yet -> press time
        self._polled: dict[str, float] = {}  # key -> clock time of its last take_press_edge()
        self._clock = clock
        self._lock = threading.Lock()
        self._listener: Any = None

    def set_clock(self, clock: Callable[[], float]) -> None:
        """Time base of the press timestamps (SafetyLayer passes its clock)."""
        self._clock = clock

    def _normalise(self, key: Any) -> str | None:
        try:
            from pynput.keyboard import Key, KeyCode  # type: ignore
        except ImportError:
            return None
        if isinstance(key, KeyCode) and key.char is not None:
            return key.char.lower()
        if isinstance(key, Key):
            return key.name.lower()
        return None

    def _on_press(self, key: Any) -> None:
        name = self._normalise(key)
        if name is not None and name in self._wanted:
            with self._lock:
                if name not in self._held:  # OS key repeat is not a new edge
                    self._pressed[name] = self._clock()  # latest press edge wins
                self._held.add(name)

    def _on_release(self, key: Any) -> None:
        name = self._normalise(key)
        if name is not None:
            with self._lock:
                self._held.discard(name)

    def is_pressed(self, key: str) -> bool:
        with self._lock:
            return key.lower() in self._held

    def consume_press(self, key: str) -> bool:
        """True once per press edge of ``key`` since the last call."""
        return self.take_press_time(key) is not None

    def take_press_time(self, key: str) -> float | None:
        """Clock time of the latest press edge of ``key`` not consumed yet (then
        consumed); None when there is none."""
        with self._lock:
            return self._pressed.pop(key.lower(), None)

    def take_press_edge(self, key: str) -> tuple[float, float, float] | None:
        """As take_press_time(), as (window_start, press_t, now): window_start is
        the clock time of the previous call for ``key`` (or of start()), i.e. the
        start of the poll window that saw the press, now this call's time. Every
        call is a poll. C++ Win32HotkeyBackend ResetEdge (released_at =
        previous poll; hw-safety re-review #7 F1)."""
        with self._lock:
            k = key.lower()
            now = self._clock()
            press_t = self._pressed.pop(k, None)
            window_start = self._polled.get(k, press_t)
            self._polled[k] = now
        if press_t is None:
            return None
        return (press_t if window_start is None else window_start), press_t, now

    def start(self) -> None:
        with self._lock:
            self._pressed.clear()  # no edge from before this run
            now = self._clock()
            self._polled = {k: now for k in self._wanted}  # first poll window opens here
        try:
            from pynput.keyboard import Listener  # type: ignore
        except ImportError:
            log.warning("pynput unavailable; hotkey disabled (commands will not flow)")
            return
        self._listener = Listener(on_press=self._on_press, on_release=self._on_release)
        self._listener.daemon = True
        self._listener.start()

    def stop(self) -> None:
        if self._listener is not None:
            self._listener.stop()
            self._listener = None


@dataclass
class SafetyConfig:
    deadman_key: str = "space"
    estop_key: str = "esc"
    confidence_threshold: float = 0.5
    loss_grace_period_s: float = 0.5
    ramp_to_safe_s: float = 1.5
    watchdog_factor: int = 3  # cycles
    cycle_dt_s: float = 1.0 / 30.0
    safe_pose: dict[str, float] = field(default_factory=dict)
    # Fail-closed: with no hotkey backend the deadman counts as NOT held unless
    # this is set explicitly (headless sim / CI only — never on real hardware).
    allow_without_deadman: bool = False
    # Run watchdog_tick() on an independent thread (period = cycle_dt_s) between
    # start() and stop(). Tests with an injected clock set this False and call
    # watchdog_tick() themselves.
    watchdog_thread: bool = True
    # Output slew limit, last stage: per joint |out - ref| <= v * dt with
    # dt = now - last_send_time capped at cycle_dt_s * watchdog_factor. The
    # reference is the accumulated last-sent value of that joint, else the
    # publisher's pose feedback. 3.0 rad/s sits below the filter's per-joint
    # max_velocity (6-8 rad/s), so normal motion is not throttled but step jumps
    # on state transitions are. 0 or None DISABLES it, re-allowing step jumps
    # (UNSAFE on real hardware).
    max_output_velocity_rad_s: float | None = 3.0
    # A joint with no slew reference (never sent, no finite pose feedback):
    # False -> pass it through unclamped (warning logged once per joint);
    # True  -> do NOT send it (error logged once per joint). Use True on real
    # hardware whose pose may be unknown.
    require_reference: bool = False
    # Arm (ARM_GROUPS) speed-up limit of the slew stage, rad/s^2; None = off.
    # A joint's step may be at most (its previous SENT velocity along the new
    # step's direction, >= 0, + a * dt) * dt: the output accelerates from rest
    # after a deadman press, an E-stop reset or the first command instead of
    # stepping 0 -> max_output_velocity in one cycle (hw-safety re-review #3,
    # item 2). Every joint (arm groups coordinated, wrists / head / torso per
    # joint; re-review #4 F8), the D8 ramp included (F12: a reversal into the
    # ramp starts from rest). Braking is not limited. Same value as
    # filter.max_acceleration_rad_s2 (required for non-sim publishers).
    max_output_acceleration_rad_s2: float | None = None
    # Final per-joint position bound of what is sent, joint -> (lo, hi) rad
    # (hw-safety re-review #8 F6; build_safety_config: filter.mechanical_limits,
    # the configured mechanical range: a SOFTWARE clamp, only as right as the config,
    # not verified against the physical stops and no substitute for the servo's
    # own position limits). Each target — tracked command and D8 ramp alike —
    # is clamped into it BEFORE the slew stage, so the slewed output lies
    # between the reference and an in-range target: it never jumps, and it is
    # in range whenever the reference is (a pose-feedback reference outside the
    # range slews back in). A joint with no entry is not sent (error logged
    # once). safe_pose must lie inside it (SafetyLayer refuses to start
    # otherwise). Empty = no position bound.
    position_limits: dict[str, tuple[float, float]] = field(default_factory=dict)
    # Self-collision backstop, last stage (after the slew; tracked command and
    # D8 ramp alike; core/self_collision.gate_check): per capsule pair, the step
    # from the last sent pose to the pose about to be sent (endpoint, plus
    # joint-space sub-poses when it moves a capsule more than half the
    # smallest combined radius). A pair that ends up below -tolerance_m and is
    # newly below, deeper, or (deep inside, where the clearance saturates)
    # longer in overlap / across the other's axis holds every group (right arm,
    # left arm, head joints) with a changed joint that moves either of its
    # capsules, at its last sent values (a joint never sent is not sent);
    # repeated until no pair is worse. Last sent pose of a model joint never
    # sent: the latest pose feedback read (start(), the slew stage's
    # backed-off reads; no read of its own), else the value about to be
    # sent, else the model's rest value (qpos0). Start reference: the first
    # feedback read before anything was sent — with no feedback (mock / sim,
    # self_collision.check_first_pose) the first pose that would be sent —
    # must not penetrate (any pair below -tolerance_m): otherwise SafetyLayer
    # refuses to arm (E-stop with the reason, every reset refused), as a
    # penetrating safe_pose refuses to start. E-stop, deadman and HOLD keep re-sending the last sent pose (never
    # gated). Required for non-sim publishers (build_safety_config). None = off.
    self_collision: SelfCollisionGateConfig | None = None
    # A D8 ramp the backstop keeps holding (some group held on every ramp send)
    # for this long latches the E-stop; a tracked command it keeps holding
    # (some group held on every tracked send) latches the operator HOLD (s;
    # build_safety_config: the source-loss E-stop time safety.source_estop_s).
    # Covers ramps no source-loss timer ends (low-confidence frames that still
    # arrive). Finite > 0.
    ramp_blocked_estop_s: float = 3.0


@dataclass
class _LossState:
    started_at: float | None = None
    ramping: bool = False
    ramp_start: float = 0.0
    ramp_from: dict[str, float] = field(default_factory=dict)
    # Clock time since which every ramp send had a group held by the
    # self-collision backstop (None: not blocked).
    blocked_since: float | None = None


@dataclass
class _ClampLog:
    """Position-clamp log state of one limited joint (_clamp_to_limits)."""
    engaged: bool = False  # target clamped since the last in-range target (an episode)
    logged_at: float | None = None  # clock time of the last "clamp engaged" error
    unlogged: int = 0  # episodes since logged_at not logged (rate limit)


NONFINITE_LOG_INTERVAL_S = 1.0
# Self-collision hold episodes: at most one "holding" warning per group per
# this interval (later episodes are counted and reported with the next one).
COLLISION_LOG_INTERVAL_S = 1.0
# While some joint still lacks a slew reference, pose feedback is re-read at most
# this often (a dead servo makes every read hit SDK timeouts under the lock).
FEEDBACK_RETRY_S = 0.5
FEEDBACK_LOG_INTERVAL_S = 5.0
# Position clamp episodes: at most one "clamp engaged" error per joint per this
# interval (later episodes are counted and reported with the next one).
CLAMP_LOG_INTERVAL_S = 1.0


def _all_finite(positions: dict[str, float]) -> bool:
    return all(math.isfinite(v) for v in positions.values())


class SafetyLayer:
    """Wraps a Publisher; can override or hold commands at any time.

    Per update(): E-stop hotkey -> non-finite hold -> E-stop / deadman hold ->
    tracking-loss ramp -> output slew limiter -> self-collision backstop ->
    publisher.set_target. What is
    sent is always the accumulated per-joint pose: joints missing from the
    current command are re-sent at their last value.

    Threading: ``_lock`` guards all mutable state and is held across
    ``publisher.set_target`` so that no new command can be forwarded once
    ``trigger_estop`` has returned (the latch is taken under the same lock).
    Lock order is always safety -> publisher/hotkey, and neither calls back into
    this object, so there is no cycle. ``publisher.on_estop()`` is invoked
    OUTSIDE the lock: a driver hook may block on bus I/O or read ``estopped``,
    which must not deadlock or stall the watchdog.
    """

    def __init__(
        self,
        publisher: Publisher,
        config: SafetyConfig,
        hotkey: HotkeyBackend | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        # Private copy: a caller mutating its dict later must not change what
        # this layer validates, clamps to, or logs per joint.
        position_limits = dict(config.position_limits)
        for joint, (lo, hi) in position_limits.items():
            if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
                raise ValueError(
                    f"safety position limit of {joint} must be finite with lo < hi, "
                    f"got [{lo!r}, {hi!r}]"
                )
        for joint, v in config.safe_pose.items():
            lim = position_limits.get(joint)
            if lim is not None and not lim[0] <= v <= lim[1]:  # NaN fails too
                raise ValueError(
                    f"safety.safe_pose.{joint} = {v!r} is outside its joint limits "
                    f"[{lim[0]!r}, {lim[1]!r}]; refusing to ramp to it"
                )
        if not (math.isfinite(config.ramp_blocked_estop_s) and config.ramp_blocked_estop_s > 0.0):
            raise ValueError(f"safety ramp_blocked_estop_s must be finite and > 0, "
                             f"got {config.ramp_blocked_estop_s!r}")
        self._collision: CollisionModel | None = None
        sc = config.self_collision
        if sc is not None:
            self._collision = CollisionModel.load(resolve_model_path(sc.model_path), sc.inflation_m)
            if self._collision.robot != sc.robot:
                raise ValueError(
                    f"self-collision model {sc.model_path} is for robot {self._collision.robot!r}, "
                    f"not the publisher's {sc.robot!r}; refusing to start"
                )
            if sc.verify_source:
                check_model_source(self._collision)
            bad = {g: c for g, c in self._collision.group_clearance(config.safe_pose).items()
                   if not c >= -sc.tolerance_m}
            if bad:
                raise ValueError(
                    f"safety.safe_pose penetrates the {sc.robot} self-collision model "
                    f"({', '.join(f'{g} {c * 1000:.1f} mm' for g, c in sorted(bad.items()))} < "
                    f"-{sc.tolerance_m * 1000:.1f} mm); refusing to ramp into it"
                )
        self._pub = publisher
        self._cfg = config
        self._position_limits = position_limits
        self._hotkey = hotkey
        self._clock = clock
        # One time base for hotkey press edges and the E-stop latch time (C++
        # AppRunner gives the hotkey and SafetyLayer the same clock).
        set_clock = getattr(hotkey, "set_clock", None)
        if callable(set_clock):
            set_clock(clock)
        self._lock = threading.Lock()
        self._estopped = False
        self._estop_time: float | None = None  # clock time of the current latch
        self._last_update = clock()
        # The stall check is armed by the first liveness refresh (update() /
        # note_alive()) after start(): before that nothing has been commanded,
        # so a slow tracker start-up must not latch an E-stop.
        self._armed = False
        self._loss = _LossState()
        # Accumulated per-joint last-sent pose: a joint is never removed once
        # sent, so a joint that drops out of the input (e.g. one arm's IK failed)
        # is held there and slews from there when it comes back.
        self._sent_pose: dict[str, float] = {}
        self._last_sent: JointCommand | None = None  # snapshot of _sent_pose
        self._last_send_time: float | None = None
        self._noref_logged: set[str] = set()
        # Joint without a position limit (logged once).
        self._clamp_logged: set[str] = set()
        # Position clamp engaged: logged once per episode (until the joint's
        # target is back in range), at most once per CLAMP_LOG_INTERVAL_S.
        # One entry per limited joint, made here (none on the control path).
        self._clamp_log = {joint: _ClampLog() for joint in position_limits}
        self._feedback_retry_at: float | None = None
        self._feedback_logged_at: float | None = None
        self._nonfinite_logged_at: float | None = None
        self._wd_stop = threading.Event()
        self._wd_thread: threading.Thread | None = None
        # Per-joint velocity of the last sent step (rad/s); cleared by a hold.
        self._sent_vel: dict[str, float] = {}
        # Operator HOLD latch (latch_hold): no teleop tracking until a deadman
        # release -> press edge (D8 ramp still runs); reason while latched.
        self._hold_latched: str | None = None
        self._hold_release_seen = False
        self._hold_unenforced_logged = False
        # Self-collision hold episodes: group -> consecutive gated sends held.
        self._collision_hold: dict[str, int] = {}
        self._collision_log_at: dict[str, float] = {}  # group -> last "holding" warning
        self._collision_unlogged: dict[str, int] = {}  # group -> episodes not logged since
        self._collision_logged: set[str] = set()  # current episodes whose start was logged
        # Latest non-empty pose feedback read (_robot_pose): the backstop's last
        # sent pose of joints never sent. None until a read returned any.
        self._fb_snapshot: dict[str, float] | None = None
        # Start reference check (hw-safety round 2, C1a): done on the first
        # feedback read before anything was sent; a penetrating start pose
        # refuses to arm (E-stop, reset refused) with this reason.
        self._start_ref_checked = False
        self._arm_refused: str | None = None
        # Tracked-path self-collision hold: clock time since which every
        # tracked send had a group held (C1b; HOLD latch after
        # ramp_blocked_estop_s).
        self._track_blocked_since: float | None = None
        self._estop_reason: str | None = None
        # E-stop reason raised under the lock, latched after it is released.
        self._pending_estop: str | None = None

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        if self._hotkey is not None:
            self._hotkey.start()
        elif self._cfg.allow_without_deadman:
            log.warning(
                "no deadman hotkey backend; allow_without_deadman=True -> "
                "commands flow WITHOUT a deadman (sim/CI only)"
            )
        else:
            log.warning(
                "no deadman hotkey backend and allow_without_deadman=False; "
                "commands will not flow"
            )
        self._pub.start()
        with self._lock:
            self._last_update = self._clock()
            self._armed = False
            if self._cfg.require_reference and not self._robot_pose():
                log.error(
                    "require_reference=True but the publisher reports no pose feedback: "
                    "joints never sent before will NOT be sent (nothing will move)"
                )
            elif not self._cfg.require_reference and self._collision is not None:
                self._robot_pose()  # the backstop's start reference (C1a)
        self._flush_pending_estop()
        if self._wd_thread is not None:
            # A previous stop() could not join it; never run two watchdogs.
            raise RuntimeError("safety watchdog thread from a previous run is still alive")
        if self._cfg.watchdog_thread:
            self._wd_stop.clear()
            self._wd_thread = threading.Thread(
                target=self._watchdog_loop, name="safety-watchdog", daemon=True
            )
            self._wd_thread.start()

    def stop(self) -> None:
        try:
            self._stop_watchdog()
            self._pub.stop()
        finally:
            if self._hotkey is not None:
                self._hotkey.stop()

    def _stop_watchdog(self) -> None:
        self._wd_stop.set()
        if self._wd_thread is not None:
            self._wd_thread.join(timeout=1.0)
            if self._wd_thread.is_alive():
                # Keep the reference so start() refuses to spawn a second one.
                log.error("safety watchdog thread did not stop within 1 s")
            else:
                self._wd_thread = None

    def _watchdog_loop(self) -> None:
        period = max(self._cfg.cycle_dt_s, 1e-3)
        while not self._wd_stop.wait(period):
            try:
                self.watchdog_tick()
            except Exception:  # noqa: BLE001 - a broken watchdog must fail closed
                log.exception("watchdog tick failed")
                self.trigger_estop("watchdog error")

    # ------------------------------------------------------------------ E-stop
    @property
    def cycle_dt_s(self) -> float:
        """The control cycle this layer was configured with (read-only)."""
        return self._cfg.cycle_dt_s

    @property
    def estopped(self) -> bool:
        return self._estopped

    def debug_state(self) -> dict[str, Any]:
        """Read-only snapshot for replay/E2E records (APP_LOOP_AND_IPC.md §3.4):
        ``{estopped, ramping, loss_started_at, armed}``."""
        with self._lock:
            return {
                "estopped": self._estopped,
                "ramping": self._loss.ramping,
                "loss_started_at": self._loss.started_at,
                "armed": self._armed,
            }

    def sent_pose(self) -> dict[str, float]:
        """Read-only copy of the accumulated pose last sent to the publisher
        (every joint ever sent, latest value) — where the robot was commanded
        to be. {} before the first send."""
        with self._lock:
            return dict(self._sent_pose)

    def deadman_held(self) -> bool:
        """Whether the deadman counts as held right now (read-only)."""
        return self._deadman_held()

    def hold_latched(self) -> str | None:
        """Reason of the operator HOLD latch, None when not latched."""
        with self._lock:
            return self._hold_latched

    def hold_pending(self, deadman: bool | None = None) -> bool:
        """True while the operator HOLD would still block tracking on the next
        update(): latched, and either no deadman release seen by update() yet or
        the deadman not held. False on the press that clears it, so the
        pipeline resyncs on THAT frame, before update() clears the latch
        (hw-safety re-review #5 item 2). ``deadman``: the caller's deadman
        sample of this frame (the same one it passes to update(); re-review #6
        item 2), None = read it now. Read-only."""
        with self._lock:
            if self._hold_latched is None:
                return False
            held = self._deadman_held() if deadman is None else deadman
            return not (self._hold_release_seen and held)

    @property
    def self_collision_robot(self) -> str | None:
        """Robot whose collision model the backstop uses (None: no backstop)."""
        sc = self._cfg.self_collision
        return None if sc is None else sc.robot

    def collision_held(self) -> tuple[str, ...]:
        """Groups (right / left / head) the self-collision backstop is holding
        (in a hold episode as of the last gated send). Read-only."""
        with self._lock:
            return tuple(sorted(self._collision_hold))

    def status(self) -> dict[str, Any]:
        """Operator-facing state (status log / UI): ``estopped``,
        ``estop_reason`` (of the current latch), ``hold_latched`` (HOLD reason
        or None), ``collision_held`` (groups the self-collision backstop holds)
        and ``arm_refused`` (start-reference refusal reason or None). Read-only;
        debug_state() stays the replay-record view."""
        with self._lock:
            return {
                "estopped": self._estopped,
                "estop_reason": self._estop_reason if self._estopped else None,
                "hold_latched": self._hold_latched,
                "collision_held": tuple(sorted(self._collision_hold)),
                "arm_refused": self._arm_refused,
            }

    def initial_reference_pose(self) -> dict[str, float]:
        """Finite pose feedback when ``require_reference`` (hardware), else {}:
        the pose the filter should start from before anything was sent."""
        with self._lock:
            pose = self._robot_pose() if self._cfg.require_reference else {}
        self._flush_pending_estop()  # a penetrating start reference (C1a)
        return pose

    def latch_hold(self, reason: str) -> None:
        """Latch an operator HOLD (operator re-acquired, or source / lock lost
        for safety.hold_after_loss_s): no teleop tracking until a deadman
        release -> press edge clears it — not the filter, not time. The D8
        grace -> ramp to safe_pose (from the sent pose) still runs while
        tracking is lost; otherwise the sent pose is held. Enforced only with a deadman hotkey backend: without one
        (allow_without_deadman, sim / CI) there is no edge to clear it, so it
        is logged once and ignored."""
        with self._lock:
            self._latch_hold_locked(reason)

    def _latch_hold_locked(self, reason: str) -> None:
        """latch_hold() with the lock held."""
        if self._hotkey is None:
            if not self._hold_unenforced_logged:
                log.warning("operator HOLD (%s) not enforced: no deadman hotkey backend "
                            "(sim/CI)", reason)
                self._hold_unenforced_logged = True
            return
        if self._hold_latched is None:
            log.warning("operator HOLD latched (%s): release and press the deadman to resume",
                        reason)
        self._hold_latched = reason
        self._hold_release_seen = False

    def trigger_estop(self, reason: str = "manual") -> None:
        """Latch E-stop: output holds the last sent pose from now on.

        On the latch transition the publisher's optional ``on_estop()`` hook is
        called once (outside the lock). Deliberately, no driver disables torque
        there: on position servos, holding torque at the last commanded pose is
        safer than going limp (a raised arm would drop under gravity).
        """
        with self._lock:
            was_estopped = self._estopped
            self._estopped = True
            if not was_estopped:
                self._estop_time = self._clock()
                self._estop_reason = reason
        if was_estopped:
            return
        log.warning("E-STOP triggered (%s)", reason)
        hook = getattr(self._pub, "on_estop", None)
        if callable(hook):
            try:
                hook()
            except Exception:  # noqa: BLE001 - latch already holds; report only
                log.exception("publisher on_estop hook failed")

    def reset_estop(self) -> bool:
        """Clear the E-stop latch.

        Refused (returns False) while the deadman is held: the operator must
        release it and press it again. Also refused while the E-stop key is
        held or its tap is still unread (it would re-latch at the next check;
        re-review #7 F4). Output then resumes through the slew
        limiter starting from the held pose (no jump).
        """
        return self._reset_estop(None)

    def reset_estop_pressed_at(self, press_t: float) -> bool:
        """As reset_estop(), but also refused when the reset key was pressed
        (``press_t``, this layer's clock) before the current latch: an older
        press (e.g. R pressed, then an ESC tap or a watchdog latch while the
        main loop waited) cannot be the operator's answer to this E-stop
        (re-review #6 item 1; C++ reset_estop_pressed_at). Check and clear
        under one lock."""
        return self._reset_estop(press_t)

    def _reset_estop(self, press_t: float | None) -> bool:
        with self._lock:
            if not self._estopped:
                return True
            if self._arm_refused is not None:
                refused = f"E-stop reset refused: {self._arm_refused}"
            elif press_t is not None and self._estop_time is not None and press_t < self._estop_time:
                refused = ("E-stop reset refused: the reset was pressed before this E-stop "
                           "latched (press it again)")
            elif self._estop_key_active():
                # Held (or tapped, edge unread): the next check would re-latch at
                # once; refuse instead of reporting a reset (re-review #7 F4).
                refused = "E-stop reset refused: release the E-stop key first"
            elif self._deadman_held():
                refused = "E-stop reset refused: release the deadman first"
            else:
                refused = ""
                self._estopped = False
                self._estop_time = None
                self._estop_reason = None
                self._loss = _LossState()
                self._last_update = self._clock()
        if refused:
            log.warning(refused)
            return False
        log.warning("E-stop reset")
        return True

    # ------------------------------------------------------------------ helpers
    def _deadman_held(self) -> bool:
        if self._hotkey is None:
            return self._cfg.allow_without_deadman
        return self._hotkey.is_pressed(self._cfg.deadman_key)

    def _check_estop_key(self) -> None:
        """Latch E-stop if the estop key is held or was pressed since the last
        check (edge latch, when the backend has ``consume_press``). Called by
        update(), note_alive() and watchdog_tick(): a tap during update()-free
        stretches (calibration, retarget errors, before the first command) is
        not lost (hw-safety re-review #5 item 1). Lock NOT held."""
        if self._estop_key_active():
            self.trigger_estop("estop hotkey")

    def _estop_key_active(self) -> bool:
        """The estop key is held or was pressed since the last check (the edge
        is consumed). Lock-free on this layer (hotkey lock only)."""
        hk = self._hotkey
        if hk is None:
            return False
        consume = getattr(hk, "consume_press", None)
        # Always consume (also while held): a stale edge must not re-latch after a reset.
        tapped = bool(consume(self._cfg.estop_key)) if callable(consume) else False
        return tapped or bool(hk.is_pressed(self._cfg.estop_key))

    def _maybe_ramp(
        self, command: JointCommand, mean_confidence: float, now: float
    ) -> JointCommand:
        if mean_confidence < self._cfg.confidence_threshold:
            if self._loss.started_at is None:
                self._loss.started_at = now
            elif now - self._loss.started_at > self._cfg.loss_grace_period_s and not self._loss.ramping:
                self._loss.ramping = True
                self._loss.ramp_start = now
                # From the pose actually SENT (re-review #4 F12), not the last
                # filtered command the robot may not have reached.
                self._loss.ramp_from = {**command.positions, **self._sent_pose}
                log.warning("tracking loss > %.2fs; ramping to safe pose", self._cfg.loss_grace_period_s)
        else:
            self._loss = _LossState()

        if not self._loss.ramping:
            return command

        elapsed = now - self._loss.ramp_start
        u = min(1.0, elapsed / max(self._cfg.ramp_to_safe_s, 1e-3))
        # cosine ease-in/out for a smoother transition.
        e = 0.5 - 0.5 * math.cos(math.pi * u)
        positions = {
            joint: self._loss.ramp_from.get(joint, command.positions.get(joint, 0.0)) * (1 - e)
            + self._cfg.safe_pose.get(joint, command.positions.get(joint, 0.0)) * e
            for joint in command.positions
        }
        return JointCommand(
            timestamp=command.timestamp,
            positions=positions,
            source_frame_ts=command.source_frame_ts,
        )

    def _robot_pose(self) -> dict[str, float]:
        """Finite pose-feedback values ({} if unavailable). Lock held."""
        getter = getattr(self._pub, "current_joint_state", None)
        if not callable(getter):
            return {}
        try:
            pose = getter()
        except Exception:  # noqa: BLE001
            log.exception("publisher current_joint_state failed")
            return {}
        # A non-finite feedback value counts as "no reference" for that joint.
        out = {j: float(v) for j, v in (pose or {}).items() if math.isfinite(v)}
        if out:
            self._fb_snapshot = out
            self._check_start_reference(out)
        return out

    def _check_start_reference(self, pose: dict[str, float]) -> None:
        """hw-safety round 2, C1a: the first pose feedback read before anything
        was sent is where the robot starts (round 3: without feedback, the
        first pose that would be sent; _collision_gate). If any capsule pair of it (model
        joints missing from the feedback at qpos0) is below -tolerance_m, the
        backstop would hold most moves out of it forever (deep inside, the
        clearance saturates and even steps toward safe_pose read as worse): refuse
        to arm — latch the E-stop with the reason and refuse every reset
        (restart after fixing the servo offsets / calibration), as a
        penetrating safe_pose refuses to start. Lock held."""
        model, sc = self._collision, self._cfg.self_collision
        if self._start_ref_checked or self._sent_pose or model is None or sc is None:
            return
        self._start_ref_checked = True
        lab = model.labelled_clearance({j: v for j, v in pose.items() if j in model.joint_body})
        bad = sorted((c, k) for k, c in lab.items() if not c >= -sc.tolerance_m)
        if not bad:
            return
        reason = (
            "self-collision start reference: the robot's reported pose penetrates the "
            f"{sc.robot} collision model ({', '.join(f'{k} {c * 1000:.1f} mm' for c, k in bad[:3])} "
            f"< -{sc.tolerance_m * 1000:.1f} mm); refusing to arm: check servo zero offsets / "
            "calibration and restart"
        )
        log.error("%s", reason)
        self._arm_refused = reason
        self._pending_estop = reason

    def _flush_pending_estop(self) -> None:
        """Latch an E-stop raised under the lock (lock NOT held)."""
        with self._lock:
            reason, self._pending_estop = self._pending_estop, None
        if reason is not None:
            self.trigger_estop(reason)

    def _feedback_with_backoff(self, cmd: JointCommand, now: float) -> dict[str, float]:
        """Pose feedback, re-read at most every FEEDBACK_RETRY_S while it does not
        cover every joint still lacking a reference. Lock held."""
        if self._feedback_retry_at is not None and now < self._feedback_retry_at:
            return {}
        pose = self._robot_pose()
        missing = sorted(j for j in cmd.positions if j not in self._sent_pose and j not in pose)
        if missing:
            self._feedback_retry_at = now + FEEDBACK_RETRY_S
            last = self._feedback_logged_at
            if last is None or now - last >= FEEDBACK_LOG_INTERVAL_S:
                log.warning(
                    "pose feedback unavailable for %s; retrying every %.1fs",
                    ",".join(missing), FEEDBACK_RETRY_S,
                )
                self._feedback_logged_at = now
        else:
            self._feedback_retry_at = None
        return pose

    def _slew_dt(self, now: float) -> float:
        """The dt the slew stage uses for a joint with a sent reference."""
        cap = self._cfg.cycle_dt_s * self._cfg.watchdog_factor
        if self._last_send_time is not None:
            return min(max(now - self._last_send_time, 0.0), cap)
        return self._cfg.cycle_dt_s

    def _slew(self, cmd: JointCommand, now: float) -> dict[str, float]:
        """Slew-limit ``cmd`` against each joint's reference. Lock held.

        Returns the positions to merge into the sent pose; joints without a
        reference are omitted under ``require_reference``. Targets are first
        clamped to ``position_limits`` (see SafetyConfig).
        """
        cmd = self._clamp_to_limits(cmd, now)
        vmax = self._cfg.max_output_velocity_rad_s
        if vmax is None or vmax <= 0.0:
            return dict(cmd.positions)
        cap = self._cfg.cycle_dt_s * self._cfg.watchdog_factor
        if self._last_send_time is not None:
            dt_sent = min(max(now - self._last_send_time, 0.0), cap)
        else:
            dt_sent = self._cfg.cycle_dt_s
        feedback: dict[str, float] | None = None
        out: dict[str, float] = {}
        stepped: dict[str, tuple[float, float, float]] = {}  # joint -> (ref, value, step)
        acc = self._cfg.max_output_acceleration_rad_s2
        accel_on = acc is not None and acc > 0.0
        for joint, value in cmd.positions.items():
            ref = self._sent_pose.get(joint)
            dt = dt_sent
            if ref is None:
                if feedback is None:
                    feedback = self._feedback_with_backoff(cmd, now)
                ref = feedback.get(joint)
                dt = self._cfg.cycle_dt_s
            if ref is None:
                if self._cfg.require_reference:
                    if joint not in self._noref_logged:
                        log.error(
                            "no slew reference for %s (never sent, no pose feedback); "
                            "not sending it (require_reference)",
                            joint,
                        )
                        self._noref_logged.add(joint)
                    continue
                if joint not in self._noref_logged:
                    log.warning(
                        "no slew reference for %s (never sent, no pose feedback); "
                        "passing it without slew limiting",
                        joint,
                    )
                    self._noref_logged.add(joint)
                out[joint] = value
                continue
            step = vmax * dt
            if accel_on and value != ref:
                v_along = max(0.0, math.copysign(1.0, value - ref) * self._sent_vel.get(joint, 0.0))
                step = min(step, (v_along + acc * dt) * dt)
            out[joint] = min(max(value, ref - step), ref + step)
            stepped[joint] = (ref, value, step)
        # Arm joints are slewed as a unit (ARM_GROUPS): all joints of an arm move
        # the same fraction of their step, the largest one that keeps every joint
        # within its own cap — independent per-joint slewing distorted the arm's
        # configuration during large moves. Never exceeds the per-joint cap.
        for group in ARM_GROUPS:
            members = [j for j in group if j in stepped]
            if len(members) < 2:
                continue
            frac = 1.0
            for j in members:
                ref, value, step = stepped[j]
                d = abs(value - ref)
                if d > step:
                    frac = min(frac, step / d)
            if frac < 1.0:
                for j in members:
                    ref, value, _step = stepped[j]
                    out[j] = ref + frac * (value - ref)
        return out

    def _clamp_to_limits(self, cmd: JointCommand, now: float) -> JointCommand:
        """``cmd`` with every target clamped to its position limit and joints
        without one removed (no-op without position_limits). Lock held."""
        limits = self._position_limits
        if not limits:
            return cmd
        positions: dict[str, float] = {}
        for joint, value in cmd.positions.items():
            lim = limits.get(joint)
            if lim is None:
                if joint not in self._clamp_logged:
                    log.error("no position limit for %s; not sending it", joint)
                    self._clamp_logged.add(joint)
                continue
            v = min(max(value, lim[0]), lim[1])
            st = self._clamp_log[joint]
            if v != value and math.isfinite(value):
                if not st.engaged:
                    # Episode start: one error per joint per CLAMP_LOG_INTERVAL_S.
                    st.engaged = True
                    if st.logged_at is not None and now - st.logged_at < CLAMP_LOG_INTERVAL_S:
                        st.unlogged += 1
                    else:
                        log.error(
                            "position clamp engaged on %s: %.4f -> [%.4f, %.4f]%s",
                            joint, value, lim[0], lim[1],
                            f"; {st.unlogged} more clamp episode(s) since the last report"
                            if st.unlogged else "",
                        )
                        st.logged_at = now
                        st.unlogged = 0
            elif v == value:
                # Back in range: that clamp episode is over.
                st.engaged = False
            positions[joint] = v
        return JointCommand(
            timestamp=cmd.timestamp, positions=positions, source_frame_ts=cmd.source_frame_ts
        )

    def _gate_feedback(self) -> dict[str, float]:
        """Pose feedback of the collision model's joints for the backstop's last
        sent pose of joints never sent: the latest non-empty read (start(),
        or the slew stage's _feedback_with_backoff); no read of its own. Lock held."""
        model = self._collision
        if model is None or self._fb_snapshot is None:
            return {}
        return {j: v for j, v in self._fb_snapshot.items() if j in model.joint_body}

    def _collision_gate(self, out: dict[str, float], now: float) -> dict[str, float]:
        """Self-collision backstop (SafetyConfig.self_collision) on the slewed,
        finite ``out``. Returns ``out`` with the held groups' joints at their
        last sent values (never-sent ones removed). Lock held."""
        model = self._collision
        sc = self._cfg.self_collision
        if model is None or sc is None:
            return out
        sent = self._sent_pose
        fb = {j: v for j, v in self._gate_feedback().items() if j not in sent}
        prev = {**fb, **{j: v for j, v in out.items() if j not in sent and j not in fb}, **sent}
        if sc.check_first_pose and self._fb_snapshot is None and out:
            # No pose feedback: the first pose that would be sent is the start
            # reference (round 3 MINOR-1; no-op once checked or anything sent).
            # Not gated against qpos0: the unslewed rest -> target path could
            # cross the body, and a hold would drop the never-sent joints.
            self._check_start_reference(prev)
            if self._arm_refused is not None:
                return {}
        res = gate_check(model, prev, {**prev, **out}, sc.tolerance_m)
        cand = dict(out)
        for g in res.held:
            for j in model.group_joints[g]:
                if j in cand:
                    if j in sent:
                        cand[j] = sent[j]
                    else:
                        del cand[j]
            if g in self._collision_hold:
                continue
            # Episode start: one warning per group per COLLISION_LOG_INTERVAL_S.
            last = self._collision_log_at.get(g)
            if last is not None and now - last < COLLISION_LOG_INTERVAL_S:
                self._collision_unlogged[g] = self._collision_unlogged.get(g, 0) + 1
                continue
            label, c_prev, c_cand = res.worst[g]
            unlogged = self._collision_unlogged.pop(g, 0)
            log.warning(
                "self-collision backstop: holding %s joints (pair %s %.1f mm, last sent %.1f mm; "
                "tolerance -%.1f mm)%s",
                g, label, c_cand * 1000.0, c_prev * 1000.0, sc.tolerance_m * 1000.0,
                f"; {unlogged} more hold episode(s) since the last report" if unlogged else "",
            )
            self._collision_log_at[g] = now
            self._collision_logged.add(g)
        for g in list(self._collision_hold):
            if g not in res.held:
                n = self._collision_hold.pop(g)
                if g in self._collision_logged:
                    self._collision_logged.discard(g)
                    log.warning("self-collision backstop: %s released after %d held command(s)", g, n)
        for g in res.held:
            self._collision_hold[g] = self._collision_hold.get(g, 0) + 1
        return cand

    def _note_track_gate(self, now: float) -> None:
        """After a tracked (non-ramp) send, hw-safety round 2 C1b: a group the
        backstop has held on every tracked send for ramp_blocked_estop_s
        escalates to the operator HOLD latch (release + press the deadman to
        resume; TeleopStep then resyncs from the sent pose). HOLD, not E-stop:
        the robot is already static at the last sent pose, which is safe; what
        is lost is tracking, and the operator must notice and re-engage
        deliberately — the HOLD latch's meaning for re-acquisition and source
        loss. Without a hotkey backend (sim / CI) the latch is not enforced
        (latch_hold); the warning is logged regardless. Lock held."""
        if self._loss.ramping or not self._collision_hold:
            self._track_blocked_since = None
            return
        if self._track_blocked_since is None:
            self._track_blocked_since = now
            return
        held_for = now - self._track_blocked_since
        if held_for >= self._cfg.ramp_blocked_estop_s:
            reason = (f"self-collision backstop held {', '.join(sorted(self._collision_hold))} "
                      f"for {held_for:.2f} s")
            log.warning("%s on the tracked path: operator HOLD", reason)
            self._latch_hold_locked(reason)
            self._track_blocked_since = None

    def _note_ramp_gate(self, now: float) -> None:
        """After a gated send: a D8 ramp whose sends the backstop has kept
        holding (some group held each time) for ramp_blocked_estop_s raises
        the E-stop (latched by update() after the lock). Lock held."""
        loss = self._loss
        if not loss.ramping or not self._collision_hold:
            loss.blocked_since = None
            return
        if loss.blocked_since is None:
            loss.blocked_since = now
        elif now - loss.blocked_since >= self._cfg.ramp_blocked_estop_s:
            self._pending_estop = (
                f"D8 ramp blocked by the self-collision backstop "
                f"({', '.join(sorted(self._collision_hold))}) for "
                f"{now - loss.blocked_since:.2f} s"
            )

    def _hold(self, now: float) -> None:
        """Re-send the accumulated last-sent pose (nothing if none). Lock held."""
        self._sent_vel.clear()  # holding: the output is at rest
        self._track_blocked_since = None  # not tracking: no tracked-path hold episode
        if self._last_sent is not None:
            self._pub.set_target(self._last_sent)
            self._last_send_time = now

    def _log_nonfinite(self, now: float) -> None:
        last = self._nonfinite_logged_at
        if last is None or now - last >= NONFINITE_LOG_INTERVAL_S:
            log.warning("non-finite joint command; holding last sent command")
            self._nonfinite_logged_at = now

    # ------------------------------------------------------------------ main path
    def update(
        self, command: JointCommand, mean_confidence: float = 1.0, deadman: bool | None = None
    ) -> bool:
        """Forward a (possibly safety-adjusted) command to the wrapped publisher.

        ``deadman``: the caller's deadman sample of this frame (TeleopStep's
        resync decision used it). The deadman then counts as held only if that
        sample AND this call's own read say so: a press landing between the two
        reads neither commands nor clears a HOLD on a frame the pipeline judged
        paused (it resyncs on the next one), and a release in between is still
        honoured now (re-review #6 item 2). None = this call's read only.

        Returns True when this call TRACKED ``command`` (the teleop path: held,
        not E-stopped, no HOLD, no group held by the self-collision backstop;
        also when no joint had a slew reference yet and nothing was ever sent —
        there is nothing to reseed from); False when it held, ramped under a
        HOLD or the backstop held a group. On False the pipeline resyncs on its next
        commanding frame, also when its own deadman sample said held
        (re-review #7 F3)."""
        self._check_estop_key()
        try:
            with self._lock:
                tracked = self._update_locked(command, mean_confidence, deadman)
                raised = self._pending_estop is not None
        finally:
            # Also when _update_locked raised (e.g. the publisher): latch what it
            # raised, outside the lock (on_estop hook).
            self._flush_pending_estop()
        return False if raised else tracked

    def _update_locked(
        self, command: JointCommand, mean_confidence: float, deadman: bool | None
    ) -> bool:
        """update() under the lock (see there)."""
        now = self._clock()
        if not _all_finite(command.positions):
            # Not a valid command: hold, and do NOT refresh liveness.
            self._log_nonfinite(now)
            self._hold(now)
            return False
        self._last_update = now
        self._armed = True
        held = self._deadman_held() and (deadman is None or deadman)
        if self._hold_latched is not None:
            if not held:
                self._hold_release_seen = True
            elif self._hold_release_seen:
                log.warning("operator HOLD (%s) cleared by deadman press", self._hold_latched)
                self._hold_latched = None
        if self._estopped or not held:
            # Hold the last command actually sent; never synthesise a pose.
            self._hold(now)
            return False
        if self._hold_latched is not None:
            # Operator HOLD: no teleop tracking — but the D8 grace -> ramp ->
            # E-stop sequence still runs (re-review #4 F6, user-approved D8):
            # while tracking is lost the robot ramps to safe_pose from the
            # sent pose; otherwise it holds the sent pose.
            conf = mean_confidence if math.isfinite(mean_confidence) else 0.0
            ramped = self._maybe_ramp(
                JointCommand(timestamp=command.timestamp, positions=dict(self._sent_pose),
                             source_frame_ts=command.source_frame_ts),
                conf, now,
            )
            if not self._loss.ramping:
                self._hold(now)
                return False
            command = ramped
            out = self._slew(command, now)
            if not _all_finite(out):
                self._log_nonfinite(now)
                self._hold(now)
                return False
            out = self._collision_gate(out, now)
            self._note_ramp_gate(now)
            if not out and not self._sent_pose:
                return False  # nothing ever sent: no pose to ramp from (re-review #5 item 3)
            self._send_locked(out, command, now)
            return False

        conf = mean_confidence if math.isfinite(mean_confidence) else 0.0
        out = self._slew(self._maybe_ramp(command, conf, now), now)
        if not _all_finite(out):  # e.g. a non-finite safe_pose
            self._log_nonfinite(now)
            self._hold(now)
            return False
        gated = self._collision_gate(out, now)
        self._note_ramp_gate(now)
        if not gated and not self._sent_pose:
            # no joint has a reference and nothing was ever sent: the
            # tracking path, with nothing a resync could reseed from
            return True
        self._send_locked(gated, command, now)
        self._note_track_gate(now)
        # An arm held by the self-collision backstop did not track: the
        # pipeline resyncs from the sent pose, so its next target leads
        # out of the contact from where the arm is (a filter state that
        # kept tracking past the obstacle would keep the slew path into it).
        return not self._collision_hold

    def _send_locked(self, out: dict[str, float], command: JointCommand, now: float) -> None:
        """Merge ``out`` into the sent pose and send it. Lock held. Refused to
        arm (C1a; possibly detected by this cycle's first feedback read): hold
        instead."""
        if self._arm_refused is not None:
            self._hold(now)
            return
        dt_v = self._slew_dt(now)
        for j, v in out.items():
            ref = self._sent_pose.get(j)
            self._sent_vel[j] = 0.0 if ref is None or dt_v <= 0.0 else (v - ref) / dt_v
        self._sent_pose.update(out)
        cmd = JointCommand(
            timestamp=command.timestamp,
            positions=dict(self._sent_pose),
            source_frame_ts=command.source_frame_ts,
        )
        self._pub.set_target(cmd)
        self._last_sent = cmd
        self._last_send_time = now

    def watchdog_tick(self) -> None:
        """E-stop on a main-loop stall or a publisher fault.

        Runs on the watchdog thread when ``watchdog_thread`` is enabled; also
        callable directly (tests with an injected clock). Also samples the
        E-stop key (re-review #5 item 1). Liveness is refreshed
        only by update() with a finite command and by note_alive(); the stall
        check is armed by the first such refresh.
        """
        if bool(getattr(self._pub, "faulted", False)):
            self.trigger_estop("publisher fault")
            return
        self._check_estop_key()
        with self._lock:
            stalled = self._armed and self._clock() - self._last_update > (
                self._cfg.cycle_dt_s * self._cfg.watchdog_factor
            )
        if stalled:
            self.trigger_estop("watchdog")

    def note_alive(self) -> None:
        """Mark the loop as alive without forwarding a command.

        Use this during initialisation phases (e.g. operator-arm calibration) where
        we are processing frames but cannot yet emit valid joint targets — without
        this, the watchdog would fire because no ``update()`` has happened yet.
        Samples the E-stop key too (re-review #5 item 1).
        """
        self._check_estop_key()
        with self._lock:
            self._last_update = self._clock()
            self._armed = True
