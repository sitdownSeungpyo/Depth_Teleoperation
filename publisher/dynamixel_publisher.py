"""Dynamixel SDK 직접 제어 Publisher — UBP 실 로봇용.

[PC] ─USB─ [U2D2 or USB→RS485] ─RS485 daisy chain─ [DXL servos]

지원 모델 (모두 Protocol 2.0):
- MX-64 / MX-28: GOAL_POSITION addr 116, 4 byte, range [0, 4095] = [0°, 360°]
- XL430:         GOAL_POSITION addr 116, 4 byte, range [0, 4095] = [0°, 360°]

Radian → DXL unit 변환:
- 모든 모델 4096 unit / 2π rad. 중앙(angle 0 rad)이 unit 2048.
- 변환: unit = int(2048 + angle * 4096 / (2π))
"""

from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import dataclass
from typing import Any

from core.types import JointCommand
from publisher.base import InterpolatingPublisherBase

log = logging.getLogger(__name__)

# Protocol 2.0 control table — MX-64, MX-28 (2.0 firmware), XL430, 2XL430 모두 동일
# (ROBOTIS e-Manual X-series / MX(2.0) tables; not board-verified here).
ADDR_DRIVE_MODE = 10  # bit 0: reverse mode; bit 2: 0 = velocity-based profile, 1 = time-based
DRIVE_MODE_REVERSE_BIT = 0x01
DRIVE_MODE_TIME_BASED_BIT = 0x04
# Hardware Error Status bits — for the LOG MESSAGE only. The fault decision is
# "any non-zero status" (unknown / future bits fault too).
# Teleop start: present position (model rad) may sit this far outside the
# direction table's [min_rad, max_rad] (encoder noise at a hard stop); beyond
# it the first goal would be clamped to the range edge and the servo would
# jump there at profile speed, bypassing the software slew / acceleration.
START_RANGE_TOL_RAD = 0.02
HW_ERROR_BITS = {
    0x01: "input voltage",
    0x04: "overheating",
    0x08: "motor encoder",
    0x10: "electrical shock",
    0x20: "overload",
}
ADDR_OPERATING_MODE = 11  # 1 byte; 3 = Position Control Mode (single turn)
OPERATING_MODE_POSITION = 3
ADDR_TORQUE_ENABLE = 64
ADDR_HARDWARE_ERROR_STATUS = 70  # 1 byte; non-zero = overload / overheat / voltage / ...
ADDR_PROFILE_ACCELERATION = 108  # 4 byte, velocity-based: 214.577 rev/min^2 per unit
ADDR_PROFILE_VELOCITY = 112  # 4 byte, velocity-based: 0.229 rev/min per unit, 0 = unlimited
ADDR_GOAL_POSITION = 116
LEN_GOAL_POSITION = 4
ADDR_PRESENT_POSITION = 132
LEN_PRESENT_POSITION = 4
FEEDBACK_ERROR_LOG_INTERVAL_S = 5.0
# Models whose control table is the one above. Any other model string is
# refused: the profile / error-status addresses would be a guess.
SUPPORTED_MODELS = frozenset({"MX-64", "MX-28", "XL430", "2XL430"})
# Protocol 2.0 status-packet error byte: bit 7 = Alert (Hardware Error Status
# is non-zero), bits 0-6 = instruction error number.
STATUS_ALERT_BIT = 0x80
# Goal Position readback before torque enable must match what was written.
GOAL_READBACK_TOL_UNITS = 2
PROFILE_REGISTER_MAX = 32767
ON_EXIT_MODES = ("hold", "release")

DXL_RESOLUTION = 4096  # units per revolution
DXL_CENTER = 2048  # unit at angle 0

# Bench jog mode (hw-safety F-C): the only mode allowed with an unvalidated
# direction table. One joint moves, inside +-JOG_LIMIT_RAD of its model zero,
# at <= JOG_MAX_VELOCITY_RAD_S; every other servo holds its present position.
JOG_LIMIT_RAD = 0.2
JOG_MAX_VELOCITY_RAD_S = 0.3
# Scripted jog (app.main --dxl-jog-scripted): the jog joint follows a fixed sine
# instead of the tracked pose (direction checks without an operator in front of
# the camera). Peak velocity 2*pi*A/T = 0.236 rad/s <= JOG_MAX_VELOCITY_RAD_S;
# the jog window / rate limiter and the safety layer still apply on top.
JOG_SCRIPT_AMPLITUDE_RAD = 0.15
JOG_SCRIPT_PERIOD_S = 4.0
assert JOG_SCRIPT_AMPLITUDE_RAD <= JOG_LIMIT_RAD
assert 2.0 * math.pi * JOG_SCRIPT_AMPLITUDE_RAD / JOG_SCRIPT_PERIOD_S <= JOG_MAX_VELOCITY_RAD_S


def jog_script_target(t_s: float) -> float:
    """Scripted jog target (model rad) ``t_s`` seconds after the script started."""
    return JOG_SCRIPT_AMPLITUDE_RAD * math.sin(2.0 * math.pi * t_s / JOG_SCRIPT_PERIOD_S)


class DynamixelFault(RuntimeError):
    """A bus / servo operation failed (torque enable, goal write / readback,
    Hardware Error Status, repeated read failures)."""


def angle_rad_to_dxl_unit(angle_rad: float) -> int:
    """Convert radian to DXL unit, clamped to [0, 4095]."""
    unit = int(round(DXL_CENTER + angle_rad * DXL_RESOLUTION / (2.0 * math.pi)))
    return max(0, min(unit, DXL_RESOLUTION - 1))


def dxl_unit_to_angle_rad(unit: int) -> float:
    """Inverse of angle_rad_to_dxl_unit (no clamp). ``unit`` is the raw 4-byte
    Present Position, interpreted as signed int32 (multi-turn modes go negative)."""
    unit = int(unit) & 0xFFFFFFFF
    if unit >= 0x80000000:
        unit -= 0x100000000
    return (unit - DXL_CENTER) * (2.0 * math.pi) / DXL_RESOLUTION


@dataclass
class ServoSpec:
    """One servo's identity."""
    id: int
    model: str  # "MX-64", "MX-28", "XL430"


@dataclass(frozen=True)
class JointDirection:
    """Model joint angle -> servo angle for one joint (applied after the safety
    layer, before the unit conversion):

        servo_rad = sign * clamp(model_rad, min_rad, max_rad) + zero_offset_rad

    and the inverse for Present Position feedback. ``sign`` is +1 or -1. The
    values must come from a bench test of the real robot (direction of each
    servo for a positive model angle, servo angle at the model zero pose)."""

    sign: float = 1.0
    zero_offset_rad: float = 0.0
    # Default range 3.14 rad, not pi: +pi maps to unit 4096, one past the servo
    # range (validate_directions rejects it).
    min_rad: float = -3.14
    max_rad: float = 3.14

    def __post_init__(self) -> None:
        if self.sign not in (1.0, -1.0):
            raise ValueError(f"JointDirection.sign must be +1 or -1, got {self.sign!r}")
        if not (math.isfinite(self.zero_offset_rad) and math.isfinite(self.min_rad)
                and math.isfinite(self.max_rad) and self.min_rad <= self.max_rad):
            raise ValueError(f"invalid JointDirection {self!r}")

    def to_servo(self, model_rad: float) -> float:
        return self.sign * min(max(model_rad, self.min_rad), self.max_rad) + self.zero_offset_rad

    def to_model(self, servo_rad: float) -> float:
        return self.sign * (servo_rad - self.zero_offset_rad)

    def servo_unit_range(self) -> tuple[float, float]:
        """Unrounded, unclamped DXL units of the servo angles of min_rad / max_rad."""
        ends = [DXL_CENTER + self.to_servo(x) * DXL_RESOLUTION / (2.0 * math.pi)
                for x in (self.min_rad, self.max_rad)]
        return min(ends), max(ends)


def validate_directions(
    directions: dict[str, JointDirection],
    mechanical_limits: dict[str, tuple[float, float]] | None,
) -> None:
    """Startup check of the direction table (hw-safety F-C), ValueError on:
    a joint whose sign * [min, max] + zero_offset maps outside the servo range
    0..4095 (angle_rad_to_dxl_unit would silently clamp it), or whose [min, max]
    is not inside its filter.mechanical_limits entry (missing entry included)."""
    errors = []
    for joint, d in sorted(directions.items()):
        lo_u, hi_u = d.servo_unit_range()
        if lo_u < 0.0 or hi_u > DXL_RESOLUTION - 1:
            errors.append(f"{joint}: servo units [{lo_u:.0f}, {hi_u:.0f}] outside 0..{DXL_RESOLUTION - 1}")
        if mechanical_limits is not None:
            mech = mechanical_limits.get(joint)
            if mech is None:
                errors.append(f"{joint}: no filter.mechanical_limits entry")
            elif d.min_rad < float(mech[0]) or d.max_rad > float(mech[1]):
                errors.append(f"{joint}: table [{d.min_rad}, {d.max_rad}] not inside "
                              f"mechanical_limits {list(mech)}")
    if errors:
        raise ValueError("invalid dynamixel joint direction table: " + "; ".join(errors))


class DynamixelPublisher(InterpolatingPublisherBase):
    """Position-control publisher over Dynamixel SDK.

    `servos` 는 joint name (예: 'r_shoulder_pitch') → ServoSpec 매핑.
    ``directions`` (required): joint -> :class:`JointDirection` for EVERY servo
    joint (ValueError otherwise), checked by :func:`validate_directions`
    (``mechanical_limits`` = filter.mechanical_limits).

    ``mode="teleop"`` (default) REFUSES to start unless ``directions_validated``
    (the shipped placeholder table is not): an unchecked sign drives a joint the
    wrong way. ``mode="jog"`` (bench procedure, allowed unvalidated) moves only
    ``jog_joint``, clamped to +-JOG_LIMIT_RAD (model) at <= JOG_MAX_VELOCITY_RAD_S,
    and refuses to start if that joint's present position is outside the window.
    NOTE: jog mode still FOLLOWS THE LIVE TRACKED POSE of that joint (the
    operator's arm, through the safety layer) — it only limits how far and how
    fast. For a direction check without an operator use app.main
    ``--dxl-jog-scripted`` (fixed sine, :func:`jog_script_target`).

    Start sequence (hw-safety F-D): per servo, Hardware Error Status must be 0
    (ANY non-zero value refuses; bits are decoded only for the message),
    Drive Mode velocity-based, Drive Mode bit 0 (Reverse) must equal the
    joint's declared ``servo_reverse`` (default False: the direction table's
    ``sign`` stays the only sign source — a servo-side reverse would silently
    compound with it), and the current Torque Enable state is noted; Present
    Position of every servo is written as Goal Position and Goal Position is
    read back (mismatch -> refused — ROBOTIS does not document the Goal
    Position value after power-up, and the sync write has no status packet);
    Profile Velocity / Profile
    Acceleration are written (``profile_velocity`` / ``profile_acceleration``,
    raw register units, REQUIRED: a servo-side speed / acceleration backstop);
    then torque is enabled — torque-on causes no motion. If any step fails, the
    servos THIS start enabled are torqued off again (they were torque-off
    before), the port is closed and :class:`DynamixelFault` is raised. A servo
    absent from a command is held at its present / last commanded position.

    Operating Mode (addr 11) must be 3 (Position Control), and in teleop mode
    every present position (model rad) must lie inside its direction-table
    [min_rad, max_rad] (+-START_RANGE_TOL_RAD), else the start is refused.

    From torque enable on (also before the first command) the worker reads
    ONE servo's Hardware Error Status per tick, rate-limited to a full sweep at ``hw_error_check_hz``: a non-zero
    status (or the status-packet alert bit), ``read_fail_limit`` consecutive
    failed reads of one servo, or ``read_fail_limit`` consecutive failed
    Present Position reads (:meth:`current_joint_state`) latch ``faulted``: the
    worker stops sending and the safety watchdog E-stops.

    Exit (``on_exit``): ``"hold"`` (default, operator decision D10) leaves the
    torque ON, holding the last goal sent — the robot stays STIFF after the
    program ends and must be powered down via the hardware E-stop / power
    switch. ``"release"`` (explicit opt-in) turns torque off on every servo:
    gravity-loaded arms DROP, support them first. After an E-stop
    (:meth:`on_estop`) or a fault the publisher never releases automatically,
    whatever ``on_exit`` says.
    """

    def __init__(
        self,
        port: str,
        baud: int,
        servos: dict[str, ServoSpec],
        rate_hz: int = 100,
        protocol: float = 2.0,
        torque_on_start: bool = True,
        *,
        directions: dict[str, JointDirection],
        directions_validated: bool = False,
        mechanical_limits: dict[str, tuple[float, float]] | None = None,
        mode: str = "teleop",
        jog_joint: str | None = None,
        profile_velocity: int | None = None,
        profile_acceleration: int | None = None,
        on_exit: str = "hold",
        hw_error_check_hz: float = 4.0,
        read_fail_limit: int = 3,
        servo_reverse: dict[str, bool] | None = None,
    ) -> None:
        super().__init__(rate_hz=rate_hz)
        unknown_rev = sorted(set(servo_reverse or {}) - set(servos))
        if unknown_rev:
            raise ValueError("servo_reverse names non-servo joint(s): " + ", ".join(unknown_rev))
        # Expected Drive Mode Reverse bit per servo; undeclared -> False.
        self._servo_reverse = {j: bool((servo_reverse or {}).get(j, False)) for j in servos}
        unsupported = sorted(f"{j}={s.model}" for j, s in servos.items()
                             if s.model not in SUPPORTED_MODELS)
        if unsupported:
            raise ValueError("unsupported dynamixel model(s) (control table unknown): "
                             + ", ".join(unsupported))
        for name, value in (("profile_velocity", profile_velocity),
                            ("profile_acceleration", profile_acceleration)):
            # None is allowed here and refused at start (no silent default);
            # 0 means "unlimited" on the servo and is refused.
            if value is not None and not (isinstance(value, int) and not isinstance(value, bool)
                                          and 1 <= value <= PROFILE_REGISTER_MAX):
                raise ValueError(f"{name} must be an int in 1..{PROFILE_REGISTER_MAX}, got {value!r}")
        if on_exit not in ON_EXIT_MODES:
            raise ValueError(f"dynamixel on_exit must be one of {ON_EXIT_MODES}, got {on_exit!r}")
        if not (math.isfinite(hw_error_check_hz) and hw_error_check_hz > 0.0):
            raise ValueError(f"hw_error_check_hz must be > 0, got {hw_error_check_hz!r}")
        if int(read_fail_limit) < 1:
            raise ValueError(f"read_fail_limit must be >= 1, got {read_fail_limit!r}")
        missing = sorted(j for j in servos if j not in directions)
        if missing:
            raise ValueError(
                "dynamixel joint direction table missing servo joint(s): " + ", ".join(missing)
            )
        validate_directions({j: directions[j] for j in servos}, mechanical_limits)
        if mode not in ("teleop", "jog"):
            raise ValueError(f"dynamixel mode must be 'teleop' or 'jog', got {mode!r}")
        if mode == "jog" and jog_joint not in servos:
            raise ValueError(f"jog mode needs jog_joint = one servo joint, got {jog_joint!r}")
        self._mode = mode
        self._jog_joint = jog_joint
        # Per-servo goal held when a command does not contain the joint (raw DXL
        # unit): the present position read at start, then the last commanded one.
        self._hold_units: dict[str, int] = {}
        self._jog_last: float | None = None
        self._jog_t: float | None = None
        self._port = port
        self._baud = baud
        self._servos = servos
        self._directions = dict(directions)
        self._directions_validated = bool(directions_validated)
        self._protocol = protocol
        self._torque_on_start = torque_on_start
        self._port_handler: Any = None
        self._packet_handler: Any = None
        self._group_sync_write: Any = None
        # The SDK port is not thread-safe: the worker thread writes goals while
        # the safety layer may read Present Position from the control thread.
        self._bus_lock = threading.Lock()
        self._feedback_error_logged_at: float | None = None
        self._profile_velocity = profile_velocity
        self._profile_acceleration = profile_acceleration
        self._on_exit = on_exit
        self._hw_check_interval_s = 1.0 / (float(hw_error_check_hz) * max(len(servos), 1))
        self._read_fail_limit = int(read_fail_limit)
        # Servos whose torque THIS start turned on (rolled back on a failed start).
        self._enabled_by_start: list[str] = []
        self._estop_seen = False
        self._fault_reason: str | None = None
        self._present_fail_streak = 0
        self._hw_fail: dict[str, int] = {j: 0 for j in servos}
        self._hw_idx = 0
        self._hw_next_at: float | None = None
        self._hw_error_logged_at: float | None = None

    def _open(self) -> None:
        try:
            from dynamixel_sdk import (
                COMM_SUCCESS,
                GroupSyncWrite,
                PacketHandler,
                PortHandler,
            )
        except ImportError as exc:
            raise RuntimeError(
                "dynamixel-sdk not installed; pip install dynamixel-sdk"
            ) from exc

        self._port_handler = PortHandler(self._port)
        self._packet_handler = PacketHandler(self._protocol)

        if not self._port_handler.openPort():
            raise RuntimeError(f"failed to open port {self._port}")
        if not self._port_handler.setBaudRate(self._baud):
            raise RuntimeError(f"failed to set baud {self._baud}")

        self._group_sync_write = GroupSyncWrite(
            self._port_handler, self._packet_handler,
            ADDR_GOAL_POSITION, LEN_GOAL_POSITION,
        )

        if self._profile_velocity is None or self._profile_acceleration is None:
            raise DynamixelFault(
                "publisher.dynamixel.profile_velocity / profile_acceleration not set; "
                "refusing to enable torque without the servo-side speed backstop"
            )
        # Per-servo pre-checks (nothing written yet): no latched hardware error,
        # a velocity-based profile (time-based would make Profile Velocity a
        # duration, i.e. no speed backstop), and the current torque state (a
        # servo left torque-on by an on_exit=hold session is not ours to turn
        # off if this start fails).
        was_on: dict[str, bool] = {}
        for joint, spec in self._servos.items():
            hw = self._read1(joint, ADDR_HARDWARE_ERROR_STATUS, COMM_SUCCESS)
            if hw != 0:
                raise DynamixelFault(
                    f"{joint} (id={spec.id}) Hardware Error Status 0x{hw:02x} "
                    f"({describe_hw_error(hw)}) at start; fix the cause and power-cycle the servo"
                )
            drive = self._read1(joint, ADDR_DRIVE_MODE, COMM_SUCCESS)
            if drive & DRIVE_MODE_TIME_BASED_BIT:
                raise DynamixelFault(
                    f"{joint} (id={spec.id}) Drive Mode 0x{drive:02x} is time-based; "
                    "Profile Velocity would not limit speed"
                )
            reverse = bool(drive & DRIVE_MODE_REVERSE_BIT)
            if reverse != self._servo_reverse[joint]:
                raise DynamixelFault(
                    f"{joint} (id={spec.id}) Drive Mode 0x{drive:02x}: Reverse bit is "
                    f"{int(reverse)} but joint_directions.joints.{joint}.servo_reverse is "
                    f"{str(self._servo_reverse[joint]).lower()}; a servo-side reverse flips "
                    "Goal/Present and compounds with the direction table's sign"
                )
            op_mode = self._read1(joint, ADDR_OPERATING_MODE, COMM_SUCCESS)
            if op_mode != OPERATING_MODE_POSITION:
                raise DynamixelFault(
                    f"{joint} (id={spec.id}) Operating Mode {op_mode} is not Position Control "
                    f"({OPERATING_MODE_POSITION}); set it with Dynamixel Wizard (torque off)"
                )
            was_on[joint] = self._read1(joint, ADDR_TORQUE_ENABLE, COMM_SUCCESS) != 0

        # Goal := present position for every servo BEFORE torque enable, so
        # enabling torque does not move a servo to a stale Goal register.
        present = self._read_present_units()
        if present is None:
            raise DynamixelFault("present-position read failed at start; refusing to enable torque")
        self._hold_units = present
        if self._mode == "teleop":
            outside = []
            for joint in self._servos:
                d = self._directions[joint]
                model = d.to_model(dxl_unit_to_angle_rad(present[joint]))
                if not (d.min_rad - START_RANGE_TOL_RAD <= model <= d.max_rad + START_RANGE_TOL_RAD):
                    outside.append(f"{joint} (id={self._servos[joint].id}) at {model:+.3f} rad, "
                                   f"range [{d.min_rad}, {d.max_rad}]")
            if outside:
                raise DynamixelFault(
                    "teleop: present position outside the joint_directions range (the first goal "
                    "would be clamped to the edge and jump there at profile speed); move the "
                    "joint(s) into range by hand first: " + "; ".join(outside)
                )
        if self._mode == "jog":
            joint = str(self._jog_joint)
            model = self._directions[joint].to_model(dxl_unit_to_angle_rad(present[joint]))
            if abs(model) > JOG_LIMIT_RAD:
                raise DynamixelFault(
                    f"jog: {joint} present position {model:+.3f} rad is outside the "
                    f"+-{JOG_LIMIT_RAD} rad jog window; move it there by hand first"
                )
            self._jog_last = model
        self._write_goal_units(dict(present), COMM_SUCCESS)
        # The sync write has no status packet: read Goal Position back.
        goal = self._sync_read_units(ADDR_GOAL_POSITION, LEN_GOAL_POSITION)
        if goal is None:
            raise DynamixelFault("goal-position readback failed at start; refusing to enable torque")
        bad = [f"{j} (id={self._servos[j].id}) goal={goal[j]} present={present[j]}"
               for j in self._servos
               if abs(_signed32(goal[j]) - _signed32(present[j])) > GOAL_READBACK_TOL_UNITS]
        if bad:
            raise DynamixelFault("goal != present after the goal write; refusing to enable torque: "
                                 + "; ".join(bad))

        # Servo-side backstop (RAM area; status-checked per servo).
        for addr, value, name in ((ADDR_PROFILE_ACCELERATION, self._profile_acceleration,
                                   "profile acceleration"),
                                  (ADDR_PROFILE_VELOCITY, self._profile_velocity,
                                   "profile velocity")):
            for joint, spec in self._servos.items():
                with self._bus_lock:
                    rc, err = self._packet_handler.write4ByteTxRx(
                        self._port_handler, spec.id, addr, int(value)
                    )
                if rc != COMM_SUCCESS or err != 0:
                    raise DynamixelFault(
                        f"{name} write failed for {joint} (id={spec.id}): "
                        f"{self._comm_str(rc)} (rc={rc}) err={err}"
                    )

        if self._torque_on_start:
            for joint, spec in self._servos.items():
                if was_on[joint]:
                    log.warning("torque was already ON for %s (id=%d), e.g. left holding by a "
                                "previous on_exit=hold session", joint, spec.id)
                    continue
                # Recorded BEFORE the write: a lost status packet may still have
                # enabled it, so a rollback turns it off too.
                self._enabled_by_start.append(joint)
                with self._bus_lock:
                    rc, err = self._packet_handler.write1ByteTxRx(
                        self._port_handler, spec.id, ADDR_TORQUE_ENABLE, 1
                    )
                if rc != COMM_SUCCESS or err != 0:
                    self._faulted = True
                    raise DynamixelFault(
                        f"torque enable failed for {joint} (id={spec.id}): rc={rc} err={err}"
                    )
                log.info("torque enabled: %s id=%d model=%s", joint, spec.id, spec.model)

    def _read1(self, joint: str, addr: int, comm_success: int) -> int:
        """Read one byte of one servo; DynamixelFault on a comm / status error or
        the status-packet alert bit (= Hardware Error Status non-zero)."""
        spec = self._servos[joint]
        with self._bus_lock:
            data, rc, err = self._packet_handler.read1ByteTxRx(self._port_handler, spec.id, addr)
        if rc != comm_success or err != 0:
            alert = " (alert bit: hardware error)" if err & STATUS_ALERT_BIT else ""
            raise DynamixelFault(
                f"read of addr {addr} failed for {joint} (id={spec.id}): "
                f"{self._comm_str(rc)} (rc={rc}) err={err}{alert}"
            )
        return int(data)

    def _read_present_units(self) -> dict[str, int] | None:
        """Raw Present Position (DXL units) of every servo; None on any failure."""
        return self._sync_read_units(ADDR_PRESENT_POSITION, LEN_PRESENT_POSITION)

    def _sync_read_units(self, addr: int, length: int) -> dict[str, int] | None:
        """Raw ``length``-byte register ``addr`` of every servo; None on any failure."""
        from dynamixel_sdk import COMM_SUCCESS, GroupSyncRead

        with self._bus_lock:
            try:
                reader = GroupSyncRead(self._port_handler, self._packet_handler, addr, length)
                for spec in self._servos.values():
                    if not reader.addParam(spec.id):
                        return None
                if reader.txRxPacket() != COMM_SUCCESS:
                    return None
                out: dict[str, int] = {}
                for joint, spec in self._servos.items():
                    if not reader.isAvailable(spec.id, addr, length):
                        return None
                    out[joint] = int(reader.getData(spec.id, addr, length))
                return out
            except Exception:  # noqa: BLE001 - any bus error == no reading
                log.exception("sync read of addr %d failed", addr)
                return None

    def _write_goal_units(self, units: dict[str, int], comm_success: int) -> None:
        """Sync-write Goal Position (raw units); DynamixelFault on any failure."""
        self._group_sync_write.clearParam()
        for joint, unit in units.items():
            u = int(unit) & 0xFFFFFFFF
            param = [u & 0xFF, (u >> 8) & 0xFF, (u >> 16) & 0xFF, (u >> 24) & 0xFF]
            if not self._group_sync_write.addParam(self._servos[joint].id, bytes(param)):
                raise DynamixelFault(f"goal addParam failed for {joint} (id={self._servos[joint].id})")
        rc = self._group_sync_write.txPacket()
        if rc != comm_success:
            raise DynamixelFault(f"goal sync write failed: {self._comm_str(rc)} (rc={rc})")

    def start(self) -> None:
        if not self._directions_validated:
            if self._mode != "jog":
                raise RuntimeError(
                    "refusing to start DYNAMIXEL teleop: joint direction table not "
                    "bench-validated (publisher.dynamixel.joint_directions.validated: "
                    "false). Bench-test every joint in jog mode first, then set "
                    "validated: true."
                )
            log.warning(
                "!!! DYNAMIXEL jog mode with an UNVALIDATED direction table: only %s "
                "moves, within +-%.2f rad at <= %.2f rad/s. !!!",
                self._jog_joint, JOG_LIMIT_RAD, JOG_MAX_VELOCITY_RAD_S,
            )
        if self._mode == "jog":
            log.warning("jog mode: %s follows its COMMANDED value (the live tracked pose unless "
                        "--dxl-jog-scripted), window / rate limited", self._jog_joint)
        self._enabled_by_start = []
        self._estop_seen = False
        self._fault_reason = None
        self._present_fail_streak = 0
        self._hw_fail = {j: 0 for j in self._servos}
        self._hw_next_at = None
        try:
            self._open()
            super().start()
        except BaseException:
            self._abort_start()
            raise

    def _abort_start(self) -> None:
        """Failed start: torque OFF exactly the servos this start enabled (they
        were torque-off before it), then close the port. Never raises."""
        log.error("dynamixel start failed; rolling back")
        if self._port_handler is not None and self._packet_handler is not None:
            comm_success = _comm_success()
            for joint in reversed(self._enabled_by_start):
                spec = self._servos[joint]
                try:
                    rc, err = self._packet_handler.write1ByteTxRx(
                        self._port_handler, spec.id, ADDR_TORQUE_ENABLE, 0
                    )
                except Exception as exc:  # noqa: BLE001
                    rc, err = None, f"{type(exc).__name__}: {exc}"
                if rc != comm_success or err != 0:
                    log.critical("!!! rollback torque OFF failed for %s (id=%d): rc=%s err=%s — "
                                 "servo may still be STIFF; use the hardware E-stop !!!",
                                 joint, spec.id, rc, err)
                else:
                    log.warning("rollback: torque off %s (id=%d)", joint, spec.id)
        self._enabled_by_start = []
        self._close_port()

    def _close_port(self) -> None:
        if self._port_handler is not None:
            try:
                self._port_handler.closePort()
            except Exception as exc:  # noqa: BLE001
                log.warning("port close failed: %s", exc)
        self._port_handler = None
        self._group_sync_write = None

    def on_estop(self) -> None:
        """SafetyLayer E-stop hook (D10): torque stays ON holding the last sent
        pose; marks the session so stop() never releases torque."""
        self._estop_seen = True
        log.warning("dynamixel: E-stop latched — torque stays ON holding the last goal and "
                    "will NOT be released at exit (hardware E-stop / power switch to release)")

    def stop(self) -> None:
        super().stop()
        if self._port_handler is None:
            return
        if not self._bus_lock.acquire(timeout=1.0):
            log.critical("!!! dynamixel stop: bus busy (worker stuck?) — torque state unchanged, "
                         "the robot may be STIFF; use the hardware E-stop / power switch !!!")
            self._close_port()
            return
        try:
            self._stop_locked()
        finally:
            self._bus_lock.release()

    def _stop_locked(self) -> None:
        release = self._on_exit == "release" and self._torque_on_start
        if release and (self._estop_seen or self._faulted):
            log.critical("!!! on_exit=release IGNORED after %s: torque stays ON holding the last "
                         "goal. Support the arms, then power down via the hardware E-stop / "
                         "power switch. !!!",
                         "an E-stop" if self._estop_seen else
                         f"a fault ({self._fault_reason or 'publisher fault'})")
            release = False
        if release:
            comm_success = _comm_success()
            log.warning("!!! on_exit=release: turning torque OFF on every servo — "
                        "gravity-loaded arms DROP; they must be supported !!!")
            for joint, spec in self._servos.items():
                try:
                    rc, err = self._packet_handler.write1ByteTxRx(
                        self._port_handler, spec.id, ADDR_TORQUE_ENABLE, 0
                    )
                except Exception as exc:  # noqa: BLE001
                    rc, err = None, f"{type(exc).__name__}: {exc}"
                if rc != comm_success or err != 0:
                    log.critical("!!! torque OFF failed for %s (id=%d): rc=%s err=%s — the servo "
                                 "may still be STIFF !!!", joint, spec.id, rc, err)
        elif self._torque_on_start:
            log.critical("!!! on_exit=hold: torque stays ON — the robot is STIFF, holding the "
                         "last goal after exit. Power it down via the hardware E-stop / power "
                         "switch (support the arms first). !!!")
        self._close_port()

    def _latch_fault(self, reason: str) -> None:
        """Latch a fault: ``faulted`` -> watchdog E-stop; the worker raises on its
        next tick and stops sending."""
        if self._fault_reason is None:
            self._fault_reason = reason
            log.error("dynamixel fault: %s", reason)
        self._faulted = True

    def _feedback_error(self, msg: str, *args: Any) -> dict[str, float]:
        """Log a Present-Position read failure (rate-limited), count it toward a
        fault (``read_fail_limit`` consecutive -> faulted) and return {}."""
        now = time.monotonic()
        last = self._feedback_error_logged_at
        if last is None or now - last >= FEEDBACK_ERROR_LOG_INTERVAL_S:
            log.error("present-position read failed: " + msg, *args)
            self._feedback_error_logged_at = now
        self._present_fail_streak += 1
        if self._present_fail_streak >= self._read_fail_limit:
            self._latch_fault(f"{self._present_fail_streak} consecutive present-position "
                              "read failures")
        return {}

    def _comm_str(self, rc: int) -> str:
        try:
            return str(self._packet_handler.getTxRxResult(rc))
        except Exception:  # noqa: BLE001
            return f"rc={rc}"

    def current_joint_state(self) -> dict[str, float]:
        """Read Present Position of every servo -> {joint: rad}.

        Used by SafetyLayer as the slew reference before anything was sent.
        All-or-nothing: returns {} if the port is closed, the SDK is missing, or
        ANY comm/packet step fails (logged), so the safety layer treats it as
        "no feedback" (and, with require_reference, sends nothing).
        HOST-TESTED ONLY against a fake SDK — not verified on a real bus/servo.
        """
        if self._port_handler is None or self._packet_handler is None:
            return {}
        try:
            from dynamixel_sdk import COMM_SUCCESS, GroupSyncRead
        except ImportError:
            log.error("dynamixel-sdk not installed; no position feedback")
            return {}
        with self._bus_lock:
            try:
                reader = GroupSyncRead(
                    self._port_handler, self._packet_handler,
                    ADDR_PRESENT_POSITION, LEN_PRESENT_POSITION,
                )
                for joint, spec in self._servos.items():
                    if not reader.addParam(spec.id):
                        return self._feedback_error("addParam failed for %s (id=%d)",
                                                    joint, spec.id)
                rc = reader.txRxPacket()
                if rc != COMM_SUCCESS:
                    return self._feedback_error("sync read: %s (rc=%d, ids=%s)",
                                                self._comm_str(rc), rc,
                                                [s.id for s in self._servos.values()])
                out: dict[str, float] = {}
                for joint, spec in self._servos.items():
                    if not reader.isAvailable(spec.id, ADDR_PRESENT_POSITION, LEN_PRESENT_POSITION):
                        return self._feedback_error("no data from %s (id=%d)", joint, spec.id)
                    raw = reader.getData(spec.id, ADDR_PRESENT_POSITION, LEN_PRESENT_POSITION)
                    out[joint] = self._directions[joint].to_model(dxl_unit_to_angle_rad(raw))
                self._present_fail_streak = 0
                return out
            except Exception as exc:  # noqa: BLE001 - any bus error == no feedback
                return self._feedback_error("%s: %s", type(exc).__name__, exc)

    def _idle(self) -> None:
        """Worker tick with no command yet (after torque enable, before the first
        set_target): keep polling Hardware Error Status at the same rate."""
        with self._bus_lock:
            if self._port_handler is None or self._packet_handler is None:
                return
            if self._fault_reason is not None:
                raise DynamixelFault(self._fault_reason)
            self._poll_hardware_error(_comm_success())

    def _emit(self, command: JointCommand) -> None:
        with self._bus_lock:
            self._emit_locked(command)

    def _jog_target(self, command: JointCommand) -> float | None:
        """Jog mode: the jog joint's commanded value, clamped to the window and
        rate-limited against the last jog goal."""
        joint = str(self._jog_joint)
        if joint not in command.positions or self._jog_last is None:
            return None
        target = max(-JOG_LIMIT_RAD, min(float(command.positions[joint]), JOG_LIMIT_RAD))
        now = time.monotonic()
        dt = self._dt if self._jog_t is None else max(0.0, min(now - self._jog_t, 0.1))
        self._jog_t = now
        step = JOG_MAX_VELOCITY_RAD_S * dt
        self._jog_last = max(self._jog_last - step, min(target, self._jog_last + step))
        return self._jog_last

    def _emit_locked(self, command: JointCommand) -> None:
        if self._port_handler is None or self._group_sync_write is None:
            return
        if self._fault_reason is not None:
            raise DynamixelFault(self._fault_reason)
        from dynamixel_sdk import COMM_SUCCESS

        if self._mode == "jog":
            commanded = {}
            jt = self._jog_target(command)
            if jt is not None:
                commanded[str(self._jog_joint)] = jt
        else:
            commanded = {j: v for j, v in command.positions.items() if j in self._servos}
        for joint, target_rad in commanded.items():
            self._hold_units[joint] = angle_rad_to_dxl_unit(self._directions[joint].to_servo(target_rad))
        # Every servo every tick: a joint absent from the command is held at its
        # present (start) / last commanded goal. A failed write raises: the
        # worker stops and `faulted` makes the watchdog E-stop.
        self._write_goal_units({j: self._hold_units[j] for j in self._servos if j in self._hold_units},
                               COMM_SUCCESS)
        self._poll_hardware_error(COMM_SUCCESS)

    def _poll_hardware_error(self, comm_success: int) -> None:
        """Read Hardware Error Status of ONE servo (round robin): at most one
        read per tick, a full sweep at ``hw_error_check_hz``. Raises
        DynamixelFault (worker stops -> faulted -> watchdog E-stop) on a
        non-zero status / alert bit, or on ``read_fail_limit`` consecutive
        failed reads of the same servo. Bus lock held."""
        now = time.monotonic()
        if self._hw_next_at is not None and now < self._hw_next_at:
            return
        self._hw_next_at = now + self._hw_check_interval_s
        joints = list(self._servos)
        joint = joints[self._hw_idx % len(joints)]
        self._hw_idx += 1
        spec = self._servos[joint]
        try:
            data, rc, err = self._packet_handler.read1ByteTxRx(
                self._port_handler, spec.id, ADDR_HARDWARE_ERROR_STATUS
            )
        except Exception as exc:  # noqa: BLE001 - counts as a failed read
            data, rc, err = 0, None, f"{type(exc).__name__}: {exc}"
        if rc != comm_success or not isinstance(err, int) or (err & ~STATUS_ALERT_BIT):
            self._hw_fail[joint] += 1
            last = self._hw_error_logged_at
            if last is None or now - last >= FEEDBACK_ERROR_LOG_INTERVAL_S:
                log.error("hardware-error-status read failed for %s (id=%d): rc=%s err=%s",
                          joint, spec.id, rc, err)
                self._hw_error_logged_at = now
            if self._hw_fail[joint] >= self._read_fail_limit:
                self._latch_fault(f"{joint} (id={spec.id}): {self._hw_fail[joint]} consecutive "
                                  "Hardware Error Status read failures")
                raise DynamixelFault(str(self._fault_reason))
            return
        self._hw_fail[joint] = 0
        if int(data) != 0 or err & STATUS_ALERT_BIT:
            self._latch_fault(f"{joint} (id={spec.id}): Hardware Error Status 0x{int(data):02x} "
                              f"({describe_hw_error(int(data))}, status err=0x{err:02x}); "
                              "the servo may have shut its torque off")
            raise DynamixelFault(str(self._fault_reason))


def describe_hw_error(status: int) -> str:
    """Human-readable Hardware Error Status bits (log text only, never the
    fault decision). 0 with the alert bit -> 'alert bit only'."""
    status = int(status)
    if status == 0:
        return "alert bit only"
    names = [name for bit, name in HW_ERROR_BITS.items() if status & bit]
    names += [f"unknown bit {b}" for b in range(8)
              if status & (1 << b) and (1 << b) not in HW_ERROR_BITS]
    return ", ".join(names)


def _signed32(unit: int) -> int:
    unit = int(unit) & 0xFFFFFFFF
    return unit - 0x100000000 if unit >= 0x80000000 else unit


def _comm_success() -> int:
    try:
        from dynamixel_sdk import COMM_SUCCESS
    except ImportError:
        return 0
    return int(COMM_SUCCESS)


def build_servos_from_config(servos_cfg: dict[str, Any]) -> dict[str, ServoSpec]:
    """Helper: convert YAML 'servos' dict (e.g. config/ubp.yaml) → ServoSpec map."""
    return {
        joint: ServoSpec(id=int(spec["id"]), model=str(spec["model"]))
        for joint, spec in servos_cfg.items()
    }


def build_directions_from_config(
    directions_cfg: dict[str, Any] | None,
) -> dict[str, JointDirection]:
    """YAML ``joint_directions`` ({joint: {sign, zero_offset_rad, min_rad,
    max_rad}}) -> JointDirection map (missing table -> {} -> the publisher
    refuses to start)."""
    out: dict[str, JointDirection] = {}
    for joint, spec in (directions_cfg or {}).items():
        out[str(joint)] = JointDirection(
            sign=float(spec["sign"]),
            zero_offset_rad=float(spec.get("zero_offset_rad", 0.0)),
            min_rad=float(spec["min_rad"]),
            max_rad=float(spec["max_rad"]),
        )
    return out


def build_servo_reverse_from_config(directions_cfg: dict[str, Any] | None) -> dict[str, bool]:
    """YAML ``joint_directions.joints.<joint>.servo_reverse`` (default false) ->
    {joint: expected Drive Mode Reverse bit}. Must be a YAML bool."""
    out: dict[str, bool] = {}
    for joint, spec in (directions_cfg or {}).items():
        value = spec.get("servo_reverse", False)
        if not isinstance(value, bool):
            raise ValueError(f"joint_directions.joints.{joint}.servo_reverse must be true/false, "
                             f"got {value!r}")
        out[str(joint)] = value
    return out
