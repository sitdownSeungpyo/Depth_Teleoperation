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

# Protocol 2.0 control table — MX-64, MX-28, XL430 모두 동일
ADDR_TORQUE_ENABLE = 64
ADDR_GOAL_POSITION = 116
LEN_GOAL_POSITION = 4
ADDR_PRESENT_POSITION = 132
LEN_PRESENT_POSITION = 4
FEEDBACK_ERROR_LOG_INTERVAL_S = 5.0

DXL_RESOLUTION = 4096  # units per revolution
DXL_CENTER = 2048  # unit at angle 0

# Bench jog mode (hw-safety F-C): the only mode allowed with an unvalidated
# direction table. One joint moves, inside +-JOG_LIMIT_RAD of its model zero,
# at <= JOG_MAX_VELOCITY_RAD_S; every other servo holds its present position.
JOG_LIMIT_RAD = 0.2
JOG_MAX_VELOCITY_RAD_S = 0.3


class DynamixelFault(RuntimeError):
    """A bus / servo operation failed (torque enable, goal write)."""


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

    Start sequence (hw-safety F-D): read Present Position of every servo, write
    it as Goal Position, then enable torque — torque-on causes no motion. A
    servo absent from a command (never commanded, e.g. a wrist not yet seen)
    is held at its present / last commanded position. Torque-enable, goal-write
    and read failures raise :class:`DynamixelFault` (start refused; during
    operation the worker stops and ``faulted`` -> watchdog E-stop).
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
    ) -> None:
        super().__init__(rate_hz=rate_hz)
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

        # Goal := present position for every servo BEFORE torque enable, so
        # enabling torque does not move a servo to a stale Goal register.
        present = self._read_present_units()
        if present is None:
            raise DynamixelFault("present-position read failed at start; refusing to enable torque")
        self._hold_units = present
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

        if self._torque_on_start:
            for joint, spec in self._servos.items():
                rc, err = self._packet_handler.write1ByteTxRx(
                    self._port_handler, spec.id, ADDR_TORQUE_ENABLE, 1
                )
                if rc != COMM_SUCCESS or err != 0:
                    self._faulted = True
                    raise DynamixelFault(
                        f"torque enable failed for {joint} (id={spec.id}): rc={rc} err={err}"
                    )
                log.info("torque enabled: %s id=%d model=%s", joint, spec.id, spec.model)

    def _read_present_units(self) -> dict[str, int] | None:
        """Raw Present Position (DXL units) of every servo; None on any failure."""
        from dynamixel_sdk import COMM_SUCCESS, GroupSyncRead

        with self._bus_lock:
            try:
                reader = GroupSyncRead(
                    self._port_handler, self._packet_handler,
                    ADDR_PRESENT_POSITION, LEN_PRESENT_POSITION,
                )
                for spec in self._servos.values():
                    if not reader.addParam(spec.id):
                        return None
                if reader.txRxPacket() != COMM_SUCCESS:
                    return None
                out: dict[str, int] = {}
                for joint, spec in self._servos.items():
                    if not reader.isAvailable(spec.id, ADDR_PRESENT_POSITION, LEN_PRESENT_POSITION):
                        return None
                    out[joint] = int(reader.getData(spec.id, ADDR_PRESENT_POSITION,
                                                    LEN_PRESENT_POSITION))
                return out
            except Exception:  # noqa: BLE001 - any bus error == no reading
                log.exception("present-position read failed")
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
        self._open()
        super().start()

    def stop(self) -> None:
        super().stop()
        if self._port_handler is not None:
            try:
                # 토크는 안전을 위해 다음 세션에서 명시적으로 켜도록 disable
                if self._torque_on_start and self._packet_handler is not None:
                    for spec in self._servos.values():
                        try:
                            self._packet_handler.write1ByteTxRx(
                                self._port_handler, spec.id, ADDR_TORQUE_ENABLE, 0
                            )
                        except Exception:  # noqa: BLE001
                            pass
                self._port_handler.closePort()
            except Exception as exc:  # noqa: BLE001
                log.warning("port close failed: %s", exc)
            self._port_handler = None

    def _feedback_error(self, msg: str, *args: Any) -> dict[str, float]:
        """Log a Present-Position read failure (rate-limited) and return {}."""
        now = time.monotonic()
        last = self._feedback_error_logged_at
        if last is None or now - last >= FEEDBACK_ERROR_LOG_INTERVAL_S:
            log.error("present-position read failed: " + msg, *args)
            self._feedback_error_logged_at = now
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
                return out
            except Exception as exc:  # noqa: BLE001 - any bus error == no feedback
                return self._feedback_error("%s: %s", type(exc).__name__, exc)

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
