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
    min_rad: float = -math.pi
    max_rad: float = math.pi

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


class DynamixelPublisher(InterpolatingPublisherBase):
    """Position-control publisher over Dynamixel SDK.

    `servos` 는 joint name (예: 'r_shoulder_pitch') → ServoSpec 매핑.
    ``directions`` (required): joint -> :class:`JointDirection` for EVERY servo
    joint (ValueError otherwise). ``directions_validated`` False (the shipped
    placeholder) logs a loud warning at start: the identity table has not been
    checked against the real robot.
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
    ) -> None:
        super().__init__(rate_hz=rate_hz)
        missing = sorted(j for j in servos if j not in directions)
        if missing:
            raise ValueError(
                "dynamixel joint direction table missing servo joint(s): " + ", ".join(missing)
            )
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

        if self._torque_on_start:
            for joint, spec in self._servos.items():
                rc, err = self._packet_handler.write1ByteTxRx(
                    self._port_handler, spec.id, ADDR_TORQUE_ENABLE, 1
                )
                if rc != COMM_SUCCESS:
                    log.warning(
                        "torque enable failed for %s (id=%d): rc=%d err=%d",
                        joint, spec.id, rc, err,
                    )
                else:
                    log.info("torque enabled: %s id=%d model=%s", joint, spec.id, spec.model)

    def start(self) -> None:
        if not self._directions_validated:
            log.warning(
                "!!! DYNAMIXEL joint direction table not bench-validated "
                "(publisher.dynamixel.joint_directions, validated: false): servo "
                "signs / zero offsets are PLACEHOLDERS — joints may move the wrong "
                "way. Bench-test every joint before running teleop. !!!"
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

    def _emit_locked(self, command: JointCommand) -> None:
        if self._port_handler is None or self._group_sync_write is None:
            return
        from dynamixel_sdk import COMM_SUCCESS

        self._group_sync_write.clearParam()
        for joint, target_rad in command.positions.items():
            spec = self._servos.get(joint)
            if spec is None:
                continue
            unit = angle_rad_to_dxl_unit(self._directions[joint].to_servo(target_rad))
            param = [
                unit & 0xFF,
                (unit >> 8) & 0xFF,
                (unit >> 16) & 0xFF,
                (unit >> 24) & 0xFF,
            ]
            ok = self._group_sync_write.addParam(spec.id, bytes(param))
            if not ok:
                log.warning("addParam failed for id=%d", spec.id)
        rc = self._group_sync_write.txPacket()
        if rc != COMM_SUCCESS:
            log.warning("sync write rc=%d", rc)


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
