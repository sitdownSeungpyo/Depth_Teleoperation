"""Dynamixel publisher 단위 테스트 (실 서보 없이).

`angle_rad_to_dxl_unit` 변환 정확성 + ServoSpec 빌드 헬퍼 검증.
실제 USB-RS485 통신은 테스트 안 함 (하드웨어 필요).
"""

from __future__ import annotations

import math
import sys
import types

import pytest

from publisher.dynamixel_publisher import (
    ADDR_PRESENT_POSITION,
    DXL_CENTER,
    DXL_RESOLUTION,
    LEN_PRESENT_POSITION,
    DynamixelPublisher,
    ServoSpec,
    angle_rad_to_dxl_unit,
    JointDirection,
    build_directions_from_config,
    build_servos_from_config,
    dxl_unit_to_angle_rad,
)


def test_center_position() -> None:
    assert angle_rad_to_dxl_unit(0.0) == DXL_CENTER


def test_quarter_turn_positive() -> None:
    # +π/2 rad = +90° = 1024 units 추가 = 2048 + 1024 = 3072
    assert angle_rad_to_dxl_unit(math.pi / 2) == DXL_CENTER + 1024


def test_quarter_turn_negative() -> None:
    assert angle_rad_to_dxl_unit(-math.pi / 2) == DXL_CENTER - 1024


def test_clamp_high() -> None:
    # 4π → 단순 변환 시 unit 약 6144 (> 4095). 클램프되어야 함.
    assert angle_rad_to_dxl_unit(4.0 * math.pi) == DXL_RESOLUTION - 1


def test_clamp_low() -> None:
    assert angle_rad_to_dxl_unit(-4.0 * math.pi) == 0


def test_build_servos_from_config() -> None:
    cfg = {
        "r_shoulder_pitch": {"id": 1, "model": "MX-64"},
        "r_wrist_pitch": {"id": 7, "model": "XL430"},
    }
    out = build_servos_from_config(cfg)
    assert out["r_shoulder_pitch"] == ServoSpec(id=1, model="MX-64")
    assert out["r_wrist_pitch"] == ServoSpec(id=7, model="XL430")


def test_servo_spec_immutable_like() -> None:
    # ServoSpec is a dataclass — verifies field types.
    s = ServoSpec(id=5, model="MX-28")
    assert s.id == 5
    assert s.model == "MX-28"


def test_roundtrip_known_angles() -> None:
    # 알려진 각도 → unit → degrees 환산 후 일치 확인
    for angle_deg in (-180.0, -90.0, -45.0, 0.0, 45.0, 90.0, 180.0):
        angle_rad = math.radians(angle_deg)
        unit = angle_rad_to_dxl_unit(angle_rad)
        # 0° = 2048, 360° = 4096 → 1° = 11.378 units
        expected_unit = int(round(DXL_CENTER + angle_deg * DXL_RESOLUTION / 360.0))
        expected_unit = max(0, min(expected_unit, DXL_RESOLUTION - 1))
        assert unit == pytest.approx(expected_unit, abs=1), f"angle={angle_deg}"


# ---------------------------------------------------------------- Present Position
# Fake `dynamixel_sdk` module injected via sys.modules (no hardware). These pin
# the host-side logic only; the real bus/servo path is NOT board-verified.

COMM_SUCCESS = 0


class _FakeSyncRead:
    behaviour: dict = {}

    def __init__(self, port, packet, addr, length) -> None:
        assert (addr, length) == (ADDR_PRESENT_POSITION, LEN_PRESENT_POSITION)
        self.ids: list[int] = []

    def addParam(self, dxl_id: int) -> bool:  # noqa: N802 - SDK naming
        if dxl_id in self.behaviour.get("add_fail", ()):
            return False
        self.ids.append(dxl_id)
        return True

    def txRxPacket(self) -> int:  # noqa: N802
        return self.behaviour.get("rc", COMM_SUCCESS)

    def isAvailable(self, dxl_id: int, addr: int, length: int) -> bool:  # noqa: N802
        return dxl_id not in self.behaviour.get("unavailable", ())

    def getData(self, dxl_id: int, addr: int, length: int) -> int:  # noqa: N802
        if self.behaviour.get("raise"):
            raise OSError("bus error")
        return self.behaviour["data"][dxl_id]


@pytest.fixture
def fake_sdk(monkeypatch: pytest.MonkeyPatch) -> type[_FakeSyncRead]:
    mod = types.ModuleType("dynamixel_sdk")
    mod.COMM_SUCCESS = COMM_SUCCESS  # type: ignore[attr-defined]
    mod.GroupSyncRead = _FakeSyncRead  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "dynamixel_sdk", mod)
    _FakeSyncRead.behaviour = {"data": {1: DXL_CENTER + 1024, 7: DXL_CENTER}}
    return _FakeSyncRead


def _opened_pub() -> DynamixelPublisher:
    pub = DynamixelPublisher(
        port="FAKE",
        baud=1_000_000,
        servos={"r_shoulder_pitch": ServoSpec(1, "MX-64"), "r_wrist_pitch": ServoSpec(7, "XL430")},
        directions={"r_shoulder_pitch": JointDirection(), "r_wrist_pitch": JointDirection()},
    )
    # Simulate an opened port without touching hardware.
    pub._port_handler = object()  # noqa: SLF001
    pub._packet_handler = _FakePacketHandler()  # noqa: SLF001
    return pub


class _FakePacketHandler:
    def getTxRxResult(self, rc: int) -> str:  # noqa: N802 - SDK naming
        return f"[TxRxResult] fake comm error {rc}"


def test_unit_to_angle_inverse_and_signed() -> None:
    assert dxl_unit_to_angle_rad(DXL_CENTER) == 0.0
    assert dxl_unit_to_angle_rad(DXL_CENTER + 1024) == pytest.approx(math.pi / 2)
    assert dxl_unit_to_angle_rad(0xFFFFFFFF) == pytest.approx((-1 - DXL_CENTER) * 2 * math.pi / 4096)


def test_current_joint_state_reads_all(fake_sdk: type[_FakeSyncRead]) -> None:
    state = _opened_pub().current_joint_state()
    assert state["r_shoulder_pitch"] == pytest.approx(math.pi / 2)
    assert state["r_wrist_pitch"] == 0.0


def test_current_joint_state_closed_port_is_empty() -> None:
    pub = DynamixelPublisher(port="FAKE", baud=1, servos={"j": ServoSpec(1, "MX-64")},
                             directions={"j": JointDirection()})
    assert pub.current_joint_state() == {}


@pytest.mark.parametrize(
    "behaviour",
    [{"rc": -1001}, {"add_fail": (7,)}, {"unavailable": (1,)}, {"raise": True}],
)
def test_current_joint_state_any_failure_is_empty(
    fake_sdk: type[_FakeSyncRead], behaviour: dict
) -> None:
    fake_sdk.behaviour.update(behaviour)
    assert _opened_pub().current_joint_state() == {}



def test_current_joint_state_logs_failing_id_and_comm_string(
    fake_sdk: type[_FakeSyncRead], caplog: pytest.LogCaptureFixture
) -> None:
    import logging

    pub = _opened_pub()
    fake_sdk.behaviour.update({"unavailable": (7,)})
    with caplog.at_level(logging.ERROR):
        assert pub.current_joint_state() == {}
        assert pub.current_joint_state() == {}  # second failure: rate-limited
    msgs = [r.getMessage() for r in caplog.records if "present-position" in r.getMessage()]
    assert len(msgs) == 1 and "id=7" in msgs[0] and "r_wrist_pitch" in msgs[0]

    caplog.clear()
    pub2 = _opened_pub()
    fake_sdk.behaviour = {"data": {1: DXL_CENTER, 7: DXL_CENTER}, "rc": -3001}
    with caplog.at_level(logging.ERROR):
        assert pub2.current_joint_state() == {}
    assert any("fake comm error -3001" in r.getMessage() for r in caplog.records)



def test_direction_table_required_for_every_servo() -> None:
    with pytest.raises(ValueError, match="missing servo joint"):
        DynamixelPublisher(port="FAKE", baud=1, servos={"j": ServoSpec(1, "MX-64")},
                           directions={})
    with pytest.raises(ValueError):
        JointDirection(sign=2.0)


def test_direction_table_applied_to_goal_and_feedback(fake_sdk: type[_FakeSyncRead]) -> None:
    d = JointDirection(sign=-1.0, zero_offset_rad=0.25, min_rad=-1.0, max_rad=1.0)
    assert d.to_servo(0.5) == pytest.approx(-0.5 + 0.25)
    assert d.to_servo(3.0) == pytest.approx(-1.0 + 0.25)  # clamped to max_rad first
    assert d.to_model(d.to_servo(0.3)) == pytest.approx(0.3)
    pub = DynamixelPublisher(
        port="FAKE", baud=1,
        servos={"r_shoulder_pitch": ServoSpec(1, "MX-64"), "r_wrist_pitch": ServoSpec(7, "XL430")},
        directions={"r_shoulder_pitch": d, "r_wrist_pitch": JointDirection()},
    )
    pub._port_handler = object()  # noqa: SLF001
    pub._packet_handler = _FakePacketHandler()  # noqa: SLF001
    state = pub.current_joint_state()  # servo id 1 at +pi/2
    assert state["r_shoulder_pitch"] == pytest.approx(-(math.pi / 2 - 0.25))


def test_shipped_direction_table_covers_servos_and_is_flagged_unvalidated() -> None:
    from core.config import load_config

    dxl = load_config("config/ubp.yaml")["publisher"]["dynamixel"]
    table = build_directions_from_config(dxl["joint_directions"]["joints"])
    assert set(dxl["servos"]) <= set(table)
    assert dxl["joint_directions"]["validated"] is False  # placeholder until bench-tested
