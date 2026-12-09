"""Dynamixel publisher 단위 테스트 (실 서보 없이).

`angle_rad_to_dxl_unit` 변환 정확성 + ServoSpec 빌드 헬퍼 검증.
실제 USB-RS485 통신은 테스트 안 함 (하드웨어 필요).
"""

from __future__ import annotations

import math
import sys
import types

import pytest

from core.types import JointCommand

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


# ------------------------------------------------- hw-safety F-C / F-D (fake bus)
class _Bus:
    """Fake SDK bus with a per-servo register model. Records goal sync writes,
    torque writes and 4-byte writes in call order (reads are not recorded)."""

    def __init__(self, present: dict[int, int], torque_rc: int = COMM_SUCCESS,
                 write_rc: int = COMM_SUCCESS) -> None:
        self.present, self.torque_rc, self.write_rc = present, torque_rc, write_rc
        self.events: list[tuple] = []
        self.goal: dict[int, int] = {i: 0 for i in present}  # stale Goal register
        self.torque: dict[int, int] = {i: 0 for i in present}
        self.hw_error: dict[int, int] = {}
        self.drive_mode: dict[int, int] = {}
        self.operating_mode: dict[int, int] = {}  # addr 11; missing -> 3 (position)
        self.torque_fail_ids: set[int] = set()
        self.drop_goal_write = False  # sync write "succeeds" but servos never latch it
        self.goal_offset = 0  # Goal readback differs from what was written
        self.goal_read_rc = COMM_SUCCESS
        self.present_rc = COMM_SUCCESS
        self.read1_rc: dict[tuple[int, int], int] = {}  # (id, addr) -> rc
        self.read1_err: dict[tuple[int, int], int] = {}  # (id, addr) -> status err byte
        self.write4_rc = COMM_SUCCESS
        self.closed = False


def _bus_sdk(monkeypatch: pytest.MonkeyPatch, bus: _Bus) -> None:
    from publisher.dynamixel_publisher import ADDR_GOAL_POSITION

    class SyncRead:
        def __init__(self, port, packet, addr, length) -> None:
            self.addr = addr
            self.ids: list[int] = []

        def addParam(self, i):  # noqa: N802
            self.ids.append(i)
            return True

        def txRxPacket(self):  # noqa: N802
            return bus.goal_read_rc if self.addr == ADDR_GOAL_POSITION else bus.present_rc

        def isAvailable(self, i, a, n):  # noqa: N802
            return i in bus.present

        def getData(self, i, a, n):  # noqa: N802
            if a == ADDR_GOAL_POSITION:
                return bus.goal[i] + bus.goal_offset
            return bus.present[i]

    class SyncWrite:
        def __init__(self, *a) -> None:
            self.params: dict[int, int] = {}

        def clearParam(self):  # noqa: N802
            self.params = {}

        def addParam(self, i, data):  # noqa: N802
            self.params[i] = int.from_bytes(bytes(data), "little")
            return True

        def txPacket(self):  # noqa: N802
            bus.events.append(("goal", dict(self.params)))
            if bus.write_rc == COMM_SUCCESS and not bus.drop_goal_write:
                bus.goal.update(self.params)
            return bus.write_rc

    class Port:
        def __init__(self, name) -> None: ...
        def openPort(self):  # noqa: N802
            return True
        def setBaudRate(self, b):  # noqa: N802
            return True
        def closePort(self):  # noqa: N802
            bus.closed = True

    class Packet:
        def __init__(self, proto) -> None: ...
        def write1ByteTxRx(self, port, i, addr, val):  # noqa: N802
            bus.events.append(("torque", i, val))
            if val == 1 and (bus.torque_rc != COMM_SUCCESS or i in bus.torque_fail_ids):
                return (bus.torque_rc if bus.torque_rc != COMM_SUCCESS else -1001), 0
            bus.torque[i] = val
            return COMM_SUCCESS, 0
        def write4ByteTxRx(self, port, i, addr, val):  # noqa: N802
            bus.events.append(("write4", i, addr, val))
            return bus.write4_rc, 0
        def read1ByteTxRx(self, port, i, addr):  # noqa: N802
            from publisher.dynamixel_publisher import (
                ADDR_DRIVE_MODE, ADDR_HARDWARE_ERROR_STATUS, ADDR_TORQUE_ENABLE)
            value = {ADDR_TORQUE_ENABLE: bus.torque.get(i, 0),
                     ADDR_HARDWARE_ERROR_STATUS: bus.hw_error.get(i, 0),
                     ADDR_DRIVE_MODE: bus.drive_mode.get(i, 0),
                     11: bus.operating_mode.get(i, 3)}[addr]
            return value, bus.read1_rc.get((i, addr), COMM_SUCCESS), bus.read1_err.get((i, addr), 0)
        def getTxRxResult(self, rc):  # noqa: N802
            return f"rc{rc}"

    mod = types.ModuleType("dynamixel_sdk")
    mod.COMM_SUCCESS = COMM_SUCCESS  # type: ignore[attr-defined]
    mod.GroupSyncRead, mod.GroupSyncWrite = SyncRead, SyncWrite  # type: ignore[attr-defined]
    mod.PortHandler, mod.PacketHandler = Port, Packet  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "dynamixel_sdk", mod)


def _pub(**kw) -> DynamixelPublisher:
    args = dict(port="FAKE", baud=1, servos={"a": ServoSpec(1, "MX-64"), "b": ServoSpec(2, "MX-28")},
                directions={"a": JointDirection(), "b": JointDirection()}, rate_hz=50,
                profile_velocity=150, profile_acceleration=100)
    args.update(kw)
    return DynamixelPublisher(**args)


def test_teleop_refused_unless_directions_validated(monkeypatch: pytest.MonkeyPatch) -> None:
    _bus_sdk(monkeypatch, _Bus({1: DXL_CENTER, 2: DXL_CENTER}))
    with pytest.raises(RuntimeError, match="refusing to start DYNAMIXEL teleop"):
        _pub().start()
    jog = _pub(mode="jog", jog_joint="a")
    jog.start()  # bench jog is allowed with an unvalidated table
    jog.stop()
    with pytest.raises(ValueError, match="jog_joint"):
        _pub(mode="jog", jog_joint="zz")


def test_direction_table_validated_against_units_and_mechanical_limits() -> None:
    from publisher.dynamixel_publisher import validate_directions

    with pytest.raises(ValueError, match="outside 0..4095"):
        _pub(directions={"a": JointDirection(zero_offset_rad=1.0), "b": JointDirection()})
    with pytest.raises(ValueError, match="not inside mechanical_limits"):
        _pub(mechanical_limits={"a": (-1.0, 1.0), "b": (-3.14, 3.14)})
    with pytest.raises(ValueError, match="no filter.mechanical_limits entry"):
        _pub(mechanical_limits={"a": (-3.14, 3.14)})
    validate_directions({"a": JointDirection(sign=-1.0, zero_offset_rad=0.5, min_rad=-2.0, max_rad=2.0)},
                        {"a": (-2.5, 2.5)})
    from core.config import load_config

    cfg = load_config("config/ubp.yaml")  # the shipped table passes the startup check
    dxl = cfg["publisher"]["dynamixel"]
    validate_directions(build_directions_from_config(dxl["joint_directions"]["joints"]),
                        {j: tuple(v) for j, v in cfg["filter"]["mechanical_limits"].items()})


def test_start_writes_present_as_goal_before_torque_enable(monkeypatch: pytest.MonkeyPatch) -> None:
    bus = _Bus({1: DXL_CENTER + 300, 2: DXL_CENTER - 100})
    _bus_sdk(monkeypatch, bus)
    pub = _pub(directions_validated=True)
    pub._open()  # noqa: SLF001 - start sequence without the worker thread
    first_torque = next(i for i, e in enumerate(bus.events) if e[0] == "torque")
    assert bus.events[0] == ("goal", {1: DXL_CENTER + 300, 2: DXL_CENTER - 100})
    assert first_torque > 0
    # a never-commanded servo (b) is held at its present position
    pub._emit(JointCommand(timestamp=0.0, positions={"a": 0.0}, source_frame_ts=0.0))  # noqa: SLF001
    assert bus.events[-1] == ("goal", {1: DXL_CENTER, 2: DXL_CENTER - 100})


def test_torque_and_goal_write_failures_fault(monkeypatch: pytest.MonkeyPatch) -> None:
    from publisher.dynamixel_publisher import DynamixelFault

    _bus_sdk(monkeypatch, _Bus({1: DXL_CENTER, 2: DXL_CENTER}, torque_rc=-1001))
    pub = _pub(directions_validated=True)
    with pytest.raises(DynamixelFault, match="torque enable failed"):
        pub.start()
    assert pub.faulted
    bus = _Bus({1: DXL_CENTER, 2: DXL_CENTER})
    _bus_sdk(monkeypatch, bus)
    pub = _pub(directions_validated=True)
    pub._open()  # noqa: SLF001
    bus.write_rc = -3001
    with pytest.raises(DynamixelFault, match="goal sync write failed"):
        pub._emit(JointCommand(timestamp=0.0, positions={"a": 0.1}, source_frame_ts=0.0))  # noqa: SLF001
    _bus_sdk(monkeypatch, _Bus({1: DXL_CENTER}))  # servo 2 does not answer
    with pytest.raises(Exception, match="present-position read failed"):
        _pub(directions_validated=True)._open()  # noqa: SLF001


def test_jog_mode_window_rate_and_other_joints_held(monkeypatch: pytest.MonkeyPatch) -> None:
    from publisher.dynamixel_publisher import JOG_LIMIT_RAD, DynamixelFault

    bus = _Bus({1: DXL_CENTER, 2: DXL_CENTER + 500})
    _bus_sdk(monkeypatch, bus)
    pub = _pub(mode="jog", jog_joint="a")
    pub._open()  # noqa: SLF001
    t = [100.0]
    monkeypatch.setattr("publisher.dynamixel_publisher.time.monotonic", lambda: t[0])
    vals = []
    for _ in range(200):  # 2 s at 100 Hz asking for +1 rad on a and -1 rad on b
        t[0] += 0.01
        pub._emit(JointCommand(timestamp=t[0], positions={"a": 1.0, "b": -1.0}, source_frame_ts=0.0))  # noqa: SLF001
        goal = bus.events[-1][1]
        assert goal[2] == DXL_CENTER + 500  # b never moves in jog mode
        vals.append(dxl_unit_to_angle_rad(goal[1]))
    steps = [abs(b - a) for a, b in zip(vals, vals[1:])]
    assert max(steps) <= 0.3 * 0.01 + 2 * math.pi / 4096  # <= 0.3 rad/s (+1 unit rounding)
    assert vals[-1] == pytest.approx(JOG_LIMIT_RAD, abs=2 * math.pi / 4096)  # clamped to the window
    _bus_sdk(monkeypatch, _Bus({1: DXL_CENTER + 400, 2: DXL_CENTER}))  # a at +0.61 rad
    with pytest.raises(DynamixelFault, match="outside the"):
        _pub(mode="jog", jog_joint="a")._open()  # noqa: SLF001


# ------------------------------------------- hw-safety review rr3 (fake bus only)
def _three_servo_pub(**kw) -> DynamixelPublisher:
    return _pub(servos={"a": ServoSpec(1, "MX-64"), "b": ServoSpec(2, "MX-28"),
                        "c": ServoSpec(3, "XL430")},
                directions={"a": JointDirection(), "b": JointDirection(), "c": JointDirection()},
                directions_validated=True, **kw)


def _torque_writes(bus: _Bus, val: int) -> list[int]:
    return [e[1] for e in bus.events if e[0] == "torque" and e[2] == val]


def test_partial_torque_enable_failure_rolls_back_exactly_this_starts_servos(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from publisher.dynamixel_publisher import DynamixelFault

    bus = _Bus({1: DXL_CENTER, 2: DXL_CENTER, 3: DXL_CENTER})
    bus.torque[1] = 1  # left holding by a previous on_exit=hold session: not ours
    bus.torque_fail_ids = {3}
    _bus_sdk(monkeypatch, bus)
    pub = _three_servo_pub()
    with pytest.raises(DynamixelFault, match="torque enable failed for c"):
        pub.start()
    assert pub.faulted
    assert _torque_writes(bus, 1) == [2, 3]  # 1 was already on: not re-enabled
    assert _torque_writes(bus, 0) == [3, 2]  # rollback, reverse order, incl. the failed one
    assert bus.torque == {1: 1, 2: 0, 3: 0}
    assert bus.closed and pub._port_handler is None  # noqa: SLF001
    pub.stop()  # harmless after a failed start (port closed, nothing written)
    assert _torque_writes(bus, 0) == [3, 2]


def test_goal_readback_mismatch_or_failure_refuses_torque(monkeypatch: pytest.MonkeyPatch) -> None:
    from publisher.dynamixel_publisher import DynamixelFault

    for setup, match in (
        (lambda b: setattr(b, "goal_offset", 10), "goal != present"),
        (lambda b: setattr(b, "drop_goal_write", True), "goal != present"),  # stale register 0
        (lambda b: setattr(b, "goal_read_rc", -3001), "goal-position readback failed"),
    ):
        bus = _Bus({1: DXL_CENTER + 300, 2: DXL_CENTER - 100})
        setup(bus)
        _bus_sdk(monkeypatch, bus)
        pub = _pub(directions_validated=True)
        with pytest.raises(DynamixelFault, match=match):
            pub.start()
        assert _torque_writes(bus, 1) == [] and bus.torque == {1: 0, 2: 0}
        assert bus.closed
    # within tolerance (+-2 units) is accepted
    bus = _Bus({1: DXL_CENTER, 2: DXL_CENTER})
    bus.goal_offset = 2
    _bus_sdk(monkeypatch, bus)
    pub = _pub(directions_validated=True)
    pub.start()
    pub.stop()
    assert _torque_writes(bus, 1) == [1, 2]


def test_profile_velocity_acceleration_written_before_torque_and_required(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from publisher.dynamixel_publisher import (
        ADDR_PROFILE_ACCELERATION, ADDR_PROFILE_VELOCITY, DynamixelFault)

    bus = _Bus({1: DXL_CENTER, 2: DXL_CENTER})
    _bus_sdk(monkeypatch, bus)
    pub = _pub(directions_validated=True)
    pub._open()  # noqa: SLF001
    w4 = [(e[1], e[2], e[3]) for e in bus.events if e[0] == "write4"]
    assert sorted(w4) == sorted([(1, ADDR_PROFILE_ACCELERATION, 100), (2, ADDR_PROFILE_ACCELERATION, 100),
                                 (1, ADDR_PROFILE_VELOCITY, 150), (2, ADDR_PROFILE_VELOCITY, 150)])
    last_w4 = max(i for i, e in enumerate(bus.events) if e[0] == "write4")
    first_torque = min(i for i, e in enumerate(bus.events) if e[0] == "torque")
    assert last_w4 < first_torque
    # unset -> refused before anything is written
    bus = _Bus({1: DXL_CENTER, 2: DXL_CENTER})
    _bus_sdk(monkeypatch, bus)
    with pytest.raises(DynamixelFault, match="profile_velocity / profile_acceleration not set"):
        _pub(directions_validated=True, profile_velocity=None).start()
    assert bus.events == []
    # 0 (= unlimited on the servo) / out of range / non-int refused at construction
    for bad in (0, -1, 40000, 1.5, True):
        with pytest.raises(ValueError, match="profile_velocity"):
            _pub(profile_velocity=bad)
    # a failed (status-checked) profile write refuses torque
    bus = _Bus({1: DXL_CENTER, 2: DXL_CENTER})
    bus.write4_rc = -3001
    _bus_sdk(monkeypatch, bus)
    with pytest.raises(DynamixelFault, match="profile acceleration write failed"):
        _pub(directions_validated=True).start()
    assert _torque_writes(bus, 1) == []


def test_start_refused_on_hardware_error_time_based_profile_or_unknown_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from publisher.dynamixel_publisher import ADDR_HARDWARE_ERROR_STATUS, DynamixelFault

    for setup, match in (
        (lambda b: b.hw_error.update({2: 0x20}), r"Hardware Error Status 0x20 \(overload\) at start"),
        (lambda b: b.read1_err.update({(1, ADDR_HARDWARE_ERROR_STATUS): 0x80}), "alert bit"),
        (lambda b: b.read1_rc.update({(2, ADDR_HARDWARE_ERROR_STATUS): -3001}), "read of addr 70"),
        (lambda b: b.drive_mode.update({1: 0x04}), "time-based"),
    ):
        bus = _Bus({1: DXL_CENTER, 2: DXL_CENTER})
        setup(bus)
        _bus_sdk(monkeypatch, bus)
        with pytest.raises(DynamixelFault, match=match):
            _pub(directions_validated=True).start()
        assert bus.events == []  # nothing written to any servo
    with pytest.raises(ValueError, match="unsupported dynamixel model"):
        _pub(servos={"a": ServoSpec(1, "AX-12"), "b": ServoSpec(2, "MX-28")})


def _ticking(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    t = [100.0]
    monkeypatch.setattr("publisher.dynamixel_publisher.time.monotonic", lambda: t[0])
    return t


def _cmd(**pos: float) -> JointCommand:
    return JointCommand(timestamp=0.0, positions=dict(pos), source_frame_ts=0.0)


def test_hardware_error_bit_during_operation_faults_and_estops(monkeypatch: pytest.MonkeyPatch) -> None:
    from core.safety import SafetyConfig, SafetyLayer
    from publisher.dynamixel_publisher import ADDR_HARDWARE_ERROR_STATUS, DynamixelFault

    bus = _Bus({1: DXL_CENTER, 2: DXL_CENTER})
    _bus_sdk(monkeypatch, bus)
    pub = _pub(directions_validated=True, hw_error_check_hz=5.0)
    pub._open()  # noqa: SLF001
    t = _ticking(monkeypatch)
    safety = SafetyLayer(publisher=pub, config=SafetyConfig(watchdog_thread=False,
                                                            allow_without_deadman=True))
    for _ in range(50):  # 0.5 s healthy at 100 Hz
        t[0] += 0.01
        pub._emit(_cmd(a=0.0))  # noqa: SLF001
    assert not pub.faulted
    bus.hw_error[2] = 0x20  # overload on servo b
    with pytest.raises(DynamixelFault, match=r"b \(id=2\): Hardware Error Status 0x20"):
        for _ in range(100):  # one full sweep takes 1/5 s
            t[0] += 0.01
            pub._emit(_cmd(a=0.0))  # noqa: SLF001
    assert pub.faulted
    safety.watchdog_tick()
    assert safety.estopped
    with pytest.raises(DynamixelFault):  # stays faulted: no more goal writes
        pub._emit(_cmd(a=0.0))  # noqa: SLF001
    # alert bit in the status packet alone (status register read 0) also faults
    bus = _Bus({1: DXL_CENTER, 2: DXL_CENTER})
    _bus_sdk(monkeypatch, bus)
    pub = _pub(directions_validated=True)
    pub._open()  # noqa: SLF001
    bus.read1_err[(1, ADDR_HARDWARE_ERROR_STATUS)] = 0x80
    with pytest.raises(DynamixelFault, match="Hardware Error Status"):
        for _ in range(100):
            t[0] += 0.01
            pub._emit(_cmd(a=0.0))  # noqa: SLF001


def test_hardware_status_polling_is_rate_limited_one_read_per_tick(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bus = _Bus({1: DXL_CENTER, 2: DXL_CENTER})
    _bus_sdk(monkeypatch, bus)
    reads: list[int] = []
    pub = _pub(directions_validated=True, hw_error_check_hz=4.0)
    pub._open()  # noqa: SLF001
    orig = pub._packet_handler.read1ByteTxRx  # noqa: SLF001

    def counting(port, i, addr):
        reads.append(i)
        return orig(port, i, addr)

    pub._packet_handler.read1ByteTxRx = counting  # noqa: SLF001
    t = _ticking(monkeypatch)
    for _ in range(100):  # 1 s at 100 Hz
        t[0] += 0.01
        before = len(reads)
        pub._emit(_cmd(a=0.0))  # noqa: SLF001
        assert len(reads) - before <= 1
    assert 7 <= len(reads) <= 9  # 4 Hz sweep x 2 servos = 8 reads/s
    assert set(reads) == {1, 2}


def test_consecutive_read_failures_fault(monkeypatch: pytest.MonkeyPatch) -> None:
    from publisher.dynamixel_publisher import ADDR_HARDWARE_ERROR_STATUS, DynamixelFault

    # Hardware Error Status reads of ONE servo failing (the other answers fine).
    bus = _Bus({1: DXL_CENTER, 2: DXL_CENTER})
    _bus_sdk(monkeypatch, bus)
    pub = _pub(directions_validated=True, read_fail_limit=3)
    pub._open()  # noqa: SLF001
    t = _ticking(monkeypatch)
    bus.read1_rc[(2, ADDR_HARDWARE_ERROR_STATUS)] = -3001
    n = 0
    with pytest.raises(DynamixelFault, match=r"b \(id=2\): 3 consecutive"):
        for n in range(1, 200):
            t[0] += 0.01
            pub._emit(_cmd(a=0.0))  # noqa: SLF001
    assert pub.faulted and n > 10  # not on the first failure

    # Present Position reads (current_joint_state): N consecutive -> faulted;
    # a success in between resets the count.
    bus = _Bus({1: DXL_CENTER, 2: DXL_CENTER})
    _bus_sdk(monkeypatch, bus)
    pub = _pub(directions_validated=True, read_fail_limit=3)
    pub._open()  # noqa: SLF001
    bus.present_rc = -3001
    assert pub.current_joint_state() == {} and pub.current_joint_state() == {}
    bus.present_rc = COMM_SUCCESS
    assert pub.current_joint_state() != {}
    bus.present_rc = -3001
    assert pub.current_joint_state() == {} and pub.current_joint_state() == {}
    assert not pub.faulted
    assert pub.current_joint_state() == {}
    assert pub.faulted
    with pytest.raises(DynamixelFault, match="3 consecutive present-position read failures"):
        pub._emit(_cmd(a=0.0))  # noqa: SLF001


def test_on_exit_hold_keeps_torque_and_logs_loudly(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import logging

    bus = _Bus({1: DXL_CENTER, 2: DXL_CENTER})
    _bus_sdk(monkeypatch, bus)
    pub = _pub(directions_validated=True)  # default on_exit = hold
    pub.start()
    with caplog.at_level(logging.CRITICAL):
        pub.stop()
    assert _torque_writes(bus, 0) == [] and bus.torque == {1: 1, 2: 1}
    assert bus.closed
    assert any("on_exit=hold" in r.getMessage() and "STIFF" in r.getMessage()
               and "hardware E-stop" in r.getMessage() for r in caplog.records)
    with pytest.raises(ValueError, match="on_exit"):
        _pub(on_exit="limp")


def test_on_exit_release_turns_torque_off_unless_estop_or_fault(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import logging

    bus = _Bus({1: DXL_CENTER, 2: DXL_CENTER})
    _bus_sdk(monkeypatch, bus)
    pub = _pub(directions_validated=True, on_exit="release")
    pub.start()
    with caplog.at_level(logging.WARNING):
        pub.stop()
    assert sorted(_torque_writes(bus, 0)) == [1, 2] and bus.torque == {1: 0, 2: 0}
    assert any("on_exit=release" in r.getMessage() and "DROP" in r.getMessage()
               for r in caplog.records)

    # after an E-stop (SafetyLayer calls on_estop) -> never released
    bus = _Bus({1: DXL_CENTER, 2: DXL_CENTER})
    _bus_sdk(monkeypatch, bus)
    pub = _pub(directions_validated=True, on_exit="release")
    pub.start()
    pub.on_estop()
    pub.stop()
    assert _torque_writes(bus, 0) == [] and bus.torque == {1: 1, 2: 1}

    # after a fault -> never released
    bus = _Bus({1: DXL_CENTER, 2: DXL_CENTER})
    _bus_sdk(monkeypatch, bus)
    pub = _pub(directions_validated=True, on_exit="release")
    pub.start()
    pub._latch_fault("test fault")  # noqa: SLF001
    pub.stop()
    assert _torque_writes(bus, 0) == [] and bus.torque == {1: 1, 2: 1}


def test_estop_via_safety_layer_marks_publisher_hold(monkeypatch: pytest.MonkeyPatch) -> None:
    from core.safety import SafetyConfig, SafetyLayer

    bus = _Bus({1: DXL_CENTER, 2: DXL_CENTER})
    _bus_sdk(monkeypatch, bus)
    pub = _pub(directions_validated=True, on_exit="release")
    safety = SafetyLayer(publisher=pub, config=SafetyConfig(watchdog_thread=False,
                                                            allow_without_deadman=True))
    safety.start()
    safety.trigger_estop("test")
    safety.stop()
    assert _torque_writes(bus, 0) == [] and bus.torque == {1: 1, 2: 1}


def test_jog_script_target_within_jog_window_and_speed() -> None:
    from publisher.dynamixel_publisher import (
        JOG_LIMIT_RAD, JOG_MAX_VELOCITY_RAD_S, jog_script_target)

    dt = 0.001
    vals = [jog_script_target(k * dt) for k in range(10_000)]
    assert max(abs(v) for v in vals) <= min(0.2, JOG_LIMIT_RAD)
    assert max(abs(b - a) / dt for a, b in zip(vals, vals[1:])) <= min(0.3, JOG_MAX_VELOCITY_RAD_S)


# ----------------------------------------------------------- app/main.py gates
def test_hardware_publisher_refused_without_deadman(fake_key_state_platform: None) -> None:
    from app.main import DeadmanRequiredError, check_deadman_policy, run

    for kind, jog in (("dynamixel", None), ("dynamixel", "a"), ("udp", None)):
        with pytest.raises(DeadmanRequiredError, match="--deadman"):
            # refused before the config is even read / any device is opened
            run(config_path="does/not/exist.yaml", tracker_kind="realsense",
                publisher_kind=kind, require_deadman=False, dxl_jog=jog)
    check_deadman_policy("dynamixel", True)
    for sim in ("mock", "mujoco", "pybullet"):
        check_deadman_policy(sim, False)


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["--publisher", "dynamixel"], "--deadman is required"),
        (["--publisher", "dynamixel", "--dxl-jog", "r_elbow"], "--deadman is required"),
        (["--publisher", "dynamixel", "--allow-no-deadman"], "--allow-no-deadman is simulator-only"),
        (["--publisher", "dynamixel", "--deadman", "--allow-no-deadman"],
         "--allow-no-deadman is simulator-only"),
        (["--publisher", "udp"], "--deadman is required"),
        # sim without deadman needs the explicit flag
        (["--publisher", "mock"], "no deadman: pass --deadman"),
        (["--publisher", "dynamixel", "--deadman", "--dxl-jog-scripted"],
         "--dxl-jog-scripted requires --dxl-jog JOINT"),
    ],
)
def test_cli_refuses_unsafe_deadman_combinations(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], argv: list[str],
    expected: str,
) -> None:
    import app.main as app_main

    def boom(**kw):
        raise AssertionError("run() must not be reached")

    monkeypatch.setattr(app_main, "run", boom)
    # A valid replay: the only refusal left is the one under test (not the
    # mock tracker's missing-replay parser error).
    monkeypatch.setattr(sys, "argv", ["main", "--config", "config/ubp.yaml", *argv,
                                      "--replay", "tests/fixtures/tpose.jsonl"])
    with pytest.raises(SystemExit) as exc:
        app_main.main()
    assert exc.value.code == 2
    assert expected in capsys.readouterr().err


def test_cli_allows_sim_with_explicit_allow_no_deadman(monkeypatch: pytest.MonkeyPatch) -> None:
    import app.main as app_main

    got: dict = {}
    monkeypatch.setattr(app_main, "run", lambda **kw: got.update(kw))
    monkeypatch.setattr(sys, "argv", ["main", "--config", "config/ubp.yaml", "--publisher", "mock",
                                      "--allow-no-deadman", "--replay", "tests/fixtures/tpose.jsonl"])
    app_main.main()
    assert got["publisher_kind"] == "mock" and got["require_deadman"] is False
    monkeypatch.setattr(sys, "argv", ["main", "--config", "config/ubp.yaml", "--publisher",
                                      "dynamixel", "--deadman", "--dxl-jog", "r_elbow",
                                      "--dxl-jog-scripted"])
    app_main.main()
    assert got["require_deadman"] is True and got["dxl_jog_scripted"] is True


def test_failed_publisher_start_still_stops_tracker_and_publisher(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.main as app_main

    calls: list[str] = []

    class Tracker:
        def start(self):
            calls.append("tracker.start")

        def stop(self):
            calls.append("tracker.stop")

        def stream(self):
            return iter(())

    class FailingPublisher:
        faulted = False

        def start(self):
            calls.append("pub.start")
            raise RuntimeError("torque enable failed (fake)")

        def stop(self):
            calls.append("pub.stop")

        def set_target(self, c):
            raise AssertionError("nothing may be sent")

        def current(self):
            return None

    monkeypatch.setattr(app_main, "_build_tracker", lambda *a: Tracker())
    monkeypatch.setattr(app_main, "_build_publisher", lambda *a: FailingPublisher())
    with pytest.raises(RuntimeError, match="torque enable failed"):
        app_main.run(config_path=app_main.Path("config/default.yaml"), tracker_kind="mock",
                     publisher_kind="mock", duration_s=1.0,
                     replay=app_main.Path("tests/fixtures/tpose.jsonl"))
    assert calls == ["tracker.start", "pub.start", "pub.stop", "tracker.stop"]


def test_build_publisher_reads_backstop_and_exit_config() -> None:
    from app.main import _build_publisher, _load_config

    cfg = _load_config("config/ubp.yaml")
    pub = _build_publisher(cfg, "dynamixel")
    assert pub._profile_velocity == 150 and pub._profile_acceleration == 100  # noqa: SLF001
    assert pub._on_exit == "hold" and pub._read_fail_limit == 3  # noqa: SLF001
    assert pub._port_handler is None  # noqa: SLF001 - construction opens nothing
    del cfg["publisher"]["dynamixel"]["profile_velocity"]
    assert _build_publisher(cfg, "dynamixel")._profile_velocity is None  # noqa: SLF001 - start refuses


def test_scripted_jog_loop_commands_only_the_jog_joint() -> None:
    from app.main import _run_jog_scripted

    t = [0.0]
    events: list = []

    class FakeSafety:
        estopped = False

        def start(self):
            events.append("start")

        def stop(self):
            events.append("stop")

        def update(self, cmd, conf):
            events.append((dict(cmd.positions), conf))

    out = _run_jog_scripted(FakeSafety(), None, "r", "r_elbow", 0.01, 2.0,
                            clock=lambda: t[0], sleep=lambda d: t.__setitem__(0, t[0] + d))
    cmds = [e for e in events if isinstance(e, tuple)]
    assert events[0] == "start" and events[-1] == "stop"
    assert 190 <= len(cmds) <= 202 and out["frames"] == len(cmds)
    assert all(set(p) == {"r_elbow"} and abs(p["r_elbow"]) <= 0.15 and c == 1.0 for p, c in cmds)


# -------------------------------- follow-up: Drive Mode Reverse, HW error bits
def test_drive_mode_reverse_bit_must_match_declared_servo_reverse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from publisher.dynamixel_publisher import DynamixelFault

    # servo-side reverse set but not declared -> refused, nothing written
    bus = _Bus({1: DXL_CENTER, 2: DXL_CENTER})
    bus.drive_mode[2] = 0x01
    _bus_sdk(monkeypatch, bus)
    with pytest.raises(DynamixelFault, match=r"b \(id=2\).*Reverse bit is 1.*servo_reverse is false"):
        _pub(directions_validated=True).start()
    assert bus.events == []
    # declared reverse but the servo is not reversed -> refused
    bus = _Bus({1: DXL_CENTER, 2: DXL_CENTER})
    _bus_sdk(monkeypatch, bus)
    with pytest.raises(DynamixelFault, match=r"a \(id=1\).*Reverse bit is 0.*servo_reverse is true"):
        _pub(directions_validated=True, servo_reverse={"a": True}).start()
    assert bus.events == []
    # declared and matching -> starts
    bus = _Bus({1: DXL_CENTER, 2: DXL_CENTER})
    bus.drive_mode[1] = 0x01
    _bus_sdk(monkeypatch, bus)
    pub = _pub(directions_validated=True, servo_reverse={"a": True, "b": False})
    pub.start()
    pub.stop()
    assert _torque_writes(bus, 1) == [1, 2]
    with pytest.raises(ValueError, match="non-servo joint"):
        _pub(servo_reverse={"zz": True})


def test_servo_reverse_from_config_defaults_false_and_requires_bool() -> None:
    from core.config import load_config
    from publisher.dynamixel_publisher import build_servo_reverse_from_config

    assert build_servo_reverse_from_config({"a": {"sign": 1}, "b": {"sign": 1, "servo_reverse": True}}) \
        == {"a": False, "b": True}
    with pytest.raises(ValueError, match="servo_reverse must be true/false"):
        build_servo_reverse_from_config({"a": {"servo_reverse": "yes"}})
    dxl = load_config("config/ubp.yaml")["publisher"]["dynamixel"]
    shipped = build_servo_reverse_from_config(dxl["joint_directions"]["joints"])
    assert set(dxl["servos"]) <= set(shipped) and not any(shipped.values())


@pytest.mark.parametrize("status", [0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x21])
def test_any_nonzero_hardware_error_status_faults(monkeypatch: pytest.MonkeyPatch, status: int) -> None:
    from publisher.dynamixel_publisher import DynamixelFault

    # at start
    bus = _Bus({1: DXL_CENTER, 2: DXL_CENTER})
    bus.hw_error[1] = status
    _bus_sdk(monkeypatch, bus)
    with pytest.raises(DynamixelFault, match=f"Hardware Error Status 0x{status:02x}"):
        _pub(directions_validated=True).start()
    assert bus.events == []
    # during operation (bits never decoded for the decision)
    bus = _Bus({1: DXL_CENTER, 2: DXL_CENTER})
    _bus_sdk(monkeypatch, bus)
    pub = _pub(directions_validated=True)
    pub._open()  # noqa: SLF001
    t = _ticking(monkeypatch)
    bus.hw_error[2] = status
    with pytest.raises(DynamixelFault, match=f"Hardware Error Status 0x{status:02x}"):
        for _ in range(100):
            t[0] += 0.01
            pub._emit(_cmd(a=0.0))  # noqa: SLF001
    assert pub.faulted


def test_describe_hw_error_uses_table_bits() -> None:
    from publisher.dynamixel_publisher import describe_hw_error

    assert describe_hw_error(0x01) == "input voltage"
    assert describe_hw_error(0x04) == "overheating"
    assert describe_hw_error(0x08) == "motor encoder"
    assert describe_hw_error(0x10) == "electrical shock"
    assert describe_hw_error(0x20) == "overload"
    assert describe_hw_error(0x21) == "input voltage, overload"
    assert describe_hw_error(0x42) == "unknown bit 1, unknown bit 6"
    assert describe_hw_error(0) == "alert bit only"


# ------------------------------------------- hw re-review #4 (fake bus only)
@pytest.mark.parametrize("mode", [0, 1, 4, 5, 16])
def test_start_refused_unless_operating_mode_is_position(
    monkeypatch: pytest.MonkeyPatch, mode: int
) -> None:
    from publisher.dynamixel_publisher import DynamixelFault

    bus = _Bus({1: DXL_CENTER, 2: DXL_CENTER})
    bus.operating_mode[2] = mode
    _bus_sdk(monkeypatch, bus)
    with pytest.raises(DynamixelFault, match=rf"b \(id=2\) Operating Mode {mode} is not Position"):
        _pub(directions_validated=True).start()
    assert bus.events == []  # nothing written, no torque
    # jog mode is checked too
    bus = _Bus({1: DXL_CENTER, 2: DXL_CENTER})
    bus.operating_mode[1] = mode
    _bus_sdk(monkeypatch, bus)
    with pytest.raises(DynamixelFault, match="Operating Mode"):
        _pub(mode="jog", jog_joint="a").start()
    assert bus.events == []


def test_teleop_start_refused_when_present_outside_direction_range(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from publisher.dynamixel_publisher import DynamixelFault

    rng = {"a": JointDirection(min_rad=-0.5, max_rad=0.5), "b": JointDirection()}
    unit = 2.0 * math.pi / DXL_RESOLUTION
    # b fine; a at +0.6 rad (beyond max 0.5 + tol 0.02)
    bus = _Bus({1: DXL_CENTER + round(0.6 / unit), 2: DXL_CENTER})
    _bus_sdk(monkeypatch, bus)
    with pytest.raises(DynamixelFault, match=r"present position outside.*a \(id=1\) at \+0\.6"):
        _pub(directions_validated=True, directions=rng).start()
    assert _torque_writes(bus, 1) == [] and bus.closed
    # sign / zero offset applied before the check: servo at -0.6 rad with sign -1 -> model +0.6
    rng_neg = {"a": JointDirection(sign=-1.0, min_rad=-0.5, max_rad=0.5), "b": JointDirection()}
    bus = _Bus({1: DXL_CENTER - round(0.6 / unit), 2: DXL_CENTER})
    _bus_sdk(monkeypatch, bus)
    with pytest.raises(DynamixelFault, match="present position outside"):
        _pub(directions_validated=True, directions=rng_neg).start()
    # just inside the tolerance (max + 0.01 rad) starts
    bus = _Bus({1: DXL_CENTER + round(0.51 / unit), 2: DXL_CENTER})
    _bus_sdk(monkeypatch, bus)
    pub = _pub(directions_validated=True, directions=rng)
    pub.start()
    pub.stop()
    assert _torque_writes(bus, 1) == [1, 2]


def test_hardware_error_polled_from_start_before_first_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import time as _time

    from core.safety import SafetyConfig, SafetyLayer

    bus = _Bus({1: DXL_CENTER, 2: DXL_CENTER})
    _bus_sdk(monkeypatch, bus)
    pub = _pub(directions_validated=True, hw_error_check_hz=20.0)
    safety = SafetyLayer(publisher=pub, config=SafetyConfig(watchdog_thread=False,
                                                            allow_without_deadman=True))
    pub.start()  # real worker thread, fake bus; no set_target ever
    try:
        _time.sleep(0.2)
        assert not pub.faulted and pub.current() is None
        bus.hw_error[2] = 0x04  # overheating before any command was sent
        deadline = _time.monotonic() + 2.0
        while not pub.faulted and _time.monotonic() < deadline:
            _time.sleep(0.01)
        assert pub.faulted
        assert "overheating" in str(pub._fault_reason)  # noqa: SLF001
        safety.watchdog_tick()
        assert safety.estopped
        assert not [e for e in bus.events if e[0] == "goal" and e is not bus.events[0]]
    finally:
        pub.stop()
    assert _torque_writes(bus, 0) == []  # on_exit hold after a fault: torque stays on


def test_idle_tick_without_open_port_is_a_noop() -> None:
    pub = _pub()
    pub._idle()  # noqa: SLF001 - never opened: no bus access, no fault
    assert not pub.faulted


# ----------------------------- app/main.py: operator_reacquired through the slot
def _frame(t: float, reacq: bool = False):
    from core.types import SkeletonFrame

    return SkeletonFrame(timestamp=t, keypoints={}, confidence={}, operator_reacquired=reacq)


def test_drop_oldest_slot_keeps_operator_reacquired_sticky() -> None:
    import queue

    from app.main import _offer_drop_oldest

    slot: queue.Queue = queue.Queue(maxsize=1)
    a = _frame(1.0, reacq=True)
    _offer_drop_oldest(slot, a)
    _offer_drop_oldest(slot, _frame(2.0))  # drops a (untaken) -> flag carried
    _offer_drop_oldest(slot, _frame(3.0))  # drops that one -> still carried
    got = slot.get_nowait()
    assert got.timestamp == 3.0 and got.operator_reacquired
    assert a.operator_reacquired  # the dropped original is not modified away
    # once consumed it is not sticky any more
    _offer_drop_oldest(slot, _frame(4.0))
    _offer_drop_oldest(slot, _frame(5.0))
    got = slot.get_nowait()
    assert got.timestamp == 5.0 and not got.operator_reacquired
    # a frame that already carries the flag is unaffected; plain replacement too
    _offer_drop_oldest(slot, _frame(6.0))
    _offer_drop_oldest(slot, _frame(7.0, reacq=True))
    assert slot.get_nowait().operator_reacquired
    # the tracker's frame object is not mutated when the flag is carried
    _offer_drop_oldest(slot, _frame(8.0, reacq=True))
    plain = _frame(9.0)
    _offer_drop_oldest(slot, plain)
    assert slot.get_nowait().operator_reacquired and not plain.operator_reacquired


def test_main_run_latches_hold_for_a_reacquired_frame_dropped_in_the_slot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End to end: the tracker emits a reacquired frame immediately followed by
    plain ones faster than the loop takes them; the HOLD must still latch."""
    import threading

    import app.main as app_main

    latched: list[str] = []
    release = threading.Event()

    class Tracker:
        def start(self):
            pass

        def stop(self):
            release.set()

        def stream(self):
            # burst: reacquired + 4 plain frames before the loop can take one
            yield _frame(0.0, reacq=True)
            for k in range(1, 5):
                yield _frame(float(k))
            release.wait(5.0)

    class Step:
        cycle_dt = 0.05
        target_calib_frames = 1

        def __init__(self, *a, **k):
            pass

        def start(self, now):
            pass

        def next_source_deadline(self, now):
            return None

        def on_source_timeout(self, now):
            pass

        def on_frame(self, frame, now, gravity_up):
            if frame.operator_reacquired:
                latched.append("hold")

            class R:
                calibration_done = None
                stage = "calib"
            return R()

    real_offer = app_main._offer_drop_oldest  # noqa: SLF001
    burst_done = threading.Event()
    n = [0]

    def offer(slot, f):
        real_offer(slot, f)
        n[0] += 1
        if n[0] == 5:
            burst_done.set()

    monkeypatch.setattr(app_main, "_offer_drop_oldest", offer)
    monkeypatch.setattr(app_main, "_build_tracker", lambda *a: Tracker())
    monkeypatch.setattr(app_main, "TeleopStep", Step)
    orig_get = app_main.queue.Queue.get

    def slow_get(self, block=True, timeout=None):  # the loop takes only after the burst
        if block:  # the control loop; the pump's get_nowait() stays immediate
            burst_done.wait(2.0)
        return orig_get(self, block, timeout)

    monkeypatch.setattr(app_main.queue.Queue, "get", slow_get)
    app_main.run(config_path=app_main.Path("config/default.yaml"), tracker_kind="mock",
                 publisher_kind="mock", duration_s=1.0,
                 replay=app_main.Path("tests/fixtures/tpose.jsonl"))
    assert latched == ["hold"]
