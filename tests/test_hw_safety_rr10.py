"""hw-safety re-review #9, minor findings (HEAD 02a8339).

F1: the soft limit was ``[lo * factor, hi * factor]``, inside the mechanical
range only when lo <= 0 <= hi and factor <= 1 (elbow [0.05, 2.79] x 0.9 ->
soft_min 0.045 < 0.05): the filter then commanded past the mechanical limit
and SafetyLayer's position clamp engaged every frame. Now
``joint_limits_factor`` must be finite and in (0, 1] (build_filter and
apply_joint_limit_policy, which read a NaN factor unchecked and wrote NaN IK
limits) and the soft range is intersected with the mechanical range; an empty
soft range refuses to start.
F2: build_safety_config accepted an empty / incomplete ``position_limits``
for a hardware publisher (no final position bound). Now every
REQUIRED_LIMIT_JOINTS entry is required for non-sim publishers, like
``max_acceleration_rad_s2``; sim / mock unchanged.
C++ twins: cpp/tests/test_control_pipeline.cpp ``Rr10*``."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from core.config import apply_joint_limit_policy, load_config
from core.teleop_step import SIM_PUBLISHERS, build_filter, build_safety_config
from core.types import REQUIRED_LIMIT_JOINTS

ROOT = Path(__file__).resolve().parents[1]
CYCLE = 1.0 / 30.0


# --------------------------------------------------------------------- F1
@pytest.mark.parametrize("factor", [1.1, math.nan, 0.0])
def test_f1_bad_factor_refused_by_build_filter(factor: float) -> None:
    cfg = load_config(ROOT / "config" / "ubp.yaml")
    cfg["filter"]["joint_limits_factor"] = factor
    with pytest.raises(ValueError, match=r"joint_limits_factor must be finite and in \(0, 1\]"):
        build_filter(cfg)


@pytest.mark.parametrize("factor", [1.1, math.nan, 0.0])
def test_f1_bad_factor_refused_by_joint_limit_policy(factor: float) -> None:
    cfg = load_config(ROOT / "config" / "ubp.yaml")
    cfg["filter"]["joint_limits_factor"] = factor
    with pytest.raises(ValueError, match=r"joint_limits_factor must be finite and in \(0, 1\]"):
        apply_joint_limit_policy(cfg)  # before: NaN -> NaN robot.joint_limits


def test_f1_factor_one_accepted() -> None:
    cfg = load_config(ROOT / "config" / "ubp.yaml")
    cfg["filter"]["joint_limits_factor"] = 1.0
    apply_joint_limit_policy(cfg)
    lim = build_filter(cfg).limiter.limits["r_elbow"]
    assert (lim.soft_min, lim.soft_max) == (0.0, 2.79)


def test_f1_zero_excluding_range_stays_inside_mechanical_range() -> None:
    cfg = load_config(ROOT / "config" / "ubp.yaml")
    assert cfg["filter"]["joint_limits_factor"] == 0.9
    cfg["filter"]["mechanical_limits"]["r_elbow"] = [0.05, 2.79]  # excludes 0 (lo > 0)
    cfg["filter"]["mechanical_limits"]["l_wrist_pitch"] = [-1.57, -0.05]  # excludes 0 (hi < 0)
    limits = build_filter(cfg).limiter.limits
    assert (limits["r_elbow"].soft_min, limits["r_elbow"].soft_max) == (0.05, 2.79 * 0.9)
    wp = limits["l_wrist_pitch"]
    assert (wp.soft_min, wp.soft_max) == (-1.57 * 0.9, -0.05)  # before: hi -0.045
    # the IK limits follow the same rule
    apply_joint_limit_policy(cfg)
    assert cfg["robot"]["joint_limits"]["r_elbow"] == [0.05, 2.79 * 0.9]  # before: 0.045
    assert cfg["robot"]["joint_limits"]["l_wrist_pitch"] == [-1.57 * 0.9, -0.05]
    # and every soft range lies inside its mechanical range
    for joint, (lo, hi) in cfg["filter"]["mechanical_limits"].items():
        assert lo <= limits[joint].soft_min < limits[joint].soft_max <= hi, joint


@pytest.mark.parametrize("pair", [[0.05, 0.055], [-0.055, -0.05]])
def test_f1_empty_soft_range_refused(pair: list[float]) -> None:
    cfg = load_config(ROOT / "config" / "ubp.yaml")
    cfg["filter"]["mechanical_limits"]["r_elbow"] = pair  # x 0.9 is past the other bound
    with pytest.raises(ValueError, match="r_elbow .*empty soft range"):
        build_filter(cfg)
    with pytest.raises(ValueError, match="r_elbow .*empty soft range"):
        apply_joint_limit_policy(cfg)


def test_f1_shipped_configs_unchanged() -> None:
    # Every shipped range has lo <= 0 <= hi with factor 0.9: soft = mech x factor
    # exactly (the golden data depends on it).
    for name in ("default.yaml", "ubp.yaml", "bench_first_teleop.yaml", "loose_visibility.yaml"):
        cfg = load_config(ROOT / "config" / name)
        factor = float(cfg["filter"]["joint_limits_factor"])
        limits = build_filter(cfg).limiter.limits
        for joint, (lo, hi) in cfg["filter"]["mechanical_limits"].items():
            assert lo <= 0.0 <= hi and factor <= 1.0, (name, joint)
            assert limits[joint].soft_min == lo * factor, (name, joint)
            assert limits[joint].soft_max == hi * factor, (name, joint)


# --------------------------------------------------------------------- F2
@pytest.mark.parametrize("kind", ["dynamixel", "udp"])
def test_f2_empty_position_limits_refused_for_hardware(kind: str) -> None:
    cfg = load_config(ROOT / "config" / "ubp.yaml")
    cfg["filter"]["mechanical_limits"] = {}
    with pytest.raises(ValueError, match="position bound is required"):
        build_safety_config(cfg, CYCLE, True, kind)


def test_f2_incomplete_position_limits_refused_for_hardware() -> None:
    cfg = load_config(ROOT / "config" / "ubp.yaml")
    del cfg["filter"]["mechanical_limits"]["head_pitch"]
    with pytest.raises(ValueError, match="no entry for head_pitch"):
        build_safety_config(cfg, CYCLE, True, "dynamixel")


def test_f2_hardware_with_full_limits_accepted() -> None:
    cfg = load_config(ROOT / "config" / "ubp.yaml")
    sc = build_safety_config(cfg, CYCLE, True, "dynamixel")
    assert set(REQUIRED_LIMIT_JOINTS) <= set(sc.position_limits)


@pytest.mark.parametrize("kind", sorted(SIM_PUBLISHERS))
def test_f2_sim_keeps_accepting_empty_or_incomplete_limits(kind: str) -> None:
    cfg = load_config(ROOT / "config" / "ubp.yaml")
    del cfg["filter"]["mechanical_limits"]["head_pitch"]
    assert "head_pitch" not in build_safety_config(cfg, CYCLE, False, kind).position_limits
    cfg["filter"]["mechanical_limits"] = {}
    assert build_safety_config(cfg, CYCLE, False, kind).position_limits == {}
