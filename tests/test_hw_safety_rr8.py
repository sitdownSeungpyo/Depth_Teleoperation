"""hw-safety re-review #8: a joint the pipeline commands with no
``filter.mechanical_limits`` entry got no JointLimits at all — no soft position
clamp, no velocity / acceleration clamp, no 5x violation check, no coordinated
arm limiting. config/default.yaml and loose_visibility.yaml had no
r/l_shoulder_yaw: after a deadman release -> press reseed the One-Euro returned
the raw target, filtered r_shoulder_yaw jumped 1.17 rad from the sent pose and
the sent pose slewed to -3.63 rad, past the +-3.14 mechanical range (scratchpad
rr8dbg p1/p3/p4). Now every shipped config limits every robot-model joint and
build_filter refuses (ValueError) a config that does not. C++ twins:
cpp/tests/test_control_pipeline.cpp ``Rr8*``."""

from __future__ import annotations

import copy
import logging
import sys
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_hw_safety_rr6 as R6  # noqa: E402
from core.config import load_config  # noqa: E402
from core.safety import SafetyLayer  # noqa: E402
from core.teleop_step import TeleopStep, build_filter, build_safety_config  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CYCLE = R6.CYCLE


@pytest.fixture(autouse=True)
def _quiet() -> Any:
    logging.disable(logging.WARNING)
    yield
    logging.disable(logging.NOTSET)


def _model_joints(kinematics: str) -> set[str]:
    """Canonical joint names of models/<kinematics>.xml (independent oracle of
    what a robot model can be commanded)."""
    root = ET.parse(ROOT / "models" / f"{kinematics}.xml").getroot()
    names = {j.get("name", "") for j in root.iter("joint")}
    return {n[:-6] if n.endswith("_joint") else n for n in names if n}


def _shipped_configs_with_limits() -> list[Path]:
    out = []
    for p in sorted((ROOT / "config").glob("*.yaml")):
        if ((load_config(p).get("filter") or {}).get("mechanical_limits")):
            out.append(p)
    return out


def test_shipped_configs_limit_every_commanded_joint() -> None:
    paths = _shipped_configs_with_limits()
    assert {p.name for p in paths} >= {"default.yaml", "loose_visibility.yaml", "ubp.yaml"}
    for p in paths:
        cfg = load_config(p)
        kin = str(((cfg.get("retarget") or {}).get("robot") or {}).get("kinematics", "ubp"))
        required = _model_joints(kin)
        assert {"r_shoulder_yaw", "l_shoulder_yaw", "r_wrist_yaw", "neck_yaw"} <= required
        missing = sorted(required - set(cfg["filter"]["mechanical_limits"]))
        assert not missing, f"{p.name}: no filter.mechanical_limits for {missing}"
        if "one_euro" in cfg["filter"]:  # a full config, not an include fragment
            build_filter(cfg)  # the startup guard accepts it


def test_build_filter_refuses_a_commanded_joint_without_limits() -> None:
    cfg = load_config(ROOT / "config" / "ubp.yaml")
    del cfg["filter"]["mechanical_limits"]["r_shoulder_yaw"]
    with pytest.raises(ValueError, match="r_shoulder_yaw"):
        build_filter(cfg)
    cfg2 = load_config(ROOT / "config" / "default.yaml")
    del cfg2["filter"]["mechanical_limits"]["l_wrist_pitch"]
    del cfg2["filter"]["mechanical_limits"]["neck_yaw"]
    with pytest.raises(ValueError, match="l_wrist_pitch.*neck_yaw|neck_yaw.*l_wrist_pitch"):
        build_filter(cfg2)
    pub = R6.T._Pub()  # noqa: SLF001
    safety = SafetyLayer(pub, replace(build_safety_config(cfg, 1 / 60, False, "mock"), watchdog_thread=False))
    with pytest.raises(ValueError, match="r_shoulder_yaw"):
        TeleopStep(cfg, safety, cycle_dt=CYCLE, publisher_kind="mock")


def test_torso_yaw_is_not_required() -> None:
    # No repo robot model has torso_yaw (UBP torso is fixed): config/joint_limit.yaml
    # (ubp.yaml) deliberately lists no torso_yaw.
    cfg = load_config(ROOT / "config" / "ubp.yaml")
    assert "torso_yaw" not in cfg["filter"]["mechanical_limits"]
    assert "torso_yaw" not in _model_joints("ubp") | _model_joints("upperbody_sim")
    build_filter(cfg)


def test_reseed_after_deadman_press_keeps_shoulder_yaw_limited() -> None:
    # rr6/rr7 arm_circle rig: deadman released 45..59, pressed at 60 (reseed).
    step, safety, hk, clock, frames, reseeds = R6._rig("arm_circle.jsonl")  # noqa: SLF001
    cfg = load_config(ROOT / "config" / "default.yaml")
    max_v = float(cfg["filter"]["max_velocity_rad_s"])
    # Mechanical range from config/joint_limit.yaml (the single source of truth).
    lo, hi = load_config(ROOT / "config" / "ubp.yaml")["filter"]["mechanical_limits"]["r_shoulder_yaw"]
    factor = float(cfg["filter"]["joint_limits_factor"])
    sent: list[dict[str, float]] = []
    filt: list[dict[str, float]] = []
    ts: list[float] = []
    try:
        t = 0.0
        for i, f in enumerate(frames[:90]):
            clock[0] = t
            ts.append(t)
            hk.held["space"] = not (45 <= i < 60)
            res = step.on_frame(replace(f, timestamp=t), now=t, gravity_up=None)
            if i >= 40:
                assert res.stage == "cmd", i
            filt.append(dict(res.filtered.positions) if res.filtered is not None else {})
            sent.append(safety.sent_pose())
            t += CYCLE
    finally:
        safety.stop()
    assert ts[60] in reseeds
    gap = max(abs(filt[60][j] - sent[59][j]) for j in sent[59] if j in filt[60])
    assert gap <= max_v * CYCLE + 1e-9  # before: 1.1702 (r_shoulder_yaw)
    ys = [s["r_shoulder_yaw"] for s in sent[60:90]]
    assert lo * factor - 1e-9 <= min(ys) and max(ys) <= hi * factor + 1e-9  # before: -3.629
