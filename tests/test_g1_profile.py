"""Unitree G1 simulation profile (config/g1.yaml, models/g1/g1_upperbody.xml).

Sim only: the hardware publishers stay pinned to the UBP and must refuse the G1 IK
model; the profile must start with the sim publishers; and the operator -> G1 frame
map must keep sides and directions (operator right arm out -> G1 right arm out).
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")

from core.config import load_config
from core.robot_model import RobotModel
from core.safety import SafetyLayer
from core.teleop_step import TeleopStep, build_filter, build_safety_config, check_publisher_model

ROOT = Path(__file__).resolve().parents[1]


def _cfg() -> dict:
    cfg = load_config(ROOT / "config" / "g1.yaml")
    cfg["robot"]["model_path"] = str(ROOT / cfg["robot"]["model_path"])
    return cfg


class _Pub:
    def set_target(self, command: object) -> None:
        pass


@pytest.mark.parametrize("kind", ["dynamixel", "udp", "pybullet"])
@pytest.mark.parametrize("mode", ["numik", "analytic"])
def test_g1_profile_refused_by_non_g1_publishers(kind: str, mode: str) -> None:
    with pytest.raises(ValueError, match="does not match"):
        check_publisher_model(_cfg(), kind, mode)


@pytest.mark.parametrize("kind", ["mock", "mujoco"])
def test_g1_profile_starts_numik_with_sim_publishers(kind: str) -> None:
    cfg = _cfg()
    build_filter(cfg)
    sc = replace(build_safety_config(cfg, 1 / 60, False, kind), watchdog_thread=False)
    step = TeleopStep(cfg, SafetyLayer(_Pub(), sc), cycle_dt=1 / 30, mode="numik", publisher_kind=kind)
    upper, fore = step._rm.link_lengths()["right"]  # noqa: SLF001
    assert upper == pytest.approx(0.1845, abs=1e-3) and fore == pytest.approx(0.1384, abs=1e-3)


def test_g1_mechanical_limits_match_the_model() -> None:
    import mujoco

    cfg = _cfg()
    m = mujoco.MjModel.from_xml_path(cfg["robot"]["model_path"])
    mech = cfg["filter"]["mechanical_limits"]
    for j in range(m.njnt):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)[: -len("_joint")]
        lo, hi = mech[name]
        # within the model range, rounded inward by at most 1e-5 rad
        assert m.jnt_range[j][0] <= lo <= m.jnt_range[j][0] + 1e-5, name
        assert m.jnt_range[j][1] - 1e-5 <= hi <= m.jnt_range[j][1], name


@pytest.mark.parametrize("side", ["right", "left"])
def test_g1_frame_map_keeps_sides_and_directions(side: str) -> None:
    rm = RobotModel(dict(_cfg()["robot"]))
    out = 1.0 if side == "right" else -1.0  # operator frame T: +x = operator's right

    def reach(d_upper: tuple[float, float, float], d_fore: tuple[float, float, float]) -> tuple:
        sh = np.array([0.18 * out, 0.0, 0.0])
        el = sh + 0.28 * np.asarray(d_upper, float)
        wr = el + 0.25 * np.asarray(d_fore, float)
        rm.data.qpos[:] = rm.model.qpos0
        rm._last_targets = {}  # noqa: SLF001
        for _ in range(30):  # warm-started frames, as the pipeline runs it
            rm.solve_arm(side, sh, el, wr)
        ik = rm.arms[side].ik
        s, e, w = (ik.body_pos(rm.data, n) for n in ("shoulder", "elbow", "wrist"))
        return (e - s) / np.linalg.norm(e - s), (w - e) / np.linalg.norm(w - e), s

    # G1 world: +x forward, +y left, +z up; right_* arm on -y.
    u, f, s = reach((out, 0, 0), (out, 0, 0))  # arm straight out to the operator's side
    assert np.sign(s[1]) == -out
    assert u[1] * -out > 0.99 and f[1] * -out > 0.99
    u, f, _ = reach((0, 0, 1), (0, 0, 1))  # straight forward
    assert u[0] > 0.99 and f[0] > 0.99
    u, f, _ = reach((0, -1, 0), (0, 0, 1))  # upper arm down, forearm forward
    assert u[2] < -0.99 and f[0] > 0.99
