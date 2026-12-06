"""P4.1: core.teleop_step.TeleopStep == pre-refactor app/main.py loop body, exactly.

The golden (tests/golden/teleop_step_prerefactor.json) was dumped from the
UNMODIFIED loop body by tests/tools/dump_prerefactor_stages.py. Here the same
scenarios are driven through TeleopStep with the same fake clock and capturing
publisher; every per-frame record (stage, smoothed keypoints, aligned rotation,
calibration, raw targets, filtered, sent, safety debug state) must be equal
after the same JSON serialisation — i.e. bit-identical floats.
"""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from typing import Any

import numpy as np
import pytest

from core.config import load_config
from core.safety import SafetyLayer
from core.teleop_step import TeleopStep, build_safety_config
from tests.tools import dump_prerefactor_stages as pre

GOLDEN = json.loads(pre.GOLDEN.read_text(encoding="utf-8"))


def _norm(obj: Any) -> Any:
    return json.loads(json.dumps(obj, sort_keys=True))


def _run_teleop_step(
    cfg: dict[str, Any], scenario: tuple[Any, ...]
) -> dict[str, Any]:
    _name, fixture, publisher_kind, feedback, lowconf_from, drop_head = scenario
    frames = pre.load_frames(pre.FIXTURES / fixture, lowconf_from, drop_head)
    loop_dt = 1.0 / float(cfg.get("main", {}).get("loop_rate_hz", 60))

    clock = pre._Clock()
    clock.t = frames[0].timestamp
    fb = {j: 0.0 for j in cfg["safety"]["safe_pose"]} if feedback == "zeros" else None
    publisher = pre.CapturePublisher(fb)
    safety_cfg = build_safety_config(cfg, loop_dt, with_hotkey=False, publisher_kind=publisher_kind)
    safety = SafetyLayer(
        publisher=publisher,
        config=replace(safety_cfg, watchdog_thread=False),
        hotkey=None,
        clock=lambda: clock.t,
    )
    gravity_up_cfg = cfg.get("tracker", {}).get("realsense", {}).get("gravity_up")
    gravity_up = np.asarray(gravity_up_cfg, dtype=np.float64) if gravity_up_cfg else None
    step = TeleopStep(cfg, safety, publisher_kind=publisher_kind)

    safety.start()
    records = []
    for i, frame in enumerate(frames):
        clock.t = frame.timestamp
        n_before = len(publisher.sent)
        res = step.on_frame(frame, now=frame.timestamp, gravity_up=gravity_up)
        if res.stage == "cmd":
            safety.watchdog_tick()  # app/main.py calls it after a cmd step
        cal = res.calibration_done
        rec = {
            "i": i,
            "t": frame.timestamp,
            "stage": res.stage,
            "mean_conf": res.mean_confidence,
            "smoothed": {k: [float(x) for x in v] for k, v in res.smoothed.keypoints.items()},
            "rotation": None if res.aligned is None else res.aligned.rotation.tolist(),
            "calibration": None
            if cal is None
            else {"operator_arm_length": cal.operator_arm_length, "rest_offsets": cal.rest_offsets},
            "raw": res.raw_targets,
            "filtered": pre._cmd(res.filtered),
            "sent": [pre._cmd(c) for c in publisher.sent[n_before:]],
            **safety.debug_state(),
        }
        records.append(rec)
    safety.stop()
    return {"safety_config": asdict(safety_cfg), "records": records}


@pytest.mark.parametrize("scenario", pre.SCENARIOS, ids=[s[0] for s in pre.SCENARIOS])
def test_teleop_step_matches_prerefactor_golden(scenario: tuple[Any, ...]) -> None:
    cfg = load_config(pre.CONFIG)
    expected = GOLDEN["scenarios"][scenario[0]]
    got = _norm(_run_teleop_step(cfg, scenario))

    assert got["safety_config"] == expected["safety_config"]
    assert len(got["records"]) == len(expected["records"])
    for g, e in zip(got["records"], expected["records"]):
        assert g == e, f"{scenario[0]}: first divergence at frame {e['i']} (stage {e['stage']})"


def test_golden_covers_every_fixture_and_stage() -> None:
    fixtures = {p.name for p in pre.FIXTURES.glob("*.jsonl")}
    assert fixtures <= {s[1] for s in pre.SCENARIOS}
    stages = {r["stage"] for s in GOLDEN["scenarios"].values() for r in s["records"]}
    assert {"calib", "cmd", "align_err"} <= stages
    assert any(r["ramping"] for r in GOLDEN["scenarios"]["arm_circle_lowconf"]["records"])


def test_on_frame_none_is_no_body_and_keeps_alive() -> None:
    cfg = load_config(pre.CONFIG)
    clock = pre._Clock()
    publisher = pre.CapturePublisher(None)
    safety = SafetyLayer(
        publisher=publisher,
        config=replace(build_safety_config(cfg, 1 / 60, False, "mock"), watchdog_thread=False),
        clock=lambda: clock.t,
    )
    step = TeleopStep(cfg, safety, publisher_kind="mock")
    assert safety.debug_state()["armed"] is False
    res = step.on_frame(None, now=0.0, gravity_up=None)
    assert res.stage == "no_body" and res.filtered is None
    assert safety.debug_state() == {
        "estopped": False, "ramping": False, "loss_started_at": None, "armed": True,
    }
    assert publisher.sent == []
