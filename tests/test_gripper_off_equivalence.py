"""WP4(a) R4-1 / A4-3: with the gripper module present but disabled, every command stream is
bit-identical to before the module existed.

tests/golden/gripper_off_streams.json holds the sha256 of cpp/tools/e2e/run_reference.py
render() (per item: stage, raw targets, filtered command, every sent command, E-stop / ramp
state) for ubp (Mode A mock / mujoco, and the hardware ``dynamixel`` kind with zero pose
feedback), upperbody_sim / G1 / TALOS Mode N, computed on develop 6ba3e7a, before any gripper
code. Each case is replayed here (a) as the profile ships (no ``gripper`` section) and
(b) with an explicit, fully filled ``gripper`` section with ``enabled: false`` AND thumb / index
tip keypoints (no confidence entry, as the tracker adds them when the feature is on) in
every frame that has a hand. Both must give the golden bytes.

Not covered: apollo / booster_t1 (their avoidance makes a replay slow; their paths through
TeleopStep are the same code as G1's).
"""

from __future__ import annotations

import hashlib
import json
import logging
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
E2E = ROOT / "cpp" / "tools" / "e2e"
if str(E2E) not in sys.path:
    sys.path.insert(0, str(E2E))

import run_reference as rr  # noqa: E402

GOLDEN = json.loads((ROOT / "tests" / "golden" / "gripper_off_streams.json").read_text(encoding="utf-8"))
CASES: list[dict[str, Any]] = GOLDEN["cases"]

# A filled-in section, valid if it were enabled for a robot with gripper joints.
DISABLED_SECTION = {
    "enabled": False, "mode": "binary", "r_closed": 0.35, "r_open": 0.55,
    "min_confidence": 0.5, "max_velocity_rad_s": 1.0, "lost_hold_ms": 100, "initial": "open",
    "joints": {"r": {"q_open": 0.0, "q_closed": -0.85}, "l": {"q_open": 0.0, "q_closed": -0.85}},
}


@pytest.fixture(autouse=True)
def _repo_cwd(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    monkeypatch.chdir(ROOT)  # profiles name their models relative to the repo root
    caplog.set_level(logging.CRITICAL)


def _id(c: dict[str, Any]) -> str:
    return f"{Path(c['config']).stem}-{Path(c['replay']).stem}-{c['publisher']}-{c['mode']}"


def _digest(config: Path, replay: Path, c: dict[str, Any]) -> str:
    recs = rr.run_reference(config, replay, c["publisher"], feedback=c["feedback"], mode=c["mode"])
    return hashlib.sha256(rr.render(recs)).hexdigest()


def _with_tips(src: Path, dst: Path) -> int:
    """Copy of the replay with <side>_hand_thumb_tip / _index_tip added to every frame that
    has <side>_hand_wrist, else <side>_wrist (keypoints only, no confidence). Returns the
    number of tip pairs added."""
    n = 0
    lines = []
    for line in src.read_text(encoding="utf-8").splitlines():
        obj = json.loads(line) if line.strip() else None
        if isinstance(obj, dict) and isinstance(obj.get("keypoints"), dict):
            kp = obj["keypoints"]
            for side in ("right", "left"):
                w = kp.get(f"{side}_hand_wrist", kp.get(f"{side}_wrist"))
                if isinstance(w, list) and all(isinstance(x, (int, float)) for x in w):
                    kp[f"{side}_hand_thumb_tip"] = [w[0] + 0.03, w[1] - 0.05, w[2] + 0.01]
                    kp[f"{side}_hand_index_tip"] = [w[0] - 0.01, w[1] - 0.12, w[2] + 0.02]
                    n += 1
            line = json.dumps(obj)
        lines.append(line)
    dst.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return n


@pytest.mark.parametrize("case", CASES, ids=_id)
def test_profile_as_shipped_matches_pre_gripper_golden(case: dict[str, Any]) -> None:
    if case["mode"] == "numik" or case["publisher"] == "mujoco":
        pytest.importorskip("mujoco")
    assert _digest(ROOT / case["config"], ROOT / case["replay"], case) == case["sha256"]


@pytest.mark.parametrize("case", CASES, ids=_id)
def test_disabled_section_and_tip_keypoints_match_pre_gripper_golden(
    case: dict[str, Any], tmp_path: Path
) -> None:
    if case["mode"] == "numik" or case["publisher"] == "mujoco":
        pytest.importorskip("mujoco")
    cfg_path = tmp_path / "profile.yaml"
    cfg_path.write_text(yaml.safe_dump({"include": [str(ROOT / case["config"])],
                                        "gripper": DISABLED_SECTION}), encoding="utf-8")
    replay = tmp_path / "replay.jsonl"
    changed = _with_tips(ROOT / case["replay"], replay)
    assert changed > 0
    assert _digest(cfg_path, replay, case) == case["sha256"]


def test_golden_covers_hardware_kind_and_every_mode() -> None:
    kinds = {(c["publisher"], c["mode"]) for c in CASES}
    assert ("dynamixel", "analytic") in kinds
    assert {"analytic", "numik"} <= {m for _, m in kinds}
    assert {"config/ubp.yaml", "config/g1.yaml", "config/talos.yaml"} <= {c["config"] for c in CASES}
