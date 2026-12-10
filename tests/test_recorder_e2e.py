"""WP1 end to end: a synthesised video file through the live app path
(app.main.run: VideoFileSource -> CameraTracker -> TeleopStep -> SafetyLayer ->
mock publisher) with --record, then the exporter's dry run on the result.

The pose backend is the fake T-pose backend of tests/test_camera_source.py (no
MediaPipe model is needed); everything else is the real app path."""

from __future__ import annotations

import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

import pytest

import app.main as app_main
from tests.test_camera_source import FakeBody, _write_video
from tools.dataset import export_lerobot

REPO = Path(__file__).resolve().parent.parent


def _profile(tmp: Path) -> Path:
    cfg = tmp / "record_e2e.yaml"
    root = (tmp / "rec").as_posix()
    cfg.write_text(
        f"include:\n  - {(REPO / 'config' / 'record_upperbody_sim.yaml').as_posix()}\n"
        f"recorder:\n  arm: auto\n  root: {root}\n", encoding="utf-8")
    return cfg


def _read(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x]


def test_video_run_records_an_episode_and_the_exporter_plans_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    video = _write_video(tmp_path / "clip.avi", 120, 30.0)  # 4 s
    monkeypatch.setattr(app_main, "_build_body_backend", lambda rs_cfg, pose_cfg: FakeBody())
    monkeypatch.setattr(app_main, "_build_hand_backend", lambda rs_cfg: None)
    summary = app_main.run(_profile(tmp_path), "video", "mock", duration_s=15.0, video=video,
                           record=True)
    assert summary["frames"] >= 40
    assert summary["rec_episodes"] >= 1 and summary["rec_flushed"] == 1.0
    assert summary["rec_dropped"] == 0.0 and summary["rec_failed"] == 0.0

    (session,) = list((tmp_path / "rec").iterdir())
    ep = session / "episode_000000"
    meta = json.loads((ep / "meta.json").read_text(encoding="utf-8"))
    assert meta["status"] == "complete" and meta["robot"] == "upperbody_sim"
    assert meta["state_source"] == "commanded" and meta["publisher"] == "mock"
    assert meta["camera"]["tracker"] == "video" and meta["camera"]["has_depth"] is False
    assert meta["git"]["commit"] is None or len(meta["git"]["commit"]) == 40
    assert meta["label"] == "unlabelled" and meta["dropped_total"] == 0
    assert meta["counts"]["color_frames"] > 30 and meta["counts"]["depth_frames"] == 0
    assert not (ep / "depth").exists()
    frames = _read(ep / "frames.jsonl")
    assert all(f["depth"] is None and f["intrinsics"] is None for f in frames)
    actions = _read(ep / "action.jsonl")
    assert set(actions[0]["positions"]) == set(meta["joint_order"])
    steps = _read(ep / "steps.jsonl")
    assert steps[0]["stage"] == "cmd" and steps[0]["frame_id"] is not None

    # Default selection refuses it (unlabelled, commanded state), saying why.
    out = io.StringIO()
    with redirect_stdout(out):
        assert export_lerobot.main([str(tmp_path / "rec"), "--dry-run"]) == 1
    plan = json.loads(out.getvalue())
    assert plan["selected"] == [] and any("commanded" in r for r in plan["rejected"][0]["reasons"])

    out = io.StringIO()
    with redirect_stdout(out):
        rc = export_lerobot.main([str(tmp_path / "rec"), "--dry-run", "--labels", "unlabelled",
                                  "--allow-commanded-state"])
    plan = json.loads(out.getvalue())
    assert rc == 0, plan["rejected"]
    assert plan["robot_type"] == "upperbody_sim" and plan["frames_total"] > 30
    assert plan["features"]["observation.images.color"]["shape"] == [48, 64, 3]
    assert plan["features"]["action"]["names"] == meta["export_joints"]
    assert "observation.images.depth" not in plan["features"]
