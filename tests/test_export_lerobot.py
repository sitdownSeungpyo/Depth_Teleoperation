"""WP1 exporter, pure part (no lerobot here): resampling, ages / stale, N/A
handling, selection, schema; the writer's lazy import fails with a clear error;
the exporter imports nothing from this repository (R1-11)."""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tools.dataset import export_lerobot as ex

EXPORTER = Path(ex.__file__)
JOINTS = ["a", "b"]


def test_exporter_imports_only_stdlib_and_numpy() -> None:
    tree = ast.parse(EXPORTER.read_text(encoding="utf-8"))
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module.split(".")[0])
    repo = {"core", "tracker", "publisher", "app", "recorder", "tools", "cpp", "itu_sidecar"}
    assert not mods & repo
    assert mods <= {"__future__", "argparse", "json", "math", "sys", "dataclasses", "pathlib",
                    "typing", "numpy", "importlib", "PIL", "av"}


def test_ticks_and_zero_order_hold_with_jitter_and_gaps() -> None:
    ticks = ex.build_ticks(10.0, 10.1, 30.0)
    assert ticks.size == 4 and ticks[-1] == pytest.approx(10.1)
    times = np.array([10.001, 10.03, 10.031, 10.095])  # jitter, a burst, a gap
    vals = np.array([[1.0], [2.0], [3.0], [4.0]])
    out, age = ex.resample_zoh(times, vals, ticks)
    assert math.isnan(out[0, 0]) and math.isnan(age[0])  # nothing yet: N/A, not 0
    assert out[1:, 0].tolist() == [3.0, 3.0, 4.0]  # newest with ts <= t_k
    assert age[1:] == pytest.approx([10.0 + 1 / 30 - 10.031, 10.0 + 2 / 30 - 10.031,
                                     10.1 - 10.095])
    with pytest.raises(ex.EpisodeRejected, match="monotonic"):
        ex.zoh_index(np.array([2.0, 1.0]), ticks)
    with pytest.raises(ex.EpisodeRejected):
        ex.build_ticks(1.0, 0.5, 30.0)


def _episode(tmp: Path, name: str = "episode_000000", *, actions: list[tuple[float, dict]],
             states: list[tuple[float, dict]], frames: list[float] | None = None,
             meta: dict[str, Any] | None = None) -> Path:
    ep = tmp / "s" / name
    ep.mkdir(parents=True)
    m = {"status": "complete", "label": "success", "outcome": "ended", "too_short": False,
         "state_source": "measured_sim", "dropped_total": 0, "joint_order_violations": 0,
         "joint_order": JOINTS, "t_start": 0.0, "t_end": 1.0, "robot": "r", "task": "t",
         "camera": {"has_color": frames is not None}, "max_stale_frac": 0.05}
    m.update(meta or {})
    (ep / "meta.json").write_text(json.dumps(m), encoding="utf-8")

    def jl(name: str, rows: list[dict]) -> None:
        (ep / name).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    jl("action.jsonl", [{"t_arrival": t, "positions": p} for t, p in actions])
    jl("state.jsonl", [{"t": t, "positions": p, "source": m["state_source"]} for t, p in states])
    steps = [{"t": t, "mean_confidence": 0.8, "flags": {"ramping": False, "held": False}}
             for t, _ in actions]
    jl("steps.jsonl", steps)
    if frames is not None:
        jl("frames.jsonl", [{"frame_id": k, "t": t, "color": f"color/{k:08d}.jpg",
                             "depth": None, "width": 64, "height": 48}
                            for k, t in enumerate(frames)])
    return ep


def _uniform(t0: float, t1: float, dt: float, f: Any) -> list[tuple[float, dict]]:
    n = int(round((t1 - t0) / dt)) + 1
    return [(t0 + k * dt, f(t0 + k * dt)) for k in range(n)]


def test_episode_arrays_float32_trim_and_stale(tmp_path: Path) -> None:
    acts = _uniform(0.001, 1.0, 1 / 30, lambda t: {"a": t, "b": -t})
    sts = _uniform(0.005, 1.0, 0.01, lambda t: {"a": 2 * t, "b": 0.0})
    ep = ex.load_episode(_episode(tmp_path, actions=acts, states=sts,
                                  frames=[0.0005 + k / 30 for k in range(30)]))
    arr = ex.episode_arrays(ep, ex.Options())
    assert arr.trimmed_head == 1  # tick 0 (t = 0.0) precedes every first sample
    assert arr.action.dtype == np.float32 and arr.action.shape == (arr.ticks.size, 2)
    assert arr.state.dtype == np.float32 and arr.confidence.shape == (arr.ticks.size, 1)
    k = 5
    t = arr.ticks[k]
    i = max(j for j, (ta, _) in enumerate(acts) if ta <= t)
    assert arr.action[k, 0] == np.float32(acts[i][0])
    assert arr.color_files[k] == f"color/{int(np.floor((t - 0.0005) * 30 + 1e-9)):08d}.jpg"
    assert not arr.stale.any() and arr.image_hw == (48, 64)


def test_gap_makes_ticks_stale_and_rejects_by_fraction(tmp_path: Path) -> None:
    acts = [a for a in _uniform(0.001, 1.0, 1 / 30, lambda t: {"a": t, "b": t})
            if not 0.3 < a[0] < 0.6]  # 0.3 s without commands
    sts = _uniform(0.001, 1.0, 0.01, lambda t: {"a": t, "b": t})
    path = _episode(tmp_path, actions=acts, states=sts)
    arr = ex.episode_arrays(ex.load_episode(path), ex.Options())
    last = max(t for t, _ in acts if t <= 0.3)
    nxt = min(t for t, _ in acts if t >= 0.6)
    expected = (arr.ticks - last > 2 / 30) & (arr.ticks < nxt)
    assert expected.sum() == 8 and np.array_equal(arr.stale, expected)
    assert arr.ages["action"][arr.stale] == pytest.approx(arr.ticks[arr.stale] - last)
    plan = ex.plan_export([tmp_path], ex.Options())
    assert plan.selected == [] and "stale_frac" in plan.rejected[0][1][0]
    plan = ex.plan_export([tmp_path], ex.Options(max_stale_frac=1.0))
    assert len(plan.selected) == 1


def test_missing_joint_is_never_filled(tmp_path: Path) -> None:
    acts = _uniform(0.001, 1.0, 1 / 30, lambda t: {"a": t, "b": t})
    sts = _uniform(0.001, 1.0, 0.01, lambda t: {"a": t})  # the sim model has no joint b
    path = _episode(tmp_path, actions=acts, states=sts)
    with pytest.raises(ex.EpisodeRejected, match=r"observation.state has no value for joint\(s\) \['b'\]"):
        ex.episode_arrays(ex.load_episode(path), ex.Options())
    arr = ex.episode_arrays(ex.load_episode(path), ex.Options(drop_joints=("b",)))
    assert arr.joints == ["a"] and arr.notes == ["dropped joints ['b']"]
    with pytest.raises(ex.EpisodeRejected, match="not in the export joints"):
        ex.episode_arrays(ex.load_episode(path), ex.Options(drop_joints=("zz",)))


@pytest.mark.parametrize(("meta", "opts", "reason"), [
    ({"status": "incomplete"}, {}, "status"),
    ({"label": "unlabelled"}, {}, "label"),
    ({"label": "discard"}, {"labels": ("success", "fail")}, "label"),
    ({"outcome": "aborted", "end_reason": "estop"}, {}, "aborted"),
    ({"too_short": True}, {}, "too_short"),
    ({"state_source": "commanded"}, {}, "commanded"),
    ({"dropped_total": 3}, {}, "dropped"),
    ({"joint_order_violations": 1}, {}, "outside joint_order"),
])
def test_selection_reasons(meta: dict[str, Any], opts: dict[str, Any], reason: str) -> None:
    base = {"status": "complete", "label": "success", "outcome": "ended", "too_short": False,
            "state_source": "measured_sim", "dropped_total": 0}
    got = ex.selection_reasons({**base, **meta}, ex.Options(**opts))
    assert len(got) == 1 and reason in got[0]
    assert ex.selection_reasons(base, ex.Options()) == []


def test_options_widen_the_selection() -> None:
    meta = {"status": "complete", "label": "unlabelled", "outcome": "aborted",
            "too_short": True, "state_source": "commanded", "dropped_total": 1}
    opts = ex.Options(labels=("unlabelled",), include_aborted=True, include_too_short=True,
                      allow_commanded_state=True, allow_dropped=True)
    assert ex.selection_reasons(meta, opts) == []


def test_schema_and_plan_without_color(tmp_path: Path) -> None:
    feats = ex.feature_schema(JOINTS, None, use_videos=True)
    assert set(feats) == {"action", "observation.state", "observation.tracking_confidence"}
    assert feats["action"] == {"dtype": "float32", "shape": (2,), "names": JOINTS}
    feats = ex.feature_schema(JOINTS, (480, 640), use_videos=False)
    assert feats["observation.images.color"]["dtype"] == "image"
    assert feats["observation.images.color"]["shape"] == (480, 640, 3)
    acts = _uniform(0.001, 1.0, 1 / 30, lambda t: {"a": t, "b": t})
    _episode(tmp_path, actions=acts, states=acts)
    s = ex.plan_export([tmp_path], ex.Options()).summary()
    assert s["frames_total"] == 30 and "observation.images.color" not in s["features"]
    assert s["selected"][0]["has_color"] is False


def test_truncated_last_line_is_skipped(tmp_path: Path) -> None:
    acts = _uniform(0.001, 1.0, 1 / 30, lambda t: {"a": t, "b": t})
    path = _episode(tmp_path, actions=acts, states=acts)
    with (path / "action.jsonl").open("a", encoding="utf-8") as f:
        f.write('{"t_arrival": 1.0, "posi')
    ep = ex.load_episode(path)
    assert ep.bad_lines == 1 and len(ep.actions) == len(acts)


def test_mixed_robots_are_not_merged(tmp_path: Path) -> None:
    acts = _uniform(0.001, 1.0, 1 / 30, lambda t: {"a": t, "b": t})
    _episode(tmp_path, "episode_000000", actions=acts, states=acts)
    _episode(tmp_path, "episode_000001", actions=acts, states=acts, meta={"robot": "other"})
    plan = ex.plan_export([tmp_path], ex.Options())
    assert len(plan.selected) == 1 and "robot" in plan.rejected[0][1][0]


def test_writer_without_lerobot_fails_clearly(tmp_path: Path) -> None:
    try:
        import lerobot  # noqa: F401
    except ImportError:
        pass
    else:
        pytest.fail("lerobot is installed in this environment; this test expects it absent")
    acts = _uniform(0.001, 1.0, 1 / 30, lambda t: {"a": t, "b": t})
    _episode(tmp_path, actions=acts, states=acts)
    plan = ex.plan_export([tmp_path], ex.Options())
    with pytest.raises(ex.LeRobotUnavailableError, match="tools/dataset/README.md"):
        ex.write_lerobot(plan, tmp_path / "out", "local/x")
    assert not (tmp_path / "out").exists()
    with pytest.raises(SystemExit):
        ex.main([str(tmp_path)])  # --out / --repo-id required without --dry-run


def test_encoder_check_reports_instead_of_raising() -> None:
    got = ex.check_video_encoder("no_such_codec_xyz")
    assert got["available"] is False and got["codec"] == "no_such_codec_xyz" and got["reason"]
