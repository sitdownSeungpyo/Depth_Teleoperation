"""WP2 cross-robot benchmark (tools/eval_video/bench_*.py, tracker_cache.py, fetch_clips.py):
metric definitions on synthetic sequences, the tracker cache (bit-exact replay, refusal on a
different tracker / config / payload), byte-identical tables with N/A reasons, and a replay of
one synthetic cache through two sim robots (reproducible bench section, TALOS N/A), plus the
code-review fixes: no config override, every robot in the table, stale-cache refusal in `all`,
nothing-sent / E-stop latch reporting, full SkeletonFrame round trip, fingerprint refusals,
fetch_clips containment / https / limits, and a fast collision-free swing that never stalls."""

from __future__ import annotations

import copy
import inspect
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cpp" / "tools" / "e2e"))

from tools.eval_video import bench_metrics as BM  # noqa: E402
from tools.eval_video import bench_table as BT  # noqa: E402
from tools.eval_video import fetch_clips as FC  # noqa: E402
from tools.eval_video import tracker_cache as TC  # noqa: E402


# ===================================================================== metrics
def test_count_rising_counts_latch_onsets() -> None:
    assert BM.count_rising([]) == 0
    assert BM.count_rising([False, True, True, False, True]) == 2
    assert BM.count_rising([True, True]) == 1  # set from the first sample: one latch


def test_stall_flags_threshold_and_hold() -> None:
    t = {"r_elbow": 1.0, "r_shoulder_pitch": 0.0}
    pairs = [
        (t, {"r_elbow": 1.0, "r_shoulder_pitch": 0.0}),   # untouched
        (t, {"r_elbow": 0.4, "r_shoulder_pitch": 0.0}),   # 0.6 rad off -> stall
        (t, {"r_elbow": 0.5, "r_shoulder_pitch": 0.0}),   # exactly 0.5: not > threshold
        (t, {"r_elbow": 0.2, "r_shoulder_pitch": 0.0}),   # 0.8 off but a hold is active
    ]
    assert BM.stall_flags(pairs, [False, False, False, True]) == [False, True, False, False]
    sec = _section(avoid_pairs=pairs, avoid_held=[False, False, False, True], avoid_reason=None)
    assert sec["avoid.stall_frac"] == {"value": 0.25, "unit": "ratio", "status": "OK", "reason": None}


def _section(**kw: object) -> dict:
    base = dict(clearances=[0.02, -0.001, 0.01, -0.003], collision_reason=None,
                backstop_held=[False, True, False, False], hold_flags=[False, True, True, False],
                estop_flags=[False] * 4, frame_ids=[10, 11, 12, 13], frame_hold=[False, True, True, False],
                frame_estop=[False] * 4, avoid_pairs=None, avoid_held=None, avoid_reason="avoidance disabled",
                step_ms=[1.0, 2.0, 3.0, 4.0], forearm_err={"p95": 12.5, "max": 20.0})
    base.update(kw)
    return BM.bench_section(**base)  # type: ignore[arg-type]


def test_penetration_and_clearance_on_synthetic_trajectory() -> None:
    s = _section()
    assert s["selfcol.penetration_frac"]["value"] == 0.5
    assert s["selfcol.min_clearance_m.min"]["value"] == -0.003
    assert s["selfcol.min_clearance_m.p5"]["value"] == pytest.approx(np.percentile([0.02, -0.001, 0.01, -0.003], 5))
    assert s["selfcol.backstop_hold_frac"]["value"] == 0.25
    assert s["safety.hold_events"]["value"] == 1 and s["safety.estop_events"]["value"] == 0
    assert s["safety.hold_frac"]["value"] == 0.5 and s["safety.hold_first_frame"]["value"] == 11
    assert s["safety.estop_first_frame"] == {"value": None, "unit": "frame", "status": "NA",
                                             "reason": "never latched on a frame"}
    assert s["cost.step_ms.p50"]["value"] == 2.5
    assert list(s) == list(BM.METRIC_KEYS)


def test_latched_hold_counts_once_and_held_frames_never_stall() -> None:
    """A HOLD latched from frame 2 on (never cleared offline): one event, hold_frac and
    first frame reported, and the held frames' large avoidance gaps are not stalls."""
    t = {"r_elbow": 1.0}
    pairs = [(t, {"r_elbow": 1.0}), (t, {"r_elbow": 1.0})] + [(t, {"r_elbow": 0.0})] * 4
    held = [False, False, True, True, True, True]
    latched = [False, False, True, True, True, True]
    s = _section(clearances=[0.02] * 6, backstop_held=[False] * 6, hold_flags=latched + [True],
                 estop_flags=[False] * 7, frame_ids=list(range(6)), frame_hold=latched,
                 frame_estop=[False] * 6, avoid_pairs=pairs, avoid_held=held, avoid_reason=None)
    assert s["safety.hold_events"]["value"] == 1  # latched: saturates at 1
    assert s["safety.hold_first_frame"]["value"] == 2
    assert s["safety.hold_frac"]["value"] == pytest.approx(4 / 6)
    assert s["avoid.stall_frac"]["value"] == 0.0  # 1 rad gaps, but all while held


def test_nothing_sent_is_reported_with_its_reason_and_nonfinite_clearance_is_an_error() -> None:
    reason = "nothing sent (arm refused / E-stopped: bench test)"
    s = _section(clearances=[None, None, None, None], nothing_sent_reason=reason)
    for k in ("selfcol.min_clearance_m.p5", "selfcol.min_clearance_m.min", "selfcol.penetration_frac"):
        assert s[k]["status"] == "NA" and s[k]["reason"] == reason, k
    assert s["selfcol.backstop_hold_frac"]["value"] == 0.25  # over cmd frames, still defined
    # a partly-sent run: clearance stats over the sent frames only
    part = _section(clearances=[None, 0.02, None, -0.01])
    assert part["selfcol.penetration_frac"]["value"] == 0.5
    with pytest.raises(ValueError, match="non-finite clearance on cmd frame index"):
        _section(clearances=[0.02, math.nan, 0.01, 0.0])


def test_no_collision_model_is_na_with_reason_never_zero() -> None:
    s = _section(clearances=None, collision_reason="no collision model: talos_upperbody", backstop_held=[])
    for k in ("selfcol.min_clearance_m.p5", "selfcol.min_clearance_m.min", "selfcol.penetration_frac",
              "selfcol.backstop_hold_frac"):
        assert s[k]["status"] == "NA" and s[k]["value"] is None
        assert s[k]["reason"].startswith("no collision model")
    assert s["selfcol.mesh_min_distance_m"]["reason"] == BM.MESH_NA_REASON
    assert s["avoid.stall_frac"] == {"value": None, "unit": "ratio", "status": "NA", "reason": "avoidance disabled"}


def test_empty_inputs_are_na_not_zero() -> None:
    s = _section(clearances=[], backstop_held=[], step_ms=[], forearm_err=None, avoid_reason=None, avoid_pairs=[])
    for k in ("selfcol.penetration_frac", "selfcol.backstop_hold_frac", "avoid.stall_frac",
              "cost.step_ms.p50", "tracking.forearm_err_deg.p95"):
        assert s[k]["status"] == "NA" and s[k]["reason"], k


def test_cells_require_reason_or_value() -> None:
    with pytest.raises(ValueError):
        BM.na("", "m")
    with pytest.raises(ValueError):
        BM.ok(math.nan, "m")
    with pytest.raises(ValueError, match="without a reason"):
        BM.check_cell("k", {"value": None, "unit": "m", "status": "NA", "reason": None})
    with pytest.raises(ValueError, match="without a finite value"):
        BM.check_cell("k", {"value": None, "unit": "m", "status": "OK", "reason": None})


# ===================================================================== cache
def _frames(n: int = 4) -> list[dict]:
    from core.types import SkeletonFrame

    out = []
    for k in range(n):
        kp = {"left_shoulder": np.array([0.1 / 3.0, 1.0 + k * 1e-17, math.pi]),
              "right_shoulder": np.array([-0.18, 0.2, math.nan]) if k == 1 else np.array([-0.18, 0.2, 0.3])}
        out.append({"k": k, "src": 2 * k, "t": k / 30.0, "wh": (640, 480), "status": "ok",
                    "score": {"left_shoulder": 0.9}, "kp2d": {"left_shoulder": [1.5, 2.25]}, "hands": [],
                    "skeleton": SkeletonFrame(timestamp=k / 30.0, keypoints=kp,
                                              confidence={"left_shoulder": 0.9, "right_shoulder": 0.8})})
    out.append({"k": n, "src": 2 * n, "t": n / 30.0, "wh": (640, 480), "status": "no_body", "score": None,
                "kp2d": None, "hands": [], "skeleton": None})
    return out


FP = {"body_backend": "mediapipe", "hand_backend": "mediapipe", "tracker_cfg_sha256": "a" * 64,
      "models": {"model_asset_path": "b" * 64}, "mediapipe_version": "0.10.35",
      "detection_code_sha256": "d" * 64}


def _save(path: Path, frames: list[dict]) -> dict:
    return TC.save(path, frames, fp=FP, clip={"name": "wt_sofie", "sha256": "c" * 64, "pinned": True},
                   target_fps=25.0, max_frames=0, info={"body_kind": "world3d_hip"})


def test_cache_roundtrip_is_bit_exact(tmp_path: Path) -> None:
    fr = _frames()
    h = _save(tmp_path / "c.json", fr)
    header, back = TC.load(tmp_path / "c.json", expect_fp=FP, expect_clip_sha256="c" * 64)
    assert header["frames_sha256"] == h["frames_sha256"] and header["n_frames"] == len(fr)
    for a, b in zip(fr, back, strict=True):
        assert a["k"] == b["k"] and a["t"] == b["t"] and tuple(a["wh"]) == b["wh"]
        if a["skeleton"] is None:
            assert b["skeleton"] is None
            continue
        assert b["skeleton"].timestamp == a["skeleton"].timestamp
        for n, v in a["skeleton"].keypoints.items():
            assert np.array_equal(v, b["skeleton"].keypoints[n], equal_nan=True)
            assert b["skeleton"].keypoints[n].dtype == np.float64
        assert b["skeleton"].confidence == a["skeleton"].confidence
    # the same frames give the same file bytes
    _save(tmp_path / "d.json", fr)
    assert (tmp_path / "c.json").read_bytes() == (tmp_path / "d.json").read_bytes()


def test_cache_refuses_corruption_and_other_tracker(tmp_path: Path) -> None:
    p = tmp_path / "c.json"
    _save(p, _frames())
    for key, val in (("tracker_cfg_sha256", "f" * 64), ("body_backend", "rtmpose")):
        with pytest.raises(TC.CacheMismatch, match=key):
            TC.load(p, expect_fp={**FP, key: val})
    with pytest.raises(TC.CacheMismatch, match="model model_asset_path"):
        TC.load(p, expect_fp={**FP, "models": {"model_asset_path": "e" * 64}})
    # a model configured but not on this machine: refused unless explicitly allowed
    with pytest.raises(TC.CacheMismatch, match="not found on this machine.*--allow-missing-models"):
        TC.load(p, expect_fp={**FP, "models": {"model_asset_path": "missing"}})
    TC.load(p, expect_fp={**FP, "models": {"model_asset_path": "missing"}}, allow_missing_models=True)
    with pytest.raises(TC.CacheMismatch, match="detection_code_sha256 .*detection source code changed"):
        TC.load(p, expect_fp={**FP, "detection_code_sha256": "0" * 64})
    with pytest.raises(TC.CacheMismatch, match="mediapipe_version .*installed mediapipe differs"):
        TC.load(p, expect_fp={**FP, "mediapipe_version": "0.10.14"})
    with pytest.raises(TC.CacheMismatch, match="clip sha256"):
        TC.load(p, expect_clip_sha256="0" * 64)
    data = json.loads(p.read_text(encoding="utf-8"))
    data["frames"][0]["t"] = 0.5
    p.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(TC.CacheMismatch, match="frames_sha256"):
        TC.load(p)


def test_cache_roundtrip_keeps_every_skeleton_field_and_nan_side_fields(tmp_path: Path) -> None:
    fr = _frames(3)
    fr[1]["skeleton"].operator_reacquired = True
    fr[0].update({"infer_ms": math.nan, "score": {"left_shoulder": math.nan},
                  "kp2d": {"left_shoulder": [math.nan, 2.5]}, "world3d_rejects": {"right": math.inf}})
    _save(tmp_path / "c.json", fr)
    _, back = TC.load(tmp_path / "c.json")
    assert [f["skeleton"].operator_reacquired for f in back[:3]] == [False, True, False]
    assert math.isnan(back[0]["infer_ms"]) and math.isnan(back[0]["score"]["left_shoulder"])
    assert math.isnan(back[0]["kp2d"]["left_shoulder"][0]) and back[0]["kp2d"]["left_shoulder"][1] == 2.5
    assert back[0]["world3d_rejects"] == {"right": math.inf}
    raw = json.loads((tmp_path / "c.json").read_text(encoding="utf-8"))
    assert set(raw["frames"][0]["skeleton"]) == set(TC.SKELETON_FIELDS)
    # a format-1 cache (no operator_reacquired) is refused with a rebuild hint
    raw["format"] = "drlabs-tracker-cache/1"
    (tmp_path / "old.json").write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(TC.CacheMismatch, match="drlabs-tracker-cache/1.*rebuild it"):
        TC.load(tmp_path / "old.json")


def test_fingerprint_records_mediapipe_and_detection_code_and_skips_unused_hand_model(tmp_path: Path) -> None:
    from tools.eval_video import bench_run as BR

    pose = tmp_path / "pose.task"
    pose.write_bytes(b"pose")
    cfg = {"tracker": {"realsense": {"model_asset_path": str(pose),
                                     "hand_model_asset_path": str(tmp_path / "absent_hand.task")}}}
    fp = TC.fingerprint(cfg, "mediapipe", "none")
    assert fp["models"] == {"model_asset_path": TC.file_sha256(pose)}  # hand model not used, not required
    assert fp["mediapipe_version"] == TC.mediapipe_version()
    assert len(fp["detection_code_sha256"]) == 64
    assert TC.fingerprint(cfg, "mediapipe", "mediapipe")["models"]["hand_model_asset_path"] == "missing"
    BR.check_models(cfg, "none")  # L6: no hand model needed without hands
    with pytest.raises(SystemExit, match="hand_model_asset_path not found"):
        BR.check_models(cfg, "mediapipe")
    # the detection code hash follows the source
    (tmp_path / "tracker").mkdir()
    (tmp_path / "tracker" / "body_backend.py").write_text("x = 1\n", encoding="utf-8")
    h1 = TC.detection_code_sha256(tmp_path)
    (tmp_path / "tracker" / "body_backend.py").write_text("x = 2\n", encoding="utf-8")
    assert TC.detection_code_sha256(tmp_path) != h1


_DETECTION_IMPORT_SNIPPET = """
import importlib, json, sys
for mod in ("itu_sidecar.pipeline", "itu_sidecar.adapters", "itu_sidecar.connection", "itu_sidecar.protocol",
            "tracker.realsense_tracker", "tracker.operator_lock", "tracker.lr_guard", "tracker.gravity",
            "tracker.hmr2_body_backend", "tracker.rtmpose_body_backend"):
    importlib.import_module(mod)
print(json.dumps(sorted(m.__file__ for n, m in list(sys.modules.items())
                        if n.split(".")[0] in ("tracker", "itu_sidecar") and getattr(m, "__file__", None))))
"""


def _detection_modules_in_fresh_interpreter() -> set[Path]:
    """tracker.* / itu_sidecar.* files a fresh interpreter loads for the offline detection path."""
    import os
    import subprocess

    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")])}
    out = subprocess.run([sys.executable, "-c", _DETECTION_IMPORT_SNIPPET], cwd=ROOT, env=env,
                         capture_output=True, text=True, timeout=120, check=True).stdout
    return {Path(f).resolve() for f in json.loads(out.strip().splitlines()[-1])}


def _uncovered_by_detection_code(loaded: set[Path], detection_code: tuple[str, ...]) -> list[str]:
    covered: set[Path] = set()
    for rel in detection_code:
        p = ROOT / rel
        covered |= {p.resolve()} if p.is_file() else {f.resolve() for f in p.rglob("*.py")}
    return sorted(str(x) for x in loaded - covered)


def test_detection_code_hash_covers_every_imported_detection_module() -> None:
    """Every tracker / itu_sidecar module the detection path imports (fresh interpreter, so
    independent of test order) is in DETECTION_CODE."""
    loaded = _detection_modules_in_fresh_interpreter()
    assert loaded
    assert _uncovered_by_detection_code(loaded, TC.DETECTION_CODE) == []


def test_detection_code_coverage_check_reports_a_missing_module() -> None:
    """The comparison can fail: dropping a module from the list names it as uncovered."""
    loaded = _detection_modules_in_fresh_interpreter()
    victim = (ROOT / "tracker" / "lr_guard.py").resolve()
    assert victim in loaded
    reduced = tuple(r for r in TC.DETECTION_CODE if r != "tracker/lr_guard.py")
    assert reduced != TC.DETECTION_CODE
    assert _uncovered_by_detection_code(loaded, reduced) == [str(victim)]


def test_tracker_cfg_hash_ignores_model_paths_only() -> None:
    cfg = {"tracker": {"realsense": {"model_asset_path": "/a/pose.task", "fps": 30.0}}}
    other_path = copy.deepcopy(cfg)
    other_path["tracker"]["realsense"]["model_asset_path"] = "/b/pose.task"
    other_fps = copy.deepcopy(cfg)
    other_fps["tracker"]["realsense"]["fps"] = 25.0
    assert TC.tracker_cfg_sha256(cfg) == TC.tracker_cfg_sha256(other_path)
    assert TC.tracker_cfg_sha256(cfg) != TC.tracker_cfg_sha256(other_fps)


def test_eval_configs_share_one_tracker_section() -> None:
    """Every robot can replay a cache made with any of them (fingerprint check)."""
    from tools.eval_video import bench_run as BR

    hashes = {r: TC.tracker_cfg_sha256(BR.prepare_cfg(p, 30.0)) for r, p in BR.BENCH_ROBOTS.items()}
    assert len(set(hashes.values())) == 1, hashes


# ===================================================================== table
def _record(robot: str, clip: str = "wt_sofie", frames_sha: str = "1" * 64, **cells: dict) -> dict:
    bench = _section(avoid_reason=None, avoid_pairs=[({"r_elbow": 0.0}, {"r_elbow": 0.0})], avoid_held=[False])
    if robot == "talos":
        bench = _section(clearances=None, collision_reason="no collision model: talos_upperbody not in "
                         "self_collision.models", backstop_held=[], avoid_reason="avoidance off: no collision model")
    bench.update(cells)
    return {"meta": {"robot": robot, "clip": clip, "config": f"tools/eval_video/{robot}.yaml",
                     "config_sha256": "9" * 64, "command_model": robot,
                     "clip_sha256": "c" * 64, "clip_sha256_pinned": True,
                     "cmd_frames": 4, "sent_frames": 4,
                     "tracker_cache": {"frames_sha256": frames_sha, "n_frames": 4, "max_frames": 4,
                                       "target_fps": 25.0,
                                       "fingerprint": {"body_backend": "mediapipe", "hand_backend": "mediapipe"}},
                     "git": {"head": "0123456789abcdef", "pipeline_diff_sha256": "f" * 64},
                     "host": {"platform": "test"}},
            "bench": bench}


def test_table_is_byte_identical_and_shows_na_reasons() -> None:
    recs = [_record("talos"), _record("g1"), _record("upperbody_sim")]
    a = BT.build(recs)
    b = BT.build(list(reversed(copy.deepcopy(recs))))
    assert a == b
    md, csv_text, js = a
    rows = [ln for ln in md.splitlines() if ln.startswith("| ")]
    # every benchmark robot, table order; booster_t1 / apollo have no run
    assert [r.split(" | ")[0][2:] for r in rows[1:]] == list(BT.ROBOT_ORDER)
    talos = rows[-1]
    assert "N/A(no collision model: talos_upperbody not in self_collision.models)" in talos
    assert f"N/A({BM.MESH_NA_REASON})" in rows[1]
    assert "simulation / host only" in md and "small sample" in md
    assert BT.COST_NOTE in md and "not the production step cost" in md and BT.LATCH_NOTE in md
    assert "CC BY-SA 4.0" in md and "Wikitongues" in md  # footer from clips.json
    assert "frames_sha256 " + "1" * 64 in md
    lines = csv_text.splitlines()
    assert lines[0] == "robot,clip,metric,value,unit,status,reason"
    na_rows = [ln for ln in lines if ln.startswith("talos,wt_sofie,selfcol.penetration_frac,")]
    assert na_rows == ["talos,wt_sofie,selfcol.penetration_frac,,ratio,NA,"
                       "no collision model: talos_upperbody not in self_collision.models"]
    cells = json.loads(js)["cells"]
    assert all((c["value"] is None) == (c["status"] == "NA") for c in cells)
    assert all(c["reason"] for c in cells if c["status"] == "NA")


def test_table_marks_missing_runs_and_rejects_unexplained_gaps() -> None:
    recs = [_record("g1", "wt_sofie"), _record("g1", "nsl_anthem", "2" * 64), _record("talos", "wt_sofie")]
    md, csv_text, _ = BT.build(recs)
    assert f"N/A({BT.NOT_RUN})" in md
    assert "talos,nsl_anthem,avoid.stall_frac,,,NA,not run" in csv_text
    # a robot with no run at all keeps its row (it does not disappear)
    rows = {ln.split(" | ")[0][2:]: ln for ln in md.splitlines() if ln.startswith("| ") and "<br>" not in ln}
    assert set(rows) == set(BT.ROBOT_ORDER)
    assert rows["apollo"].count(f"N/A({BT.NOT_RUN})") == 2 * len(BM.METRIC_KEYS)
    assert "- robot `apollo`: not run" in md
    assert "apollo,wt_sofie,safety.hold_events,,,NA,not run" in csv_text
    # an explicit robot list narrows the rows; a run outside it is an error
    md2, _, _ = BT.build([_record("g1")], robots=["g1", "talos"])
    assert [ln.split(" | ")[0][2:] for ln in md2.splitlines() if ln.startswith("| ")][1:] == ["g1", "talos"]
    with pytest.raises(ValueError, match="not in the table's robots"):
        BT.build([_record("talos")], robots=["g1"])
    bad = _record("g1", **{"avoid.stall_frac": {"value": None, "unit": "ratio", "status": "NA", "reason": ""}})
    with pytest.raises(ValueError, match="without a reason"):
        BT.build([bad])
    gap = _record("g1")
    del gap["bench"]["safety.hold_events"]
    with pytest.raises(ValueError, match="missing"):
        BT.build([gap])


def test_table_rejects_different_tracker_outputs_and_ubp() -> None:
    with pytest.raises(ValueError, match="different tracker outputs"):
        BT.build([_record("g1"), _record("talos", frames_sha="3" * 64)])
    with pytest.raises(ValueError, match="excluded"):
        BT.build([_record("ubp")])


def test_table_robot_order_matches_runner() -> None:
    from tools.eval_video import bench_run as BR

    assert tuple(BR.BENCH_ROBOTS) == BT.ROBOT_ORDER
    assert "ubp" not in BR.BENCH_ROBOTS and "ubp" in BR.FROZEN_ROBOTS
    with pytest.raises(SystemExit, match="excluded"):
        BR.resolve_robot("ubp")


# ===================================================================== fetch_clips
def test_fetch_clips_verifies_sha256(tmp_path: Path) -> None:
    src = tmp_path / "src.webm"
    src.write_bytes(b"clip bytes")
    good = {"file": "video.webm", "download_url": src.as_uri(), "sha256": FC.sha256_of(src)}
    root = tmp_path / "videos"
    kw = dict(timeout_s=5, _allow_file_url=True)
    assert FC.fetch_one("c", good, root, verify_only=False, **kw) == "ok"
    assert (root / "c" / "video.webm").read_bytes() == b"clip bytes"
    assert FC.fetch_one("c", good, root, verify_only=True, **kw) == "ok"
    bad = {**good, "sha256": "0" * 64}
    with pytest.raises(RuntimeError, match="sha256"):
        FC.fetch_one("d", bad, root, verify_only=False, **kw)
    assert not (root / "d" / "video.webm").exists() and not (root / "d" / "video.webm.part").exists()
    with pytest.raises(RuntimeError, match="no sha256"):
        FC.fetch_one("e", {k: v for k, v in good.items() if k != "sha256"}, root, verify_only=False, **kw)


def test_fetch_clips_refuses_mismatch_traversal_non_https_and_limits(tmp_path: Path) -> None:
    src = tmp_path / "src.webm"
    src.write_bytes(b"clip bytes" * 1000)
    good = {"file": "video.webm", "download_url": src.as_uri(), "sha256": FC.sha256_of(src)}
    root = tmp_path / "videos"
    # an existing file with other bytes: refused, left as it is (not overwritten)
    (root / "m").mkdir(parents=True)
    (root / "m" / "video.webm").write_bytes(b"other")
    with pytest.raises(RuntimeError, match=r"m: .* sha256 \w+ != pinned"):
        FC.fetch_one("m", good, root, timeout_s=5, verify_only=False, _allow_file_url=True)
    assert (root / "m" / "video.webm").read_bytes() == b"other"
    # a `file` (or clip name) that escapes --videos-root
    for name, entry in (("t", {**good, "file": "../../evil.webm"}), ("../x", good)):
        with pytest.raises(RuntimeError, match="outside --videos-root"):
            FC.fetch_one(name, entry, root, timeout_s=5, verify_only=False, _allow_file_url=True)
    assert not (tmp_path / "evil.webm").exists() and not (tmp_path / "x").exists()
    # https only (file: needs the test-only flag; http never)
    for url in (src.as_uri(), "http://example.invalid/v.webm"):
        with pytest.raises(RuntimeError, match="https only"):
            FC.fetch_one("s", {**good, "download_url": url}, root, timeout_s=5, verify_only=False)
    # size limit and overall deadline: refused, no partial file left
    with pytest.raises(RuntimeError, match="max-bytes 100"):
        FC.fetch_one("b", good, root, timeout_s=5, verify_only=False, max_bytes=100, _allow_file_url=True)
    with pytest.raises(RuntimeError, match="deadline"):
        FC.fetch_one("d", good, root, timeout_s=5, verify_only=False, deadline_s=-1.0, _allow_file_url=True)
    for n in ("b", "d"):
        assert not (root / n / "video.webm").exists() and not (root / n / "video.webm.part").exists()


def test_clips_json_pins_the_video_clips() -> None:
    clips = json.loads((ROOT / "tools/eval_video/clips.json").read_text(encoding="utf-8"))
    for name in ("wt_sofie", "nsl_anthem", "gsl_bicycle"):
        assert len(clips[name]["sha256"]) == 64


# ===================================================================== replay (mujoco)
WT_SOFIE_PIN = json.loads((ROOT / "tools/eval_video/clips.json").read_text(encoding="utf-8"))["wt_sofie"]["sha256"]


def _across_chest(n: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Right arm raised across the chest (upper-arm, forearm directions)."""
    out = []
    for i in range(n):
        a = min(1.0, i / (0.6 * n)) * 1.3
        u = np.array([-0.5 * math.sin(a), -math.cos(a), math.sin(a)])
        f = np.array([-0.9 * math.sin(a), -0.2, 0.4])
        out.append((u / np.linalg.norm(u), f / np.linalg.norm(f)))
    return out


def _synthetic_cache(path: Path, n: int = 50, right: list[tuple[np.ndarray, np.ndarray]] | None = None) -> None:
    """World3d frames of an operator moving the right arm (default: raised across
    the chest), with the sidecar fields compute_metrics reads, saved as a tracker
    cache made with the shared eval tracker config (clip: wt_sofie, its clips.json pin)."""
    pytest.importorskip("mujoco")
    from tools.eval_video import bench_run as BR
    from tools.eval_video import dynamics as D
    from tools.eval_video import synth_gt as G

    cfg = BR.prepare_cfg(BR.BENCH_ROBOTS["upperbody_sim"], 30.0)
    right = right or _across_chest(n)
    seq = [D.skeleton({"right": r, "left": (D.DOWN, D.DOWN)}, (0.25, 0.25)) for r in right]
    cams = [G.to_camera(s, G.CAM["distance"]) for s in seq]
    frames = G.frames_world3d(cfg, cams, None, 0.0)
    for fr, cam in zip(frames, cams, strict=True):
        px = {k: list(v) for k, v in G.project(cam).items()}
        fr.update({"wh": (G.CAM["w"], G.CAM["h"]), "status": "ok", "infer_ms": 0.0, "kp2d": px, "kp2d_pre": px,
                   "guard": "none", "world3d_rejects": {}, "operator": None, "operator_reacquired": False,
                   "score": {k: 0.99 for k in px}, "wrist_xy": None, "hands": []})
    fp = TC.fingerprint(cfg, "mediapipe", "mediapipe")
    TC.save(path, frames, fp=fp, clip={"name": "wt_sofie", "sha256": WT_SOFIE_PIN, "pinned": True,
                                       "source_fps": 30.0, "max_side": 0},
            target_fps=30.0, max_frames=len(right), info={"body_kind": "world3d_hip"})


@pytest.fixture(scope="module")
def synth_cache(tmp_path_factory: pytest.TempPathFactory) -> Path:
    p = tmp_path_factory.mktemp("bench") / "cache.json"
    _synthetic_cache(p)
    return p


def test_replay_is_reproducible_and_matches_direct_run(synth_cache: Path, tmp_path: Path) -> None:
    from tools.eval_video import bench_run as BR
    from tools.eval_video import run_eval as R

    orig = R.TeleopStep
    a = BR.replay_robot(synth_cache, "upperbody_sim", tmp_path / "a", allow_missing_models=True)
    b = BR.replay_robot(synth_cache, "upperbody_sim", tmp_path / "b", allow_missing_models=True)
    assert R.TeleopStep is orig  # instrumentation removed after the run
    assert a["meta"]["cmd_frames"] > 0 and a["meta"]["sent_frames"] == a["meta"]["cmd_frames"]
    assert BM.deterministic_part(a["bench"]) == BM.deterministic_part(b["bench"])  # A2-2
    assert a["bench"]["selfcol.min_clearance_m.min"]["status"] == "OK"
    assert a["bench"]["avoid.stall_frac"]["status"] == "OK"
    assert a["meta"]["tracker_cache"]["frames_sha256"] == json.loads(
        synth_cache.read_text(encoding="utf-8"))["frames_sha256"]
    m = json.loads((tmp_path / "a" / "metrics.json").read_text(encoding="utf-8"))
    assert set(m) == {"meta", "metrics", "gate", "bench"} and set(m["gate"]) >= {"A1", "A2", "A11"}
    # the instrumented, cached replay sends exactly what plain run_teleop sends on the same frames
    _, frames = TC.load(synth_cache)
    cfg = BR.prepare_cfg(BR.BENCH_ROBOTS["upperbody_sim"], 30.0)
    plain = R.run_teleop(cfg, frames, "numik")
    rec = BR._Recorder()
    with BR._instrumented(rec):
        inst = R.run_teleop(cfg, TC.load(synth_cache)[1], "numik")
    assert inst["sent"] == plain["sent"]
    assert [r.stage for r in inst["results"]] == [r.stage for r in plain["results"]]


def test_replay_talos_reports_na_not_zero(synth_cache: Path, tmp_path: Path) -> None:
    from tools.eval_video import bench_run as BR

    t = BR.replay_robot(synth_cache, "talos", tmp_path / "t", allow_missing_models=True)["bench"]
    for k in ("selfcol.min_clearance_m.p5", "selfcol.penetration_frac", "selfcol.backstop_hold_frac"):
        assert t[k]["status"] == "NA" and t[k]["reason"].startswith("no collision model"), t[k]
    assert t["avoid.stall_frac"]["status"] == "NA"
    assert t["cost.step_ms.p50"]["status"] == "OK"
    md, _, _ = BT.build(BT.load_runs([tmp_path]))
    assert "N/A(no collision model: talos_upperbody not in self_collision.models)" in md


def test_replay_refuses_a_cache_of_another_tracker_config(synth_cache: Path, tmp_path: Path) -> None:
    from tools.eval_video import bench_run as BR

    data = json.loads(synth_cache.read_text(encoding="utf-8"))
    data["fingerprint"]["tracker_cfg_sha256"] = "0" * 64
    other = tmp_path / "other.json"
    other.write_text(TC.canonical_json(data), encoding="utf-8")
    with pytest.raises(TC.CacheMismatch, match="tracker_cfg_sha256"):
        BR.replay_robot(other, "g1", tmp_path / "x", allow_missing_models=True)


def test_replay_refuses_missing_models_and_other_clip_pin(synth_cache: Path, tmp_path: Path) -> None:
    from tools.eval_video import bench_run as BR

    with pytest.raises(TC.CacheMismatch, match="model_asset_path is configured but not found.*--allow-missing-models"):
        BR.replay_robot(synth_cache, "g1", tmp_path / "m", pose_model=tmp_path / "absent_pose.task")
    assert not (tmp_path / "m").exists()
    data = json.loads(synth_cache.read_text(encoding="utf-8"))
    data["clip"]["sha256"] = "c" * 64  # not the clips.json pin
    other = tmp_path / "other.json"
    other.write_text(TC.canonical_json(data), encoding="utf-8")
    with pytest.raises(TC.CacheMismatch, match="clip sha256"):
        BR.replay_robot(other, "g1", tmp_path / "x", allow_missing_models=True)


def test_replay_has_no_config_override(synth_cache: Path, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """`replay --robot g1 --config config/ubp.yaml` used to run ubp's config labelled g1."""
    from tools.eval_video import bench_run as BR

    assert "config" not in inspect.signature(BR.replay_robot).parameters
    with pytest.raises(SystemExit) as ei:
        BR.main(["replay", "--cache", str(synth_cache), "--robot", "g1", "--out", str(tmp_path / "o"),
                 "--config", str(ROOT / "config" / "ubp.yaml")])
    assert ei.value.code == 2 and "unrecognized arguments: --config" in capsys.readouterr().err
    assert not (tmp_path / "o").exists()
    with pytest.raises(SystemExit, match="'ubp' is excluded"):
        BR.replay_robot(synth_cache, "ubp", tmp_path / "u", allow_missing_models=True)


def test_all_refuses_a_stale_cache(synth_cache: Path, tmp_path: Path) -> None:
    from tools.eval_video import bench_run as BR

    out = tmp_path / "out"
    (out / "cache").mkdir(parents=True)
    shutil.copy(synth_cache, out / "cache" / "wt_sofie.json")  # made with max_frames 50, 30 fps
    argv = ["all", "--clip", "wt_sofie", "--videos-root", str(tmp_path / "videos"), "--robots", "g1",
            "--out", str(out), "--allow-missing-models"]
    with pytest.raises(SystemExit, match=r"does not match this request: max_frames 50 != requested 120.*"
                                         r"Refusing to reuse it"):
        BR.main(argv + ["--max-frames", "120"])
    with pytest.raises(SystemExit, match=r"target_fps 30.0 != effective requested 25.0"):
        BR.main(argv + ["--max-frames", "50", "--target-fps", "25"])
    data = json.loads(synth_cache.read_text(encoding="utf-8"))
    data["fingerprint"]["detection_code_sha256"] = "0" * 64
    data["clip"]["sha256"] = "c" * 64
    (out / "cache" / "wt_sofie.json").write_text(TC.canonical_json(data), encoding="utf-8")
    with pytest.raises(SystemExit, match=r"clip sha256 c+ != clips.json pin .*detection source code changed"):
        BR.main(argv + ["--max-frames", "50"])
    assert not (out / "runs").exists()  # nothing replayed on a refused cache


class _EstopAt:
    """A TeleopStep that latches the E-stop before on_frame call ``n`` (a real
    SafetyLayer latch; nothing clears it offline)."""

    def __init__(self, n: int) -> None:
        self.n = n

    def __call__(self, base: type) -> type:
        n = self.n

        class _Step(base):  # type: ignore[misc, valid-type]
            calls = 0

            def on_frame(self, frame, now, gravity_up):  # type: ignore[no-untyped-def]
                if _Step.calls >= n:
                    self._safety.trigger_estop("bench test")
                _Step.calls += 1
                return super().on_frame(frame, now=now, gravity_up=gravity_up)

        return _Step


def test_replay_estop_latch_counts_once_and_excludes_held_frames(synth_cache: Path, tmp_path: Path,
                                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    from tools.eval_video import bench_run as BR
    from tools.eval_video import run_eval as R

    monkeypatch.setattr(R, "TeleopStep", _EstopAt(30)(R.TeleopStep))
    rec = BR.replay_robot(synth_cache, "upperbody_sim", tmp_path / "e", allow_missing_models=True)
    b = rec["bench"]
    assert b["safety.estop_events"]["value"] == 1  # latched, saturates at 1
    assert b["safety.estop_first_frame"]["value"] == 30
    assert rec["meta"]["final_safety"]["estop_reason"] == "bench test"
    assert b["avoid.stall_frac"]["status"] == "OK"
    m = json.loads((tmp_path / "e" / "metrics.json").read_text(encoding="utf-8"))
    assert m["bench"] == json.loads((tmp_path / "e" / "bench.json").read_text(encoding="utf-8"))["bench"]
    assert not list((tmp_path / "e").glob("*.tmp"))  # temp file + rename


def test_replay_nothing_sent_reports_estop_not_no_cmd_frames(synth_cache: Path, tmp_path: Path,
                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    from tools.eval_video import bench_run as BR
    from tools.eval_video import run_eval as R

    monkeypatch.setattr(R, "TeleopStep", _EstopAt(0)(R.TeleopStep))
    rec = BR.replay_robot(synth_cache, "upperbody_sim", tmp_path / "n", allow_missing_models=True)
    b, meta = rec["bench"], rec["meta"]
    assert meta["sent_frames"] == 0 and meta["cmd_frames"] > 0  # cmd frames exist, nothing went out
    want = "nothing sent (arm refused / E-stopped: bench test)"
    for k in ("selfcol.min_clearance_m.p5", "selfcol.min_clearance_m.min", "selfcol.penetration_frac"):
        assert b[k] == {"value": None, "unit": b[k]["unit"], "status": "NA", "reason": want}, b[k]
    assert b["safety.estop_first_frame"]["value"] == 0


def test_fast_collision_free_swing_never_stalls(tmp_path: Path) -> None:
    """Reviewer question (a): the avoidance's per-step cap (max_step_rad) applies only
    to its search; a clear target on a clear chord is returned unchanged, so a fast
    swing away from the body gives stall_frac 0 even with per-frame IK target jumps
    well above STALL_THRESHOLD_RAD."""
    from tools.eval_video import bench_run as BR
    from tools.eval_video import dynamics as D
    from tools.eval_video import run_eval as R

    swing = []
    for i in range(40):  # right arm straight, down -> sideways-up in 2 frames, back, repeated
        a = (0.0, 0.8, 1.6, 0.8)[(i // 5) % 4] if i >= 10 else 0.0
        u = math.cos(a) * D.DOWN + math.sin(a) * D.LAT
        swing.append((u, u))
    cache = tmp_path / "swing.json"
    _synthetic_cache(cache, right=swing)
    rec = BR.replay_robot(cache, "upperbody_sim", tmp_path / "s", allow_missing_models=True)
    assert rec["bench"]["avoid.stall_frac"]["value"] == 0.0
    assert rec["bench"]["selfcol.penetration_frac"]["value"] == 0.0
    # the swing is fast: the IK target jumps more than the stall threshold from the last output
    r = BR._Recorder()
    with BR._instrumented(r):
        R.run_teleop(BR.prepare_cfg(BR.BENCH_ROBOTS["upperbody_sim"], 30.0), TC.load(cache)[1], "numik")
    pairs = [row["avoid"] for row in r.rows if row["stage"] == "cmd"]
    jumps = [BM.max_joint_gap(t, prev_out) for (t, _), (_, prev_out) in zip(pairs[1:], pairs[:-1], strict=True)]
    assert max(jumps) > BM.STALL_THRESHOLD_RAD
    assert all(BM.max_joint_gap(t, o) == 0.0 for t, o in pairs)  # output == target on every frame
