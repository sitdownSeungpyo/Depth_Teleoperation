"""Cross-robot retargeting benchmark (docs/EXTENSION_SPEC.md WP2): one tracker run
per clip, cached; every sim robot profile replays that identical cache.

    # 1) detect once, cache (MediaPipe; the only step that reads the video)
    python tools/eval_video/bench_run.py cache --clip wt_sofie --videos-root VIDEOS \\
        --pose-model P.task --hand-model H.task --max-frames 90 --out-cache OUT/cache/wt_sofie.json
    # 2) replay one robot on it (Mode N, mock publisher; writes metrics.json + bench.json)
    python tools/eval_video/bench_run.py replay --cache OUT/cache/wt_sofie.json --robot g1 \\
        --out OUT/runs/wt_sofie/g1
    # 1 + 2 for several robots (one subprocess per robot, sequential: R2-5) + the table
    python tools/eval_video/bench_run.py all --clip wt_sofie --videos-root VIDEOS \\
        --pose-model P.task --hand-model H.task --max-frames 90 \\
        --robots upperbody_sim,g1,booster_t1,apollo,talos --out OUT

Simulation only: run_eval.run_teleop drives TeleopStep + SafetyLayer with the
synchronous capture publisher (``publisher_kind="mock"``); no publisher, serial
port or device is opened. Robot ``ubp`` (hardware, frozen) is refused.

Every robot runs Mode N (``numik``: the robot's own MuJoCo IK model). Mode A has
kinematics tables for ubp / upperbody_sim only, so it cannot be compared across
robots.

The per-frame instrumentation (on_frame wall clock, the avoidance's input and
output, the safety latches) is a TeleopStep subclass that run_eval.run_teleop
constructs while :func:`_instrumented` is active (run_eval.py is not modified;
its own CLI output is unchanged). That swaps the module global
``run_eval.TeleopStep``, which is NOT thread-safe: one replay per process at a
time (``all`` runs every robot in its own subprocess).

``replay`` always uses the robot's own eval config (:data:`BENCH_ROBOTS`); there
is no config override, so a frozen robot's config cannot run under another
robot's name.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import os
import platform
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.eval_video import bench_metrics as BM  # noqa: E402
from tools.eval_video import bench_table  # noqa: E402
from tools.eval_video import metrics as M  # noqa: E402
from tools.eval_video import run_eval as R  # noqa: E402
from tools.eval_video import tracker_cache as TC  # noqa: E402

log = logging.getLogger("bench_run")

# Sim robot profiles in table order (there is no robot registry yet: WP0). Mode N
# configs of tools/eval_video; eval.yaml's IK model (robot.model_path) is upperbody_sim.
BENCH_ROBOTS: dict[str, Path] = {
    "upperbody_sim": HERE / "eval.yaml",
    "g1": HERE / "eval_g1.yaml",
    "booster_t1": HERE / "eval_booster_t1.yaml",
    "apollo": HERE / "eval_apollo.yaml",
    "talos": HERE / "eval_talos.yaml",
}
FROZEN_ROBOTS = {"ubp": "frozen by the owner (EXTENSION_SPEC §6 rule 9); its model is a placeholder"}
MODE = "numik"


def host_info() -> dict[str, Any]:
    return {"platform": platform.platform(), "processor": platform.processor(),
            "machine": platform.machine(), "python": platform.python_version(),
            "cpu_count": os.cpu_count(), "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS")}


def _repo_rel(path: Path) -> str:
    p = Path(path).resolve()
    return p.relative_to(REPO_ROOT).as_posix() if p.is_relative_to(REPO_ROOT) else str(p)


def config_sha256(path: Path) -> str:
    """sha256 of the merged config (includes resolved), canonical JSON."""
    from core.config import load_config

    return TC.json_sha256(json.loads(json.dumps(load_config(path), default=str)))


def prepare_cfg(path: Path, target_fps: float, pose_model: Path | None = None,
                hand_model: Path | None = None) -> dict[str, Any]:
    """run_eval.main's config preparation (model overrides, fps, absolute IK model)."""
    from core.config import load_config

    cfg = load_config(path)
    rs = cfg.setdefault("tracker", {}).setdefault("realsense", {})
    if pose_model:
        rs["model_asset_path"] = str(pose_model)
    if hand_model:
        rs["hand_model_asset_path"] = str(hand_model)
    rs["fps"] = target_fps
    robot_path = Path(cfg["robot"]["model_path"])
    if not robot_path.is_absolute():
        cfg["robot"]["model_path"] = str((REPO_ROOT / robot_path).resolve())
    return cfg


def resolve_robot(robot: str) -> Path:
    if robot in FROZEN_ROBOTS:
        raise SystemExit(f"robot {robot!r} is excluded from the benchmark: {FROZEN_ROBOTS[robot]}")
    if robot not in BENCH_ROBOTS:
        raise SystemExit(f"unknown robot {robot!r}; known: {', '.join(BENCH_ROBOTS)}")
    return BENCH_ROBOTS[robot]


def check_models(cfg: dict[str, Any], hands: str) -> None:
    """SystemExit unless every model file the detection reads exists (no hand
    model needed with ``hands`` "none")."""
    for k in TC.used_model_keys(hands):
        p = cfg["tracker"]["realsense"].get(k)
        if not p or not Path(p).is_file():
            raise SystemExit(f"tracker model {k} not found: {p!r} (pass --pose-model / --hand-model)")


def _write_atomic(path: Path, text: str) -> None:
    """Write via a temp file + rename (no half-written file on a crash)."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def clip_entry(name: str) -> dict[str, Any]:
    clips = json.loads(R.CLIPS_FILE.read_text(encoding="utf-8"))
    if name not in clips:
        raise SystemExit(f"clip {name!r} not in {R.CLIPS_FILE}")
    return clips[name]


# ===================================================================== cache
def build_cache(clip: str, videos_root: Path, out_cache: Path, *, pose_model: Path | None,
                hand_model: Path | None, backend: str = "mediapipe", hands: str = "mediapipe",
                target_fps: float = 30.0, max_frames: int = 0, max_side: int = 0) -> dict[str, Any]:
    import cv2

    entry = clip_entry(clip)
    if entry.get("rgbd_preset"):
        raise SystemExit(f"clip {clip!r} is an RGB-D sequence: not supported by the benchmark cache")
    video = videos_root / clip / entry["file"]
    if not video.is_file():
        raise SystemExit(f"video not found: {video} (tools/eval_video/fetch_clips.py downloads it)")
    sha = TC.file_sha256(video)
    pinned = entry.get("sha256")
    if pinned is not None and pinned != sha:
        raise SystemExit(f"{video}: sha256 {sha} != clips.json {pinned} (refusing)")
    cap = cv2.VideoCapture(str(video))
    src_fps = float(cap.get(cv2.CAP_PROP_FPS)) or target_fps
    cap.release()
    target_fps = min(target_fps, src_fps)  # never upsample (run_eval.main)
    cfg = prepare_cfg(BENCH_ROBOTS["upperbody_sim"], target_fps, pose_model, hand_model)
    check_models(cfg, hands)
    fp = TC.fingerprint(cfg, backend, hands)
    source = R.FrameSource(video, target_fps, max_side)
    frames, info = R.run_detection(cfg, source, backend, hands, None, max_frames)
    if info["body_kind"] == "pixel2d":
        raise SystemExit("pixel2d backend without depth: no SkeletonFrame to replay")
    header = TC.save(out_cache, frames, fp=fp,
                     clip={"name": clip, "file": entry["file"], "sha256": sha, "pinned": pinned is not None,
                           "source_fps": src_fps, "max_side": max_side},
                     target_fps=target_fps, max_frames=max_frames, info=info)
    log.info("cache %s: %d frames, frames_sha256 %s", out_cache, header["n_frames"], header["frames_sha256"])
    return header


# ===================================================================== replay
class _Recorder:
    """Per-frame record of one instrumented TeleopStep run."""

    def __init__(self) -> None:
        self.step: Any = None
        self.avoid: tuple[dict[str, float], dict[str, float]] | None = None
        self.rows: list[dict[str, Any]] = []
        self.samples: list[tuple[bool, bool]] = []  # (HOLD latched, E-stopped)

    def sample(self, safety: Any) -> dict[str, Any]:
        st = safety.status()
        self.samples.append((st["hold_latched"] is not None, bool(st["estopped"])))
        return st

    def frame(self, safety: Any, result: Any, ms: float) -> None:
        st = self.sample(safety)
        cmd = result is not None and result.stage == "cmd"
        self.rows.append({
            "stage": None if result is None else result.stage, "ms": ms,
            "sent": safety.sent_pose() if cmd else None,
            "hold": st["hold_latched"] is not None, "estop": bool(st["estopped"]),
            "collision_held": bool(st["collision_held"]),
            "held": st["hold_latched"] is not None or bool(st["collision_held"]) or bool(st["estopped"]),
            "avoid": self.avoid if cmd else None,
        })


@contextlib.contextmanager
def _instrumented(rec: _Recorder) -> Iterator[None]:
    """run_eval.run_teleop builds this TeleopStep subclass while active."""
    base = R.TeleopStep

    class _BenchStep(base):  # type: ignore[misc, valid-type]
        def __init__(self, *a: Any, **kw: Any) -> None:
            super().__init__(*a, **kw)
            rec.step = self

        def _avoid_self_collision(self, targets: dict[str, float], now: float) -> dict[str, float]:
            out = super()._avoid_self_collision(targets, now)
            if self._avoid is not None:
                rec.avoid = (dict(targets), dict(out))
            return out

        def on_frame(self, frame: Any, now: float, gravity_up: Any) -> Any:
            rec.avoid = None
            t0 = time.perf_counter()
            r = super().on_frame(frame, now=now, gravity_up=gravity_up)
            rec.frame(self._safety, r, (time.perf_counter() - t0) * 1000.0)
            return r

        def on_source_timeout(self, now: float) -> Any:
            r = super().on_source_timeout(now)
            rec.sample(self._safety)
            return r

    R.TeleopStep = _BenchStep
    try:
        yield
    finally:
        R.TeleopStep = base


def replay_robot(cache: Path, robot: str, out: Path, *, pose_model: Path | None = None,
                 hand_model: Path | None = None, backend: str = "mediapipe", hands: str = "mediapipe",
                 allow_missing_models: bool = False) -> dict[str, Any]:
    """Replay the cached tracker output through ``robot``'s Mode N pipeline (its
    own eval config, always); write ``out/metrics.json`` (run_eval layout +
    ``bench``) and ``out/bench.json``."""
    from core.self_collision import CollisionModel, resolve_model_path
    from core.teleop_step import HARDWARE_ROBOT_MODEL, command_model_name

    cfg_path = resolve_robot(robot)
    pre = TC.read_header(cache)
    clip = pre["clip"]["name"]
    entry = clip_entry(clip)
    cfg = prepare_cfg(cfg_path, float(pre["target_fps"]), pose_model, hand_model)
    # payload hash, fingerprint and the clips.json sha256 pin checked here
    header, frames = TC.load(cache, expect_fp=TC.fingerprint(cfg, backend, hands),
                             expect_clip_sha256=entry.get("sha256"), allow_missing_models=allow_missing_models)
    model_name = command_model_name(cfg, MODE)
    if model_name == HARDWARE_ROBOT_MODEL:
        raise SystemExit(f"{cfg_path}: IK model is the hardware robot {model_name!r}: refused")
    lo, hi = 0, 1 << 30
    if entry.get("in_view"):
        a, _, b = str(entry["in_view"]).partition(":")
        lo, hi = int(a or 0), int(b) if b else (1 << 30)

    rec = _Recorder()
    with _instrumented(rec):
        tr = R.run_teleop(cfg, frames, MODE)
    if rec.step is None:
        raise RuntimeError("instrumentation did not attach (run_eval.run_teleop changed?)")
    final = rec.sample(rec.step._safety)  # final state (a watchdog latch after the last frame)
    frame_ids = [f["k"] for f, r in zip(frames, tr["results"], strict=True) if r is not None]
    if len(rec.rows) != len(frame_ids):
        raise RuntimeError("instrumented frame count != run_teleop results")

    fk = {MODE: R.FkEvaluator(cfg["robot"])}
    m = R.compute_metrics(cfg, frames, {MODE: tr}, (lo, hi), fk, header["info"]["body_kind"],
                          entry.get("blocked") or {})
    gate = M.evaluate_gate(m["gate_inputs"], {})

    # ---- bench section
    cmd_rows = [r for r in rec.rows if r["stage"] == "cmd"]
    sent_frames = sum(1 for r in cmd_rows if r["sent"])
    why = (final["estop_reason"] if final["estopped"] else final["arm_refused"]
           or "no E-stop or arm refusal recorded")
    nothing_sent = f"nothing sent (arm refused / E-stopped: {why})"
    sc = cfg.get("self_collision") or {}
    coll_path = (sc.get("models") or {}).get(model_name)
    coll_reason = None
    clear: list[float | None] | None = None
    if coll_path is None:
        coll_reason = f"no collision model: {model_name} not in self_collision.models"
    else:
        cm = CollisionModel.load(resolve_model_path(coll_path), float(sc.get("inflation_m", 0.0)))
        clear = [cm.min_clearance(r["sent"]) if r["sent"] else None for r in cmd_rows]
    avoid_on = rec.step._avoid is not None
    avoid_reason = None
    if not avoid_on:
        avoid_reason = ("avoidance disabled (self_collision.avoidance.enabled false)"
                        if not (sc.get("avoidance") or {}).get("enabled", False)
                        else f"avoidance off: no collision model for {model_name}")
    if avoid_on and any(r["avoid"] is None for r in cmd_rows):
        raise RuntimeError("a cmd frame without an avoidance record")
    a11 = (m["modes"][MODE].get("a11") or {})
    bench = BM.bench_section(
        clearances=clear, collision_reason=coll_reason,
        backstop_held=[r["collision_held"] for r in cmd_rows],
        hold_flags=[s[0] for s in rec.samples], estop_flags=[s[1] for s in rec.samples],
        frame_ids=frame_ids, frame_hold=[r["hold"] for r in rec.rows],
        frame_estop=[r["estop"] for r in rec.rows],
        avoid_pairs=[r["avoid"] for r in cmd_rows] if avoid_on else None,
        avoid_held=[r["held"] for r in cmd_rows] if avoid_on else None,
        avoid_reason=avoid_reason,
        step_ms=[r["ms"] for r in rec.rows],
        forearm_err=a11.get("forearm_err_deg"),
        forearm_reason=None if a11 else "no A11 (no FK evaluation)",
        nothing_sent_reason=nothing_sent,
    )

    meta = {
        "robot": robot, "mode": MODE, "command_model": model_name, "clip": clip,
        "config": _repo_rel(cfg_path),
        "config_sha256": config_sha256(cfg_path),
        "tracker_cache": {"file": str(cache), "file_sha256": TC.file_sha256(cache),
                          "frames_sha256": header["frames_sha256"], "fingerprint": header["fingerprint"],
                          "n_frames": header["n_frames"], "max_frames": header["max_frames"],
                          "target_fps": header["target_fps"], "rng_seeds": header.get("rng_seeds")},
        "clip_sha256": header["clip"]["sha256"], "clip_sha256_pinned": header["clip"]["pinned"],
        "git": R.git_state(), "host": host_info(), "publisher_kind": "mock",
        "stall_threshold_rad": BM.STALL_THRESHOLD_RAD, "note": bench_table.SIM_NOTE,
        "frames": len(frames), "cmd_frames": len(cmd_rows), "sent_frames": sent_frames,
        "final_safety": {k: final[k] for k in ("estopped", "estop_reason", "hold_latched", "arm_refused")},
    }
    out.mkdir(parents=True, exist_ok=True)
    _write_atomic(out / "metrics.json", json.dumps(R._jsonable(
        {"meta": meta, "metrics": m, "gate": gate, "bench": bench}), indent=2, sort_keys=True))
    record = {"meta": meta, "bench": bench, "gate_status": {k: g["status"] for k, g in gate.items()}}
    _write_atomic(out / "bench.json", json.dumps(R._jsonable(record), indent=2, sort_keys=True))
    return record


def check_cache_matches(cache: Path, clip: str, *, max_frames: int, target_fps: float,
                        pose_model: Path | None, hand_model: Path | None, backend: str, hands: str,
                        allow_missing_models: bool = False) -> None:
    """SystemExit unless the existing ``cache`` was made for this request: same
    max_frames, effective target fps (min(requested, source fps)), max_side 0,
    clips.json sha256 pin and tracker fingerprint (``all`` never reuses a stale cache)."""
    problems: list[str] = []
    try:
        h = TC.read_header(cache)
    except TC.CacheMismatch as exc:
        raise SystemExit(f"existing cache {cache} is not usable: {exc}; delete it or use another --out") from exc
    if h["clip"].get("name") != clip:
        problems.append(f"clip {h['clip'].get('name')!r} != requested {clip!r}")
    if int(h["max_frames"]) != int(max_frames):
        problems.append(f"max_frames {h['max_frames']} != requested {max_frames}")
    src_fps = h["clip"].get("source_fps")
    if src_fps is None:
        problems.append("no source_fps recorded (cannot check the effective target fps)")
    elif float(h["target_fps"]) != min(float(target_fps), float(src_fps)):
        problems.append(f"target_fps {h['target_fps']} != effective requested "
                        f"{min(float(target_fps), float(src_fps))} (min(--target-fps, source {src_fps}))")
    if h["clip"].get("max_side", 0) != 0:
        problems.append(f"max_side {h['clip'].get('max_side')} != 0")
    pin = clip_entry(clip).get("sha256")
    if pin is not None and h["clip"].get("sha256") != pin:
        problems.append(f"clip sha256 {h['clip'].get('sha256')} != clips.json pin {pin}")
    cfg = prepare_cfg(BENCH_ROBOTS["upperbody_sim"], float(h["target_fps"]), pose_model, hand_model)
    try:
        TC.check_fingerprint(h, TC.fingerprint(cfg, backend, hands), "fingerprint",
                             allow_missing_models=allow_missing_models)
    except TC.CacheMismatch as exc:
        problems.append(str(exc))
    if problems:
        raise SystemExit(f"existing cache {cache} does not match this request: " + "; ".join(problems)
                         + ". Refusing to reuse it: delete it or use another --out")


# ===================================================================== CLI
def _common(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--pose-model", type=Path)
    ap.add_argument("--hand-model", type=Path)
    ap.add_argument("--backend", choices=("mediapipe",), default="mediapipe")
    ap.add_argument("--hands", choices=("mediapipe", "none"), default="mediapipe")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Cross-robot retargeting benchmark (sim only)")
    ap.add_argument("--log-level", default="INFO")
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("cache", help="run the tracker once on a clip and cache its output")
    c.add_argument("--clip", required=True)
    c.add_argument("--videos-root", type=Path, required=True)
    c.add_argument("--out-cache", type=Path, required=True)
    c.add_argument("--max-frames", type=int, default=0)
    c.add_argument("--target-fps", type=float, default=30.0)
    c.add_argument("--max-side", type=int, default=0)
    _common(c)

    r = sub.add_parser("replay", help="replay a cache through one robot")
    r.add_argument("--cache", type=Path, required=True)
    r.add_argument("--robot", required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--allow-missing-models", action="store_true",
                   help="do not refuse a configured tracker model that is missing here (its hash is not compared)")
    _common(r)

    a = sub.add_parser("all", help="cache (if absent) + every robot (one subprocess each) + table")
    a.add_argument("--clip", required=True, action="append", help="repeatable")
    a.add_argument("--videos-root", type=Path, required=True)
    a.add_argument("--robots", default=",".join(BENCH_ROBOTS))
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--max-frames", type=int, default=0)
    a.add_argument("--target-fps", type=float, default=30.0)
    a.add_argument("--robot-timeout-s", type=float, default=4 * 3600.0)
    a.add_argument("--allow-missing-models", action="store_true")
    _common(a)

    args = ap.parse_args(argv)
    logging.basicConfig(level=args.log_level, format="%(levelname)s %(name)s: %(message)s")

    if args.cmd == "cache":
        h = build_cache(args.clip, args.videos_root, args.out_cache, pose_model=args.pose_model,
                        hand_model=args.hand_model, backend=args.backend, hands=args.hands,
                        target_fps=args.target_fps, max_frames=args.max_frames, max_side=args.max_side)
        print(f"{args.out_cache}: {h['n_frames']} frames, frames_sha256 {h['frames_sha256']}")
        return 0
    if args.cmd == "replay":
        rec = replay_robot(args.cache, args.robot, args.out, pose_model=args.pose_model,
                           hand_model=args.hand_model, backend=args.backend, hands=args.hands,
                           allow_missing_models=args.allow_missing_models)
        print(f"{args.out / 'bench.json'}: {args.robot} on {rec['meta']['clip']}, "
              f"tracker frames_sha256 {rec['meta']['tracker_cache']['frames_sha256']}")
        return 0

    robots = [x.strip() for x in args.robots.split(",") if x.strip()]
    for rb in robots:
        resolve_robot(rb)

    run_dirs = []
    for clip in args.clip:
        cache = args.out / "cache" / f"{clip}.json"
        if cache.is_file():
            check_cache_matches(cache, clip, max_frames=args.max_frames, target_fps=args.target_fps,
                                pose_model=args.pose_model, hand_model=args.hand_model, backend=args.backend,
                                hands=args.hands, allow_missing_models=args.allow_missing_models)
        else:
            build_cache(clip, args.videos_root, cache, pose_model=args.pose_model, hand_model=args.hand_model,
                        backend=args.backend, hands=args.hands, target_fps=args.target_fps,
                        max_frames=args.max_frames)
        for rb in robots:  # R2-5: one robot at a time, own process (memory)
            out = args.out / "runs" / clip / rb
            cmd = [sys.executable, str(Path(__file__).resolve()), "--log-level", args.log_level, "replay",
                   "--cache", str(cache), "--robot", rb, "--out", str(out),
                   "--backend", args.backend, "--hands", args.hands]
            if args.pose_model:
                cmd += ["--pose-model", str(args.pose_model)]
            if args.hand_model:
                cmd += ["--hand-model", str(args.hand_model)]
            if args.allow_missing_models:
                cmd += ["--allow-missing-models"]
            t0 = time.perf_counter()
            res = subprocess.run(cmd, timeout=args.robot_timeout_s, check=False)
            if res.returncode != 0:
                raise SystemExit(f"replay {rb} on {clip} failed (exit {res.returncode})")
            print(f"  {clip}/{rb}: {time.perf_counter() - t0:.1f} s")
            run_dirs.append(out)
    # every benchmark robot gets a row (N/A(not run) for those not requested here)
    md, csv_text, js = bench_table.build(bench_table.load_runs(run_dirs))
    bench_table.write_outputs(md, csv_text, js, args.out / "bench.md", args.out / "bench.csv",
                              args.out / "bench.json")
    print(f"{args.out / 'bench.md'}, bench.csv, bench.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
