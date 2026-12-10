"""Raw episode store (WP1, recorder/raw_store.py) -> LeRobot dataset (format v3.0).

    python tools/dataset/export_lerobot.py RAW_ROOT [RAW_ROOT ...] --dry-run
    python tools/dataset/export_lerobot.py RAW_ROOT --out D:/datasets/teleop_v1 --repo-id local/teleop_v1

Runs in its OWN environment (LeRobot needs Python >= 3.12, this repository is pinned to
3.11; tools/dataset/README.md). R1-11: imports nothing from this repository and reads the
raw files only; the pure part below needs only the standard library and numpy, so it is
tested here without lerobot. ``--dry-run`` stops before anything lerobot-related and
prints the export plan as JSON.

Pure part: episode discovery and selection (status, label, outcome, too_short,
state_source, drops, joint_order violations, stale fraction), resampling every stream to
the dataset fps with zero-order hold (tick t_k = t_start + k/fps takes the newest sample
with ts <= t_k; per-stream age t_k - ts; a tick is stale when any age exceeds 2/fps),
N/A handling (leading ticks before every stream has a sample are trimmed and counted; a
joint missing from an action / state sample is never filled: the episode is rejected
unless the joint is dropped explicitly with --drop-joints), the feature schema, the
per-frame arrays and the color frame file list.

LeRobot writer (``write_lerobot``): UNVERIFIED AGAINST LEROBOT. lerobot was not installed
when this was written, so nothing below the lazy import has been run. It follows the
API as described in docs/EXTENSION_SPEC.md WP1 §8 (read from lerobot main-branch sources
on 2026-12-09, not from an installed release): ``LeRobotDataset.create(repo_id, fps,
features, root, robot_type, use_videos)``, ``add_frame(dict with "task")``,
``save_episode()``, ``finalize()``. What must be checked before trusting it is listed in
tools/dataset/README.md ("Unverified").

Depth: never exported (EXTENSION_SPEC Q3: raw store only; LeRobot depth support in an
installed release is unverified). Diagnostics (ages, safety, stage) are not LeRobot
features; they go to ``<out>.teleop_meta/episodes.jsonl`` beside the dataset root.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_FPS = 30.0
STALE_FACTOR = 2.0  # a tick is stale when a stream's age exceeds STALE_FACTOR / fps
LEROBOT_IMPORT = "lerobot.datasets.lerobot_dataset"


class EpisodeRejected(ValueError):
    """The episode cannot be exported as it is (reason in the message)."""


class LeRobotUnavailableError(RuntimeError):
    """lerobot is not importable in this environment."""


# ------------------------------------------------------------------ raw files
def read_jsonl(path: Path) -> tuple[list[dict[str, Any]], int]:
    """Rows of a JSONL file and the number of unreadable lines (a recording cut
    off mid-write leaves a partial last line). Missing file: no rows."""
    if not path.is_file():
        return [], 0
    rows: list[dict[str, Any]] = []
    bad = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            bad += 1
    return rows, bad


@dataclass
class RawEpisode:
    path: Path
    meta: dict[str, Any]
    steps: list[dict[str, Any]]
    actions: list[dict[str, Any]]
    states: list[dict[str, Any]]
    frames: list[dict[str, Any]]
    bad_lines: int = 0


def load_episode(path: Path) -> RawEpisode:
    meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
    parts = {n: read_jsonl(path / f"{n}.jsonl") for n in ("steps", "action", "state", "frames")}
    return RawEpisode(path, meta, parts["steps"][0], parts["action"][0], parts["state"][0],
                      parts["frames"][0], bad_lines=sum(b for _, b in parts.values()))


def find_episodes(roots: list[Path]) -> list[Path]:
    """Episode directories (holding meta.json) under each root: a root may be an
    episode, a session or a folder of sessions. Sorted, no duplicates."""
    found: set[Path] = set()
    for root in roots:
        root = Path(root)
        if (root / "meta.json").is_file():
            found.add(root.resolve())
            continue
        for meta in root.rglob("episode_*/meta.json"):
            found.add(meta.parent.resolve())
    return sorted(found)


# ------------------------------------------------------------------ selection
@dataclass(frozen=True)
class Options:
    fps: float = DEFAULT_FPS
    labels: tuple[str, ...] = ("success",)
    include_aborted: bool = False
    include_too_short: bool = False
    allow_commanded_state: bool = False
    allow_dropped: bool = False
    drop_joints: tuple[str, ...] = ()
    max_stale_frac: float | None = None  # None: each episode's recorder.max_stale_frac
    allow_ramping: bool = False  # keep episodes with SafetyLayer ramp steps (analysis only)
    allow_held: bool = False  # keep held steps inside an episode (analysis only)


def selection_reasons(meta: dict[str, Any], opts: Options) -> list[str]:
    """Why an episode is left out by its metadata alone ([] = selected)."""
    out = []
    if meta.get("status") != "complete":
        out.append(f"status {meta.get('status')!r} (writer did not finalise it)")
    if meta.get("label", "unlabelled") not in opts.labels:
        out.append(f"label {meta.get('label', 'unlabelled')!r} not in {list(opts.labels)}")
    if meta.get("outcome") == "aborted" and not opts.include_aborted:
        out.append(f"aborted ({meta.get('end_reason')})")
    if meta.get("too_short", True) and not opts.include_too_short:
        out.append(f"too_short ({meta.get('duration_s')} s < {meta.get('min_episode_s')} s)")
    if meta.get("state_source") == "commanded" and not opts.allow_commanded_state:
        out.append("state_source commanded (observation.state would be the command; "
                   "--allow-commanded-state)")
    if int(meta.get("dropped_total") or 0) > 0 and not opts.allow_dropped:
        out.append(f"dropped {meta.get('dropped_total')} item(s) while recording (--allow-dropped)")
    if int(meta.get("joint_order_violations") or 0) > 0:
        out.append(f"{meta['joint_order_violations']} action(s) outside joint_order")
    return out


# ----------------------------------------------------------------- resampling
def build_ticks(t0: float, t1: float, fps: float) -> np.ndarray:
    """t_k = t0 + k / fps for every k with t_k <= t1 (k from 0)."""
    if not (math.isfinite(t0) and math.isfinite(t1) and fps > 0 and t1 >= t0):
        raise EpisodeRejected(f"bad time span [{t0}, {t1}] at {fps} fps")
    n = int(math.floor((t1 - t0) * fps + 1e-9)) + 1
    return t0 + np.arange(n, dtype=np.float64) / fps


def zoh_index(times: np.ndarray, ticks: np.ndarray) -> np.ndarray:
    """Index of the newest sample with time <= tick, -1 where there is none.
    ``times`` must be non-decreasing."""
    if times.size and np.any(np.diff(times) < 0):
        raise EpisodeRejected("stream timestamps are not monotonic")
    return np.searchsorted(times, ticks, side="right") - 1


def resample_zoh(times: np.ndarray, values: np.ndarray,
                 ticks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(values at each tick, age at each tick); NaN rows / ages where the stream
    has no sample yet (N/A, never zero)."""
    idx = zoh_index(times, ticks)
    shape = (ticks.size, *values.shape[1:])
    out = np.full(shape, np.nan, dtype=np.float64)
    age = np.full(ticks.size, np.nan, dtype=np.float64)
    ok = idx >= 0
    out[ok] = values[idx[ok]]
    age[ok] = ticks[ok] - times[idx[ok]]
    return out, age


def _joint_matrix(rows: list[dict[str, Any]], t_key: str,
                  joints: list[str]) -> tuple[np.ndarray, np.ndarray]:
    t = np.array([float(r[t_key]) for r in rows], dtype=np.float64)
    v = np.array([[float(r["positions"].get(j, np.nan)) for j in joints] for r in rows],
                 dtype=np.float64).reshape(len(rows), len(joints))
    return t, v


@dataclass
class EpisodeArrays:
    joints: list[str]
    ticks: np.ndarray
    action: np.ndarray  # (N, J) float32
    state: np.ndarray  # (N, J) float32
    confidence: np.ndarray  # (N, 1) float32
    color_files: list[str] | None  # relative to the episode dir, per frame
    ages: dict[str, np.ndarray]
    stale: np.ndarray  # (N,) bool
    trimmed_head: int
    image_hw: tuple[int, int] | None
    notes: list[str] = field(default_factory=list)

    @property
    def stale_frac(self) -> float:
        return float(self.stale.mean()) if self.stale.size else 0.0


def safety_window(steps: list[dict[str, Any]], t_start: float, t_end: float,
                  opts: Options) -> tuple[float, float, list[str]]:
    """Time window of the episode that is a demonstration (F1), from the
    per-step flags the recorder writes (``flags.ramping`` / ``flags.held``).

    * A step flagged ``ramping`` (the SafetyLayer moving toward safe_pose)
      rejects the episode (``--allow-ramping`` keeps it, for analysis only).
    * Steps flagged ``held`` (E-stop, deadman released, HOLD, self-collision
      backstop hold, a re-sent command) at the START or END are trimmed: the
      window runs from the first to the last non-held step (so the hold
      re-sent at a deadman release is never part of the data). A held step
      BETWEEN non-held steps rejects the episode (``--allow-held`` keeps it).
    * Steps without flags (raw schema 1) reject the episode."""
    if any("flags" not in s for s in steps):
        raise EpisodeRejected("steps without safety flags (raw schema 1): cannot tell held / "
                              "ramping steps from the demonstration")
    ramping = [s["t"] for s in steps if s["flags"].get("ramping")]
    if ramping and not opts.allow_ramping:
        raise EpisodeRejected(f"{len(ramping)} step(s) with the SafetyLayer ramping to safe_pose "
                              f"(first at t={ramping[0]}; --allow-ramping)")
    held = [bool(s["flags"].get("held")) for s in steps]
    ok = [i for i, h in enumerate(held) if not h]
    if not ok:
        raise EpisodeRejected("every step is held by the SafetyLayer")
    first, last = ok[0], ok[-1]
    inner = [steps[i] for i in range(first, last + 1) if held[i]]
    if inner and not opts.allow_held:
        raise EpisodeRejected(
            f"{len(inner)} held step(s) inside the episode ({inner[0]['flags'].get('held_reason')} "
            f"at t={inner[0]['t']}; --allow-held)")
    notes = []
    t_lo = t_start if first == 0 else float(steps[first]["t"])
    t_hi = t_end if last == len(steps) - 1 else float(steps[last]["t"])
    if first:
        notes.append(f"trimmed {first} leading held step(s)")
    if last < len(steps) - 1:
        notes.append(f"trimmed {len(steps) - 1 - last} trailing held step(s) "
                     f"({steps[last + 1]['flags'].get('held_reason')})")
    if inner:
        notes.append(f"kept {len(inner)} held step(s) (--allow-held)")
    if ramping:
        notes.append(f"kept {len(ramping)} ramping step(s) (--allow-ramping)")
    low = sum(1 for s in steps[first:last + 1] if s["flags"].get("low_confidence"))
    if low:
        notes.append(f"{low} low-confidence step(s) (tracked by the SafetyLayer's grace period)")
    return t_lo, t_hi, notes


def episode_arrays(ep: RawEpisode, opts: Options) -> EpisodeArrays:
    meta = ep.meta
    # F2: the profile's export list (recorder.export_joints, default joint_order):
    # e.g. torso_yaw is commanded by Mode A but upperbody_sim has no such joint.
    order = list(meta.get("export_joints") or meta["joint_order"])
    unknown = sorted(set(opts.drop_joints) - set(order))
    if unknown:
        raise EpisodeRejected(f"--drop-joints {unknown} not in the export joints {order}")
    joints = [j for j in order if j not in opts.drop_joints]
    if not joints:
        raise EpisodeRejected("no joint left after --drop-joints")
    t_lo, t_hi, window_notes = safety_window(ep.steps, float(meta["t_start"]),
                                             float(meta["t_end"]), opts)
    ticks = build_ticks(t_lo, t_hi, opts.fps)
    if not ep.actions:
        raise EpisodeRejected("no action samples")
    if not ep.states:
        raise EpisodeRejected("no observation.state samples")
    ta, va = _joint_matrix(ep.actions, "t_arrival", joints)
    ts, vs = _joint_matrix(ep.states, "t", joints)
    steps = [s for s in ep.steps if s.get("mean_confidence") is not None]
    tc = np.array([float(s["t"]) for s in steps], dtype=np.float64)
    vc = np.array([[float(s["mean_confidence"])] for s in steps], dtype=np.float64).reshape(-1, 1)
    action, age_a = resample_zoh(ta, va, ticks)
    state, age_s = resample_zoh(ts, vs, ticks)
    conf, age_c = resample_zoh(tc, vc, ticks)
    ages = {"action": age_a, "state": age_s, "confidence": age_c}

    has_color = bool((meta.get("camera") or {}).get("has_color")) and bool(ep.frames)
    color_idx = None
    image_hw = None
    if has_color:
        tf = np.array([float(f["t"]) for f in ep.frames], dtype=np.float64)
        color_idx = zoh_index(tf, ticks)
        ages["color"] = np.where(color_idx >= 0, ticks - tf[np.maximum(color_idx, 0)], np.nan)
        sizes = {(int(f["height"]), int(f["width"])) for f in ep.frames}
        if len(sizes) != 1:
            raise EpisodeRejected(f"color frames change size within the episode: {sorted(sizes)}")
        image_hw = sizes.pop()

    present = np.ones(ticks.size, dtype=bool)
    for a in ages.values():
        present &= np.isfinite(a)
    if not present.any():
        raise EpisodeRejected("no tick has a sample of every stream")
    first = int(np.argmax(present))
    if not present[first:].all():
        raise EpisodeRejected("a stream has no sample after its first one (non-monotonic data)")
    sl = slice(first, None)
    for name, arr in (("action", action[sl]), ("observation.state", state[sl])):
        missing = [joints[i] for i in range(len(joints)) if not np.isfinite(arr[:, i]).all()]
        if missing:
            raise EpisodeRejected(f"{name} has no value for joint(s) {missing} (not filled; "
                                  "--drop-joints to leave them out explicitly)")
    limit = STALE_FACTOR / opts.fps
    stale = np.zeros(ticks.size - first, dtype=bool)
    for a in ages.values():
        stale |= a[sl] > limit
    color_files = None
    if color_idx is not None:
        color_files = [ep.frames[int(i)]["color"] for i in color_idx[sl]]
    notes = list(window_notes)
    if opts.drop_joints:
        notes.append(f"dropped joints {list(opts.drop_joints)}")
    return EpisodeArrays(
        joints=joints, ticks=ticks[sl], action=action[sl].astype(np.float32),
        state=state[sl].astype(np.float32), confidence=conf[sl].astype(np.float32),
        color_files=color_files, ages={k: v[sl] for k, v in ages.items()}, stale=stale,
        trimmed_head=first, image_hw=image_hw, notes=notes,
    )


# --------------------------------------------------------------------- schema
def feature_schema(joints: list[str], image_hw: tuple[int, int] | None,
                   use_videos: bool) -> dict[str, dict[str, Any]]:
    """LeRobot ``features`` (EXTENSION_SPEC WP1 §8). The image axis order
    (H, W, C) and the ``names`` of image features are UNVERIFIED against an
    installed lerobot."""
    feats: dict[str, dict[str, Any]] = {
        "action": {"dtype": "float32", "shape": (len(joints),), "names": list(joints)},
        "observation.state": {"dtype": "float32", "shape": (len(joints),),
                              "names": list(joints)},
        "observation.tracking_confidence": {"dtype": "float32", "shape": (1,),
                                            "names": ["mean_confidence"]},
    }
    if image_hw is not None:
        h, w = image_hw
        feats["observation.images.color"] = {
            "dtype": "video" if use_videos else "image", "shape": (h, w, 3),
            "names": ["height", "width", "channels"]}
    return feats


# ----------------------------------------------------------------------- plan
@dataclass
class Plan:
    fps: float
    robot: str | None
    joints: list[str] | None
    image_hw: tuple[int, int] | None
    selected: list[tuple[RawEpisode, EpisodeArrays]]
    rejected: list[tuple[Path, list[str]]]

    def summary(self, use_videos: bool = True) -> dict[str, Any]:
        return {
            "fps": self.fps,
            "robot_type": self.robot,
            "joints": self.joints,
            "features": None if self.joints is None else {
                k: {**v, "shape": list(v["shape"])}
                for k, v in feature_schema(self.joints, self.image_hw, use_videos).items()},
            "selected": [{
                "episode": str(ep.path), "frames": int(arr.ticks.size),
                "trimmed_head_ticks": arr.trimmed_head, "stale_frac": arr.stale_frac,
                "label": ep.meta.get("label"), "state_source": ep.meta.get("state_source"),
                "has_color": arr.color_files is not None, "notes": arr.notes,
            } for ep, arr in self.selected],
            "rejected": [{"episode": str(p), "reasons": r} for p, r in self.rejected],
            "frames_total": int(sum(arr.ticks.size for _, arr in self.selected)),
        }


def plan_export(roots: list[Path], opts: Options) -> Plan:
    selected: list[tuple[RawEpisode, EpisodeArrays]] = []
    rejected: list[tuple[Path, list[str]]] = []
    robot = joints = image_hw = None
    for path in find_episodes(roots):
        try:
            ep = load_episode(path)
        except (OSError, json.JSONDecodeError) as exc:
            rejected.append((path, [f"unreadable: {exc}"]))
            continue
        reasons = selection_reasons(ep.meta, opts)
        if reasons:
            rejected.append((path, reasons))
            continue
        try:
            arr = episode_arrays(ep, opts)
        except (EpisodeRejected, KeyError, ValueError) as exc:
            rejected.append((path, [str(exc)]))
            continue
        limit = (opts.max_stale_frac if opts.max_stale_frac is not None
                 else float(ep.meta.get("max_stale_frac", 0.05)))
        if arr.stale_frac > limit:
            rejected.append((path, [f"stale_frac {arr.stale_frac:.3f} > {limit}"]))
            continue
        if robot is None:
            robot, joints, image_hw = ep.meta.get("robot"), arr.joints, arr.image_hw
        mismatch = [n for n, a, b in (("robot", robot, ep.meta.get("robot")),
                                      ("joints", joints, arr.joints),
                                      ("image size", image_hw, arr.image_hw)) if a != b]
        if mismatch:
            rejected.append((path, [f"differs from the first selected episode in "
                                    f"{', '.join(mismatch)}"]))
            continue
        selected.append((ep, arr))
    return Plan(opts.fps, robot, joints, image_hw, selected, rejected)


# ------------------------------------------------------- lerobot (UNVERIFIED)
def check_video_encoder(codec: str = "libsvtav1") -> dict[str, Any]:
    """R1-12: can PyAV encode ``codec`` here (Windows, no system ffmpeg)? The
    default codec name is taken from EXTENSION_SPEC §8 (lerobot main branch);
    UNVERIFIED against an installed lerobot."""
    try:
        import av  # type: ignore[import-not-found]
    except ImportError as exc:
        return {"available": False, "codec": codec, "reason": f"PyAV not importable: {exc}"}
    try:
        av.codec.Codec(codec, "w")
    except Exception as exc:  # noqa: BLE001 - reported, never silently replaced
        return {"available": False, "codec": codec, "reason": f"{type(exc).__name__}: {exc}"}
    return {"available": True, "codec": codec, "pyav": getattr(av, "__version__", None)}


def write_lerobot(plan: Plan, out: Path, repo_id: str, image_mode: str = "auto") -> dict[str, Any]:
    """Write ``plan`` as a LeRobot dataset at ``out`` (must not exist).
    UNVERIFIED AGAINST LEROBOT: never run (lerobot not installed when written)."""
    try:
        import importlib

        lerobot_dataset = importlib.import_module(LEROBOT_IMPORT)
    except ImportError as exc:
        raise LeRobotUnavailableError(
            f"cannot import {LEROBOT_IMPORT} ({exc}). The exporter's writer runs in its own "
            "Python >= 3.12 environment with lerobot installed: see tools/dataset/README.md. "
            "--dry-run works without it.") from exc
    from PIL import Image  # lerobot dependency (UNVERIFIED that every release ships it)

    if not plan.selected:
        raise EpisodeRejected("nothing to export (see the plan's rejected list)")
    if out.exists():
        raise FileExistsError(f"{out} exists: LeRobotDataset.create needs a new root")
    encoder = check_video_encoder()
    if image_mode == "auto":
        use_videos = bool(encoder["available"])
    else:
        use_videos = image_mode == "video"
        if use_videos and not encoder["available"]:
            raise RuntimeError(f"--image-mode video, but {encoder}")
    print(f"export: image mode {'video' if use_videos else 'image'} (encoder check {encoder})",
          file=sys.stderr)
    assert plan.joints is not None
    features = feature_schema(plan.joints, plan.image_hw, use_videos)
    ds = lerobot_dataset.LeRobotDataset.create(
        repo_id=repo_id, fps=int(round(plan.fps)), features=features, root=out,
        robot_type=plan.robot, use_videos=use_videos)
    side = out.parent / f"{out.name}.teleop_meta"
    side.mkdir(parents=True, exist_ok=False)
    with (side / "episodes.jsonl").open("w", encoding="utf-8") as f:
        for i, (ep, arr) in enumerate(plan.selected):
            task = str(ep.meta.get("task") or "")
            for k in range(arr.ticks.size):
                frame: dict[str, Any] = {
                    "action": arr.action[k],
                    "observation.state": arr.state[k],
                    "observation.tracking_confidence": arr.confidence[k],
                    "task": task,
                }
                if arr.color_files is not None:
                    with Image.open(ep.path / arr.color_files[k]) as im:
                        frame["observation.images.color"] = np.asarray(im.convert("RGB"))
                ds.add_frame(frame)
            ds.save_episode()
            f.write(json.dumps({
                "dataset_episode_index": i, "raw_episode": str(ep.path),
                "frames": int(arr.ticks.size), "trimmed_head_ticks": arr.trimmed_head,
                "stale_frac": arr.stale_frac, "state_source": ep.meta.get("state_source"),
                "label": ep.meta.get("label"), "end_reason": ep.meta.get("end_reason"),
                "max_age_s": {k: float(np.nanmax(v)) for k, v in arr.ages.items()},
                "notes": arr.notes,
            }) + "\n")
    ds.finalize()
    meta = {"video_encoder": encoder, "use_videos": use_videos, "verified_against_lerobot": False}
    (side / "export.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


# ------------------------------------------------------------------------ CLI
def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("roots", nargs="+", type=Path, help="episode / session / recordings dirs")
    p.add_argument("--out", type=Path, help="new dataset root (required without --dry-run)")
    p.add_argument("--repo-id", default=None, help="LeRobot repo_id (local name; nothing is "
                   "uploaded)")
    p.add_argument("--fps", type=float, default=DEFAULT_FPS)
    p.add_argument("--labels", default="success", help="comma-separated labels to export")
    p.add_argument("--include-aborted", action="store_true")
    p.add_argument("--include-too-short", action="store_true")
    p.add_argument("--allow-commanded-state", action="store_true",
                   help="export episodes whose observation.state is the command (R1-9)")
    p.add_argument("--allow-dropped", action="store_true")
    p.add_argument("--drop-joints", default="", help="comma-separated joints to leave out")
    p.add_argument("--max-stale-frac", type=float, default=None)
    p.add_argument("--allow-ramping", action="store_true",
                   help="ANALYSIS ONLY: keep episodes with SafetyLayer ramp-to-safe-pose steps")
    p.add_argument("--allow-held", action="store_true",
                   help="ANALYSIS ONLY: keep held steps inside an episode")
    p.add_argument("--image-mode", choices=("auto", "video", "image"), default="auto")
    p.add_argument("--dry-run", action="store_true", help="print the plan; no lerobot needed")
    a = p.parse_args(argv)
    if not (a.fps > 0 and math.isfinite(a.fps)):
        p.error("--fps must be > 0")
    opts = Options(
        fps=a.fps, labels=tuple(x for x in a.labels.split(",") if x),
        include_aborted=a.include_aborted, include_too_short=a.include_too_short,
        allow_commanded_state=a.allow_commanded_state, allow_dropped=a.allow_dropped,
        drop_joints=tuple(x for x in a.drop_joints.split(",") if x),
        max_stale_frac=a.max_stale_frac, allow_ramping=a.allow_ramping,
        allow_held=a.allow_held)
    plan = plan_export(a.roots, opts)
    print(json.dumps(plan.summary(use_videos=a.image_mode != "image"), indent=1))
    if a.dry_run:
        return 0 if plan.selected else 1
    if a.out is None or not a.repo_id:
        p.error("--out and --repo-id are required without --dry-run")
    write_lerobot(plan, a.out, a.repo_id, a.image_mode)
    return 0


if __name__ == "__main__":
    sys.exit(main())
