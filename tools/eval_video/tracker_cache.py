"""Tracker-output cache of the cross-robot benchmark (docs/EXTENSION_SPEC.md WP2 §1, R2-3).

The detector (MediaPipe on CPU; determinism unverified) runs ONCE per clip; every
robot then replays the same cached per-frame records (``run_eval.run_detection``
output: sidecar fields + assembled SkeletonFrame). The file is canonical JSON
(sorted keys, Python float repr, which round-trips float64 exactly; NaN kept as
``NaN``), so the replayed SkeletonFrames are bit-identical to the detected ones.

Recorded with the frames and checked on load (refused on mismatch):
* ``frames_sha256``: sha256 of the canonical frames payload (corruption check;
  the "same tracker output" proof every robot run records);
* ``fingerprint``: body / hand backend, sha256 of the ``tracker`` config section
  (model file paths removed: they are machine-specific, their CONTENT hash is
  kept instead), sha256 of the model files (the hand model only when a hand
  backend is used), the installed mediapipe version and a hash of the detection
  source code (:data:`DETECTION_CODE`); a model file configured but not found on
  the replaying machine is refused unless the caller allows it;
* the clip's sha256 (``clips.json`` pin when present, else the file hash).

Every :class:`SkeletonFrame` field is stored (``dataclasses.fields``), so a field
such as ``operator_reacquired`` replays as detected. Format 2 (this one) refuses
format-1 caches, which dropped ``operator_reacquired``: rebuild them.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from core.types import SkeletonFrame

FORMAT = "drlabs-tracker-cache/2"
MODEL_KEYS = ("model_asset_path", "hand_model_asset_path")
REPO_ROOT = Path(__file__).resolve().parents[2]
# Source of the detection path (run_eval.run_detection: the itu_sidecar engine and the
# tracker modules it and RealSenseTracker's hand injection import, SkeletonFrame); any
# change invalidates a cache. Explicit tracker files, not the whole package: tracker/
# also holds device / camera code the offline detection never imports
# (tests/test_bench.py checks that every tracker module the detection imports is here).
DETECTION_CODE = (
    "itu_sidecar", "core/types.py", "tools/eval_video/run_eval.py",
    "tracker/__init__.py", "tracker/base.py", "tracker/body_backend.py", "tracker/hand_backend.py",
    "tracker/frame_tracker.py", "tracker/realsense_tracker.py", "tracker/operator_lock.py",
    "tracker/lr_guard.py", "tracker/gravity.py", "tracker/depth_lift.py",
    "tracker/hmr2_body_backend.py", "tracker/rtmpose_body_backend.py",
)
SKELETON_FIELDS = tuple(f.name for f in dataclasses.fields(SkeletonFrame))


class CacheMismatch(RuntimeError):
    """The cache does not belong to this tracker / config / clip."""


def file_sha256(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def path_sha256(path: Path | str) -> str:
    """sha256 of a file, or of a directory's files (sorted relative path + content
    hash lines; RGB-D sequences)."""
    p = Path(path)
    if p.is_file():
        return file_sha256(p)
    h = hashlib.sha256()
    for f in sorted(x for x in p.rglob("*") if x.is_file()):
        h.update(f"{f.relative_to(p).as_posix()} {file_sha256(f)}\n".encode())
    return h.hexdigest()


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=True)


def json_sha256(obj: Any) -> str:
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def tracker_cfg_sha256(cfg: dict[str, Any]) -> str:
    """sha256 of ``cfg["tracker"]`` without the model file paths."""
    tr = json.loads(json.dumps(cfg.get("tracker") or {}, default=str))
    rs = tr.get("realsense") or {}
    for k in MODEL_KEYS:
        rs.pop(k, None)
    return json_sha256(tr)


def used_model_keys(hands: str) -> tuple[str, ...]:
    """The model files the detection reads (no hand model with ``hands`` "none")."""
    return tuple(k for k in MODEL_KEYS if not (k == "hand_model_asset_path" and hands == "none"))


def model_hashes(cfg: dict[str, Any], keys: tuple[str, ...] = MODEL_KEYS) -> dict[str, str]:
    """sha256 of each configured model file of ``keys`` that exists ("missing" otherwise)."""
    rs = (cfg.get("tracker") or {}).get("realsense") or {}
    out = {}
    for k in keys:
        p = rs.get(k)
        if p:
            out[k] = file_sha256(p) if Path(p).is_file() else "missing"
    return out


def mediapipe_version() -> str:
    try:
        return importlib.metadata.version("mediapipe")
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def detection_code_sha256(root: Path = REPO_ROOT) -> str:
    """sha256 over the ``*.py`` files of :data:`DETECTION_CODE` (sorted relative
    path + content hash lines; CRLF read as LF so a checkout's line ends do not count)."""
    files: list[Path] = []
    for rel in DETECTION_CODE:
        p = root / rel
        files += [p] if p.is_file() else [f for f in p.rglob("*.py") if f.is_file()]
    h = hashlib.sha256()
    for f in sorted(files, key=lambda x: x.relative_to(root).as_posix()):
        body = hashlib.sha256(f.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        h.update(f"{f.relative_to(root).as_posix()} {body}\n".encode())
    return h.hexdigest()


def fingerprint(cfg: dict[str, Any], backend: str, hands: str) -> dict[str, Any]:
    return {"body_backend": backend, "hand_backend": hands,
            "tracker_cfg_sha256": tracker_cfg_sha256(cfg), "models": model_hashes(cfg, used_model_keys(hands)),
            "mediapipe_version": mediapipe_version(), "detection_code_sha256": detection_code_sha256()}


# ------------------------------------------------------------------ frames <-> JSON
def _plain(v: Any) -> Any:
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if isinstance(v, np.ndarray):
        return _plain(v.tolist())
    if isinstance(v, np.floating):
        return float(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.bool_):
        return bool(v)
    return v


def _skeleton_to_json(sk: SkeletonFrame) -> dict[str, Any]:
    """Every SkeletonFrame field (keypoints as float64 lists, the rest plain)."""
    out: dict[str, Any] = {}
    for name in SKELETON_FIELDS:
        v = getattr(sk, name)
        if name == "keypoints":
            out[name] = {n: [float(x) for x in np.asarray(p, dtype=np.float64).reshape(-1)] for n, p in v.items()}
        elif name == "confidence":
            out[name] = {n: float(c) for n, c in v.items()}
        elif name == "timestamp":
            out[name] = float(v)
        else:
            out[name] = _plain(v)
    return out


def _skeleton_from_json(sk: dict[str, Any]) -> SkeletonFrame:
    if set(sk) != set(SKELETON_FIELDS):
        raise CacheMismatch(f"skeleton fields {sorted(sk)} != SkeletonFrame fields {sorted(SKELETON_FIELDS)} "
                            "(cache made by another version: rebuild it)")
    kw = dict(sk)
    kw["timestamp"] = float(sk["timestamp"])
    kw["keypoints"] = {n: np.asarray(p, dtype=np.float64) for n, p in sk["keypoints"].items()}
    kw["confidence"] = {n: float(c) for n, c in sk["confidence"].items()}
    return SkeletonFrame(**kw)


def frames_to_json(frames: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for f in frames:
        rec = {k: _plain(v) for k, v in f.items() if k != "skeleton"}
        sk = f.get("skeleton")
        rec["skeleton"] = None if sk is None else _skeleton_to_json(sk)
        out.append(rec)
    return out


def frames_from_json(recs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for r in recs:
        f = dict(r)
        sk = r.get("skeleton")
        f["skeleton"] = None if sk is None else _skeleton_from_json(sk)
        out.append(f)
    return out


# ------------------------------------------------------------------ file
def save(path: Path, frames: list[dict[str, Any]], *, fp: dict[str, Any], clip: dict[str, Any],
         target_fps: float, max_frames: int, info: dict[str, Any]) -> dict[str, Any]:
    """Write the cache; returns its header (everything but the frames)."""
    payload = frames_to_json(frames)
    header = {
        "format": FORMAT, "fingerprint": fp, "clip": clip, "target_fps": float(target_fps),
        "max_frames": int(max_frames), "n_frames": len(payload), "info": _plain(info),
        "frames_sha256": json_sha256(payload),
        # R2-4: no random number generator was found in the detection / teleop path
        # (itu_sidecar, tracker, core: no `random` / np.random use), so no seed exists.
        "rng_seeds": None,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(canonical_json({**header, "frames": payload}) + "\n", encoding="utf-8")
    return header


_FP_HINTS = {
    "mediapipe_version": "the installed mediapipe differs from the one that made the cache",
    "detection_code_sha256": "the detection source code changed since the cache was made",
}


def check_fingerprint(header: dict[str, Any], expect_fp: dict[str, Any], what: str = "cache", *,
                      allow_missing_models: bool = False) -> None:
    """CacheMismatch unless backends, tracker config hash, mediapipe version and
    detection code hash match, and every model file hash in ``expect_fp``. A
    model "missing" on this side (configured, file not found) is refused unless
    ``allow_missing_models`` (then it is not compared)."""
    got = header["fingerprint"]
    for k in ("body_backend", "hand_backend", "tracker_cfg_sha256", "mediapipe_version", "detection_code_sha256"):
        if got.get(k) != expect_fp.get(k):
            hint = f" ({_FP_HINTS[k]}: rebuild the cache)" if k in _FP_HINTS else ""
            raise CacheMismatch(f"{what}: {k} {got.get(k)!r} != expected {expect_fp.get(k)!r}{hint}")
    for k, h in (expect_fp.get("models") or {}).items():
        if h == "missing":
            if allow_missing_models:
                continue
            raise CacheMismatch(f"{what}: model {k} is configured but not found on this machine, so its "
                                "sha256 cannot be compared with the cache's; pass the model file "
                                "(--pose-model / --hand-model) or --allow-missing-models")
        if got.get("models", {}).get(k) != h:
            raise CacheMismatch(f"{what}: model {k} sha256 {got.get('models', {}).get(k)!r} != {h!r}")


def read_header(path: Path) -> dict[str, Any]:
    """The cache's header (no checks beyond the format)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("format") != FORMAT:
        raise CacheMismatch(f"{path}: format {data.get('format')!r} != {FORMAT!r} "
                            "(made by another version of tracker_cache.py: rebuild it)")
    data.pop("frames", None)
    return data


def load(path: Path, *, expect_fp: dict[str, Any] | None = None, expect_clip_sha256: str | None = None,
         allow_missing_models: bool = False) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """(header, frames). CacheMismatch on another format, a corrupted payload, a
    different tracker fingerprint (:func:`check_fingerprint`) or clip."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("format") != FORMAT:
        raise CacheMismatch(f"{path}: format {data.get('format')!r} != {FORMAT!r} "
                            "(made by another version of tracker_cache.py: rebuild it)")
    recs = data.pop("frames")
    if json_sha256(recs) != data["frames_sha256"]:
        raise CacheMismatch(f"{path}: frames payload does not match its frames_sha256")
    if expect_fp is not None:
        check_fingerprint(data, expect_fp, str(path), allow_missing_models=allow_missing_models)
    if expect_clip_sha256 is not None and data["clip"].get("sha256") != expect_clip_sha256:
        raise CacheMismatch(f"{path}: clip sha256 {data['clip'].get('sha256')!r} != {expect_clip_sha256!r}")
    frames = frames_from_json(recs)
    for f in frames:  # JSON has no tuples; run_eval reads wh as a pair
        if isinstance(f.get("wh"), list):
            f["wh"] = tuple(f["wh"])
        if not all(isinstance(f.get(k), (int, float)) and math.isfinite(f[k]) for k in ("k", "src", "t")):
            raise CacheMismatch(f"{path}: frame without finite k / src / t")
    return data, frames
