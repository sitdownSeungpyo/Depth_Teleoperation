"""File source shim: aligned RGB + depth sequences on disk, fed through the same
path the RealSense tracker / sidecar use (RGB -> body backend ``detect_2d`` ->
pixel2d; depth + pinhole intrinsics + depth scale -> the backend's ``lift``),
with no camera hardware.

Supported layout: the TUM RGB-D benchmark (``rgb.txt`` / ``depth.txt`` with
``timestamp filename`` lines, 640x480 colour PNG, 16-bit depth PNG registered
1:1 to colour). Presets carry the published intrinsics and depth scale:

  tum-fr3  fx 535.4 fy 539.2 cx 320.1 cy 247.6, undistorted, depth / 5000 = m
  tum-fr2  fx 520.9 fy 521.0 cx 325.1 cy 249.7 (NOT undistorted), depth / 5000
  camera.json  read from ``<dir>/camera.json`` (written by capture_realsense.py:
               the RealSense colour intrinsics and depth scale of that capture)

Untrusted data: images are only decoded with OpenCV; nothing in the directory is
executed or imported.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PRESETS: dict[str, dict[str, float]] = {
    "tum-fr3": {"fx": 535.4, "fy": 539.2, "cx": 320.1, "cy": 247.6, "depth_scale": 1.0 / 5000.0},
    "tum-fr2": {"fx": 520.9, "fy": 521.0, "cx": 325.1, "cy": 249.7, "depth_scale": 1.0 / 5000.0},
}
CAMERA_JSON = "camera.json"  # preset name = file name, read from the sequence directory
log = logging.getLogger(__name__)
MAX_ASSOC_S = 0.02  # max |t_rgb - t_depth| for a pair (TUM associate.py default)


@dataclass(frozen=True)
class Intrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    depth_scale: float  # metres per depth unit

    def deproject(self, px: float, py: float, depth_m: float) -> tuple[float, float, float]:
        """Pinhole back-projection, camera axes x right, y down, z forward (the
        RealSense deprojector convention the backends expect)."""
        return ((px - self.cx) / self.fx * depth_m, (py - self.cy) / self.fy * depth_m, depth_m)


def camera_json_intrinsics(root: Path | str) -> dict[str, float]:
    """fx, fy, cx, cy, depth_scale from ``root/camera.json`` (capture_realsense.py)."""
    path = Path(root) / CAMERA_JSON
    try:
        cam = json.loads(path.read_text(encoding="utf-8"))
        intr = cam["intrinsics"]
        out = {k: float(intr[k]) for k in ("fx", "fy", "cx", "cy")}
        out["depth_scale"] = float(cam["depth_scale"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"{path}: not a usable camera.json ({type(exc).__name__}: {exc})") from exc
    bad = [k for k, v in out.items() if not (math.isfinite(v) and v > 0)]
    if bad:
        raise ValueError(f"{path}: non-positive / non-finite {bad}")
    coeffs = intr.get("coeffs") or []
    if any(abs(float(c)) > 1e-6 for c in coeffs):
        # the file source deprojects with a pinhole model; production
        # (rs2_deproject_pixel_to_point) applies the distortion model
        log.warning("%s: distortion %s %s ignored (pinhole deprojection)", path, intr.get("model"), coeffs)
    return out


def intrinsics_from(preset: str | None = None, fx: float | None = None, fy: float | None = None,
                    cx: float | None = None, cy: float | None = None,
                    depth_scale: float | None = None, root: Path | str | None = None) -> Intrinsics:
    if preset == CAMERA_JSON:
        if root is None:
            raise ValueError("preset camera.json needs the sequence directory (root)")
        base = camera_json_intrinsics(root)
    else:
        base = dict(PRESETS[preset]) if preset else {}
    for k, v in (("fx", fx), ("fy", fy), ("cx", cx), ("cy", cy), ("depth_scale", depth_scale)):
        if v is not None:
            base[k] = float(v)
    missing = [k for k in ("fx", "fy", "cx", "cy", "depth_scale") if k not in base]
    if missing:
        raise ValueError(f"RGB-D intrinsics incomplete: {missing}")
    return Intrinsics(**base)


def _read_list(path: Path) -> list[tuple[float, str]]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        ts, name = line.split()[:2]
        out.append((float(ts), name))
    return out


def associate(rgb: list[tuple[float, str]], depth: list[tuple[float, str]],
              max_dt: float = MAX_ASSOC_S) -> list[tuple[float, str, str]]:
    """Greedy nearest-timestamp pairing, each depth frame used once, in rgb order."""
    pairs = []
    d_ts = np.array([t for t, _ in depth])
    used = np.zeros(len(depth), dtype=bool)
    for t, name in rgb:
        if not len(d_ts):
            break
        order = np.argsort(np.abs(d_ts - t))
        for j in order[:3]:
            if not used[j] and abs(d_ts[j] - t) <= max_dt:
                used[j] = True
                pairs.append((t, name, depth[j][1]))
                break
    return pairs


class TumRgbdSource:
    """Iterate (index, t_rebased, rgb HxWx3 uint8, depth HxW uint16) from a TUM dir."""

    def __init__(self, root: Path | str, target_fps: float = 30.0) -> None:
        self.root = Path(root)
        rgb = _read_list(self.root / "rgb.txt")
        depth = _read_list(self.root / "depth.txt")
        self.pairs = associate(rgb, depth)
        if not self.pairs:
            raise RuntimeError(f"no associated RGB/depth pairs in {self.root}")
        span = self.pairs[-1][0] - self.pairs[0][0]
        self.source_fps = (len(self.pairs) - 1) / span if span > 0 else target_fps
        self.target_fps = min(target_fps, self.source_fps)

    def __iter__(self) -> Iterator[tuple[int, float, np.ndarray, np.ndarray]]:
        """Downsampled to at most ``target_fps``: a pair is taken when it is at least
        0.9 frame periods after the last taken one (tolerates recording jitter, so a
        30 Hz recording at target 30 keeps every frame); t = the recorded colour
        timestamp rebased to the first pair."""
        import cv2

        t0 = self.pairs[0][0]
        last_t: float | None = None
        for i, (t, rgb_name, depth_name) in enumerate(self.pairs):
            if last_t is not None and t - last_t < 0.9 / self.target_fps:
                continue
            last_t = t
            bgr = cv2.imread(str(self.root / rgb_name), cv2.IMREAD_COLOR)
            depth = cv2.imread(str(self.root / depth_name), cv2.IMREAD_UNCHANGED)
            if bgr is None or depth is None or depth.dtype != np.uint16 or depth.shape[:2] != bgr.shape[:2]:
                raise RuntimeError(f"bad RGB-D pair {rgb_name} / {depth_name}")
            yield i, t - t0, np.ascontiguousarray(bgr[..., ::-1]), depth
