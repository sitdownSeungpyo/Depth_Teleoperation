"""tools/eval_video/rgbd_source.py: TUM-layout RGB-D file source (no download)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from tools.eval_video.rgbd_source import (  # noqa: E402
    PRESETS,
    TumRgbdSource,
    associate,
    intrinsics_from,
)


def _write_seq(root: Path, rgb_ts: list[float], depth_ts: list[float]) -> None:
    (root / "rgb").mkdir(parents=True)
    (root / "depth").mkdir()
    lines_r, lines_d = ["# color images", "# timestamp filename"], ["# depth maps"]
    for i, t in enumerate(rgb_ts):
        img = np.full((48, 64, 3), (10 * i) % 255, dtype=np.uint8)
        img[0, 0] = (0, 0, 255)  # BGR red pixel -> RGB (255, 0, 0)
        cv2.imwrite(str(root / "rgb" / f"{t:.6f}.png"), img)
        lines_r.append(f"{t:.6f} rgb/{t:.6f}.png")
    for i, t in enumerate(depth_ts):
        d = np.full((48, 64), 5000 + 100 * i, dtype=np.uint16)  # 1.0 m + i * 2 cm
        cv2.imwrite(str(root / "depth" / f"{t:.6f}.png"), d)
        lines_d.append(f"{t:.6f} depth/{t:.6f}.png")
    (root / "rgb.txt").write_text("\n".join(lines_r) + "\n", encoding="utf-8")
    (root / "depth.txt").write_text("\n".join(lines_d) + "\n", encoding="utf-8")


def test_associate_nearest_within_20ms_each_depth_once() -> None:
    rgb = [(0.000, "a"), (0.033, "b"), (0.066, "c"), (0.200, "d")]
    depth = [(0.005, "A"), (0.031, "B"), (0.070, "C")]
    assert associate(rgb, depth) == [(0.000, "a", "A"), (0.033, "b", "B"), (0.066, "c", "C")]
    assert associate([(0.0, "a"), (0.001, "b")], [(0.0005, "A")]) == [(0.0, "a", "A")]


def test_intrinsics_presets_and_deprojection() -> None:
    k = intrinsics_from("tum-fr3")
    assert (k.fx, k.fy, k.cx, k.cy) == (535.4, 539.2, 320.1, 247.6)
    assert k.depth_scale == pytest.approx(1 / 5000)
    x, y, z = k.deproject(320.1 + 535.4, 247.6, 2.0)  # one focal length right of centre
    assert (x, y, z) == pytest.approx((2.0, 0.0, 2.0))
    assert intrinsics_from("tum-fr3", fx=500.0).fx == 500.0
    with pytest.raises(ValueError):
        intrinsics_from(None, fx=1.0)
    assert set(PRESETS) == {"tum-fr3", "tum-fr2"}


def test_source_yields_aligned_rgb_and_depth(tmp_path: Path) -> None:
    rgb_ts = [100.0 + i / 30 for i in range(10)]
    depth_ts = [t + 0.004 for t in rgb_ts[:9]]  # last colour frame has no depth
    _write_seq(tmp_path, rgb_ts, depth_ts)
    src = TumRgbdSource(tmp_path, target_fps=30.0)
    assert len(src.pairs) == 9 and src.source_fps == pytest.approx(30.0, rel=1e-3)
    out = list(src)
    assert len(out) == 9  # every pair kept at the native rate
    i, t, rgb, depth = out[0]
    assert (i, t) == (0, 0.0)
    assert rgb.shape == (48, 64, 3) and tuple(rgb[0, 0]) == (255, 0, 0)  # converted to RGB
    assert depth.dtype == np.uint16 and int(depth[1, 1]) == 5000
    ts = [x[1] for x in out]
    assert all(b > a for a, b in zip(ts, ts[1:]))  # recorded timestamps, rebased
    # downsampled: at most one frame per 1/15 s
    half = list(TumRgbdSource(tmp_path, target_fps=15.0))
    assert 4 <= len(half) <= 5
