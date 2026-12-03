"""Export the capsule self-collision model of a robot (core/self_collision.py).

Reads the robot's MJCF with MuJoCo (offline tool; the runtime model is pure
numpy) and writes ``models/collision/<robot>.json``:

* ``bodies``: the body tree from the world down to every body that carries a
  capsule or an arm's elbow / wrist point, with the compiled body pose
  (``body_pos`` / ``body_quat``) and at most one hinge per body (canonical
  joint name, axis, anchor, qpos0). Joints off that tree are not exported.
* ``capsules``: segment endpoints in the body frame + radius, each labelled
  ``torso`` / ``pelvis`` / ``head`` or ``{r,l}_{upper,forearm,hand}``. Fitted
  to cover the collision geometry (no under-coverage):
    sphere / capsule  exact;  cylinder  capsule of the same radius and axis
    (overshoots the flat ends by the radius);
    box  a grid of parallel capsules along the longest axis, cells of at most
    ``box_cell_m`` half-size (overshoots a face by radius - cell half-size);
    mesh  columns: capsules parallel to the body-frame axis of the largest
    extent of the body's meshes of that label, one per occupied cell of a grid across it (cell
    half-size ``mesh_cell``), each covering its cell's surface points
    (vertices + a grid on large triangles); overshoots a side face by at most
    sqrt(2) - 1 times the cell half-size, but a column spans face to face, so it
    is as wide as the widest slice of its cell (``mesh_fit="columns"``);
    mesh, ``mesh_fit="solid"`` (G1)  the same columns over samples of the solid
    (``mesh_voxel_m`` voxels: inside by even-odd crossings or holding surface,
    each cross-section's enclosed holes filled; surface + interior points), cut
    at gaps between slices and, up to ``split_depth`` times, along the axis
    where a part gets narrower (fit_solid_columns).
* ``fit``: coverage and volume statistics per label.

    python tools/models/export_collision_model.py --robot ubp
    python tools/models/export_collision_model.py --all          # every robot below
    python tools/models/export_collision_model.py --all --check  # regenerate + compare

Deterministic (no RNG). Regenerate after any model change: the JSON records the
model file's sha256 (line endings normalised) and tests/test_self_collision.py
refuses a stale one.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "models" / "collision"
FORMAT = "itu-self-collision/1"
SIDES = {"right": "r", "left": "l"}


@dataclass(frozen=True)
class Spec:
    model: str  # repo-relative MJCF
    # body name -> capsule label ("{side}" is expanded to r / l, "{name}" to right / left)
    labels: dict[str, str]
    elbow_body: str  # "{p}" / "{side}" expanded per arm
    wrist_body: str
    box_cell_m: float = 0.03
    # Mesh column-grid cell half-size (m): "<body>/<label>" -> cell, else mesh_cell_m.
    mesh_cell_m: float = 0.02
    mesh_cell: dict[str, float] | None = None
    # Visual-only meshes that are physical parts (e.g. G1's rubber hands).
    extra_meshes: tuple[str, ...] = ()
    # Mesh fit: "columns" (fit_columns on surface samples) or "solid" (fit_solid_columns
    # on the voxelised, slice-filled solid; mesh_voxel_m voxels, columns split along
    # their axis up to split_depth["<body>/<label>"] times, default 0).
    mesh_fit: str = "columns"
    mesh_voxel_m: float = 0.0025
    split_depth: dict[str, int] | None = None
    # Same-arm body pairs checked against each other ("{p}" / "{side}" expanded
    # per arm). Every other same-arm pair is excluded: adjacent bodies overlap
    # around the joint between them in every pose (the capsules are inflated
    # past the joint, so the pair would be "in contact" forever), or a rigid
    # link holds them at a fixed distance (survey: random poses within the
    # joint ranges, per body pair the share of poses in contact).
    self_pairs: tuple[tuple[str, str], ...] = ()


SPECS: dict[str, Spec] = {
    "ubp": Spec(
        model="models/ubp.xml",
        # The shoulder housing ({p}_sh_pr_geom: sphere on the shoulder pitch link,
        # 45 mm outside the torso box; a 35 mm placeholder until measured) is an
        # upper-arm capsule: checked against the other arm and (self_pairs) its own
        # hand and forearm.
        labels={"base_link": "torso", "neck_link": "head", "head_link": "head",
                "{p}_shoulder_pr_link": "{p}_upper",
                "{p}_upper_arm_link": "{p}_upper", "{p}_elbow_link": "{p}_upper",
                "{p}_forearm_link": "{p}_forearm", "{p}_hand_link": "{p}_hand"},
        elbow_body="{p}_elbow_link", wrist_body="{p}_hand_link",
        # Hand vs own shoulder housing / upper arm / elbow ball (in contact at elbow
        # >= ~2.6: down to -14 / -10 mm), forearm vs own shoulder housing (>= 23 mm).
        # Excluded: housing-upper arm, upper arm-elbow ball, upper arm-forearm,
        # elbow ball-forearm, forearm-hand (adjacent: in contact in every pose);
        # housing-elbow ball (rigid, 187 mm apart).
        self_pairs=(("{p}_hand_link", "{p}_shoulder_pr_link"), ("{p}_hand_link", "{p}_upper_arm_link"),
                    ("{p}_hand_link", "{p}_elbow_link"), ("{p}_forearm_link", "{p}_shoulder_pr_link")),
    ),
    "upperbody_sim": Spec(
        model="models/upperbody_sim.xml",
        labels={"pelvis/post_geom": "pelvis", "pelvis/torso_geom": "torso",
                "neck_link": "head", "head_link": "head",
                "{p}_shoulder_yaw_link": "{p}_upper", "{p}_elbow_link": "{p}_upper",
                "{p}_forearm_link": "{p}_forearm", "{p}_hand_link": "{p}_hand"},
        elbow_body="{p}_elbow_link", wrist_body="{p}_hand_link",
        # Hand vs own upper arm / elbow ball (down to -57 mm). Excluded: upper arm-
        # elbow ball, upper arm-forearm, elbow ball-forearm, forearm-hand (adjacent).
        self_pairs=(("{p}_hand_link", "{p}_shoulder_yaw_link"), ("{p}_hand_link", "{p}_elbow_link")),
    ),
    "g1_upperbody": Spec(
        model="models/g1/g1_upperbody.xml",
        labels={"pelvis": "pelvis", "torso_link/torso_link": "torso",
                "torso_link/logo_link": "torso", "torso_link/head_link": "head",
                "{side}_shoulder_yaw_link": "{p}_upper",
                "{side}_elbow_link": "{p}_forearm", "{side}_wrist_roll_link": "{p}_forearm",
                "{side}_wrist_pitch_link": "{p}_hand", "{side}_wrist_yaw_link": "{p}_hand"},
        elbow_body="{side}_elbow_link", wrist_body="{side}_wrist_pitch_link",
        mesh_cell={"torso_link/torso": 0.0125, "torso_link/head": 0.025, "pelvis/pelvis": 0.0125},
        extra_meshes=("right_rubber_hand", "left_rubber_hand"),
        # Solid fit: the surface-column fit spanned every column face to face, so the
        # shoulder-level torso bulge and the upper arm's shoulder housing widened whole
        # columns (arm 10.6 mm inside the torso at qpos0, mesh 9 mm apart). Splits only
        # where arms touch (torso, upper arm, forearm); head / pelvis / hands unsplit
        # (capsule count = avoidance cost).
        mesh_fit="solid",
        split_depth={"torso_link/torso": 3, "{side}_shoulder_yaw_link/{p}_upper": 3,
                     "{side}_elbow_link/{p}_forearm": 2, "{side}_wrist_roll_link/{p}_forearm": 2},
        # Distal forearm (wrist roll link) and hand (wrist pitch / yaw links) vs own
        # upper arm (down to -9 / -8 / -22 mm), hand (wrist yaw link) vs own
        # proximal forearm (elbow link, down to -16 mm by wrist pitch). Excluded
        # (adjacent: in contact in every pose): upper arm-elbow link (5 of its 143
        # capsule pairs always touch at the elbow: the forearm folding onto the
        # upper arm is NOT checked), elbow link-wrist roll / wrist pitch links,
        # and the three wrist links among themselves.
        self_pairs=(("{side}_wrist_roll_link", "{side}_shoulder_yaw_link"),
                    ("{side}_wrist_pitch_link", "{side}_shoulder_yaw_link"),
                    ("{side}_wrist_yaw_link", "{side}_shoulder_yaw_link"),
                    ("{side}_wrist_yaw_link", "{side}_elbow_link")),
    ),
}


def file_sha256(path: Path) -> str:
    """sha256 of a text file with CRLF normalised to LF (git autocrlf-proof)."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


# ------------------------------------------------------------------ capsule fitting
def _seg_dist(P: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = b - a
    L2 = float(d @ d)
    t = np.zeros(len(P)) if L2 < 1e-18 else np.clip((P - a) @ d / L2, 0.0, 1.0)
    return np.linalg.norm(P - (a + t[:, None] * d), axis=1)


def _enclosing_circle(Q: np.ndarray, iters: int = 400) -> np.ndarray:
    """Approximate minimum enclosing circle centre of 2-D points (Badoiu-Clarkson)."""
    c = Q.mean(axis=0)
    for i in range(1, iters + 1):
        far = Q[int(np.argmax(np.einsum("ij,ij->i", Q - c, Q - c)))]
        c = c + (far - c) / (i + 1)
    return c


def _covering_capsule(P: np.ndarray, axis: np.ndarray, c2: np.ndarray, basis: np.ndarray,
                      r_scale: float) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Capsule along ``axis`` through the line at 2-D offset ``c2`` (in ``basis``)
    covering every point of P: radius = r_scale x max distance to the line,
    shortest segment such that every point is within the radius."""
    t = P @ axis
    q = P @ basis.T - c2
    d2 = np.einsum("ij,ij->i", q, q)
    r = math.sqrt(float(d2.max())) * r_scale + 1e-9
    h = np.sqrt(np.maximum(r * r - d2, 0.0))
    s0, s1 = float(np.min(t + h)), float(np.max(t - h))
    if s1 < s0:  # a sphere suffices
        s0 = s1 = 0.5 * (s0 + s1)
    o = basis.T @ c2
    a, b = o + s0 * axis, o + s1 * axis
    vol = math.pi * r * r * (s1 - s0) + 4.0 / 3.0 * math.pi * r ** 3
    return a, b, r, vol


def surface_points(v: np.ndarray, f: np.ndarray, spacing: float) -> np.ndarray:
    """Vertices plus a barycentric grid on every triangle with an edge longer
    than ``spacing`` (so no surface patch larger than ``spacing`` is unsampled)."""
    out = [v]
    tri = v[f]  # (nf, 3, 3)
    edge = np.max(np.linalg.norm(tri - np.roll(tri, 1, axis=1), axis=2), axis=1)
    for n in sorted(set(np.ceil(edge[edge > spacing] / spacing).astype(int).tolist())):
        sel = tri[np.ceil(edge / spacing).astype(int) == n]
        w = np.array([(i / n, j / n, 1.0 - (i + j) / n) for i in range(n + 1) for j in range(n + 1 - i)])
        out.append(np.einsum("wk,tkd->twd", w, sel).reshape(-1, 3))
    return np.vstack(out)


def fit_columns(P: np.ndarray, cell: float) -> tuple[list[tuple[np.ndarray, np.ndarray, float]], float]:
    """Covering capsules of a surface point cloud: parallel to the body-frame
    axis of its largest extent, one per occupied cell of a grid (half-size
    <= ``cell``) across it (axis-aligned, so the columns follow the link /
    torso faces; a principal axis tilted by an asymmetric bulge did not).
    Each capsule covers its cell's points (radius = their max distance to the
    cell's axis line, through their enclosing-circle centre; shortest
    segment). A closed surface's column spans it from face to face, so the
    solid is covered too. Returns (capsules, bound of the side overshoot =
    sqrt(cu^2 + cv^2) - min(cu, cv))."""
    c = P.mean(axis=0)
    L = int(np.argmax(P.max(axis=0) - P.min(axis=0)))
    axis = np.eye(3)[L]
    basis = np.delete(np.eye(3), L, axis=0)
    uv = (P - c) @ basis.T
    lo, hi = uv.min(axis=0), uv.max(axis=0)
    n = np.maximum(1, np.ceil((hi - lo) / (2.0 * cell) - 1e-9)).astype(int)
    half = (hi - lo) / (2.0 * n)
    idx = np.minimum(((uv - lo) / (2.0 * half)).astype(int), n - 1)
    key = idx[:, 0] * n[1] + idx[:, 1]
    caps = []
    for k in np.unique(key):
        Q = P[key == k] - c
        c2 = _enclosing_circle(Q @ basis.T)
        a, b, r, _vol = _covering_capsule(Q, axis, c2, basis, 1.0)
        caps.append((a + c, b + c, r))
    return caps, float(math.hypot(*half) - min(half))


def box_grid(half: np.ndarray, cell: float) -> tuple[list[tuple[np.ndarray, np.ndarray, float]], float]:
    """Covering capsules of a box (geom frame): parallel to its longest axis on a
    grid of the other two, each covering one cell. Returns (capsules, largest
    overshoot of a side face = radius - smaller cell half-size)."""
    L = int(np.argmax(half))
    u, v = (i for i in range(3) if i != L)
    nu, nv = max(1, math.ceil(half[u] / cell - 1e-9)), max(1, math.ceil(half[v] / cell - 1e-9))
    cu, cv = half[u] / nu, half[v] / nv
    r = math.hypot(cu, cv)
    out = []
    for i in range(nu):
        for j in range(nv):
            o = np.zeros(3)
            o[u] = -half[u] + cu * (2 * i + 1)
            o[v] = -half[v] + cv * (2 * j + 1)
            a, b = o.copy(), o.copy()
            a[L], b[L] = -half[L], half[L]
            out.append((a, b, r))
    return out, r - min(cu, cv)


def _line_crossings(tri_uv: np.ndarray, tri_t: np.ndarray, u0: float, v0: float, g: float,
                    nu: int, nv: int) -> tuple[np.ndarray, np.ndarray]:
    """Crossings of the lines (u0 + i g, v0 + j g) (parallel to t) with triangles
    given by their (u, v) (n, 3, 2) and t (n, 3) vertex coordinates: (line id
    i * nv + j, t) per hit."""
    lo, hi = tri_uv.min(axis=1), tri_uv.max(axis=1)
    iu0 = np.maximum(np.ceil((lo[:, 0] - u0) / g).astype(int), 0)
    iu1 = np.minimum(np.floor((hi[:, 0] - u0) / g).astype(int), nu - 1)
    iv0 = np.maximum(np.ceil((lo[:, 1] - v0) / g).astype(int), 0)
    iv1 = np.minimum(np.floor((hi[:, 1] - v0) / g).astype(int), nv - 1)
    cu, cv = np.maximum(iu1 - iu0 + 1, 0), np.maximum(iv1 - iv0 + 1, 0)
    cnt = cu * cv
    if int(cnt.sum()) == 0:
        return np.zeros(0, dtype=int), np.zeros(0)
    ti = np.repeat(np.arange(len(cnt)), cnt)
    k = np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    iu = iu0[ti] + k // np.maximum(cv[ti], 1)
    iv = iv0[ti] + k % np.maximum(cv[ti], 1)
    p = np.column_stack([u0 + iu * g, v0 + iv * g])
    a, b, c = tri_uv[ti, 0], tri_uv[ti, 1], tri_uv[ti, 2]

    def cross(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0]

    d = cross(b - a, c - a)
    ok = np.abs(d) > 1e-14
    ds = np.where(ok, d, 1.0)
    w0, w1 = cross(b - p, c - p) / ds, cross(c - p, a - p) / ds
    w2 = 1.0 - w0 - w1
    hit = ok & (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
    t = w0 * tri_t[ti, 0] + w1 * tri_t[ti, 1] + w2 * tri_t[ti, 2]
    return (iu * nv + iv)[hit], t[hit]


def _fill_holes_2d(m: np.ndarray) -> np.ndarray:
    """``m`` with every region not 4-connected to the image border set."""
    ext = np.zeros_like(m)
    ext[0, :] = ext[-1, :] = ext[:, 0] = ext[:, -1] = True
    ext &= ~m
    while True:
        grow = ext.copy()
        grow[1:] |= ext[:-1]
        grow[:-1] |= ext[1:]
        grow[:, 1:] |= ext[:, :-1]
        grow[:, :-1] |= ext[:, 1:]
        grow &= ~m
        if np.array_equal(grow, ext):
            return ~ext
        ext = grow


def solid_samples(meshes: list[tuple[np.ndarray, np.ndarray]], g: float
                  ) -> tuple[np.ndarray, np.ndarray, int, float, float]:
    """Samples of the solid of closed meshes (vertices, faces; body frame):
    (surface points (vertices + ``g`` grid), interior points, axis L, solid
    volume m^3, slice origin). Voxels of size ``g`` are occupied when their
    centre is inside a mesh (even-odd crossings along L, the body axis of the
    largest extent; a line with an odd count - a mesh hole - fills its first to
    last crossing) or they hold a surface sample (``g`` / 2 grid); then each
    slice across L gets its enclosed holes filled (cavities an arm cannot enter
    from the side, e.g. G1's torso bay). Interior points = centres of the
    occupied voxels that hold no surface sample (those are inside the solid)."""
    allv = np.vstack([v for v, _ in meshes])
    lo = allv.min(axis=0) - (2.0 + 0.3819660113) * g  # off-grid: lines avoid vertices / edges
    n = np.ceil((allv.max(axis=0) + 2.0 * g - lo) / g).astype(int)
    L = int(np.argmax(allv.max(axis=0) - allv.min(axis=0)))
    u, v_ = (d for d in range(3) if d != L)
    c0 = lo + 0.5 * g
    occ = np.zeros(n, dtype=bool)
    surf_vox = np.zeros(n, dtype=bool)
    surf = []
    for v, f in meshes:
        tri = v[f]
        lid, t = _line_crossings(tri[:, :, [u, v_]], tri[:, :, L], c0[u], c0[v_], g, n[u], n[v_])
        order = np.lexsort((t, lid))
        lid, t = lid[order], t[order]
        for seg_l, seg_t in zip(*(np.split(x, np.flatnonzero(np.diff(lid)) + 1) for x in (lid, t))):
            if len(seg_l) == 0:
                continue
            ts = seg_t[np.concatenate([[True], np.diff(seg_t) > 1e-9])]
            ivs = ([(ts[k], ts[k + 1]) for k in range(0, len(ts), 2)] if len(ts) % 2 == 0
                   else [(ts[0], ts[-1])])
            idx: list[Any] = [0, 0, 0]
            idx[u], idx[v_] = int(seg_l[0]) // n[v_], int(seg_l[0]) % n[v_]
            for a, b in ivs:
                k0 = max(int(math.ceil((a - c0[L]) / g)), 0)
                k1 = min(int(math.floor((b - c0[L]) / g)), n[L] - 1)
                if k1 >= k0:
                    idx[L] = slice(k0, k1 + 1)
                    occ[tuple(idx)] = True
        ii = np.floor((surface_points(v, f, 0.5 * g) - lo) / g).astype(int)
        surf_vox[ii[:, 0], ii[:, 1], ii[:, 2]] = True
        surf.append(surface_points(v, f, g))
    occ |= surf_vox
    occ = np.moveaxis(occ, L, 0).copy()
    for k in range(occ.shape[0]):
        if occ[k].any():
            occ[k] = _fill_holes_2d(occ[k])
    occ = np.moveaxis(occ, 0, L)
    inner = lo + (np.argwhere(occ & ~surf_vox) + 0.5) * g
    return np.vstack(surf), inner, L, float(occ.sum()) * g ** 3, float(lo[L])


def fit_solid_columns(P: np.ndarray, L: int, g: float, t0: float, cell: float, depth: int,
                      gain: float = 0.002, min_len: float = 0.02
                      ) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Covering capsules of solid samples ``P`` (solid_samples): columns along
    body axis ``L`` on a grid (cell half-size <= ``cell``) across the samples'
    extent, as fit_columns, but each column is cut where its samples leave a
    gap of a voxel slice (``g``, slices from ``t0``) and each run is cut in two
    (at one of 7 eighths of its length, the smallest r^2 x length sum) while
    one part's radius drops by more than ``gain`` - a column then follows the
    solid's width along its axis instead of its widest slice - at most
    ``depth`` times, parts >= ``min_len``."""
    axis = np.eye(3)[L]
    basis = np.delete(np.eye(3), L, axis=0)
    uv = P @ basis.T
    t = P @ axis
    lo, hi = uv.min(axis=0), uv.max(axis=0)
    n = np.maximum(1, np.ceil((hi - lo) / (2.0 * cell) - 1e-9)).astype(int)
    half = (hi - lo) / (2.0 * n)
    idx = np.minimum(((uv - lo) / (2.0 * half)).astype(int), n - 1)
    key = idx[:, 0] * n[1] + idx[:, 1]
    tk = np.floor((t - t0) / g).astype(int)
    out: list[tuple[np.ndarray, np.ndarray, float]] = []

    def fit(ix: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        Q = P[ix]
        a, b, r, _vol = _covering_capsule(Q, axis, _enclosing_circle(Q @ basis.T), basis, 1.0)
        return a, b, r

    def split(ix: np.ndarray, level: int, f: tuple[np.ndarray, np.ndarray, float]) -> None:
        ts = t[ix]
        lo_t, hi_t = float(ts.min()), float(ts.max())
        best = None
        if level < depth and hi_t - lo_t >= 2.0 * min_len:
            for q in range(1, 8):
                cut = lo_t + q / 8.0 * (hi_t - lo_t)
                if min(cut - lo_t, hi_t - cut) < min_len:
                    continue
                ia, ib = ix[ts <= cut], ix[ts > cut]
                if len(ia) == 0 or len(ib) == 0:
                    continue
                fa, fb = fit(ia), fit(ib)
                if min(fa[2], fb[2]) >= f[2] - gain:
                    continue
                cost = fa[2] ** 2 * (cut - lo_t) + fb[2] ** 2 * (hi_t - cut)
                if best is None or cost < best[0]:
                    best = (cost, ia, ib, fa, fb)
        if best is not None and best[0] < f[2] ** 2 * (hi_t - lo_t):
            split(best[1], level + 1, best[3])
            split(best[2], level + 1, best[4])
        else:
            out.append(f)

    for k in np.unique(key):
        ix = np.flatnonzero(key == k)
        ks = np.unique(tk[ix])
        for run in np.split(ks, np.flatnonzero(np.diff(ks) > 1) + 1):
            sel = ix[(tk[ix] >= run[0]) & (tk[ix] <= run[-1])]
            split(sel, 0, fit(sel))
    return out


# ------------------------------------------------------------------ export
def _expand(s: str, side: str) -> str:
    return s.replace("{side}", side).replace("{p}", SIDES[side])


def _label_map(spec: Spec) -> dict[str, str]:
    out: dict[str, str] = {}
    for k, v in spec.labels.items():
        if "{" in k:
            for side in SIDES:
                out[_expand(k, side)] = _expand(v, side)
        else:
            out[k] = v
    return out


def _mesh_cell(spec: Spec, body: str, label: str) -> float:
    for k, v in (spec.mesh_cell or {}).items():
        for side in SIDES:
            if _expand(k, side) == f"{body}/{label}":
                return float(v)
    return spec.mesh_cell_m


def _split_depth(spec: Spec, body: str, label: str) -> int:
    for k, v in (spec.split_depth or {}).items():
        for side in SIDES:
            if _expand(k, side) == f"{body}/{label}":
                return int(v)
    return 0


def export(robot: str) -> dict[str, Any]:
    import mujoco

    spec = SPECS[robot]
    path = ROOT / spec.model
    m = mujoco.MjModel.from_xml_path(str(path))
    name = lambda t, i: mujoco.mj_id2name(m, t, i)  # noqa: E731
    B, J, G, M = (mujoco.mjtObj.mjOBJ_BODY, mujoco.mjtObj.mjOBJ_JOINT,
                  mujoco.mjtObj.mjOBJ_GEOM, mujoco.mjtObj.mjOBJ_MESH)
    labels = _label_map(spec)

    def label_of(g: int) -> str | None:
        body = name(B, int(m.geom_bodyid[g]))
        geom = name(G, g)
        mesh = name(M, int(m.geom_dataid[g])) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH else None
        if mesh is not None and int(m.geom_group[g]) != 3 and mesh not in spec.extra_meshes:
            return None  # visual-only mesh
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE:
            return None
        for key in (f"{body}/{geom}", f"{body}/{mesh}", body):
            if key in labels:
                return labels[key]
        return None

    # capsules per (body, label)
    caps: list[dict[str, Any]] = []
    fit: dict[str, Any] = {}
    meshes: dict[tuple[int, str], list[np.ndarray]] = {}
    solids: dict[tuple[int, str], list[tuple[np.ndarray, np.ndarray]]] = {}
    for g in range(m.ngeom):
        lab = label_of(g)
        if lab is None:
            continue
        b = int(m.geom_bodyid[g])
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, m.geom_quat[g])
        R = R.reshape(3, 3)
        pos = np.array(m.geom_pos[g], dtype=np.float64)
        size = np.array(m.geom_size[g], dtype=np.float64)
        t = int(m.geom_type[g])
        to_body = lambda x, R=R, pos=pos: R @ x + pos  # noqa: E731
        new: list[tuple[np.ndarray, np.ndarray, float]]
        kind: str
        if t == mujoco.mjtGeom.mjGEOM_SPHERE:
            new, kind = [(pos, pos, float(size[0]))], "sphere (exact)"
        elif t == mujoco.mjtGeom.mjGEOM_CAPSULE:
            ax = R[:, 2] * size[1]
            new, kind = [(pos - ax, pos + ax, float(size[0]))], "capsule (exact)"
        elif t == mujoco.mjtGeom.mjGEOM_CYLINDER:
            ax = R[:, 2] * size[1]
            new, kind = [(pos - ax, pos + ax, float(size[0]))], f"cylinder (ends +{size[0]*1000:.0f} mm)"
        elif t == mujoco.mjtGeom.mjGEOM_BOX:
            grid, over = box_grid(size, spec.box_cell_m)
            new = [(to_body(a), to_body(bb), r) for a, bb, r in grid]
            kind = f"box {len(grid)} capsules (face overshoot <= {over*1000:.1f} mm)"
        elif t == mujoco.mjtGeom.mjGEOM_MESH:
            i = int(m.geom_dataid[g])
            v = np.array(m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i] + m.mesh_vertnum[i]])
            f = np.array(m.mesh_face[m.mesh_faceadr[i]:m.mesh_faceadr[i] + m.mesh_facenum[i]])
            if spec.mesh_fit == "solid":
                solids.setdefault((b, lab), []).append((v @ R.T + pos, f))
                continue
            cell = _mesh_cell(spec, name(B, b), lab)
            meshes.setdefault((b, lab), []).append(surface_points(v, f, cell) @ R.T + pos)
            continue
        else:
            raise ValueError(f"{robot}: geom {g} type {t} not supported")
        for a, bb, r in new:
            caps.append({"body": name(B, b), "group": lab, "a": a.tolist(), "b": bb.tolist(), "radius": r})
        fit.setdefault(lab, []).append({"body": name(B, b), "source": kind, "capsules": len(new)})
    for (b, lab), pts_list in sorted(meshes.items(), key=lambda x: (x[0][0], x[0][1])):
        P = np.vstack(pts_list)
        cell = _mesh_cell(spec, name(B, b), lab)
        new, over = fit_columns(P, cell)
        inside = np.min([_seg_dist(P, a, bb) - r for a, bb, r in new], axis=0) <= 1e-9
        vol_caps = _union_volume(new)
        for a, bb, r in new:
            caps.append({"body": name(B, b), "group": lab, "a": a.tolist(), "b": bb.tolist(), "radius": r})
        fit.setdefault(lab, []).append({
            "body": name(B, b),
            "source": f"mesh, {len(P)} surface points, cell {cell * 1000:g} mm "
                      f"(side overshoot <= {over * 1000:.1f} mm)",
            "capsules": len(new), "coverage": float(np.mean(inside)),
            "capsule_union_volume_l": round(vol_caps * 1000, 4),
            "point_bbox_volume_l": round(float(np.prod(P.max(0) - P.min(0))) * 1000, 4),
        })

    for (b, lab), parts in sorted(solids.items(), key=lambda x: (x[0][0], x[0][1])):
        gv = spec.mesh_voxel_m
        S, V, L, vol_solid, t0 = solid_samples(parts, gv)
        P = np.vstack([S, V])
        cell = _mesh_cell(spec, name(B, b), lab)
        depth = _split_depth(spec, name(B, b), lab)
        new = fit_solid_columns(P, L, gv, t0, cell, depth)
        gap = np.full(len(P), np.inf)  # running min: ~1.7 M points x 131 capsules (torso)
        for a, bb, r in new:
            np.minimum(gap, _seg_dist(P, a, bb) - r, out=gap)
        inside = gap <= 1e-9
        vol_caps = _union_volume(new)
        for a, bb, r in new:
            caps.append({"body": name(B, b), "group": lab, "a": a.tolist(), "b": bb.tolist(), "radius": r})
        fit.setdefault(lab, []).append({
            "body": name(B, b),
            "source": f"mesh solid, voxel {gv * 1000:g} mm, {len(S)} surface + {len(V)} interior points, "
                      f"cell {cell * 1000:g} mm, axial split depth {depth}",
            "capsules": len(new), "coverage": float(np.mean(inside)),
            "capsule_union_volume_l": round(vol_caps * 1000, 4),
            "solid_volume_l": round(vol_solid * 1000, 4),
            "point_bbox_volume_l": round(float(np.prod(P.max(0) - P.min(0))) * 1000, 4),
        })

    # bodies: every ancestor of a capsule body or an arm point
    want: set[int] = set()
    arms: dict[str, Any] = {}
    for side, p in SIDES.items():
        eb = mujoco.mj_name2id(m, B, _expand(spec.elbow_body, side))
        wb = mujoco.mj_name2id(m, B, _expand(spec.wrist_body, side))
        if min(eb, wb) < 0:
            raise ValueError(f"{robot}: elbow / wrist body of {side} not found")
        want |= {eb, wb}
        joints = [j for j in (f"{p}_shoulder_pitch", f"{p}_shoulder_roll", f"{p}_shoulder_yaw",
                              f"{p}_elbow", f"{p}_wrist_yaw", f"{p}_wrist_pitch")
                  if mujoco.mj_name2id(m, J, j + "_joint") >= 0]
        self_pairs = [[_expand(a, side), _expand(b, side)] for a, b in spec.self_pairs]
        for pair in self_pairs:
            for body in pair:
                if not any(c["body"] == body and c["group"].startswith(p + "_") for c in caps):
                    raise ValueError(f"{robot}: self pair body {body} carries no {side} arm capsule")
        arms[side] = {"joints": joints, "elbow_body": name(B, eb), "wrist_body": name(B, wb),
                      "self_pairs": self_pairs}
    want |= {mujoco.mj_name2id(m, B, c["body"]) for c in caps}
    keep: set[int] = set()
    for b in want:
        while b > 0:
            keep.add(b)
            b = int(m.body_parentid[b])
    bodies = []
    for b in sorted(keep):  # MuJoCo body ids are topologically ordered
        jnt = None
        if int(m.body_jntnum[b]) > 1:
            raise ValueError(f"{robot}: body {name(B, b)} has more than one joint")
        if int(m.body_jntnum[b]) == 1:
            j = int(m.body_jntadr[b])
            if int(m.jnt_type[j]) != mujoco.mjtJoint.mjJNT_HINGE:
                raise ValueError(f"{robot}: joint {name(J, j)} is not a hinge")
            jn = name(J, j)
            jnt = {"name": jn[:-6] if jn.endswith("_joint") else jn,
                   "axis": [float(x) for x in m.jnt_axis[j]], "pos": [float(x) for x in m.jnt_pos[j]],
                   "qpos0": float(m.qpos0[m.jnt_qposadr[j]])}
        parent = int(m.body_parentid[b])
        bodies.append({"name": name(B, b), "parent": None if parent == 0 else name(B, parent),
                       "pos": [float(x) for x in m.body_pos[b]], "quat": [float(x) for x in m.body_quat[b]],
                       "joint": jnt})
    return {
        "format": FORMAT,
        "robot": robot,
        "source": {"model": spec.model, "sha256_lf": file_sha256(path),
                   "generator": "tools/models/export_collision_model.py",
                   "box_cell_m": spec.box_cell_m, "mesh_cell_m": spec.mesh_cell_m,
                   "mesh_cell": spec.mesh_cell or {},
                   **({"mesh_fit": spec.mesh_fit, "mesh_voxel_m": spec.mesh_voxel_m,
                       "split_depth": spec.split_depth or {}} if spec.mesh_fit != "columns" else {})},
        "arms": arms,
        "bodies": bodies,
        "capsules": caps,
        "fit": fit,
    }


def _union_volume(caps: list[tuple[np.ndarray, np.ndarray, float]], step: float = 0.002) -> float:
    """Volume of the capsule union (voxel count, ``step`` grid; deterministic)."""
    lo = np.min([np.minimum(a, b) - r for a, b, r in caps], axis=0)
    hi = np.max([np.maximum(a, b) + r for a, b, r in caps], axis=0)
    axes = [np.arange(lo[i] + step / 2, hi[i], step) for i in range(3)]
    n = 0
    for x in axes[0]:
        Y, Z = np.meshgrid(axes[1], axes[2], indexing="ij")
        Q = np.column_stack([np.full(Y.size, x), Y.ravel(), Z.ravel()])
        inside = np.zeros(len(Q), dtype=bool)
        for a, b, r in caps:
            inside |= _seg_dist(Q, a, b) <= r
        n += int(inside.sum())
    return n * step ** 3


def _canonical_text(d: dict[str, Any]) -> str:
    return json.dumps(d, indent=1, sort_keys=True) + "\n"


def _close(a: Any, b: Any, tol: float = 1e-9) -> bool:
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_close(a[k], b[k], tol) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_close(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, (int, float)):
        return abs(a - b) <= tol * max(1.0, abs(a))
    return bool(a == b)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--robot", choices=sorted(SPECS))
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--check", action="store_true", help="regenerate and compare (1e-9)")
    args = ap.parse_args(argv)
    robots = sorted(SPECS) if args.all else [args.robot] if args.robot else []
    if not robots:
        ap.error("--robot or --all")
    bad = 0
    for robot in robots:
        data = export(robot)
        out = OUT_DIR / f"{robot}.json"
        if args.check:
            ok = out.exists() and _close(json.loads(out.read_text(encoding="utf-8")), data)
            print(f"{robot}: {'OK' if ok else 'DIFFERS'} ({out.relative_to(ROOT).as_posix()})")
            bad += not ok
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(_canonical_text(data), encoding="utf-8", newline="\n")
        print(f"wrote {out.relative_to(ROOT).as_posix()}: {len(data['bodies'])} bodies, "
              f"{len(data['capsules'])} capsules")
        for lab, items in data["fit"].items():
            print(f"  {lab:10s}", "; ".join(f"{it['body']}: {it['source']}, {it['capsules']} cap"
                                           + (f", coverage {it['coverage']:.4f}, union "
                                              f"{it['capsule_union_volume_l']} l" if "coverage" in it else "")
                                           for it in items))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
