"""WP3-M probe: MuJoCo mesh distance (mj_geomDistance) vs the capsule model.

Measurement only (docs/EXTENSION_SPEC.md WP3 section 2): nothing here is used by core/.
For one robot it measures

  timing   per-query cost of mj_geomDistance (distmax 0.1 m) and the cost of one sweep
           over the whole query set (= the pairs the capsule model checks, at geom level),
           plain Python loop and with a numpy bounding-sphere prefilter;
  agree    per configuration, minimum capsule clearance (core/self_collision.py) vs
           minimum mesh distance over the same body pairs (robots with a capsule model);
  grad     first-order distance gradient n^T (J_to - J_from) built from the fromto
           points (mj_jac) vs central finite differences, per arm, closest pair;
  hull     how far each torso / hand mesh's convex hull (what MuJoCo collides) sticks
           out of the mesh (offline, upper bound);
  ccdcheck native CCD vs libccd against a certified lower bound (support gap);
  verify   capsule-vs-hull disagreements checked against the original mesh vertices.

Geom selection: the geoms tools/models/export_collision_model.py fits the capsules to
(same label rule), so mesh and capsule describe the same parts. Mesh geoms that are
visual-only in the MJCF (contype = conaffinity = 0) get no convex hull from the
compiler; the probe sets contype / conaffinity = 1 on the selected geoms of an
in-memory MjSpec copy so MuJoCo builds the hull graph (files are not touched).
TALOS has no capsule model: its MJCF collision geoms (group 3) are used.

Usage:
  python tools/collision/probe_mesh_distance.py --robot g1 --n 1000 --seed 0 \
      --parts timing,ccdcheck,agree,verify,grad,hull --out <dir> [--eval-frames a.jsonl ...]

Robots: g1, booster_t1, apollo, talos (ubp / upperbody_sim are refused: frozen,
placeholder geometry). Run with OPENBLAS_NUM_THREADS=1.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DISTMAX_TIMING_M = 0.1  # spec WP3-M: distmax = 0.1 m
DISTMAX_EXACT_M = 10.0  # agreement / gradient: no cap (1.0 capped far wrist pairs, Apollo)
MARGIN_M = 0.015  # config/self_collision.yaml avoidance.margin_m
GATE_TOL_M = 0.005  # config/self_collision.yaml gate.tolerance_m
BODY_LABELS = ("torso", "pelvis", "head")

ROBOTS: dict[str, dict[str, Any]] = {
    "g1": {"mjcf": "models/g1/g1_upperbody.xml", "capsule": "g1_upperbody", "config": "config/g1.yaml"},
    "booster_t1": {"mjcf": "models/booster_t1/booster_t1_upperbody.xml", "capsule": "booster_t1_upperbody",
                   "config": "config/booster_t1.yaml"},
    "apollo": {"mjcf": "models/apollo/apollo_upperbody.xml", "capsule": "apollo_upperbody",
               "config": "config/apollo.yaml"},
    # No capsule model: MJCF collision geoms (group 3). Shoulder link arm_*_1 sits on the
    # torso (MJCF exclude torso_2-arm_1) and is left out like the other robots' shoulder links.
    "talos": {"mjcf": "models/talos/talos_upperbody.xml", "capsule": None, "config": "config/talos.yaml",
              "labels": {"base_link": "pelvis", "torso_1_link": "torso", "torso_2_link": "torso",
                         "head_1_link": "head", "head_2_link": "head",
                         **{f"arm_{s}_{k}_link": f"{p}_arm" for s, p in (("right", "r"), ("left", "l"))
                            for k in range(2, 8)},
                         **{f"gripper_{s}_{g}_link": f"{p}_arm" for s, p in (("right", "r"), ("left", "l"))
                            for g in ("motor_double", "inner_double", "fingertip_1", "fingertip_2",
                                      "motor_single", "inner_single", "fingertip_3")}}},
}
FROZEN = {"ubp", "upperbody_sim"}


# ----------------------------------------------------------------------------- pure functions
def sample_configs(lo: np.ndarray, hi: np.ndarray, n: int, seed: int) -> np.ndarray:
    """n x len(lo) joint vectors, uniform inside [lo, hi] (numpy default_rng(seed))."""
    rng = np.random.default_rng(seed)
    return lo + (hi - lo) * rng.random((n, len(lo)))


def distance_gradient(d: float, p_from: np.ndarray, p_to: np.ndarray,
                      J_from: np.ndarray, J_to: np.ndarray, eps: float = 1e-9) -> np.ndarray | None:
    """d(dist)/dq of a pair from its witness points. MuJoCo's fromto satisfies
    to - from = d * n with n the geom1 -> geom2 normal, for separated (d > 0) and
    penetrating (d < 0) pairs alike, so n = (to - from) / d and
    d(dist)/dq = n^T (J_to - J_from). None when |d| or the segment is ~0 (no normal)."""
    v = np.asarray(p_to, dtype=float) - np.asarray(p_from, dtype=float)
    if abs(d) < eps or float(np.linalg.norm(v)) < eps:
        return None
    n = v / d
    return n @ (np.asarray(J_to) - np.asarray(J_from))


def central_diff(f: Callable[[np.ndarray], float], q: np.ndarray, h: float,
                 cols: Sequence[int] | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(central, forward, backward) difference gradients of f at q over ``cols``."""
    cols = range(len(q)) if cols is None else cols
    f0 = f(q)
    c, fw, bw = [], [], []
    for k in cols:
        qp, qm = q.copy(), q.copy()
        qp[k] += h
        qm[k] -= h
        fp, fm = f(qp), f(qm)
        c.append((fp - fm) / (2 * h))
        fw.append((fp - f0) / h)
        bw.append((f0 - fm) / h)
    return np.array(c), np.array(fw), np.array(bw)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return math.nan
    return float(a @ b / (na * nb))


def pct(x: Iterable[float], qs: Sequence[float] = (50, 95, 99)) -> dict[str, float]:
    a = np.asarray([v for v in x if math.isfinite(v)], dtype=float)
    if a.size == 0:
        return {**{f"p{q:g}": math.nan for q in qs}, "max": math.nan, "min": math.nan, "n": 0}
    return {**{f"p{q:g}": float(np.percentile(a, q)) for q in qs}, "max": float(a.max()),
            "min": float(a.min()), "n": int(a.size)}


def classify_agreement(cap: np.ndarray, mesh: np.ndarray, tol: float = GATE_TOL_M,
                       margin: float = MARGIN_M, slack: float = 0.001) -> dict[str, Any]:
    """Counts of the disagreement cases between capsule clearance and mesh distance (m)."""
    cap, mesh = np.asarray(cap, float), np.asarray(mesh, float)
    n = len(cap)
    err = mesh - cap
    out = {
        "n": n,
        # G3-4: capsule clearance <= mesh distance + 1 mm
        "g34_ok": int(np.sum(cap <= mesh + slack)),
        "g34_ok_rate": float(np.mean(cap <= mesh + slack)) if n else math.nan,
        # dangerous: capsule backstop passes (>= -tol) while meshes penetrate deeper than tol
        "cap_pass_mesh_pen_tol": int(np.sum((cap >= -tol) & (mesh < -tol))),
        # dangerous: capsule says margin met while meshes touch / penetrate
        "cap_margin_mesh_pen": int(np.sum((cap >= margin) & (mesh < 0.0))),
        # capsule says clear (>= 0) while meshes penetrate
        "cap_clear_mesh_pen": int(np.sum((cap >= 0.0) & (mesh < 0.0))),
        # reverse (conservative): capsule backstop would hold (< -tol) while meshes are apart
        "cap_hold_mesh_clear": int(np.sum((cap < -tol) & (mesh >= 0.0))),
        "cap_hold_mesh_margin": int(np.sum((cap < -tol) & (mesh >= margin))),
        "cap_below_margin_mesh_margin": int(np.sum((cap < margin) & (mesh >= margin))),
        "err_mesh_minus_cap_m": pct(err, (1, 5, 50, 95, 99)),
    }
    return out


def hull_faces_from_graph(graph: np.ndarray, adr: int) -> np.ndarray:
    """Convex hull triangles (mesh-local vertex indices) from MuJoCo's mesh_graph at adr.
    Layout: numvert, numface, vert_edgeadr[numvert], vert_globalid[numvert],
    edge_localid[numvert + 3*numface], face_globalid[3*numface]."""
    nv, nf = int(graph[adr]), int(graph[adr + 1])
    start = adr + 2 + nv + nv + nv + 3 * nf
    return np.asarray(graph[start:start + 3 * nf], dtype=int).reshape(nf, 3)


def nearest_distance(query: np.ndarray, ref: np.ndarray, cell: float = 0.01) -> np.ndarray:
    """Distance from every query point to its nearest ref point (exact). Grid buckets of
    size ``cell``: a query whose 27-cell neighbourhood holds a point closer than the cell
    size is resolved (no closer point can lie outside it); the rest are retried with the
    cell doubled until the grid spans everything."""
    query, ref = np.asarray(query, float), np.asarray(ref, float)
    out = np.full(len(query), np.inf)
    todo = np.arange(len(query))
    span = float(np.max(np.maximum(query.max(0), ref.max(0)) - np.minimum(query.min(0), ref.min(0))))
    offs = np.array([(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)])
    while len(todo):
        last = cell >= span
        qs = query[todo]
        lo = np.minimum(qs.min(0), ref.min(0)) - cell
        rk = np.floor((ref - lo) / cell).astype(np.int64)
        qk = np.floor((qs - lo) / cell).astype(np.int64)
        dims = np.maximum(rk.max(0), qk.max(0)) + 3
        key = lambda k: (k[..., 0] * dims[1] + k[..., 1]) * dims[2] + k[..., 2]  # noqa: E731
        rkey = key(rk)
        order = np.argsort(rkey, kind="stable")
        rkey_s, ref_s = rkey[order], ref[order]
        qkey = key(qk)
        best = np.full(len(todo), np.inf)
        uq, inv = np.unique(qkey, return_inverse=True)
        groups = np.split(np.argsort(inv, kind="stable"), np.cumsum(np.bincount(inv))[:-1])
        for gi, qi in enumerate(groups):
            nk = key(qk[qi[0]] + offs)
            lo_i = np.searchsorted(rkey_s, nk, "left")
            hi_i = np.searchsorted(rkey_s, nk, "right")
            if not np.any(hi_i > lo_i):
                continue
            idx = np.concatenate([np.arange(a, b) for a, b in zip(lo_i, hi_i)])
            step = max(1, 4_000_000 // len(idx))
            for s in range(0, len(qi), step):
                q = qi[s:s + step]
                best[q] = np.sqrt(((qs[q, None, :] - ref_s[None, idx, :]) ** 2).sum(2).min(1))
        done = best < cell if not last else np.ones(len(todo), bool)
        out[todo[done]] = best[done]
        todo = todo[~done]
        cell *= 2.0
    return out


def min_point_distance(A: np.ndarray, B: np.ndarray, chunk: int = 2048, cutoff: float = math.inf) -> float:
    """Minimum distance between two point sets; exact when below ``cutoff`` (points farther
    than ``cutoff`` from the other set's bounding box are dropped first), else >= cutoff."""
    if math.isfinite(cutoff):
        A0 = A
        A = A[np.all((A >= B.min(0) - cutoff) & (A <= B.max(0) + cutoff), axis=1)]
        B = B[np.all((B >= A0.min(0) - cutoff) & (B <= A0.max(0) + cutoff), axis=1)]
        if len(A) == 0 or len(B) == 0:
            return cutoff
        if len(A) > len(B):
            A, B = B, A
    best = math.inf
    for k in range(0, len(A), chunk):
        best = min(best, float(nearest_distance(A[k:k + chunk], B, cell=0.02).min()))
    return best


# ----------------------------------------------------------------------------- MuJoCo side
@dataclass
class GeomPair:
    g1: int
    g2: int
    body1: str
    body2: str
    label: str  # "<label1>-<label2>"
    sides: frozenset[str]  # arm sides moved ("r", "l")
    kind: str  # "arm-body" | "arm-arm" | "self"


@dataclass
class MeshProbe:
    robot: str
    m: Any
    d: Any
    pairs: list[GeomPair]
    jnames: list[str]  # canonical joint names, model joint order
    qadr: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    geom_label: dict[int, str]
    hull_forced: list[str] = field(default_factory=list)
    geom_desc: dict[int, str] = field(default_factory=dict)
    fix_zero: bool = True
    zero_events: int = 0
    n_queries: int = 0
    zero_libccd: list[float] = field(default_factory=list)

    # -- configuration
    def set_q(self, q: np.ndarray) -> None:
        import mujoco
        self.d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.d)

    def q_of(self, pose: Mapping[str, float]) -> np.ndarray:
        return np.array([float(pose.get(j, self.m.qpos0[a])) for j, a in zip(self.jnames, self.qadr)])

    def pose_of(self, q: np.ndarray) -> dict[str, float]:
        return {j: float(v) for j, v in zip(self.jnames, q)}

    # -- queries (after set_q)
    def pair_distance(self, p: GeomPair, distmax: float, fromto: np.ndarray | None = None) -> float:
        """mj_geomDistance (native CCD, MuJoCo 3.9.0 default). The native solver returns an
        exact 0.0 for some separated mesh-mesh pairs (measured: certified lower bound from
        its own fromto direction > 0, libccd and vertex distances tens of mm). Such a result
        is counted in ``zero_events`` and replaced by the libccd value (mjDSBL_NATIVECCD),
        which is conservative (it underestimates hull distance by up to ~10 mm)."""
        import mujoco
        self.n_queries += 1
        v = float(mujoco.mj_geomDistance(self.m, self.d, p.g1, p.g2, distmax, fromto))
        if v == 0.0 and self.fix_zero:
            self.zero_events += 1
            flags = self.m.opt.disableflags
            self.m.opt.disableflags = flags | int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
            try:
                v = float(mujoco.mj_geomDistance(self.m, self.d, p.g1, p.g2, distmax, fromto))
            finally:
                self.m.opt.disableflags = flags
            self.zero_libccd.append(v)
        return v

    def distances(self, distmax: float) -> np.ndarray:
        return np.array([self.pair_distance(p, distmax) for p in self.pairs])

    def body_pair_min(self, dist: np.ndarray) -> dict[tuple[str, str], float]:
        out: dict[tuple[str, str], float] = {}
        for p, v in zip(self.pairs, dist):
            k = tuple(sorted((p.body1, p.body2)))
            out[k] = min(out.get(k, math.inf), float(v))
        return out

    def pair_gradient(self, p: GeomPair, distmax: float = DISTMAX_EXACT_M) -> tuple[float, np.ndarray | None,
                                                                                     np.ndarray]:
        """(distance, analytic gradient over self.jnames or None, fromto). Needs set_q."""
        import mujoco
        ft = np.zeros(6)
        dist = self.pair_distance(p, distmax, ft)
        mujoco.mj_comPos(self.m, self.d)
        J = []
        for g, pt in ((p.g1, ft[:3]), (p.g2, ft[3:])):
            jac = np.zeros((3, self.m.nv))
            mujoco.mj_jac(self.m, self.d, jac, None, pt, int(self.m.geom_bodyid[g]))
            J.append(jac[:, self._dof])
        return dist, distance_gradient(dist, ft[:3], ft[3:], J[0], J[1]), ft

    @property
    def _dof(self) -> np.ndarray:
        return np.array([int(self.m.jnt_dofadr[self.m.jnt_qposadr.tolist().index(a)]) for a in self.qadr])


def _exporter_labels(robot_key: str) -> tuple[dict[str, str], tuple[str, ...], list[tuple[str, str]]]:
    from tools.models import export_collision_model as ex
    spec = ex.SPECS[robot_key]
    self_pairs = [(ex._expand(a, s), ex._expand(b, s)) for s in ex.SIDES for a, b in spec.self_pairs]
    return ex._label_map(spec), tuple(spec.extra_meshes), self_pairs


def build_probe(robot: str, force_hulls: bool = True, exclude_bodies: Sequence[str] = ()) -> MeshProbe:
    """Load the robot's MJCF (in-memory copy), select geoms, build the geom pair list."""
    import mujoco
    if robot in FROZEN or robot not in ROBOTS:
        raise SystemExit(f"robot {robot!r} not probed (allowed: {sorted(ROBOTS)})")
    info = ROBOTS[robot]
    cache = mujoco.mj_getCache()
    cap = mujoco.mj_getCacheCapacity(cache)
    mujoco.mj_setCacheCapacity(cache, 0)  # decoded-mesh cache costs ~0.4 GB on Apollo
    try:
        spec = mujoco.MjSpec.from_file(str(ROOT / info["mjcf"]))
        m0 = spec.compile()
        B, G, M = mujoco.mjtObj.mjOBJ_BODY, mujoco.mjtObj.mjOBJ_GEOM, mujoco.mjtObj.mjOBJ_MESH
        name = lambda t, i: mujoco.mj_id2name(m0, t, i)  # noqa: E731
        if info["capsule"]:
            labels, extra, self_pairs = _exporter_labels(info["capsule"])
        else:
            labels, extra, self_pairs = info["labels"], (), []

        def label_of(g: int) -> str | None:  # export_collision_model.export.label_of, same rule
            body, geom = name(B, int(m0.geom_bodyid[g])), name(G, g)
            mesh = name(M, int(m0.geom_dataid[g])) if m0.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH else None
            if info["capsule"] is None:
                if int(m0.geom_group[g]) != 3:
                    return None
            elif mesh is not None and int(m0.geom_group[g]) != 3 and mesh not in extra:
                return None
            if m0.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE:
                return None
            for k in (f"{body}/{geom}", f"{body}/{mesh}", body):
                if k in labels:
                    return labels[k]
            return None

        sel = {g: lab for g in range(m0.ngeom) if (lab := label_of(g)) is not None
               and name(B, int(m0.geom_bodyid[g])) not in exclude_bodies}
        forced = []
        if force_hulls:
            for g, sg in enumerate(spec.geoms):
                if g in sel and sg.type == mujoco.mjtGeom.mjGEOM_MESH and sg.contype == 0 and sg.conaffinity == 0:
                    sg.contype, sg.conaffinity = 1, 1
                    forced.append(name(M, int(m0.geom_dataid[g])))
        m = spec.compile() if forced else m0
    finally:
        mujoco.mj_setCacheCapacity(cache, cap)
    # the recompiled model must keep geom ids (selection was made on m0)
    if m.ngeom != m0.ngeom or not (np.array_equal(m.geom_bodyid, m0.geom_bodyid)
                                   and np.array_equal(m.geom_dataid, m0.geom_dataid)):
        raise RuntimeError("recompiled model changed geom order")
    if any(m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and m.mesh_graphadr[m.geom_dataid[g]] < 0 for g in sel):
        raise RuntimeError("a selected mesh geom has no convex hull graph")
    d = mujoco.MjData(m)
    bname = lambda g: mujoco.mj_id2name(m, B, int(m.geom_bodyid[g]))  # noqa: E731

    def side(lab: str) -> str | None:
        return lab[0] if lab[:2] in ("r_", "l_") else None

    pairs: list[GeomPair] = []
    gs = sorted(sel)
    sp = {tuple(x) for x in self_pairs}
    for i, a in enumerate(gs):
        for b in gs[i + 1:]:
            la, lb = sel[a], sel[b]
            sa, sb = side(la), side(lb)
            ba, bb = bname(a), bname(b)
            if (sa is None) == (sb is None):
                if sa is None or sa == sb:
                    if sa is not None and ((ba, bb) in sp or (bb, ba) in sp):
                        kind = "self"
                    else:
                        continue
                else:
                    kind = "arm-arm"
            else:
                kind = "arm-body"
            pairs.append(GeomPair(a, b, ba, bb, f"{la}-{lb}", frozenset(x for x in (sa, sb) if x), kind))
    jn, qa, lo, hi = [], [], [], []
    for j in range(m.njnt):
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        jn.append(nm[:-6] if nm.endswith("_joint") else nm)
        qa.append(int(m.jnt_qposadr[j]))
        lo.append(float(m.jnt_range[j, 0]))
        hi.append(float(m.jnt_range[j, 1]))
    desc = {}
    for g in sel:
        t = mujoco.mjtGeom(int(m.geom_type[g])).name.replace("mjGEOM_", "").lower()
        if t == "mesh":
            mi = int(m.geom_dataid[g])
            t = f"mesh:{mujoco.mj_id2name(m, M, mi)}({int(m.mesh_vertnum[mi])}v,hull={'y' if m.mesh_graphadr[mi] >= 0 else 'n'})"
        desc[g] = f"{bname(g)}/{t}"
    return MeshProbe(robot, m, d, pairs, jn, np.array(qa), np.array(lo), np.array(hi), sel, forced, desc)


# ----------------------------------------------------------------------------- capsule side
def load_capsules(robot: str) -> Any:
    from core.self_collision import CollisionModel
    key = ROBOTS[robot]["capsule"]
    return None if key is None else CollisionModel.load(ROOT / "models" / "collision" / f"{key}.json")


def capsule_body_pair_min(cm: Any, pose: Mapping[str, float]) -> dict[tuple[str, str], float]:
    """Exact (no broad phase) min capsule clearance per body pair."""
    c, _, _ = cm.pair_clearance(cm.fk(pose), near_m=1e9)
    if not hasattr(cm, "_probe_bp"):  # per capsule pair, index of its (sorted) body pair
        keys = [tuple(sorted((cm.body_names[int(cm.cap_body[a])], cm.body_names[int(cm.cap_body[b])])))
                for a, b in zip(cm.pair_i, cm.pair_j)]
        uniq = sorted(set(keys))
        pos = {k: i for i, k in enumerate(uniq)}
        cm._probe_bp = (uniq, np.array([pos[k] for k in keys]))
    uniq, idx = cm._probe_bp
    best = np.full(len(uniq), np.inf)
    np.minimum.at(best, idx, c)
    return {k: float(v) for k, v in zip(uniq, best)}


# ----------------------------------------------------------------------------- configs
def safe_pose(robot: str) -> dict[str, float]:
    import yaml
    with (ROOT / ROBOTS[robot]["config"]).open(encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    return {k: float(v) for k, v in ((cfg.get("safety") or {}).get("safe_pose") or {}).items()}


def eval_configs(paths: Sequence[str], max_n: int) -> list[tuple[str, dict[str, float]]]:
    """numik.filtered poses of cmd frames of eval runs (frames.jsonl), evenly subsampled."""
    out: list[tuple[str, dict[str, float]]] = []
    for p in paths:
        rows = []
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                nk = r.get("numik") or {}
                if nk.get("stage") == "cmd" and nk.get("filtered"):
                    rows.append((f"{Path(p).parent.name}#{r['k']}", {k: float(v) for k, v in nk["filtered"].items()}))
        out += rows
    if len(out) > max_n:
        idx = np.linspace(0, len(out) - 1, max_n).round().astype(int)
        out = [out[i] for i in idx]
    return out


# ----------------------------------------------------------------------------- parts
def part_timing(pr: MeshProbe, Q: np.ndarray, repeats: int) -> dict[str, Any]:
    import mujoco
    m, d = pr.m, pr.d
    g1 = np.array([p.g1 for p in pr.pairs])
    g2 = np.array([p.g2 for p in pr.pairs])
    rb = m.geom_rbound
    tn = time.perf_counter_ns
    gd = mujoco.mj_geomDistance
    res: dict[str, Any] = {"n_pairs": len(pr.pairs), "n_configs": int(len(Q)), "repeats": []}
    # timer overhead
    o = [(lambda a: tn() - a)(tn()) for _ in range(10000)]
    res["timer_overhead_ns_p50"] = float(np.median(o))
    for rep in range(repeats):
        per_q, frame, frame_pf, kin, n_near = [], [], [], [], []
        n_zero = 0
        ft = np.zeros(6)
        for q in Q:
            t0 = tn()
            pr.set_q(q)
            kin.append(tn() - t0)
            for a, b in zip(g1.tolist(), g2.tolist()):
                t = tn()
                v = gd(m, d, a, b, DISTMAX_TIMING_M, ft)
                per_q.append(tn() - t)
                n_zero += v == 0.0
            # one sweep (avoidance evaluation): kinematics + every pair, fromto kept
            t = tn()
            mujoco.mj_kinematics(m, d)
            for a, b in zip(g1.tolist(), g2.tolist()):
                gd(m, d, a, b, DISTMAX_TIMING_M, ft)
            frame.append(tn() - t)
            # with a numpy bounding-sphere prefilter (same results below distmax)
            t = tn()
            mujoco.mj_kinematics(m, d)
            xp = d.geom_xpos
            near = np.flatnonzero(np.linalg.norm(xp[g1] - xp[g2], axis=1) - rb[g1] - rb[g2] < DISTMAX_TIMING_M)
            for k in near.tolist():
                gd(m, d, int(g1[k]), int(g2[k]), DISTMAX_TIMING_M, ft)
            frame_pf.append(tn() - t)
            n_near.append(len(near))
        res["repeats"].append({
            "query_us": pct(np.array(per_q) / 1e3, (50, 95, 99)),
            "frame_ms": pct(np.array(frame) / 1e6, (50, 95, 99)),
            "frame_prefilter_ms": pct(np.array(frame_pf) / 1e6, (50, 95, 99)),
            "kinematics_us": pct(np.array(kin) / 1e3, (50, 95)),
            "prefilter_pairs_kept": pct(n_near, (50, 95)),
            "raw_exact_zero_returns": int(n_zero),
        })
    # per query, split by pair kind / geom types (last repeat not kept separately: one extra pass)
    by_kind: dict[str, list[float]] = {}
    for q in Q[: min(len(Q), 200)]:
        pr.set_q(q)
        for p in pr.pairs:
            t = tn()
            gd(m, d, p.g1, p.g2, DISTMAX_TIMING_M, ft)
            dt = (tn() - t) / 1e3
            tk = "-".join(sorted("mesh" if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH else "prim"
                                 for g in (p.g1, p.g2)))
            by_kind.setdefault(tk, []).append(dt)
    res["query_us_by_geomtype_first200"] = {k: pct(v, (50, 99)) for k, v in by_kind.items()}
    return res


def part_agree(pr: MeshProbe, cm: Any, configs: list[tuple[str, dict[str, float]]], rows_out: list[dict]) -> dict:
    cap_min, mesh_min = [], []
    bp_cap, bp_mesh, bp_keys = [], [], []
    for src, pose in configs:
        q = pr.q_of(pose)
        pr.set_q(q)
        dist = pr.distances(DISTMAX_EXACT_M)
        mb = pr.body_pair_min(dist)
        cb = capsule_body_pair_min(cm, pr.pose_of(q)) if cm is not None else {}
        row = {"src": src, "mesh_min_m": min(mb.values())}
        if cm is not None:
            common = sorted(set(mb) & set(cb))
            row["cap_min_m"] = min(cb[k] for k in common)
            row["mesh_min_common_m"] = min(mb[k] for k in common)
            kc = min(common, key=lambda k: cb[k])
            km = min(common, key=lambda k: mb[k])
            row["cap_argmin"], row["mesh_argmin"] = "|".join(kc), "|".join(km)
            cap_min.append(row["cap_min_m"])
            mesh_min.append(row["mesh_min_common_m"])
            for k in common:
                bp_cap.append(cb[k])
                bp_mesh.append(mb[k])
                bp_keys.append(k)
        mk = min(mb, key=lambda k: mb[k])
        row["mesh_argmin_all"] = "|".join(mk)
        rows_out.append(row)
    out: dict[str, Any] = {"n": len(configs), "mesh_min_m": pct([r["mesh_min_m"] for r in rows_out], (1, 5, 50, 95))}
    if cm is not None:
        out["per_config_min"] = classify_agreement(np.array(cap_min), np.array(mesh_min))
        out["per_body_pair"] = classify_agreement(np.array(bp_cap), np.array(bp_mesh))
        # which body pairs carry the G3-4 violations
        viol: dict[str, int] = {}
        worst: dict[str, float] = {}
        for k, c, mm in zip(bp_keys, bp_cap, bp_mesh):
            if c > mm + 0.001:
                key = "|".join(k)
                viol[key] = viol.get(key, 0) + 1
                worst[key] = max(worst.get(key, 0.0), c - mm)
        out["g34_violations_by_body_pair"] = {k: {"count": v, "worst_cap_minus_mesh_mm": round(worst[k] * 1e3, 2)}
                                              for k, v in sorted(viol.items(), key=lambda x: -x[1])}
        missing_c = sorted({"|".join(k) for k in set(capsule_body_pair_min(cm, {})) - set(pr.body_pair_min(
            pr.distances(DISTMAX_EXACT_M)))})
        out["capsule_body_pairs_without_mesh_pair"] = missing_c
    return out


def verify_violations(pr: MeshProbe, cm: Any, configs: list[tuple[str, dict[str, float]]],
                      max_n: int) -> dict[str, Any]:
    """For configs where capsule clearance > hull distance + 1 mm on some body pair, compare with
    the vertex-to-vertex distance of the ORIGINAL meshes (an upper bound on the true surface
    distance): tells hull artefact (vertex distance >= capsule) from a capsule miss."""
    import mujoco
    m, d = pr.m, pr.d
    # pass 1: every violation, category 0 = capsule gate passes (>= -tol) while the hull
    # penetrates deeper than tol, 1 = capsule clear (>= 0) while the hull penetrates, 2 = rest
    cand = []
    for src, pose in configs:
        q = pr.q_of(pose)
        pr.set_q(q)
        mb = pr.body_pair_min(pr.distances(DISTMAX_EXACT_M))
        cb = capsule_body_pair_min(cm, pr.pose_of(q))
        for k in sorted(set(mb) & set(cb)):
            if cb[k] <= mb[k] + 0.001 or cb[k] > 0.1:
                continue
            cat = 0 if (cb[k] >= -GATE_TOL_M and mb[k] < -GATE_TOL_M) else 1 if (cb[k] >= 0 and mb[k] < 0) else 2
            cand.append((cat, -(cb[k] - mb[k]), src, q, k, cb[k], mb[k]))
    cand.sort(key=lambda c: (c[0], c[1]))
    n_cat = {c: sum(1 for x in cand if x[0] == c) for c in (0, 1, 2)}
    checked, real, hull_art, cat_rows = 0, [], 0, []
    for cat, _, src, q, k, cbk, mbk in cand[:max_n]:
        pr.set_q(q)
        pts = []
        for body in k:
            P = []
            for g in pr.geom_label:
                if mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])) != body:
                    continue
                if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
                    continue
                mi = int(m.geom_dataid[g])
                v = m.mesh_vert[m.mesh_vertadr[mi]:m.mesh_vertadr[mi] + m.mesh_vertnum[mi]]
                P.append(v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
            pts.append(np.vstack(P) if P else None)
        if pts[0] is None or pts[1] is None:
            continue
        checked += 1
        vd = min_point_distance(pts[0], pts[1], cutoff=0.11)  # only cb <= 0.1 is checked
        row = {"cat": cat, "src": src, "pair": "|".join(k), "cap_mm": round(cbk * 1e3, 2),
               "hull_mm": round(mbk * 1e3, 2), "vertex_mm": round(vd * 1e3, 2)}
        if cat < 2:
            cat_rows.append(row)
        if vd + 0.001 < cbk:
            real.append(row)
        else:
            hull_art += 1
    return {"candidates_by_cat": n_cat, "checked": checked,
            "hull_artefact(vertex_dist >= capsule - 1mm)": hull_art,
            "capsule_exceeds_vertex_distance(certain capsule miss)": len(real),
            "examples_capsule_miss": real[:20], "dangerous_cat0_cat1_rows": cat_rows[:40]}


def part_grad(pr: MeshProbe, configs: list[tuple[str, dict[str, float]]], max_n: int, h: float,
              rows_out: list[dict], mode: str = "argmin") -> dict[str, Any]:
    """Per arm, the closest pair (mode "argmin") or the closest pair at distance >= 0
    (mode "separated": skips pairs that penetrate in every pose, e.g. Apollo's shoulder hull)."""
    import mujoco
    pr.m.opt.ccd_tolerance = 1e-10
    pr.m.opt.ccd_iterations = 500
    groups = {s: [i for i, p in enumerate(pr.pairs) if s in p.sides] for s in ("r", "l")}
    done = 0
    for src, pose in configs:
        if done >= max_n:
            break
        q0 = pr.q_of(pose)
        pr.set_q(q0)
        dist = pr.distances(DISTMAX_EXACT_M)
        for s, idx in groups.items():
            if mode == "separated":
                idx = [i for i in idx if dist[i] >= 0.0]
                if not idx:
                    continue
            k = idx[int(np.argmin(dist[idx]))]
            dmin = float(dist[k])
            if not (-0.02 <= dmin <= 0.05):
                continue
            p = pr.pairs[k]
            pr.set_q(q0)
            zb = pr.zero_events
            d0, g, ft = pr.pair_gradient(p)
            d0_zero = pr.zero_events > zb

            def f_pair(q: np.ndarray, p: GeomPair = p) -> float:
                pr.set_q(q)
                return pr.pair_distance(p, DISTMAX_EXACT_M)

            def f_min(q: np.ndarray, idx: list[int] = idx) -> float:
                pr.set_q(q)
                return min(pr.pair_distance(pr.pairs[i], DISTMAX_EXACT_M) for i in idx)

            z0 = pr.zero_events
            fc, ff, fb = central_diff(f_pair, q0, h)
            hit_zero = pr.zero_events > z0  # an FD probe hit a native 0.0 (libccd fallback)
            mc, _, _ = central_diff(f_min, q0, h)
            pr.set_q(q0)
            asym = float(np.linalg.norm(ff - fb) / max(np.linalg.norm(fc), 1e-12))
            cos = cosine(g, fc) if g is not None else math.nan
            types = "-".join(sorted("mesh" if pr.m.geom_type[x] == mujoco.mjtGeom.mjGEOM_MESH else "prim"
                                    for x in (p.g1, p.g2)))
            rows_out.append({"src": src, "side": s, "pair": f"{pr.geom_desc[p.g1]}|{pr.geom_desc[p.g2]}",
                             "kind": p.kind, "types": types, "d_m": d0, "cos_pair": cos,
                             "cos_min": cosine(g, mc) if g is not None else math.nan,
                             "rel_err": (float(np.linalg.norm(g - fc) / max(np.linalg.norm(fc), 1e-12))
                                         if g is not None else math.nan),
                             "fd_asym": asym, "grad_norm": float(np.linalg.norm(fc)),
                             "fd_hit_native_zero": hit_zero, "base_native_zero": d0_zero})
            done += 1
    pr.m.opt.ccd_tolerance = 1e-6
    pr.m.opt.ccd_iterations = 35
    sep = [r for r in rows_out if 0.0 <= r["d_m"] <= 0.05]
    pen = [r for r in rows_out if r["d_m"] < 0.0]

    def summ(rs: list[dict]) -> dict[str, Any]:
        c = np.array([r["cos_pair"] for r in rs], float)
        cm_ = np.array([r["cos_min"] for r in rs], float)
        bad = [r for r in rs if not (r["cos_pair"] >= 0.95)]
        return {"n": len(rs), "cos_ge_095_rate": float(np.mean(c >= 0.95)) if len(rs) else math.nan,
                "cos_min_fd_ge_095_rate": float(np.mean(cm_ >= 0.95)) if len(rs) else math.nan,
                "cos": pct(c, (1, 5, 50)), "rel_err": pct([r["rel_err"] for r in rs], (50, 95, 99)),
                "bad_n": len(bad),
                "bad_nonsmooth(fd_asym>0.1)": sum(1 for r in bad if r["fd_asym"] > 0.1),
                "bad_by_types": {t: sum(1 for r in bad if r["types"] == t) for t in {r["types"] for r in bad}},
                "bad_no_normal": sum(1 for r in bad if math.isnan(r["cos_pair"])),
                "bad_fd_hit_native_zero": sum(1 for r in bad if r["fd_hit_native_zero"]),
                "bad_base_native_zero": sum(1 for r in bad if r["base_native_zero"]),
                "cos_ge_095_rate_excl_native_zero": (
                    float(np.mean([r["cos_pair"] >= 0.95 for r in rs
                                   if not (r["fd_hit_native_zero"] or r["base_native_zero"])]))
                    if any(not (r["fd_hit_native_zero"] or r["base_native_zero"]) for r in rs) else math.nan)}
    return {"h_rad": h, "ccd_tolerance": 1e-10, "ccd_iterations": 500, "separated_0_50mm": summ(sep),
            "penetrating_0_to_-20mm": summ(pen)}


def part_hull(pr: MeshProbe, labels: Sequence[str], spacing_hull: float = 0.005,
              spacing_ref: float = 0.003) -> dict[str, Any]:
    """Max distance from the convex hull surface to the original mesh surface (upper bound:
    hull samples every ``spacing_hull``, mesh samples every ``spacing_ref`` -> the true value
    is at most ~spacing_ref lower)."""
    from tools.models.export_collision_model import surface_points
    import mujoco
    m = pr.m
    out = {}
    done = set()
    for g, lab in sorted(pr.geom_label.items()):
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or not any(lab.endswith(x) for x in labels):
            continue
        mi = int(m.geom_dataid[g])
        if mi in done:
            continue
        done.add(mi)
        if m.mesh_graphadr[mi] < 0:
            out[pr.geom_desc[g]] = {"error": "no hull graph"}
            continue
        v = np.array(m.mesh_vert[m.mesh_vertadr[mi]:m.mesh_vertadr[mi] + m.mesh_vertnum[mi]], float)
        f = np.array(m.mesh_face[m.mesh_faceadr[mi]:m.mesh_faceadr[mi] + m.mesh_facenum[mi]], int)
        hf = hull_faces_from_graph(m.mesh_graph, int(m.mesh_graphadr[mi]))
        H = surface_points(v, hf, spacing_hull)
        R = surface_points(v, f, spacing_ref)
        dist = nearest_distance(H, R)
        out[pr.geom_desc[g]] = {"label": lab, "hull_faces": int(len(hf)), "mesh_faces": int(len(f)),
                                "max_mm": round(float(dist.max()) * 1e3, 1),
                                "p95_mm": round(float(np.percentile(dist, 95)) * 1e3, 1),
                                "frac_gt_5mm": round(float(np.mean(dist > 0.005)), 3)}
    return out


def support_lower_bound(A: np.ndarray, B: np.ndarray, p_from: np.ndarray, p_to: np.ndarray) -> float:
    """Certified lower bound on the distance between conv(A) and conv(B): their gap along the
    unit direction from -> to (separating-axis test). nan when from == to."""
    v = np.asarray(p_to, float) - np.asarray(p_from, float)
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        return math.nan
    v /= n
    return float((B @ v).min() - (A @ v).max())


def part_ccdcheck(pr: MeshProbe, Q: np.ndarray) -> dict[str, Any]:
    """Native CCD vs libccd on mesh-mesh pairs, each checked against a certified lower bound
    (support gap along its own fromto) and the vertex-vertex distance (upper bound)."""
    import mujoco
    m, d = pr.m, pr.d
    nat_err, lib_err, zeros, n = [], [], 0, 0
    for q in Q:
        pr.set_q(q)
        for p in pr.pairs:
            if m.geom_type[p.g1] != mujoco.mjtGeom.mjGEOM_MESH or m.geom_type[p.g2] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            P = []
            for g in (p.g1, p.g2):
                mi = int(m.geom_dataid[g])
                v = m.mesh_vert[m.mesh_vertadr[mi]:m.mesh_vertadr[mi] + m.mesh_vertnum[mi]]
                P.append(v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
            fa, fb = np.zeros(6), np.zeros(6)
            flags = m.opt.disableflags
            a = float(mujoco.mj_geomDistance(m, d, p.g1, p.g2, DISTMAX_EXACT_M, fa))
            m.opt.disableflags = flags | int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
            b = float(mujoco.mj_geomDistance(m, d, p.g1, p.g2, DISTMAX_EXACT_M, fb))
            m.opt.disableflags = flags
            if min(a, b) <= 0.0 or max(a, b) >= DISTMAX_EXACT_M:
                zeros += a == 0.0 and b > 0.001
                continue
            n += 1
            lb = max(support_lower_bound(P[0], P[1], fa[:3], fa[3:]), support_lower_bound(P[0], P[1], fb[:3], fb[3:]))
            nat_err.append((a - lb) * 1e3)
            lib_err.append((b - lb) * 1e3)
    return {"n_pairs_checked": n, "native_zero_while_libccd_gt_1mm": int(zeros),
            "native_minus_certified_lb_mm": pct(nat_err, (50, 99)),
            "libccd_minus_certified_lb_mm": pct(lib_err, (1, 50, 99))}


def part_fk_check(pr: MeshProbe, cm: Any, Q: np.ndarray) -> dict[str, float]:
    """Capsule-model FK vs MuJoCo body positions (same joint vector): max error, m."""
    import mujoco
    worst = 0.0
    for q in Q:
        pr.set_q(q)
        f = cm.fk(pr.pose_of(q))
        for i, bn in enumerate(cm.body_names):
            bid = mujoco.mj_name2id(pr.m, mujoco.mjtObj.mjOBJ_BODY, bn)
            if bid >= 0:
                worst = max(worst, float(np.linalg.norm(pr.d.xpos[bid] - f.p[i])))
    return {"max_body_pos_err_m": worst, "n": int(len(Q))}


# ----------------------------------------------------------------------------- main
def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--robot", required=True)
    ap.add_argument("--n", type=int, default=1000, help="random configurations (fixed seed)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--parts", default="timing,ccdcheck,agree,verify,grad,hull")
    ap.add_argument("--out", required=True)
    ap.add_argument("--eval-frames", nargs="*", default=[], help="frames.jsonl of eval runs")
    ap.add_argument("--eval-max", type=int, default=300)
    ap.add_argument("--timing-n", type=int, default=None, help="configs for timing (default --n)")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--grad-max", type=int, default=300)
    ap.add_argument("--grad-h", type=float, default=1e-4)
    ap.add_argument("--grad-mode", choices=("argmin", "separated"), default="argmin")
    ap.add_argument("--hull-spacing", default="0.005,0.003", help="hull,mesh sample spacing (m)")
    ap.add_argument("--verify-max", type=int, default=150)
    ap.add_argument("--exclude-bodies", nargs="*", default=[], help="bodies whose geoms are left out")
    a = ap.parse_args(argv)
    if a.robot in FROZEN:
        raise SystemExit(f"{a.robot}: frozen by the owner, not probed")
    import mujoco
    parts = set(a.parts.split(","))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    pr = build_probe(a.robot, exclude_bodies=a.exclude_bodies)
    cm = load_capsules(a.robot)
    Q = sample_configs(pr.lo, pr.hi, a.n, a.seed)
    rand = [(f"rand#{i}", pr.pose_of(q)) for i, q in enumerate(Q)]
    ev = eval_configs(a.eval_frames, a.eval_max) if a.eval_frames else []
    fixed = [("qpos0", {}), ("safe_pose", safe_pose(a.robot))]
    info = ROBOTS[a.robot]
    res: dict[str, Any] = {
        "robot": a.robot, "argv": sys.argv if argv is None else argv,
        "host": {"platform": platform.platform(), "processor": platform.processor(),
                 "cpu_count": os.cpu_count(), "python": sys.version.split()[0],
                 "mujoco": mujoco.__version__, "numpy": np.__version__,
                 "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS")},
        "model": {"mjcf": info["mjcf"], "sha256_lf": _sha(ROOT / info["mjcf"]),
                  "capsule": info["capsule"], "n_geoms_selected": len(pr.geom_label),
                  "exclude_bodies": a.exclude_bodies,
                  "hull_forced_meshes": pr.hull_forced,
                  "geoms": sorted(pr.geom_desc.values()),
                  "joints": pr.jnames, "range_lo": pr.lo.tolist(), "range_hi": pr.hi.tolist()},
        "pairs": {"n": len(pr.pairs), "by_kind": {k: sum(1 for p in pr.pairs if p.kind == k)
                                                  for k in ("arm-body", "arm-arm", "self")},
                  "n_body_pairs": len({tuple(sorted((p.body1, p.body2))) for p in pr.pairs})},
        "n": a.n, "seed": a.seed, "eval_frames": a.eval_frames, "n_eval": len(ev),
    }
    if cm is not None:
        res["pairs"]["capsule_pairs"] = int(len(cm.pair_i))
        res["fk_check"] = part_fk_check(pr, cm, Q[:50])
    # fixed poses: per body pair mesh distance
    fx = {}
    for nm, pose in fixed:
        q = pr.q_of(pose)
        pr.set_q(q)
        mb = pr.body_pair_min(pr.distances(DISTMAX_EXACT_M))
        arm_body = {k: v for k, v in mb.items()}
        e = {"mesh_min_mm": round(min(mb.values()) * 1e3, 2),
             "mesh_argmin": "|".join(min(mb, key=lambda k: mb[k])),
             "closest5_mm": {"|".join(k): round(v * 1e3, 2) for k, v in sorted(arm_body.items(),
                                                                              key=lambda x: x[1])[:5]}}
        if cm is not None:
            cb = capsule_body_pair_min(cm, pr.pose_of(q))
            e["cap_min_mm"] = round(min(cb.values()) * 1e3, 2)
        fx[nm] = e
    res["fixed_poses"] = fx

    def log(msg: str) -> None:
        print(f"[{time.perf_counter() - t_all:7.1f} s] {msg}", file=sys.stderr, flush=True)

    if "timing" in parts:
        log("timing")
        nt = a.timing_n or a.n
        res["timing"] = part_timing(pr, Q[:nt], a.repeats)
    if "ccdcheck" in parts:
        log("ccdcheck")
        res["ccdcheck"] = part_ccdcheck(pr, Q[:50])
    if "agree" in parts:
        log("agree")
        rows_r: list[dict] = []
        res["agree_random"] = part_agree(pr, cm, rand, rows_r)
        _write_csv(out / f"{a.robot}_agree_random.csv", rows_r)
        if ev:
            rows_e: list[dict] = []
            res["agree_eval"] = part_agree(pr, cm, ev, rows_e)
            _write_csv(out / f"{a.robot}_agree_eval.csv", rows_e)
    if cm is not None and "verify" in parts:
        log("verify")
        res["verify_random"] = verify_violations(pr, cm, rand, a.verify_max)
        if ev:
            res["verify_eval"] = verify_violations(pr, cm, ev, a.verify_max)
    if "grad" in parts:
        log("grad")
        rows_g: list[dict] = []
        res["grad"] = part_grad(pr, ev + rand, a.grad_max, a.grad_h, rows_g, a.grad_mode)
        res["grad"]["mode"] = a.grad_mode
        _write_csv(out / f"{a.robot}_grad.csv", rows_g)
    if "hull" in parts:
        log("hull")
        hs, rs = (float(x) for x in a.hull_spacing.split(","))
        res["hull_spacing_m"] = [hs, rs]
        res["hull"] = part_hull(pr, ("torso", "hand", "forearm", "arm") if a.robot == "talos" else
                                ("torso", "hand") if a.robot != "booster_t1" else ("torso", "forearm"), hs, rs)
    zl = np.array(pr.zero_libccd)
    res["native_zero"] = {"queries": pr.n_queries, "zero_events": pr.zero_events,
                          "rate": pr.zero_events / max(pr.n_queries, 1),
                          "libccd_gt_1mm (proven separated)": int(np.sum(zl > 0.001)),
                          "libccd_value_mm": pct(zl * 1e3, (50, 95))}
    res["wall_s"] = round(time.perf_counter() - t_all, 1)
    with (out / f"{a.robot}_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1, default=float)
    print(json.dumps({k: res[k] for k in res if k not in ("model",)}, indent=1, default=float)[:20000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
