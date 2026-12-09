"""Arm self-collision: capsule model, IK-side avoidance, SafetyLayer backstop.

core/self_collision.py (pure-numpy FK + capsule distance, push_arm_clear),
models/collision/*.json (tools/models/export_collision_model.py), the gate in
core/safety.py and the wiring in core/teleop_step.py.
"""

from __future__ import annotations

import copy
import json
import logging
import math
import os
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from core.config import load_config
from core.safety import SafetyConfig, SafetyLayer
from core.self_collision import (
    BROAD_PHASE_M,
    STALL_CLEAR,
    STALL_INSIDE,
    AvoidanceConfig,
    CollisionModel,
    SelfCollisionGateConfig,
    _ArmClearance,
    avoid_arms,
    gate_check,
    push_arm_clear,
    segment_closest,
    track_arm_clear,
)
from core.teleop_step import TeleopStep, build_avoidance, build_safety_config
from core.types import JointCommand

ROOT = Path(__file__).resolve().parents[1]
CYCLE = 1.0 / 30.0
ROBOTS = {"ubp": "models/ubp.xml", "upperbody_sim": "models/upperbody_sim.xml",
          "g1_upperbody": "models/g1/g1_upperbody.xml",
          "apollo_upperbody": "models/apollo/apollo_upperbody.xml",
          "booster_t1_upperbody": "models/booster_t1/booster_t1_upperbody.xml"}


def _model(robot: str) -> CollisionModel:
    return CollisionModel.load(ROOT / "models" / "collision" / f"{robot}.json")


# ---------------------------------------------------------------- synthetic model
# Torso capsule on the z axis (z in [-0.5, 0.2], r 0.1); per arm a 3-joint
# shoulder at y = -/+0.3 and an elbow, upper arm / forearm 0.3 m along -z
# (r 0.04), hand 0.05 m (r 0.03). At q = 0 every arm clearance is 0.16 m.
def _synthetic() -> dict[str, Any]:
    bodies: list[dict[str, Any]] = [{"name": "base", "parent": None, "pos": [0, 0, 0],
                                     "quat": [1, 0, 0, 0], "joint": None}]
    caps: list[dict[str, Any]] = [{"body": "base", "group": "torso", "a": [0, 0, -0.5],
                                   "b": [0, 0, 0.2], "radius": 0.1}]
    arms = {}
    for side, p, y in (("right", "r", -0.3), ("left", "l", 0.3)):
        chain = [(f"{p}_sp", f"{p}_shoulder_pitch", [0, 1, 0], [0, y, 0]),
                 (f"{p}_sr", f"{p}_shoulder_roll", [1, 0, 0], [0, 0, 0]),
                 (f"{p}_sy", f"{p}_shoulder_yaw", [0, 0, 1], [0, 0, 0]),
                 (f"{p}_el", f"{p}_elbow", [0, 1, 0], [0, 0, -0.3])]
        parent = "base"
        for body, joint, axis, pos in chain:
            bodies.append({"name": body, "parent": parent, "pos": pos, "quat": [1, 0, 0, 0],
                           "joint": {"name": joint, "axis": axis, "pos": [0, 0, 0], "qpos0": 0.0}})
            parent = body
        bodies.append({"name": f"{p}_wr", "parent": f"{p}_el", "pos": [0, 0, -0.3],
                       "quat": [1, 0, 0, 0], "joint": None})
        caps += [{"body": f"{p}_sy", "group": f"{p}_upper", "a": [0, 0, 0], "b": [0, 0, -0.3], "radius": 0.04},
                 {"body": f"{p}_el", "group": f"{p}_forearm", "a": [0, 0, 0], "b": [0, 0, -0.3], "radius": 0.04},
                 {"body": f"{p}_wr", "group": f"{p}_hand", "a": [0, 0, 0], "b": [0, 0, -0.05], "radius": 0.03}]
        arms[side] = {"joints": [c[1] for c in chain], "elbow_body": f"{p}_el", "wrist_body": f"{p}_wr"}
    return {"format": "itu-self-collision/1", "robot": "synthetic", "arms": arms,
            "bodies": bodies, "capsules": caps}


@pytest.fixture()
def synth_path(tmp_path: Path) -> Path:
    p = tmp_path / "synthetic.json"
    p.write_text(json.dumps(_synthetic()), encoding="utf-8")
    return p


# ---------------------------------------------------------------- model / FK
@pytest.mark.parametrize("robot", sorted(ROBOTS))
def test_numpy_fk_equals_mujoco(robot: str) -> None:
    mujoco = pytest.importorskip("mujoco")
    cm = _model(robot)
    m = mujoco.MjModel.from_xml_path(str(ROOT / ROBOTS[robot]))
    d = mujoco.MjData(m)
    rng = np.random.default_rng(7)
    for _ in range(25):
        pose = {}
        d.qpos[:] = m.qpos0
        for j in cm.joints:
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j + "_joint")
            assert jid >= 0, j
            lo, hi = m.jnt_range[jid] if m.jnt_limited[jid] else (-math.pi, math.pi)
            pose[j] = float(rng.uniform(lo, hi))
            d.qpos[m.jnt_qposadr[jid]] = pose[j]
        mujoco.mj_kinematics(m, d)
        f = cm.fk(pose)
        for i, name in enumerate(cm.body_names):
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
            np.testing.assert_allclose(f.p[i], d.xpos[bid], atol=1e-9, rtol=0)
            np.testing.assert_allclose(f.R[i], d.xmat[bid].reshape(3, 3), atol=1e-9, rtol=0)


# Robots whose export is too slow for the default run (apollo_upperbody: ~24 min, ~1.2 GB
# working set; booster_t1_upperbody: ~102 s). Their full re-fit check runs only with FULL_EXPORT_CHECK_ENV=1.
EXPENSIVE_EXPORTS = {"apollo_upperbody", "booster_t1_upperbody"}
FULL_EXPORT_CHECK_ENV = "ITU_FULL_EXPORT_CHECK"


_VERTEX_CACHE: dict[str, list[tuple[str, str, str, np.ndarray]]] = {}


def _modelled_vertices(ex: Any, robot: str) -> list[tuple[str, str, str, np.ndarray]]:
    """(body, label, mesh, body-frame vertices outside a crop_ball) of every modelled mesh.
    Kept for the last robot only, so the tests using it load a model (Apollo: ~0.7 GB
    working set while loading) once, not once each."""
    if robot not in _VERTEX_CACHE:
        _VERTEX_CACHE.clear()
        _VERTEX_CACHE[robot] = _load_modelled_vertices(ex, robot)
    return _VERTEX_CACHE[robot]


def _load_modelled_vertices(ex: Any, robot: str) -> list[tuple[str, str, str, np.ndarray]]:
    import mujoco  # noqa: PLC0415

    spec = ex.SPECS[robot]
    cache = mujoco.mj_getCache()  # as export(): no compiler cache (memory)
    capacity = mujoco.mj_getCacheCapacity(cache)
    mujoco.mj_setCacheCapacity(cache, 0)
    try:
        m = mujoco.MjModel.from_xml_path(str(ROOT / spec.model))
    finally:
        mujoco.mj_setCacheCapacity(cache, capacity)
    d0 = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d0)
    name = lambda t, i: mujoco.mj_id2name(m, t, i)  # noqa: E731
    B, G, M = mujoco.mjtObj.mjOBJ_BODY, mujoco.mjtObj.mjOBJ_GEOM, mujoco.mjtObj.mjOBJ_MESH
    labels = ex._label_map(spec)
    out = []
    for g in range(m.ngeom):
        b = int(m.geom_bodyid[g])
        body = name(B, b)
        mesh = name(M, int(m.geom_dataid[g])) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH else None
        if (mesh is not None and int(m.geom_group[g]) != 3 and mesh not in spec.extra_meshes) or \
                m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE:
            continue
        lab = next((labels[k] for k in (f"{body}/{name(G, g)}", f"{body}/{mesh}", body) if k in labels), None)
        if lab is None:
            continue
        assert mesh is not None and spec.mesh_fit == "solid", (robot, body, "only solid mesh fits are checked here")
        i = int(m.geom_dataid[g])
        v = np.array(m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i] + m.mesh_vertnum[i]], dtype=np.float64)
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, m.geom_quat[g])
        P = v @ R.reshape(3, 3).T + np.array(m.geom_pos[g], dtype=np.float64)
        crop = ex._crop_ball(spec, body, lab)
        if crop is not None:
            cb = mujoco.mj_name2id(m, B, crop[0])
            centre = d0.xmat[b].reshape(3, 3).T @ (d0.xpos[cb] - d0.xpos[b])
            P = P[np.linalg.norm(P - centre, axis=1) > crop[1]]
        out.append((body, lab, mesh, P))
    return out


def _vertex_coverage_check(ex: Any, robot: str, data: dict[str, Any]) -> None:
    """Every vertex of every modelled mesh (outside a crop_ball) lies in a stored capsule of
    its body / label, exactly (1e-9 m, as the exporter): the vertices are a subset of the
    exporter's own fit samples. And the stored capsules are on exactly the modelled
    (body, label) pairs."""
    caps: dict[tuple[str, str], list[tuple[np.ndarray, np.ndarray, float]]] = {}
    for c in data["capsules"]:
        caps.setdefault((c["body"], c["group"]), []).append((np.array(c["a"]), np.array(c["b"]), c["radius"]))
    seen = set()
    for body, lab, mesh, P in _modelled_vertices(ex, robot):
        gap = np.full(len(P), np.inf)
        for a, bb, r in caps[(body, lab)]:
            np.minimum(gap, ex._seg_dist(P, a, bb) - r, out=gap)
        assert np.all(gap <= 1e-9), (robot, body, lab, mesh, float(gap.max()))
        seen.add((body, lab))
    assert seen == set(caps), (robot, set(caps) ^ seen)


@pytest.mark.parametrize("robot", sorted(ROBOTS))
def test_exported_models_are_current_and_cover_their_geometry(robot: str) -> None:
    """The committed JSON is current for the current model file and exporter Spec, and every
    fitted body reports coverage 1.0.

    Default run, every robot: the JSON's model sha256 (line endings normalised) equals the
    model file's, and every fit coverage is 1.0. Then:

    * robots not in EXPENSIVE_EXPORTS (ubp, upperbody_sim, g1_upperbody): full re-fit,
      ``export_collision_model.py --robot <r> --check`` reproduces the JSON (1e-9).
    * EXPENSIVE_EXPORTS (apollo_upperbody, export ~24 min; booster_t1_upperbody, export
      ~102 s): NO re-fit for either in a default run. Instead the JSON's
      fit parameters (``source``: cells, split depths, voxel, crop_ball, region_fit) and arm
      entries (elbow / wrist body, self_pairs) equal the current Spec, the capsules sit on
      exactly the modelled (body, label) pairs, and every mesh vertex of every modelled mesh
      (outside a crop_ball) lies in a stored capsule of its body / label (exact, 1e-9 m).
      NOT verified by default for these robots: that the stored capsules are what the
      current exporter code would fit (a change of the fitting functions, or of a Spec
      field not recorded in ``source`` such as extra_meshes or labels, is not detected
      unless it uncovers a vertex); coverage of the exporter's 2.5 mm surface grid and
      interior solid samples (only the vertices, a subset of them, are checked: the grid
      alone took 205 s for Apollo); the recorded fit statistics (volumes, point counts).
      The body / joint tree is checked against MuJoCo by test_numpy_fk_equals_mujoco.
      Set ITU_FULL_EXPORT_CHECK=1 to run the full re-fit for these robots as well
      (Apollo: ~24 min, ~1.2 GB working set).
    """
    pytest.importorskip("mujoco")  # the exporter reads the model files with it
    sys.path.insert(0, str(ROOT / "tools" / "models"))
    try:
        import export_collision_model as ex
    finally:
        sys.path.remove(str(ROOT / "tools" / "models"))
    assert sorted(ex.SPECS) == sorted(ROBOTS)  # every exported robot is checked here
    data = json.loads((ROOT / "models" / "collision" / f"{robot}.json").read_text(encoding="utf-8"))
    # Records the model's sha256: a model edit without re-export fails here.
    assert data["source"]["sha256_lf"] == ex.file_sha256(ROOT / ROBOTS[robot])
    for items in data["fit"].values():
        for it in items:
            assert it.get("coverage", 1.0) == 1.0, (robot, it)
    if robot not in EXPENSIVE_EXPORTS or os.environ.get(FULL_EXPORT_CHECK_ENV) == "1":
        # Regenerating from the current model file reproduces the committed JSON.
        assert ex.main(["--robot", robot, "--check"]) == 0
        return
    spec = ex.SPECS[robot]
    src = data["source"]
    assert (src["model"], src["box_cell_m"], src["mesh_cell_m"], src["mesh_cell"], src["mesh_fit"],
            src["mesh_voxel_m"], src["split_depth"]) == \
        (spec.model, spec.box_cell_m, spec.mesh_cell_m, spec.mesh_cell or {}, spec.mesh_fit,
         spec.mesh_voxel_m, spec.split_depth or {})
    assert src.get("crop_ball", {}) == {k: [c, r] for k, (c, r) in (spec.crop_ball or {}).items()}
    assert src.get("region_fit", {}) == {k: [list(c), r, cl, dp]
                                         for k, (c, r, cl, dp) in (spec.region_fit or {}).items()}
    for side in ex.SIDES:
        arm = data["arms"][side]
        assert (arm["elbow_body"], arm["wrist_body"]) == (ex._expand(spec.elbow_body, side),
                                                          ex._expand(spec.wrist_body, side))
        assert arm["self_pairs"] == [[ex._expand(a, side), ex._expand(b, side)] for a, b in spec.self_pairs]
    _vertex_coverage_check(ex, robot, data)


def test_cheap_export_check_fails_on_an_uncovered_vertex() -> None:
    """The default-run check of EXPENSIVE_EXPORTS is not vacuous: in an in-memory copy of
    apollo_upperbody.json with one body's capsules 5 mm thinner, mesh vertices lie outside
    them and _vertex_coverage_check fails (the JSON file is not touched)."""
    pytest.importorskip("mujoco")
    sys.path.insert(0, str(ROOT / "tools" / "models"))
    try:
        import export_collision_model as ex
    finally:
        sys.path.remove(str(ROOT / "tools" / "models"))
    data = json.loads((ROOT / "models" / "collision" / "apollo_upperbody.json").read_text(encoding="utf-8"))
    for c in data["capsules"]:
        if c["body"] == "r_wrist_yaw_link":
            c["radius"] -= 0.005
    with pytest.raises(AssertionError, match="r_wrist_yaw_link"):
        _vertex_coverage_check(ex, "apollo_upperbody", data)


def _box_mesh(lo: tuple[float, ...], hi: tuple[float, ...]) -> tuple[np.ndarray, np.ndarray]:
    v = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    f = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                  [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    return v, f


def test_solid_fit_covers_the_solid_and_follows_its_width() -> None:
    """A bottle (80 mm block, then a 30 mm bar, along z): the solid fit covers
    every surface and interior sample and - unlike surface columns spanning
    face to face, as wide as the block - leaves the space beside the bar clear."""
    sys.path.insert(0, str(ROOT / "tools" / "models"))
    try:
        import export_collision_model as ex
    finally:
        sys.path.remove(str(ROOT / "tools" / "models"))
    parts = [_box_mesh((-0.04, -0.04, 0.0), (0.04, 0.04, 0.04)),
             _box_mesh((-0.015, -0.015, 0.04), (0.015, 0.015, 0.2))]
    g = 0.0025
    S, V, L, vol, t0 = ex.solid_samples(parts, g)
    assert L == 2
    true_vol = 0.08 * 0.08 * 0.04 + 0.03 * 0.03 * 0.16
    assert true_vol <= vol <= 1.5 * true_vol  # surface voxels add up to a voxel layer
    P = np.vstack([S, V])
    caps = ex.fit_solid_columns(P, L, g, t0, 0.02, 3)

    def clearance(x: np.ndarray, cs: list[tuple[np.ndarray, np.ndarray, float]]) -> np.ndarray:
        return np.min([ex._seg_dist(x, a, b) - r for a, b, r in cs], axis=0)

    assert np.all(clearance(P, caps) <= 1e-9)
    inner = np.array([[0.0, 0.0, 0.02], [0.03, 0.03, 0.03], [0.0, 0.0, 0.1], [0.01, -0.01, 0.15]])
    assert np.all(clearance(inner, caps) <= 1e-3)  # off-sample points: sampling resolution (2.5 mm grid)
    beside = np.array([[0.035, 0.0, 0.1], [0.0, -0.035, 0.08], [0.03, 0.03, 0.12]])  # >= 20 mm off the bar
    assert np.all(clearance(beside, caps) >= 0.005)
    surface_only = np.vstack([ex.surface_points(v, f, 0.02) for v, f in parts])
    old, _over = ex.fit_columns(surface_only, 0.02)
    assert np.all(clearance(beside, old) < 0.0)  # the face-to-face columns fill the waist


def test_ubp_shoulder_housing_is_modelled() -> None:
    """The shoulder housing of ubp ({p}_sh_pr_geom: 35 mm sphere centred on the
    shoulder pitch joint, 45 mm outside the torso box) is an upper-arm capsule:
    every capsule of the other arm is checked against it, and of its own arm
    the hand and forearm (self_pairs; the upper arm is adjacent). It turns about its own centre, so its clearance to the torso is the
    same in every pose; to the torso and the (moving) head it stays above the
    avoidance margin."""
    m = _model("ubp")
    margin = float(load_config(ROOT / "config" / "ubp.yaml")["self_collision"]["avoidance"]["margin_m"])
    rng = np.random.default_rng(37)
    poses = [{j: float(rng.uniform(-1.5, 1.5)) for j in m.joints} for _ in range(8)]
    for p, q in (("r", "l"), ("l", "r")):
        (k,) = [k for k in range(len(m.cap_label)) if m.body_names[m.cap_body[k]] == f"{p}_shoulder_pr_link"]
        assert m.cap_label[k] == f"{p}_upper" and m.cap_r[k] == 0.035
        assert np.all(m.cap_a[k] == 0.0) and np.all(m.cap_b[k] == 0.0)
        mine = np.flatnonzero((m.pair_i == k) | (m.pair_j == k))
        partners = {int(m.pair_j[i] if m.pair_i[i] == k else m.pair_i[i]) for i in mine}
        assert {c for c in partners if m.cap_side[c] == q} == set(np.flatnonzero(m.cap_side == q).tolist())
        assert {m.cap_label[c] for c in partners if m.cap_side[c] == p} == {f"{p}_hand", f"{p}_forearm"}
        body = np.array([i for i in mine if m.pair_i[i] == k and not m.cap_side[m.pair_j[i]]])
        c = np.array([m.pair_clearance(m.fk(pose), body)[0] for pose in poses])
        torso = np.array([m.cap_label[m.pair_j[i]] == "torso" for i in body])
        np.testing.assert_allclose(c[:, torso], np.broadcast_to(c[0, torso], c[:, torso].shape), atol=1e-12)
        assert c.min() >= margin


UBP_FOLDED = {"r_shoulder_pitch": -1.658, "r_shoulder_roll": 1.929, "r_shoulder_yaw": -1.519,
              "r_elbow": 2.787, "r_wrist_yaw": -0.075, "r_wrist_pitch": 0.943}


def test_same_arm_contact_is_held_by_the_gate_and_avoided() -> None:
    """ubp, elbow folded to its limit: the hand 17.6 mm into its own upper arm
    (a same-arm self pair, appended after every other pair). The backstop holds
    the step there from elbow 2.0 (it did not before: same-arm pairs were
    not checked), and avoidance stops the elbow short with the margin, a step
    the backstop passes."""
    m = _model("ubp")
    cfg = _yaml_avoidance()
    c = m.pair_clearance(m.fk(UBP_FOLDED))[0]
    k = int(np.argmin(c))
    assert k >= m.n_cross_pairs and m.pair_label[k] == "r_hand-r_upper" and c[k] < -0.015
    assert c[:m.n_cross_pairs].min() >= cfg.margin_m  # nothing else in contact
    prev = {**UBP_FOLDED, "r_elbow": 2.0}
    assert gate_check(m, prev, UBP_FOLDED, 0.005).held == ("right",)
    lim = {"r_shoulder_pitch": (-2.826, 2.826), "r_shoulder_roll": (-2.826, 2.826),
           "r_shoulder_yaw": (-2.826, 2.826), "r_elbow": (0.0, 2.79)}
    q, info = track_arm_clear(m, UBP_FOLDED, "right", prev, cfg, lim)
    out = {**UBP_FOLDED, **q}
    assert 2.0 < q["r_elbow"] < 2.787 and info.clearance_out >= cfg.margin_m
    assert m.pair_clearance(m.fk(out))[0].min() >= cfg.margin_m
    assert gate_check(m, prev, out, 0.005).held == ()


def test_same_arm_pairs_are_the_explicit_non_adjacent_list() -> None:
    """Each model's same-arm pairs are exactly its self_pairs body list (both
    arms), after the cross pairs; the excluded same-arm body pairs (adjacent
    or rigidly spaced) are not checked."""
    expected = {
        "ubp": {("hand_link", "shoulder_pr_link"), ("hand_link", "upper_arm_link"), ("hand_link", "elbow_link"),
                ("forearm_link", "shoulder_pr_link")},
        "upperbody_sim": {("hand_link", "shoulder_yaw_link"), ("hand_link", "elbow_link")},
        "g1_upperbody": {("wrist_roll_link", "shoulder_yaw_link"), ("wrist_pitch_link", "shoulder_yaw_link"),
                         ("wrist_yaw_link", "shoulder_yaw_link"), ("wrist_yaw_link", "elbow_link")},
        "apollo_upperbody": {("wrist_roll_link", "shoulder_fe_link"), ("wrist_yaw_link", "shoulder_fe_link"),
                             ("wrist_pitch_link", "shoulder_fe_link"), ("wrist_pitch_link", "elbow_fe_link")},
        "booster_t1_upperbody": set(),  # only adjacent same-arm bodies are modelled (Spec)
    }
    for robot, pairs in expected.items():
        m = _model(robot)
        n = m.n_cross_pairs
        assert all(m.cap_side[m.pair_i[k]] != m.cap_side[m.pair_j[k]] or not m.cap_side[m.pair_j[k]]
                   for k in range(n))
        for p in ("r", "l"):
            got = {(m.body_names[m.cap_body[m.pair_i[k]]], m.body_names[m.cap_body[m.pair_j[k]]])
                   for k in range(n, len(m.pair_i)) if m.cap_side[m.pair_i[k]] == p}
            strip = (lambda b: b.split("_", 1)[1]) if robot == "g1_upperbody" else (lambda b: b[2:])
            assert {(strip(a), strip(b)) for a, b in got} == pairs, (robot, p)


def test_g1_safe_pose_keeps_the_avoidance_margin() -> None:
    """G1's safe pose (stand keyframe arms) is clear of the body by at least the
    avoidance margin, so avoidance leaves it unchanged."""
    cfg = load_config(ROOT / "config" / "g1.yaml")
    margin = float(cfg["self_collision"]["avoidance"]["margin_m"])
    m = _model("g1_upperbody")
    assert min(m.group_clearance(cfg["safety"]["safe_pose"]).values()) >= margin


def test_segment_distance_analytic_cases() -> None:
    P = lambda *v: np.array([v], dtype=np.float64)  # noqa: E731
    cases = [
        # (p1, q1, p2, q2, distance, closest on 1, closest on 2)
        (P(0, 0, 0), P(1, 0, 0), P(0, 1, 0), P(1, 1, 0), 1.0, None, None),          # parallel
        (P(-1, 0, 0), P(1, 0, 0), P(0, -1, 2), P(0, 1, 2), 2.0, (0, 0, 0), (0, 0, 2)),  # skew cross
        (P(0, 0, 0), P(0, 0, 0), P(1, -1, 0), P(1, 1, 0), 1.0, (0, 0, 0), (1, 0, 0)),   # point-segment
        (P(1, -1, 0), P(1, 1, 0), P(0, 0, 0), P(0, 0, 0), 1.0, (1, 0, 0), (0, 0, 0)),   # segment-point
        (P(0, 0, 0), P(0, 0, 0), P(0, 3, 4), P(0, 3, 4), 5.0, (0, 0, 0), (0, 3, 4)),   # point-point
        (P(0, 0, 0), P(1, 0, 0), P(2, 1, 0), P(3, 1, 0), math.sqrt(2), (1, 0, 0), (2, 1, 0)),  # ends
        (P(0, 0, 0), P(2, 0, 0), P(1, 0, 0), P(3, 0, 0), 0.0, None, None),          # collinear overlap
        (P(0, 0, 0), P(0, 0, 1), P(1, 0, 2), P(1, 0, 3), math.sqrt(2), (0, 0, 1), (1, 0, 2)),  # parallel, apart
    ]
    for p1, q1, p2, q2, dist, c1, c2 in cases:
        d, a, b = segment_closest(p1, q1, p2, q2)
        assert d[0] == pytest.approx(dist, abs=1e-12)
        assert np.linalg.norm(a[0] - b[0]) == pytest.approx(dist, abs=1e-12)
        if c1 is not None:
            np.testing.assert_allclose(a[0], c1, atol=1e-12)
            np.testing.assert_allclose(b[0], c2, atol=1e-12)


def test_segment_distance_never_exceeds_a_dense_sampling() -> None:
    # Random, short (1 mm, 10 um) and long segments: the closed form is never
    # larger than the min over 101 x 101 sampled point pairs (an over-estimate
    # would report clearance that is not there).
    rng = np.random.default_rng(3)
    t = np.linspace(0.0, 1.0, 101)
    for scale in (1.0, 1e-3, 1e-5):
        p1 = rng.normal(size=(300, 3))
        q1 = p1 + scale * rng.normal(size=(300, 3))
        p2 = rng.normal(size=(300, 3))
        q2 = p2 + rng.normal(size=(300, 3))
        d, _, _ = segment_closest(p1, q1, p2, q2)
        A = p1[:, None, :] + t[None, :, None] * (q1 - p1)[:, None, :]
        B = p2[:, None, :] + t[None, :, None] * (q2 - p2)[:, None, :]
        brute = np.linalg.norm(A[:, :, None, :] - B[:, None, :, :], axis=3).min(axis=(1, 2))
        assert np.all(d <= brute + 1e-12)
        assert np.all(brute - d <= 0.01 * np.linalg.norm(q2 - p2, axis=1) + 1e-9)


def test_capsule_clearance_analytic(synth_path: Path) -> None:
    m = CollisionModel.load(synth_path)
    # q = 0: arms 0.3 m from the torso axis: 0.3 - 0.1 - 0.04; arms 0.6 apart.
    assert m.group_clearance({}) == {"right": pytest.approx(0.16), "left": pytest.approx(0.16)}
    lab = m.labelled_clearance({})
    # hand (z in [-0.65, -0.6]) below the torso's lower end (z = -0.5)
    assert lab["r_hand-torso"] == pytest.approx(math.hypot(0.3, 0.1) - 0.13)
    # far pairs: bounding-sphere lower bound (>= BROAD_PHASE_M), exact value 0.52
    assert BROAD_PHASE_M <= lab["r_upper-l_upper"] <= 0.6 - 0.08
    # Right arm rolled horizontal through the torso: its axis meets the torso
    # axis -> -(0.1 + 0.04); its forearm tip reaches the left shoulder, where
    # the left upper arm's axis starts -> the left group sees -(0.04 + 0.04).
    c = m.group_clearance({"r_shoulder_roll": math.pi / 2})
    assert c["right"] == pytest.approx(-0.14) and c["left"] == pytest.approx(-0.08)
    assert math.isnan(m.group_clearance({"r_elbow": math.nan})["right"])
    with pytest.raises(ValueError):
        CollisionModel.load(synth_path, inflation_m=-0.01)
    inflated = CollisionModel.load(synth_path, inflation_m=0.01)
    assert inflated.group_clearance({})["right"] == pytest.approx(0.14)


# ---------------------------------------------------------------- avoidance
AVOID = AvoidanceConfig(margin_m=0.02, max_iters=6, damping_m=0.05, max_step_rad=0.3)


def test_push_moves_colliding_poses_out(synth_path: Path) -> None:
    m = CollisionModel.load(synth_path)
    limits = {j: (-math.pi, math.pi) for j in m.joints}
    # Shallow / moderate, and with the other arm close: cleared to the margin.
    for pose in ({"r_shoulder_roll": 0.32}, {"r_shoulder_roll": 0.36},
                 {"r_shoulder_roll": 0.34, "l_shoulder_roll": -0.25}):
        assert m.group_clearance(pose)["right"] < 0.0
        q, info = push_arm_clear(m, pose, "right", AVOID, limits)
        assert set(q) == {"r_shoulder_pitch", "r_shoulder_roll", "r_shoulder_yaw", "r_elbow"}
        after = m.group_clearance({**pose, **q})["right"]
        assert after >= AVOID.margin_m - 1e-9, pose
        assert info.changed and info.clearance_out == pytest.approx(after)
    # Deep (forearm axis through the torso axis, clearance saturated at
    # -(0.1 + 0.04)): bounded effort, never worse, here improved.
    pose = {"r_shoulder_roll": 0.9}
    q, info = push_arm_clear(m, pose, "right", AVOID, limits)
    assert info.clearance_in == pytest.approx(-0.14) and info.clearance_out > -0.14
    assert info.evaluations <= 2 + 4 * AVOID.max_iters
    # Joint limits are kept.
    q, _info = push_arm_clear(m, {"r_shoulder_roll": 0.4}, "right", AVOID,
                              {**limits, "r_shoulder_roll": (0.35, 0.95)})
    assert 0.35 <= q["r_shoulder_roll"] <= 0.95


def test_track_passes_clear_targets_and_follows_from_the_previous_command(synth_path: Path) -> None:
    m = CollisionModel.load(synth_path)
    limits = {j: (-math.pi, math.pi) for j in m.joints}
    # Clear raw targets: returned unchanged, one evaluation.
    q, info = track_arm_clear(m, {"r_shoulder_roll": 0.1}, "right", {"r_shoulder_roll": 0.0}, AVOID, limits)
    assert not info.changed and info.evaluations == 1 and q["r_shoulder_roll"] == 0.1
    # Colliding raw targets, previous command clear: the result keeps the margin
    # and lies on the way from the previous command toward the raw targets.
    prev = {"r_shoulder_pitch": 0.0, "r_shoulder_roll": 0.1, "r_shoulder_yaw": 0.0, "r_elbow": 0.0}
    raw = {**prev, "r_shoulder_roll": 0.45}
    q, info = track_arm_clear(m, raw, "right", prev, AVOID, limits)
    assert m.group_clearance({**raw, **q})["right"] >= AVOID.margin_m - 1e-9
    assert 0.1 < q["r_shoulder_roll"] < 0.45 and info.changed
    assert info.clearance_in < 0.0 <= info.clearance_out
    # No previous command of this arm: stateless push from the raw targets.
    q2, _ = track_arm_clear(m, raw, "right", None, AVOID, limits)
    assert q2 == push_arm_clear(m, raw, "right", AVOID, limits)[0]
    # Deterministic.
    assert track_arm_clear(m, raw, "right", prev, AVOID, limits)[0] == q


SAMPLE_TRIES = 20000  # rejection-sampling bound per sample() call


@pytest.mark.parametrize("robot", sorted(ROBOTS))
def test_tracking_on_robot_models_keeps_the_margin_and_never_worsens(robot: str) -> None:
    """From a previous command with clearance >= margin, any raw target ends at
    >= margin (each accepted point is checked); a stateless push never makes
    the raw target worse."""
    m = _model(robot)
    limits = {j: (-math.pi, math.pi) for j in m.joints}
    rng = np.random.default_rng(11)

    def sample(ok: Any, what: str) -> dict[str, float]:
        # Bounded rejection sampling (same draws as before): a model whose right arm
        # (almost) never satisfies the predicate fails here instead of looping forever.
        for _ in range(SAMPLE_TRIES):
            pose = {j: float(rng.uniform(-1.6, 1.6)) for j in m.joints}
            if ok(m.group_clearance(pose)["right"]):
                return pose
        pytest.fail(f"{robot}: no pose with right-group clearance {what} in {SAMPLE_TRIES} draws")

    for _ in range(12):
        prev = sample(lambda c: c >= AVOID.margin_m, ">= margin")
        raw = {**prev, **{j: v for j, v in sample(lambda c: -0.05 < c < 0.0, "in (-0.05, 0)").items()
                          if j in m.arms["right"].ik_joints}}
        c_raw = m.group_clearance(raw)["right"]
        q, info = track_arm_clear(m, raw, "right", prev, AVOID, limits)
        after = m.group_clearance({**raw, **q})["right"]
        assert after == pytest.approx(info.clearance_out)
        assert after >= c_raw
        if c_raw < AVOID.margin_m:
            assert after >= AVOID.margin_m - 1e-9
        q2, info2 = push_arm_clear(m, raw, "right", AVOID, limits)
        assert m.group_clearance({**raw, **q2})["right"] >= c_raw


# G1 Mode N replay of wt_sofie (tools/eval_video, avoidance on): the previous
# command (= the sent pose) has the hands touching (r_hand-l_hand -3 mm) and the
# IK targets swing both forearms across each other.
G1_PREV = {"r_shoulder_pitch": -0.2786576426771384, "r_shoulder_roll": -0.2237636946220642,
           "r_shoulder_yaw": 0.7242945143482744, "r_elbow": 0.9783903510244153,
           "l_shoulder_pitch": -0.19708639327871702, "l_shoulder_roll": 0.38163410162414446,
           "l_shoulder_yaw": -0.9226233333175069, "l_elbow": 1.0255134711867462}
G1_TARGETS = {"r_shoulder_pitch": -0.2417978719537311, "r_shoulder_roll": 0.08371776132491436,
              "r_shoulder_yaw": 0.07743256812964049, "r_elbow": 1.3265007938736948,
              "l_shoulder_pitch": -0.19730149633501917, "l_shoulder_roll": 0.37102092029034256,
              "l_shoulder_yaw": -0.5217291005225241, "l_elbow": 1.25092741486846}
G1_LIMITS = {"shoulder_pitch": (-2.78028, 2.40336), "shoulder_yaw": (-1.57, 1.57),
             "elbow": (0.0, 2.3561964000000004)}
G1_LIMITS_SIDE = {"r_shoulder_roll": (-2.0263500000000003, 1.42938),
                  "l_shoulder_roll": (-1.42938, 2.0263500000000003),
                  **{f"{p}_{j}": v for p in "rl" for j, v in G1_LIMITS.items()}}


def _yaml_avoidance() -> AvoidanceConfig:
    a = load_config(ROOT / "config" / "default.yaml")["self_collision"]["avoidance"]
    return AvoidanceConfig(margin_m=float(a["margin_m"]), max_iters=int(a["max_iters"]),
                           damping_m=float(a["damping_m"]), max_step_rad=float(a["max_step_rad"]))


def test_avoid_arms_resolves_a_two_arm_crossing_the_per_arm_scheme_got_held() -> None:
    """Solving each arm against the other's raw targets / new values (the
    previous call site, right then left) gives targets that the filter's
    partial steps from the sent pose drive through each other: the backstop
    holds both arms at every step fraction. avoid_arms (each arm clear of
    where the other is along its way) is held at none and still moves."""
    m = _model("g1_upperbody")
    cfg = _yaml_avoidance()
    ik = [j for s in ("right", "left") for j in m.arms[s].ik_joints]

    def held(out: dict[str, float]) -> list[tuple[str, ...]]:
        # The filter moves each arm part of the way from the sent pose.
        return [gate_check(m, G1_PREV, {**G1_PREV, **{j: G1_PREV[j] + s * (out[j] - G1_PREV[j]) for j in ik}},
                           0.005).held for s in (0.25, 0.5, 0.75, 1.0)]

    pose, per_arm = {**G1_PREV, **G1_TARGETS}, dict(G1_TARGETS)
    for side in ("right", "left"):
        q, _ = track_arm_clear(m, pose, side, G1_PREV, cfg, G1_LIMITS_SIDE)
        per_arm.update(q)
        pose.update(q)
    assert all(set(h) == {"right", "left"} for h in held(per_arm))
    out, stalled = avoid_arms(m, G1_TARGETS, G1_PREV, cfg, G1_LIMITS_SIDE)
    assert held(out) == [()] * 4
    assert max(abs(out[j] - G1_PREV[j]) for j in ik) > 0.05
    assert avoid_arms(m, G1_TARGETS, G1_PREV, cfg, G1_LIMITS_SIDE) == (out, stalled) == (out, {})  # deterministic


# ubp Mode A replay of nsl_anthem: the left arm's previous command is 11 mm from
# the torso, the raw targets 33 mm inside it.
UBP_POSE = {"r_shoulder_pitch": -0.44003216554082647, "r_shoulder_roll": -0.09717195375585713,
            "r_elbow": 1.8898030316475443, "r_shoulder_yaw": -1.1799506934876014,
            "r_wrist_yaw": -0.8310039078492337, "r_wrist_pitch": -0.135290569367971,
            "l_shoulder_pitch": 0.06758165137860449, "l_shoulder_roll": 0.3341915103956801,
            "l_elbow": 0.8742273972700276, "l_shoulder_yaw": 1.6479886478348322,
            "l_wrist_yaw": 2.631902232391279, "l_wrist_pitch": -0.6294344615605276,
            "head_pitch": 0.2568617379495229, "neck_yaw": 0.0}
UBP_PREV = {"l_shoulder_pitch": 0.1912248081826994, "l_shoulder_roll": 0.24271412971013856,
            "l_elbow": 0.9263391892712486, "l_shoulder_yaw": 1.8199204265129203}
UBP_LIMITS = {"l_shoulder_pitch": (-2.826, 2.826), "l_shoulder_roll": (-2.826, 2.826),
              "l_shoulder_yaw": (-2.826, 2.826), "l_elbow": (0.0, 2.511)}


def test_track_stays_continuous_when_prev_cannot_reach_the_margin() -> None:
    """The previous command cannot be pushed back to the margin within
    max_iters; the stateless push from the raw targets lands across the torso
    from it, so the filter's partial steps toward it are held by the backstop.
    track_arm_clear keeps the previous command's best push instead: no hold."""
    m = _model("ubp")
    cfg = _yaml_avoidance()
    names = m.arms["left"].ik_joints
    a = _ArmClearance(m, UBP_POSE, "left", cfg, UBP_LIMITS)
    _q, c = a.push(np.clip(a.q_of(UBP_PREV), a.lo, a.hi), cfg.max_iters)
    assert c < cfg.margin_m  # the case: prev short of the margin
    base = {**UBP_POSE, **UBP_PREV}

    def held(q: dict[str, float]) -> list[tuple[str, ...]]:
        return [gate_check(m, base, {**base, **{n: UBP_PREV[n] + s * (q[n] - UBP_PREV[n]) for n in names}},
                           0.005).held for s in (0.25, 0.5, 1.0)]

    stateless, _ = push_arm_clear(m, UBP_POSE, "left", cfg, UBP_LIMITS)
    assert held(stateless) == [("left",)] * 3
    q, info = track_arm_clear(m, UBP_POSE, "left", UBP_PREV, cfg, UBP_LIMITS)
    assert held(q) == [()] * 3 and info.clearance_out >= c


@pytest.mark.parametrize("bad", [math.inf, -math.inf, math.nan])
def test_non_finite_input_never_raises(synth_path: Path, bad: float) -> None:
    """A non-finite target returns the targets unchanged; a non-finite
    previous value counts as no previous value; a non-finite extra instance is
    ignored — no exception (inf used to raise a math domain error)."""
    m = CollisionModel.load(synth_path)
    lim = {j: (-math.pi, math.pi) for j in m.joints}
    prev = {j: 0.0 for j in ARMS}
    targets = {**prev, "r_shoulder_roll": 0.45, "l_shoulder_roll": -0.1}
    out, stalled = avoid_arms(m, {**targets, "r_elbow": bad}, prev, AVOID, lim)
    assert stalled == {} and out.keys() == targets.keys()
    assert all(out[j] == v or (math.isnan(out[j]) and math.isnan(v))
               for j, v in {**targets, "r_elbow": bad}.items())
    # Non-finite previous value: as if that joint had none.
    assert avoid_arms(m, targets, {**prev, "r_elbow": bad}, AVOID, lim) ==         avoid_arms(m, targets, {j: v for j, v in prev.items() if j != "r_elbow"}, AVOID, lim)
    q, info = track_arm_clear(m, {**targets, "l_elbow": bad}, "right", prev, AVOID, lim)
    assert q == {j: targets[j] for j in m.arms["right"].ik_joints} and not info.changed
    assert math.isnan(info.clearance_out)
    q2, _ = track_arm_clear(m, targets, "right", {**prev, "r_shoulder_yaw": bad}, AVOID, lim)
    assert q2 == track_arm_clear(m, targets, "right", None, AVOID, lim)[0]
    q3, _ = track_arm_clear(m, targets, "right", prev, AVOID, lim, ({"l_shoulder_roll": bad},))
    assert q3 == track_arm_clear(m, targets, "right", prev, AVOID, lim)[0]
    q4, info4 = push_arm_clear(m, {**targets, "r_elbow": bad}, "right", AVOID, lim)
    assert q4["r_shoulder_roll"] == 0.45 and not info4.changed


def test_avoid_arms_reports_stalled_arms(synth_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An arm kept exactly at its previous command while its raw targets
    differ is stalled: STALL_CLEAR when the targets are clear, STALL_INSIDE
    when they lie inside the margin (resting against an obstacle); a target
    equal to the previous command is not stalled."""
    import core.self_collision as sc  # noqa: PLC0415

    m = CollisionModel.load(synth_path)
    lim = {j: (-math.pi, math.pi) for j in m.joints}
    prev = {j: 0.0 for j in ARMS}
    c_in = {"right": 0.05, "left": 0.05}

    def stuck(model: CollisionModel, pose: Any, side: str, prv: Any, cfg: Any, limits: Any,
              other_poses: tuple[Any, ...] = (), **kw: Any) -> Any:
        return ({n: prv[n] for n in model.arms[side].ik_joints},
                sc.AvoidInfo(clearance_in=c_in[side], clearance_out=0.05, evaluations=1, changed=True))

    monkeypatch.setattr(sc, "track_arm_clear", stuck)
    targets = {**prev, "r_shoulder_roll": 0.2, "l_shoulder_roll": -0.2}
    assert sc.avoid_arms(m, targets, prev, AVOID, lim)[1] == {"right": sc.STALL_CLEAR, "left": sc.STALL_CLEAR}
    c_in["left"] = AVOID.margin_m - 0.01  # left's target inside the margin: resting
    assert sc.avoid_arms(m, targets, prev, AVOID, lim)[1] == {"right": sc.STALL_CLEAR, "left": sc.STALL_INSIDE}
    assert sc.avoid_arms(m, prev, prev, AVOID, lim)[1] == {}  # nothing to follow


def test_teleop_step_latches_hold_on_a_persistent_avoidance_stall(monkeypatch: pytest.MonkeyPatch) -> None:
    """An arm's stall episode starts on a stalled frame with a clear target and
    ends only on a frame without a stall; reaching source_estop_s (the
    backstop's tracked-hold window) from its first clear-target frame latches
    the operator HOLD with the reason, and it is on the status line meanwhile.
    Frames resting against an obstacle (target inside the margin) are shown,
    never start an episode (2x the window of them alone: no HOLD) and never end
    one (alternating clear / inside frames still latch)."""
    import core.teleop_step as ts  # noqa: PLC0415
    from app.main import _safety_status  # noqa: PLC0415

    cfg = load_config(ROOT / "config" / "ubp.yaml")
    sc = replace(build_safety_config(cfg, CYCLE, False, "mock", mode="analytic"), watchdog_thread=False)
    safety = SafetyLayer(_Pub(), sc)
    step = TeleopStep(cfg, safety, mode="analytic", publisher_kind="mock")
    reasons: list[str] = []
    monkeypatch.setattr(safety, "latch_hold", reasons.append)
    clear, inside = {"left": STALL_CLEAR}, {"left": STALL_INSIDE}
    stalled = [clear]
    monkeypatch.setattr(ts, "avoid_arms", lambda m, t, p, c, lim: (dict(t), stalled[0]))
    window = step.source_estop_s
    t = 0.0
    while t < window - CYCLE:
        step._avoid_self_collision({"l_elbow": 1.0}, t)
        t += CYCLE
    assert reasons == [] and step.avoidance_stalled() == clear
    assert _safety_status(safety, step) == " | avoidance stalled: left (target clear)"
    stalled[0] = {}
    step._avoid_self_collision({"l_elbow": 1.0}, t)  # a frame without a stall ends the episode
    t += CYCLE
    stalled[0] = inside  # resting against an obstacle only: shown, no episode
    for _ in range(int(2 * window / CYCLE)):
        step._avoid_self_collision({"l_elbow": 1.0}, t)
        t += CYCLE
    assert reasons == [] and step.avoidance_stalled() == inside
    assert _safety_status(safety, step) == " | avoidance stalled: left (target inside the margin)"
    stalled[0] = {}
    step._avoid_self_collision({"l_elbow": 1.0}, t)
    assert step.avoidance_stalled() == {} and _safety_status(safety, step) == ""
    stalled[0] = clear
    t0 = t = t + CYCLE
    while not reasons:
        step._avoid_self_collision({"l_elbow": 1.0}, t)
        t += CYCLE
        assert t - t0 < window + 2 * CYCLE
    assert t - CYCLE - t0 >= window - 1e-9
    assert reasons[0].startswith("self-collision avoidance kept left at its last command for")
    # Raw clearance flickering around the margin: clear / inside frames alternate.
    reasons.clear()
    stalled[0] = {}
    step._avoid_self_collision({"l_elbow": 1.0}, t)
    t0 = t = t + CYCLE
    n = 0
    while not reasons:
        stalled[0] = (clear, inside)[n % 2]
        step._avoid_self_collision({"l_elbow": 1.0}, t)
        t += CYCLE
        n += 1
        assert t - t0 < window + 2 * CYCLE
    assert t - CYCLE - t0 >= window - 1e-9 and step.avoidance_stalled() in (clear, inside)


def test_avoid_arms_order_and_coverage(synth_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Right, then left, whichever moves more; the second sees the first's
    path from its previous command as extra instances (none when the first
    does not move); an arm without all four position targets is not touched."""
    import core.self_collision as sc  # noqa: PLC0415

    m = CollisionModel.load(synth_path)
    calls: list[tuple[str, int]] = []
    real = sc.track_arm_clear

    def spy(model: CollisionModel, pose: Any, side: str, prev: Any, cfg: Any, limits: Any,
            other_poses: tuple[Any, ...] = (), **kw: Any) -> Any:
        calls.append((side, len(other_poses)))
        return real(model, pose, side, prev, cfg, limits, other_poses, **kw)

    monkeypatch.setattr(sc, "track_arm_clear", spy)
    prev = {j: 0.0 for j in ARMS}
    lim = {j: (-math.pi, math.pi) for j in m.joints}
    sc.avoid_arms(m, {**prev, "l_shoulder_roll": -0.2, "r_shoulder_roll": 0.05}, prev, AVOID, lim)
    assert [s for s, _ in calls] == ["right", "left"] and calls[1][1] >= 1
    calls.clear()
    sc.avoid_arms(m, {**prev, "l_shoulder_roll": -0.2}, prev, AVOID, lim)  # right does not move
    assert calls == [("right", 0), ("left", 0)]
    calls.clear()
    sc.avoid_arms(m, {**prev, "l_shoulder_roll": -0.3}, {}, AVOID, lim)  # no previous command
    assert [s for s, _ in calls] == ["right", "left"]
    calls.clear()
    targets = {j: 0.1 for j in ARMS if j != "l_elbow"}
    out, _stalled = sc.avoid_arms(m, targets, prev, AVOID, lim)
    assert [s for s, _ in calls] == ["right"] and "l_elbow" not in out


def _shuffled(robot: str, seed: int) -> CollisionModel:
    data = json.loads((ROOT / "models" / "collision" / f"{robot}.json").read_text(encoding="utf-8"))
    np.random.default_rng(seed).shuffle(data["capsules"])
    return CollisionModel(data)


@pytest.mark.parametrize("robot", ["ubp", "g1_upperbody", "apollo_upperbody", "booster_t1_upperbody"])
def test_results_do_not_depend_on_the_capsule_order_in_the_json(robot: str) -> None:
    """Capsules are put in a canonical order at load: the same capsules in
    another JSON order give bitwise the same pairs, avoidance and gate."""
    m0, m1 = _model(robot), _shuffled(robot, 3)
    assert m0.pair_label == m1.pair_label
    assert np.array_equal(m0.cap_a, m1.cap_a) and np.array_equal(m0.cap_r, m1.cap_r)
    rng = np.random.default_rng(5)
    cfg = _yaml_avoidance()
    lim = {j: (-2.0, 2.0) for j in m0.joints}
    for _ in range(4):
        prev = {j: float(rng.uniform(-1.2, 1.2)) for j in m0.joints}
        raw = {j: v + float(rng.normal(0.0, 0.4)) for j, v in prev.items()}
        assert avoid_arms(m0, raw, prev, cfg, lim) == avoid_arms(m1, raw, prev, cfg, lim)
        g0, g1 = gate_check(m0, prev, raw, 0.005), gate_check(m1, prev, raw, 0.005)
        assert (g0.held, g0.pose, g0.worst, g0.substeps) == (g1.held, g1.pose, g1.worst, g1.substeps)


@pytest.mark.parametrize("robot", sorted(ROBOTS))
def test_arm_evaluation_matches_pair_clearance_bitwise(robot: str) -> None:
    """_ArmClearance (incremental FK, obstacles placed once, same-arm pairs as
    self-terms): exact evaluations are bitwise CollisionModel.pair_clearance
    of the arm's pairs (at ``sel_pos``); search evaluations agree below near_m
    and are >= near_m elsewhere; the extra instances of the other arm give its
    arm-arm pairs at that pose."""
    m = _model(robot)
    rng = np.random.default_rng(17)
    cfg = _yaml_avoidance()
    for t in range(12):
        side, other = (("right", "left"), ("left", "right"))[t % 2]
        pose = {j: float(rng.uniform(-1.5, 1.5)) for j in m.joints}
        if t >= 8:  # elbow folded: the hand near its own upper arm (self-terms solved)
            pose[f"{side[0]}_elbow"] = 2.6
        extra = {j: float(rng.uniform(-1.5, 1.5)) for j in m.arms[other].joints}
        a = _ArmClearance(m, pose, side, cfg, {}, (extra,))
        q = rng.uniform(-1.5, 1.5, 4)
        if t >= 8:
            q[3] = pose[f"{side[0]}_elbow"]
        sel = m.group_index[side]
        pos = a.sel_pos
        f, c, near_x, ci, cj = a.evaluate(q, exact=True)
        ref = m.fk(a.cur)
        assert all(np.array_equal(getattr(f, k), getattr(ref, k)) for k in ("R", "p", "axis", "anchor"))
        c0, ci0, cj0 = m.pair_clearance(ref, sel)
        assert np.array_equal(c[pos], c0)
        at = {int(x): i for i, x in enumerate(near_x)}  # solved exactly: every pair below BROAD_PHASE_M
        assert {int(pos[k]) for k in np.flatnonzero(c0 < BROAD_PHASE_M)} <= set(at)
        for k in np.flatnonzero(c0 < BROAD_PHASE_M):
            i = at[int(pos[k])]
            assert np.array_equal(ci[i], ci0[k]) and np.array_equal(cj[i], cj0[k])
        ghost = np.setdiff1d(np.arange(a.n_obs), pos)
        obs_sel = sel[pos < a.n_obs]
        arm_arm = m.cap_side[np.where(a.on_i[:len(obs_sel)], m.pair_j[obs_sel], m.pair_i[obs_sel])] != ""
        cx = m.pair_clearance(m.fk({**a.cur, **extra}), obs_sel)[0][arm_arm]
        assert np.array_equal(c[ghost], cx)
        _f, cs, _near, _ci, _cj = a.evaluate(q)
        lo = c < a.near_m
        assert np.array_equal(cs[lo], c[lo]) and np.all(cs[~lo] >= a.near_m)


@pytest.mark.parametrize("robot", sorted(ROBOTS))
def test_tracking_matches_a_plain_full_evaluation(robot: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """The avoidance speedups (incremental FK, narrow exact phase, memoised
    evaluations, stop at a fixed point) leave the result bitwise unchanged:
    same targets and clearances as with every evaluation a full fk +
    pair_clearance."""
    m = _model(robot)
    rng = np.random.default_rng(23)
    cfg = _yaml_avoidance()
    lim = {j: (-2.0, 2.0) for j in m.joints}
    cases = []
    for t in range(10):
        side = ("right", "left")[t % 2]
        pose = {j: float(rng.uniform(-1.2, 1.2)) for j in m.joints}
        prev = None if t % 4 == 0 else {j: v + float(rng.normal(0.0, 0.3)) for j, v in pose.items()}
        cases.append((pose, side, prev))
    fast = [track_arm_clear(m, p, s, pr, cfg, lim) for p, s, pr in cases]

    def plain(self: Any, q: Any, exact: bool = False) -> Any:
        for name, v in zip(self.names, q):
            self.cur[name] = float(v)
        self.evals += 1
        f = self.m.fk(self.cur)
        c, ci, cj = self.m.pair_clearance(f, self.m.group_index["right" if self.names[0][0] == "r" else "left"])
        near = np.flatnonzero(c < BROAD_PHASE_M)
        return f, c, near, ci[near], cj[near]

    monkeypatch.setattr(_ArmClearance, "evaluate", plain)
    for (p, s, pr), (q, info) in zip(cases, fast):
        q_ref, info_ref = track_arm_clear(m, p, s, pr, cfg, lim)
        assert q == q_ref
        assert (info.clearance_in, info.clearance_out, info.changed) == \
            (info_ref.clearance_in, info_ref.clearance_out, info_ref.changed)
        assert info.evaluations <= info_ref.evaluations


@pytest.mark.parametrize("robot", sorted(ROBOTS))
def test_lever_bounds_how_far_a_joint_move_carries_the_arm(robot: str) -> None:
    """path_frac skips sampling on the bound that, along a straight move dq of
    the position joints, no point of the arm's capsule segments travels more
    than sum |dq_j| lever_j (segment points move affinely between the ends),
    and no same-arm pair's clearance changes by more."""
    m = _model(robot)
    rng = np.random.default_rng(31)
    for t in range(16):
        side = ("right", "left")[t % 2]
        arm = m.arms[side]
        caps = np.flatnonzero(m.cap_side == side[0])
        pose = {j: float(rng.uniform(-1.6, 1.6)) for j in m.joints}
        dq = rng.normal(0.0, 0.6, len(arm.ik_joints))
        bound = float(np.abs(dq) @ np.array(arm.lever))
        a0, b0 = m.capsules_world(m.fk(pose))
        for s in np.linspace(0.0, 1.0, 9)[1:]:
            a, b = m.capsules_world(m.fk({**pose, **{j: pose[j] + s * d for j, d in zip(arm.ik_joints, dq)}}))
            travel = max(np.max(np.linalg.norm(a[caps] - a0[caps], axis=1)),
                         np.max(np.linalg.norm(b[caps] - b0[caps], axis=1)))
            assert travel <= s * bound + 1e-12
        # Same-arm pairs (both capsules move): their clearance changes by at most
        # the same bound (joints upstream of both move them rigidly together).
        own = np.flatnonzero((m.cap_side[m.pair_i] == side[0]) & (m.cap_side[m.pair_j] == side[0]))
        if len(own):
            c0 = m.pair_clearance(m.fk(pose), own, near_m=np.inf)[0]
            for s in np.linspace(0.0, 1.0, 9)[1:]:
                c = m.pair_clearance(m.fk({**pose, **{j: pose[j] + s * d for j, d in zip(arm.ik_joints, dq)}}),
                                     own, near_m=np.inf)[0]
                assert np.max(np.abs(c - c0)) <= s * bound + 1e-12


def test_teleop_step_unchanged_where_the_arms_keep_the_margin() -> None:
    """Fixture motion that never comes within margin_m of a collision gives
    bit-identical TeleopStep output with avoidance on and off (both modes)."""
    import tests.test_teleop_step as T  # noqa: PLC0415

    for config, scenario in (("default.yaml", T.pre.SCENARIOS[0]), ("default.yaml", T.pre.SCENARIOS[1])):
        cfg = load_config(ROOT / "config" / config)
        off = copy.deepcopy(cfg)
        off["self_collision"]["avoidance"]["enabled"] = False
        a = T._run_teleop_step(cfg, scenario)
        b = T._run_teleop_step(off, scenario)
        assert a["records"] == b["records"], scenario[0]
        m = _model("ubp")
        margin = cfg["self_collision"]["avoidance"]["margin_m"]
        raws = [r["raw"] for r in a["records"] if r["raw"]]
        assert raws and min(min(m.group_clearance(r).values()) for r in raws) >= margin


# ---------------------------------------------------------------- backstop
class _Pub:
    def __init__(self) -> None:
        self.sent: list[dict[str, float]] = []

    def start(self) -> None: ...
    def stop(self) -> None: ...

    def set_target(self, c: JointCommand) -> None:
        self.sent.append(dict(c.positions))


ARMS = ("r_shoulder_pitch", "r_shoulder_roll", "r_shoulder_yaw", "r_elbow",
        "l_shoulder_pitch", "l_shoulder_roll", "l_shoulder_yaw", "l_elbow")


def _gate_layer(path: Path, check_first_pose: bool = True,
                **kw: Any) -> tuple[SafetyLayer, _Pub, list[float]]:
    t = [0.0]
    pub = _Pub()
    args: dict[str, Any] = {"safe_pose": {j: 0.0 for j in ARMS}, **kw}
    cfg = SafetyConfig(watchdog_thread=False, allow_without_deadman=True, cycle_dt_s=CYCLE,
                       max_output_velocity_rad_s=None,
                       self_collision=SelfCollisionGateConfig(
                           robot="synthetic", model_path=str(path), tolerance_m=0.005,
                           check_first_pose=check_first_pose),
                       **args)
    return SafetyLayer(pub, cfg, None, clock=lambda: t[0]), pub, t


def _send(s: SafetyLayer, t: list[float], pose: dict[str, float], conf: float = 1.0) -> bool:
    t[0] += CYCLE
    return s.update(JointCommand(t[0], {**{j: 0.0 for j in ARMS}, **pose}, t[0]), mean_confidence=conf)


def test_gate_holds_a_worsening_arm_only(synth_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.WARNING)
    m = CollisionModel.load(synth_path)
    c = lambda roll: m.group_clearance({"r_shoulder_roll": roll})["right"]  # noqa: E731
    assert c(0.31) > c(0.33) > c(0.36) > c(0.38) > -0.14 and c(0.33) < -0.005
    s, pub, t = _gate_layer(synth_path, check_first_pose=False)  # starts inside on purpose
    assert _send(s, t, {"r_shoulder_roll": 0.33})  # first command: nothing sent before, not gated
    assert pub.sent[-1]["r_shoulder_roll"] == 0.33 and s.collision_held() == ()
    # deeper: right held, left moves; not tracked -> TeleopStep resyncs from the sent pose
    assert not _send(s, t, {"r_shoulder_roll": 0.38, "l_shoulder_roll": -0.2})
    assert pub.sent[-1]["r_shoulder_roll"] == 0.33 and pub.sent[-1]["l_shoulder_roll"] == -0.2
    assert s.collision_held() == ("right",)
    _send(s, t, {"r_shoulder_roll": 0.36, "l_shoulder_roll": -0.3})  # still deeper than 0.33: held
    assert pub.sent[-1]["r_shoulder_roll"] == 0.33 and pub.sent[-1]["l_shoulder_roll"] == -0.3
    starts = [r for r in caplog.records if "self-collision backstop: holding right" in r.getMessage()]
    assert len(starts) == 1  # once per episode
    assert _send(s, t, {"r_shoulder_roll": 0.31})  # less deep: allowed, tracked again
    assert pub.sent[-1]["r_shoulder_roll"] == 0.31 and s.collision_held() == ()
    assert any("right released after 2" in r.getMessage() for r in caplog.records)
    assert all(math.isfinite(v) for p in pub.sent for v in p.values())


def test_gate_allows_shallow_contact_and_free_motion(synth_path: Path) -> None:
    m = CollisionModel.load(synth_path)
    s, pub, t = _gate_layer(synth_path)
    _send(s, t, {"r_shoulder_roll": 0.3})
    # find a roll that penetrates less than the tolerance (5 mm) and is worse
    roll = next(r for r in np.linspace(0.3, 1.5, 2000)
                if m.group_clearance({"r_shoulder_roll": float(r)})["right"] < -0.004)
    _send(s, t, {"r_shoulder_roll": float(roll)})
    assert pub.sent[-1]["r_shoulder_roll"] == float(roll)  # within tolerance: passes
    _send(s, t, {"r_shoulder_roll": 0.0, "r_elbow": 1.0})
    assert pub.sent[-1]["r_elbow"] == 1.0 and s.collision_held() == ()


def test_gate_arm_vs_arm_holds_both_movers(synth_path: Path) -> None:
    m = CollisionModel.load(synth_path)
    s, pub, t = _gate_layer(synth_path)
    _send(s, t, {})
    # both arms swung forward and inward until they cross in front of the torso
    pose = {"r_shoulder_pitch": -1.5, "r_shoulder_yaw": 0.0, "r_elbow": 0.0,
            "l_shoulder_pitch": -1.5, "r_shoulder_roll": 0.9, "l_shoulder_roll": -0.9}
    assert m.labelled_clearance(pose)["r_hand-l_hand"] < -0.005 or \
        min(v for k, v in m.labelled_clearance(pose).items() if "-l_" in k) < -0.005
    _send(s, t, pose)
    assert set(s.collision_held()) == {"right", "left"}
    assert all(pub.sent[-1][j] == pub.sent[-2][j] for j in ARMS)


def test_gate_does_not_touch_estop_or_nonfinite_holds(synth_path: Path) -> None:
    s, pub, t = _gate_layer(synth_path, check_first_pose=False)  # starts inside on purpose
    _send(s, t, {"r_shoulder_roll": 0.36})
    n = len(pub.sent)
    s.trigger_estop("test")
    _send(s, t, {"r_shoulder_roll": 0.38})
    assert pub.sent[n:] == [pub.sent[n - 1]]  # E-stop re-sends the held pose, ungated
    s2, pub2, t2 = _gate_layer(synth_path)
    _send(s2, t2, {"r_shoulder_roll": 0.2})
    _send(s2, t2, {"r_shoulder_roll": math.nan})
    assert pub2.sent[-1] == pub2.sent[-2]


def test_gate_d8_ramp_out_of_contact_passes_and_a_penetrating_safe_pose_is_refused(
    synth_path: Path,
) -> None:
    with pytest.raises(ValueError, match="safe_pose penetrates"):
        _gate_layer(synth_path, safe_pose={"r_shoulder_roll": 0.4})
    # A ramp from a penetrating pose toward the (clear) safe_pose only reduces
    # the depth: it passes to the end.
    s, pub, t = _gate_layer(synth_path, check_first_pose=False, loss_grace_period_s=0.0,
                            ramp_to_safe_s=0.2)
    _send(s, t, {"r_shoulder_roll": 0.36})
    for _ in range(12):
        _send(s, t, {"r_shoulder_roll": 0.36}, conf=0.0)
    assert pub.sent[-1]["r_shoulder_roll"] == pytest.approx(0.0)
    assert s.collision_held() == ()


def test_gate_stops_a_d8_ramp_whose_path_goes_deeper(tmp_path: Path) -> None:
    # safe_pose on the far side of the torso: the ramp's straight joint path
    # drives the forearm deeper, the gate holds it there and the D8 rule's
    # source-loss E-stop (TeleopStep) ends the episode; the sent pose never
    # gets deeper than where the ramp started.
    data = _synthetic()
    p = tmp_path / "synthetic.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    m = CollisionModel.load(p)
    s, pub, t = _gate_layer(p, check_first_pose=False, loss_grace_period_s=0.0, ramp_to_safe_s=0.3,
                            safe_pose={**{j: 0.0 for j in ARMS}, "r_shoulder_pitch": 0.0})
    start = {"r_shoulder_roll": 0.33}
    _send(s, t, start)
    c0 = m.group_clearance(pub.sent[-1])["right"]
    s._cfg = replace(s._cfg, safe_pose={**s._cfg.safe_pose, "r_shoulder_roll": 0.6})
    for _ in range(15):
        _send(s, t, start, conf=0.0)
    assert s.debug_state()["ramping"]
    assert all(m.group_clearance(p_)["right"] >= c0 - 1e-12 for p_ in pub.sent)
    assert s.collision_held() == ("right",)


def test_build_safety_config_requires_a_model_for_hardware() -> None:
    cfg = load_config(ROOT / "config" / "ubp.yaml")
    sc = build_safety_config(cfg, CYCLE, True, "dynamixel")
    assert sc.self_collision is not None and sc.self_collision.robot == "ubp"
    assert build_safety_config(cfg, CYCLE, False, "mock").self_collision is None
    assert build_safety_config(cfg, CYCLE, False, "mock", mode="numik").self_collision.robot == \
        "upperbody_sim"
    bad = copy.deepcopy(cfg)
    del bad["self_collision"]["models"]["ubp"]
    for kind in ("dynamixel", "udp"):
        with pytest.raises(ValueError, match="self-collision backstop is required"):
            build_safety_config(bad, CYCLE, True, kind)
    bad["publisher"]["mujoco"]["model_path"] = "./models/ubp.xml"
    assert build_safety_config(bad, CYCLE, False, "mujoco").self_collision is None  # sim: allowed
    none = copy.deepcopy(cfg)
    del none["self_collision"]
    with pytest.raises(ValueError, match="self-collision backstop is required"):
        build_safety_config(none, CYCLE, True, "dynamixel")


@pytest.mark.parametrize("name, kind", [
    ("ubp.yaml", "dynamixel"), ("bench_first_teleop.yaml", "dynamixel"), ("default.yaml", "dynamixel"),
    ("loose_visibility.yaml", "dynamixel"), ("g1.yaml", "mujoco"), ("apollo.yaml", "mujoco"),
    ("booster_t1.yaml", "mujoco"),
])
def test_shipped_safe_poses_are_collision_free(name: str, kind: str) -> None:
    cfg = load_config(ROOT / "config" / name)
    sc = build_safety_config(cfg, CYCLE, kind != "mujoco", kind)
    assert sc.self_collision is not None
    SafetyLayer(_Pub(), sc)  # refuses a penetrating safe_pose
    m = CollisionModel.load(ROOT / sc.self_collision.model_path)
    assert min(m.group_clearance(sc.safe_pose).values()) >= 0.0, name


def test_teleop_step_refuses_a_backstop_without_avoidance() -> None:
    # C++ ControlPipeline::check_backstop_avoidance (both constructors): the
    # backstop alone holds arms at contact, so it needs the avoidance; refused
    # even for a sim (SelfCollision.YamlPipelineRefusesABackstopWithoutAvoidance).
    cfg = load_config(ROOT / "config" / "default.yaml")
    off = copy.deepcopy(cfg)
    off["self_collision"]["avoidance"]["enabled"] = False
    sc = replace(build_safety_config(off, CYCLE, False, "mock", mode="analytic"), watchdog_thread=False)
    assert sc.self_collision is not None  # the sim config itself is accepted
    with pytest.raises(ValueError, match="no self-collision avoidance is set"):
        TeleopStep(off, SafetyLayer(_Pub(), sc), mode="analytic", publisher_kind="mock")
    TeleopStep(cfg, SafetyLayer(_Pub(), sc), mode="analytic", publisher_kind="mock")
    ungated = replace(sc, self_collision=None)
    TeleopStep(off, SafetyLayer(_Pub(), ungated), mode="analytic", publisher_kind="mock")


def test_teleop_step_refuses_a_backstop_on_another_robot() -> None:
    pytest.importorskip("mujoco")  # Mode N builds the robot model
    cfg = load_config(ROOT / "config" / "ubp.yaml")
    sc = replace(build_safety_config(cfg, CYCLE, False, "mock", mode="analytic"), watchdog_thread=False)
    with pytest.raises(ValueError, match="backstop checks robot 'ubp'"):
        TeleopStep(cfg, SafetyLayer(_Pub(), sc), mode="numik", publisher_kind="mock")
    assert build_avoidance(cfg, "ubp") is not None
    off = copy.deepcopy(cfg)
    off["self_collision"]["avoidance"]["enabled"] = False
    assert build_avoidance(off, "ubp") is None
