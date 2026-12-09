"""Pure functions of tools/collision/probe_mesh_distance.py (WP3-M probe) on synthetic
geometry with known distance and gradient. Fast; no robot model is loaded."""

from __future__ import annotations

import math

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from tools.collision.probe_mesh_distance import (  # noqa: E402
    build_probe,
    central_diff,
    classify_agreement,
    cosine,
    distance_gradient,
    hull_faces_from_graph,
    min_point_distance,
    nearest_distance,
    sample_configs,
    support_lower_bound,
)

L, D, R1, R2 = 0.4, 0.5, 0.05, 0.08  # arm length, fixed centre x, radii

XML = f"""
<mujoco>
  <asset>
    <mesh name="cube" vertex="-.05 -.05 -.05  .05 -.05 -.05  -.05 .05 -.05  .05 .05 -.05
                              -.05 -.05 .05  .05 -.05 .05  -.05 .05 .05  .05 .05 .05  0 0 0"/>
  </asset>
  <worldbody>
    <geom name="fixed_sphere" type="sphere" size="{R2}" pos="{D} 0 0"/>
    <geom name="fixed_box" type="box" size=".05 .05 .05" pos="0 0 -1"/>
    <geom name="fixed_cube" type="mesh" mesh="cube" pos="0 0 -1"/>
    <body name="arm">
      <joint name="q" type="hinge" axis="0 0 1"/>
      <geom name="arm_sphere" type="sphere" size="{R1}" pos="{L} 0 0"/>
      <geom name="arm_capsule" type="capsule" size=".02" fromto="0 0 -.5 0 0 -.6"/>
    </body>
  </worldbody>
</mujoco>
"""


def _model():
    m = mujoco.MjModel.from_xml_string(XML)
    return m, mujoco.MjData(m)


def _sphere_truth(q: float) -> tuple[float, float]:
    c = np.array([L * math.cos(q), L * math.sin(q), 0.0])
    v = c - np.array([D, 0.0, 0.0])
    dist = float(np.linalg.norm(v)) - R1 - R2
    dc = np.array([-L * math.sin(q), L * math.cos(q), 0.0])
    return dist, float(v @ dc / np.linalg.norm(v))


def _gradient_from_mujoco(m, d, q: float, g1: str, g2: str) -> tuple[float, np.ndarray | None]:
    d.qpos[0] = q
    mujoco.mj_kinematics(m, d)
    mujoco.mj_comPos(m, d)
    i1, i2 = m.geom(g1).id, m.geom(g2).id
    ft = np.zeros(6)
    dist = mujoco.mj_geomDistance(m, d, i1, i2, 10.0, ft)
    J = []
    for g, p in ((i1, ft[:3]), (i2, ft[3:])):
        jac = np.zeros((3, m.nv))
        mujoco.mj_jac(m, d, jac, None, p, int(m.geom_bodyid[g]))
        J.append(jac)
    return dist, distance_gradient(dist, ft[:3], ft[3:], J[0], J[1])


@pytest.mark.parametrize("q", [0.9, 0.5, 0.1, 0.05])  # 0.1 / 0.05: penetrating
def test_sphere_distance_and_gradient_match_closed_form(q: float) -> None:
    m, d = _model()
    want_d, want_g = _sphere_truth(q)
    for g1, g2, sign in (("arm_sphere", "fixed_sphere", 1.0), ("fixed_sphere", "arm_sphere", 1.0)):
        dist, g = _gradient_from_mujoco(m, d, q, g1, g2)
        assert dist == pytest.approx(want_d, abs=1e-6)
        assert g is not None
        assert g[0] == pytest.approx(sign * want_g, rel=1e-4, abs=1e-6)
    assert (want_d < 0) == (q < 0.18)  # both regimes covered


def test_gradient_matches_central_difference() -> None:
    m, d = _model()

    def f(qv: np.ndarray) -> float:
        d.qpos[0] = qv[0]
        mujoco.mj_kinematics(m, d)
        return float(mujoco.mj_geomDistance(m, d, m.geom("arm_sphere").id, m.geom("fixed_sphere").id, 10.0, None))

    for q in (0.7, 0.1):
        _, g = _gradient_from_mujoco(m, d, q, "arm_sphere", "fixed_sphere")
        c, fw, bw = central_diff(f, np.array([q]), 1e-5)
        assert cosine(g, c) == pytest.approx(1.0, abs=1e-9)
        assert c[0] == pytest.approx(g[0], rel=1e-5)
        assert abs(fw[0] - bw[0]) < 1e-3


def test_capsule_box_and_mesh_hull_distance() -> None:
    # vertical capsule z in [-0.6, -0.5] (r 0.02) above box / cube top face z = -0.95
    m, d = _model()
    mujoco.mj_kinematics(m, d)
    cap = m.geom("arm_capsule").id
    for other in ("fixed_box", "fixed_cube"):
        dist = mujoco.mj_geomDistance(m, d, cap, m.geom(other).id, 10.0, None)
        assert dist == pytest.approx(0.95 - 0.6 - 0.02, abs=1e-6)


def test_distance_gradient_without_normal_is_none() -> None:
    p = np.zeros(3)
    J = np.eye(3)
    assert distance_gradient(0.0, p, p, J, J) is None
    g = distance_gradient(-0.01, np.array([0.01, 0, 0]), np.zeros(3), np.zeros((3, 1)), np.array([[1.0], [0], [0]]))
    # to - from = (-0.01, 0, 0) = d * n -> n = +x; moving "to" along +x increases d
    assert g is not None and g[0] == pytest.approx(1.0)


def test_hull_faces_from_graph_cube() -> None:
    m, _ = _model()
    mi = m.mesh("cube").id
    assert m.mesh_graphadr[mi] >= 0  # contype = 1 by default -> hull built
    f = hull_faces_from_graph(m.mesh_graph, int(m.mesh_graphadr[mi]))
    v = m.mesh_vert[m.mesh_vertadr[mi]:m.mesh_vertadr[mi] + m.mesh_vertnum[mi]]
    assert f.shape == (12, 3)  # 6 square faces, the inner vertex is not on the hull
    assert np.allclose(np.abs(v[np.unique(f)] - v.mean(0)), 0.05, atol=1e-6)


def test_nearest_distance_matches_brute_force() -> None:
    rng = np.random.default_rng(3)
    ref = rng.random((800, 3)) * 0.3
    query = rng.random((300, 3)) * 0.5 - 0.1  # some queries far outside the ref cloud
    want = np.linalg.norm(query[:, None] - ref[None], axis=2).min(1)
    assert np.allclose(nearest_distance(query, ref, cell=0.02), want)


def test_support_lower_bound_is_exact_along_the_true_axis_and_below_otherwise() -> None:
    cube = np.array([(x, y, z) for x in (-0.05, 0.05) for y in (-0.05, 0.05) for z in (-0.05, 0.05)])
    A, B = cube, cube + np.array([0.3, 0.0, 0.0])
    assert support_lower_bound(A, B, np.array([0.05, 0, 0]), np.array([0.25, 0, 0])) == pytest.approx(0.2)
    tilted = support_lower_bound(A, B, np.zeros(3), np.array([1.0, 0.3, 0.0]))
    assert tilted < 0.2
    assert math.isnan(support_lower_bound(A, B, np.zeros(3), np.zeros(3)))


def test_min_point_distance_cutoff() -> None:
    rng = np.random.default_rng(5)
    A = rng.random((400, 3)) * 0.2
    B = rng.random((500, 3)) * 0.2 + np.array([0.25, 0.0, 0.0])
    want = float(np.linalg.norm(A[:, None] - B[None], axis=2).min())
    assert min_point_distance(A, B) == pytest.approx(want)
    assert min_point_distance(A, B, cutoff=0.11) == pytest.approx(want)  # want < cutoff: exact
    assert min_point_distance(A, B + 1.0, cutoff=0.11) >= 0.11


def test_classify_agreement_counts() -> None:
    cap = np.array([0.020, 0.000, -0.010, 0.016, 0.030])
    mesh = np.array([0.025, -0.008, 0.002, -0.001, 0.0305])
    r = classify_agreement(cap, mesh)
    assert r["n"] == 5
    assert r["g34_ok"] == 3  # rows 1 and 3 exceed mesh + 1 mm
    assert r["cap_pass_mesh_pen_tol"] == 1  # row 1
    assert r["cap_margin_mesh_pen"] == 1  # row 3
    assert r["cap_clear_mesh_pen"] == 2
    assert r["cap_hold_mesh_clear"] == 1  # row 2
    assert r["cap_hold_mesh_margin"] == 0


def test_sample_configs_deterministic_and_inside_limits() -> None:
    lo, hi = np.array([-1.0, 0.0, 2.0]), np.array([1.0, 0.5, 2.5])
    a, b = sample_configs(lo, hi, 50, 7), sample_configs(lo, hi, 50, 7)
    assert np.array_equal(a, b)
    assert np.all(a >= lo) and np.all(a <= hi)
    assert not np.array_equal(a, sample_configs(lo, hi, 50, 8))


@pytest.mark.parametrize("robot", ["ubp", "upperbody_sim", "nope"])
def test_frozen_and_unknown_robots_refused(robot: str) -> None:
    with pytest.raises(SystemExit):
        build_probe(robot)
