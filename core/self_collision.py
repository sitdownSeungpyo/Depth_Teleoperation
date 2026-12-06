"""Arm self-collision: capsule model on a pure-numpy kinematic chain.

One implementation for the whole pipeline (no MuJoCo at runtime, portable to C++):

* :class:`CollisionModel` — loaded from ``models/collision/<robot>.json``
  (generated from the robot's MJCF by ``tools/models/export_collision_model.py``):
  the body tree with one hinge per jointed body (canonical joint names,
  ``core/types.py``), and capsules (segment endpoints in a body frame + radius)
  for the torso / pelvis / head and, per arm, the upper arm, forearm and hand.
  :meth:`CollisionModel.fk` is MuJoCo's forward kinematics for hinge joints
  (``tests/test_self_collision.py`` pins it to ``mj_kinematics`` to 1e-9).
* Signed clearance (segment distance - radii; < 0 = penetration) of every
  checked pair: each arm capsule vs every torso / pelvis / head capsule, and
  every right-arm capsule vs every left-arm capsule, and per arm the
  model's explicit list of non-adjacent same-arm body pairs (``self_pairs``,
  e.g. hand vs own upper arm; after all other pairs). Shoulder links that sit
  on the torso are not in the model (always touching it); a shoulder housing
  clear of the torso (ubp's) is an upper-arm capsule.
* :func:`track_arm_clear` — IK-side avoidance of one arm's position joints
  (shoulder pitch / roll / yaw, elbow): raw targets that keep a margin, and
  whose straight joint path from the previous command stays out of contact,
  pass unchanged; otherwise the arm moves from its previous command toward
  them while keeping the margin (sliding along the obstacle), as far as that
  straight path stays clear, or — with no usable previous command —
  :func:`push_arm_clear` moves the raw targets out with the least elbow +
  wrist displacement. Bounded iterations, deterministic; never returns less
  clearance than min(raw targets', margin, previous command's).
* :func:`avoid_arms` — both arms in turn (TeleopStep): the second keeps clear
  of the first arm along the first arm's whole path this frame.
* :class:`SelfCollisionGateConfig` and :func:`gate_check` — the SafetyLayer
  backstop (core/safety.py holds every group that moves a capsule pair whose
  penetration the next pose makes worse than the last sent pose's, per pair,
  along the interpolated joint path).

Joints missing from a pose are taken at the model's rest value (``qpos0``):
e.g. Mode N never commands the wrists, which then stay at their rest pose.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from numpy.typing import NDArray

FORMAT = "itu-self-collision/1"

BODY_GROUPS = ("torso", "pelvis", "head")
ARM_SEGMENTS = ("upper", "forearm", "hand")
SIDE_PREFIX = {"right": "r", "left": "l"}
# Gate / avoidance groups: the joints that move a capsule. "head" = neck / head
# joints (ubp, upperbody_sim); torso and pelvis capsules move with no joint.
GROUPS = ("right", "left", "head")
IK_JOINTS = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow")

_EPS = 1e-12
REPO_ROOT = Path(__file__).resolve().parents[1]
# Lowest avoidance margin: a negative margin accepts that much overlap of the
# capsules, which cover the real geometry with some overshoot (fit statistics
# in each model JSON); never more than this.
MIN_MARGIN_M = -0.03
# Broad phase: a capsule pair whose bounding spheres are this far apart is not
# evaluated; its clearance is reported as the sphere distance (a lower bound,
# >= this value). Must exceed every margin used (AvoidanceConfig checks).
BROAD_PHASE_M = 0.1
# Avoidance broad phase: capsules of a body are grouped into clusters of at
# most this many (split along the longest axis of their midpoints), each with
# a bounding sphere around its capsules' spheres.
CLUSTER_SIZE = 8
# Gate (SafetyLayer backstop): largest tolerance_m accepted for a non-sim
# publisher (self_collision_gate_config refuses more).
MAX_HW_GATE_TOLERANCE_M = 0.02
# Avoidance: largest avoidance.max_iters accepted for a non-sim publisher
# (self_collision_gate_config refuses more, and less than 1). The cost grows with it: host p99
# per frame, both arms deep, ubp 0.37 ms at 6 / 1.9 ms at 50, g1_upperbody
# 37.8 ms at 50 (cpp/HANDOFF.md; target PC not measured).
MAX_HW_AVOID_ITERS = 20
# Gate path check: a pose change whose largest capsule-endpoint displacement
# exceeds gate_step_m (half the smallest combined radius of any pair) is also
# checked at ceil(displacement / gate_step_m) evenly spaced joint-space sub-poses,
# at most this many (endpoint included).
GATE_MAX_SUBSTEPS = 8
# Deep regime of a pair: clearance < -DEEP_FRACTION x combined radius (the
# segment axes are closer than half the combined radius). There the signed
# clearance saturates at -(r_i + r_j) and is not monotone in the depth, so the
# gate also counts a longer overlap or an axis crossing as worse.
DEEP_FRACTION = 0.5
_GATE_EPS_C = 1e-9  # m: clearance decrease counted as worse
_GATE_EPS_L = 1e-7  # m: overlap length increase counted as worse
_OVERLAP_BISECTIONS = 30


def resolve_model_path(path: str | Path) -> Path:
    """A collision model path from the config: relative paths are resolved
    against the repository root (not the working directory)."""
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def joint_group(joint: str) -> str | None:
    """The group a canonical joint belongs to (None: no group, e.g. torso_yaw)."""
    if joint.startswith("r_"):
        return "right"
    if joint.startswith("l_"):
        return "left"
    if joint in ("neck_yaw", "head_pitch"):
        return "head"
    return None


def quat_to_mat(q: NDArray[np.float64]) -> NDArray[np.float64]:
    """Rotation matrix of a (w, x, y, z) quaternion (normalised first)."""
    w, x, y, z = np.asarray(q, dtype=np.float64) / float(np.linalg.norm(q))
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def axis_angle(axis: NDArray[np.float64], angle: float) -> NDArray[np.float64]:
    """Rotation by ``angle`` about the unit ``axis`` (Rodrigues)."""
    x, y, z = axis
    c, s = math.cos(angle), math.sin(angle)
    t = 1.0 - c
    return np.array([
        [c + x * x * t, x * y * t - z * s, x * z * t + y * s],
        [y * x * t + z * s, c + y * y * t, y * z * t - x * s],
        [z * x * t - y * s, z * y * t + x * s, c + z * z * t],
    ])


def segment_closest(
    p1: NDArray[np.float64], q1: NDArray[np.float64],
    p2: NDArray[np.float64], q2: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Closest points between segments [p1, q1] and [p2, q2], row-wise (N x 3).

    Returns (distance (N,), point on segment 1, point on segment 2). Ericson,
    Real-Time Collision Detection §5.1.9; degenerate (zero-length) segments
    are points."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a = np.einsum("ij,ij->i", d1, d1)
    e = np.einsum("ij,ij->i", d2, d2)
    f = np.einsum("ij,ij->i", d2, r)
    c = np.einsum("ij,ij->i", d1, r)
    b = np.einsum("ij,ij->i", d1, d2)
    pt1, pt2 = a <= _EPS, e <= _EPS
    a_s, e_s = np.where(pt1, 1.0, a), np.where(pt2, 1.0, e)
    denom = a * e - b * b  # = a e sin^2(angle)
    skew = denom > 1e-12 * a * e
    # General case: s from the infinite-line solution (0 for parallel lines).
    s = np.where(skew, np.clip((b * f - c * e) / np.where(skew, denom, 1.0), 0.0, 1.0), 0.0)
    t = (b * s + f) / e_s
    s = np.where(t < 0.0, np.clip(-c / a_s, 0.0, 1.0), np.where(t > 1.0, np.clip((b - c) / a_s, 0.0, 1.0), s))
    t = np.clip(t, 0.0, 1.0)
    # Degenerate segments.
    s = np.where(pt1, 0.0, np.where(pt2, np.clip(-c / a_s, 0.0, 1.0), s))
    t = np.where(pt2, 0.0, np.where(pt1, np.clip(f / e_s, 0.0, 1.0), t))
    c1 = p1 + s[:, None] * d1
    c2 = p2 + t[:, None] * d2
    return np.linalg.norm(c1 - c2, axis=1), c1, c2


@dataclass(frozen=True)
class SelfCollisionGateConfig:
    """SafetyLayer self-collision backstop (core/safety.py).

    ``model_path``: collision model JSON of the robot the publisher drives
    (``robot``, a model file stem; the JSON's ``robot`` must match). ``tolerance_m``:
    penetration depth below which a pose counts as colliding (clearance <
    -tolerance_m). ``inflation_m``: added to every capsule radius.
    ``verify_source``: refuse a model whose ``source.sha256_lf`` does not match
    its source model file (set for non-sim publishers). ``check_first_pose``:
    with no pose feedback (mock / sim publishers without one), the first pose
    that would be sent is the start reference SafetyLayer checks (refuses to
    arm if it penetrates), as hardware checks its feedback. On by default
    (build_safety_config sets it too); False only for unit tests that start a
    gate inside the model on purpose."""

    robot: str
    model_path: str
    tolerance_m: float
    inflation_m: float = 0.0
    verify_source: bool = False
    check_first_pose: bool = True

    def __post_init__(self) -> None:
        if not (math.isfinite(self.tolerance_m) and self.tolerance_m >= 0.0):
            raise ValueError(f"self_collision.gate.tolerance_m must be finite and >= 0, "
                             f"got {self.tolerance_m!r}")
        if not (math.isfinite(self.inflation_m) and self.inflation_m >= 0.0):
            raise ValueError(f"self_collision.inflation_m must be finite and >= 0, "
                             f"got {self.inflation_m!r}")


@dataclass(frozen=True)
class AvoidanceConfig:
    """IK-side avoidance (:func:`push_arm_clear`), see config/self_collision.yaml."""

    margin_m: float
    max_iters: int
    damping_m: float
    max_step_rad: float

    def __post_init__(self) -> None:
        # Negative = an allowed overlap of the (conservative, covering) capsules.
        if not (math.isfinite(self.margin_m) and MIN_MARGIN_M <= self.margin_m < BROAD_PHASE_M):
            raise ValueError(f"self_collision.avoidance.margin_m must be in [{MIN_MARGIN_M}, "
                             f"{BROAD_PHASE_M}), got {self.margin_m!r}")
        if not 0 <= self.max_iters <= 50:
            raise ValueError(f"self_collision.avoidance.max_iters must be in [0, 50], got {self.max_iters!r}")
        if not (math.isfinite(self.damping_m) and self.damping_m > 0.0):
            raise ValueError(f"self_collision.avoidance.damping_m must be finite and > 0, "
                             f"got {self.damping_m!r}")
        if not (math.isfinite(self.max_step_rad) and 0.0 < self.max_step_rad <= math.pi):
            raise ValueError(f"self_collision.avoidance.max_step_rad must be in (0, pi], "
                             f"got {self.max_step_rad!r}")


@dataclass
class Frames:
    """World pose of every body + world joint axis / anchor (FK output)."""

    R: NDArray[np.float64]  # (nb, 3, 3)
    p: NDArray[np.float64]  # (nb, 3)
    axis: NDArray[np.float64]  # (nb, 3) world joint axis (0 for bodies without joint)
    anchor: NDArray[np.float64]  # (nb, 3) world joint anchor


@dataclass(frozen=True)
class ArmSpec:
    joints: tuple[str, ...]  # every canonical joint of the arm (base -> tip)
    ik_joints: tuple[str, ...]  # the position joints avoidance may move
    elbow_body: int
    wrist_body: int
    bodies: tuple[int, ...] = ()  # bodies the ik_joints move (parent first)
    # Per ik joint: a bound (any configuration) on the distance from its axis
    # to any point of the arm's capsule segments it moves (link lengths).
    lever: tuple[float, ...] = ()


class CollisionModel:
    """Capsule self-collision model of one robot (see module docstring)."""

    def __init__(self, data: Mapping[str, Any], inflation_m: float = 0.0) -> None:
        if data.get("format") != FORMAT:
            raise ValueError(f"collision model format {data.get('format')!r} != {FORMAT!r}")
        if not (math.isfinite(inflation_m) and inflation_m >= 0.0):
            raise ValueError(f"capsule inflation must be finite and >= 0, got {inflation_m!r}")
        self.robot = str(data["robot"])
        self.source: dict[str, Any] = dict(data.get("source") or {})
        bodies = data["bodies"]
        self.body_names = [str(b["name"]) for b in bodies]
        index = {n: i for i, n in enumerate(self.body_names)}
        if len(index) != len(bodies):
            raise ValueError("collision model: duplicate body names")
        nb = len(bodies)
        self._parent = np.full(nb, -1, dtype=int)
        self._pos = np.zeros((nb, 3))
        self._R0 = np.zeros((nb, 3, 3))
        self._jname: list[str | None] = [None] * nb
        self._jaxis = np.zeros((nb, 3))
        self._jpos = np.zeros((nb, 3))
        self._jq0 = np.zeros(nb)
        self.joint_body: dict[str, int] = {}
        for i, b in enumerate(bodies):
            parent = b.get("parent")
            if parent is not None:
                if parent not in index or index[parent] >= i:
                    raise ValueError(f"collision model: body {b['name']!r} must follow its parent")
                self._parent[i] = index[parent]
            self._pos[i] = _vec(b["pos"], 3, f"body {b['name']} pos")
            self._R0[i] = quat_to_mat(_vec(b["quat"], 4, f"body {b['name']} quat"))
            j = b.get("joint")
            if j is not None:
                name = str(j["name"])
                axis = _vec(j["axis"], 3, f"joint {name} axis")
                n = float(np.linalg.norm(axis))
                if abs(n - 1.0) > 1e-6:
                    raise ValueError(f"collision model: joint {name} axis is not a unit vector")
                if name in self.joint_body:
                    raise ValueError(f"collision model: joint {name} appears twice")
                self._jname[i] = name
                self._jaxis[i] = axis / n
                self._jpos[i] = _vec(j["pos"], 3, f"joint {name} pos")
                self._jq0[i] = float(j["qpos0"])
                self.joint_body[name] = i
        self._moved: dict[frozenset[str], tuple[int, ...]] = {}
        self._arm_layout: dict[tuple[str, int], tuple[Any, ...]] = {}  # _ArmClearance
        # Bodies whose joint moves body i (i itself included), base -> tip.
        self._chain: list[tuple[int, ...]] = []
        for i in range(nb):
            chain, k = [], i
            while k >= 0:
                if self._jname[k] is not None:
                    chain.append(k)
                k = int(self._parent[k])
            self._chain.append(tuple(reversed(chain)))

        # Canonical capsule order (group, body, then the whole entry): the same
        # capsules in another JSON order give bitwise the same pairs, avoidance
        # rows and gate tie-breaks.
        caps = sorted(data["capsules"], key=lambda c: (
            str(c.get("group")), str(c.get("body")), json.dumps(c, sort_keys=True, default=str)))
        self.cap_label = [str(c["group"]) for c in caps]
        self.cap_body = np.array([index[str(c["body"])] for c in caps], dtype=int)
        self.cap_a = np.array([_vec(c["a"], 3, "capsule a") for c in caps])
        self.cap_b = np.array([_vec(c["b"], 3, "capsule b") for c in caps])
        self.cap_r = np.array([float(c["radius"]) for c in caps]) + float(inflation_m)
        if not np.all(np.isfinite(self.cap_r)) or np.any(self.cap_r <= 0.0):
            raise ValueError("collision model: capsule radii must be finite and > 0")
        arm_caps: dict[str, list[int]] = {"r": [], "l": []}
        body_caps: list[int] = []
        for ci, label in enumerate(self.cap_label):
            if label in BODY_GROUPS:
                body_caps.append(ci)
            elif label[:2] in ("r_", "l_") and label[2:] in ARM_SEGMENTS:
                arm_caps[label[0]].append(ci)
            else:
                raise ValueError(f"collision model: unknown capsule group {label!r}")
        if not arm_caps["r"] or not arm_caps["l"] or not body_caps:
            raise ValueError("collision model needs capsules for both arms and the body")
        pairs = [(a, b) for p in ("r", "l") for a in arm_caps[p] for b in body_caps]
        pairs += [(a, b) for a in arm_caps["r"] for b in arm_caps["l"]]
        # Same-arm pairs (after every other pair, which keep their indices): the
        # model's explicit list of non-adjacent body pairs per arm ("self_pairs";
        # tools/models/export_collision_model.py says why the rest are excluded).
        self.n_cross_pairs = len(pairs)
        for side, p in SIDE_PREFIX.items():
            for body_a, body_b in (data.get("arms", {}).get(side, {}).get("self_pairs") or []):
                if body_a not in index or body_b not in index or body_a == body_b:
                    raise ValueError(f"collision model: arm {side} self pair {body_a}-{body_b} is invalid")
                ca = [k for k in arm_caps[p] if self.cap_body[k] == index[body_a]]
                cb = [k for k in arm_caps[p] if self.cap_body[k] == index[body_b]]
                if not ca or not cb:
                    raise ValueError(f"collision model: arm {side} self pair {body_a}-{body_b} has a body "
                                     f"without {side} arm capsules")
                pairs += [(a, b) for a in ca for b in cb]
        self.pair_i = np.array([p[0] for p in pairs], dtype=int)
        self.pair_j = np.array([p[1] for p in pairs], dtype=int)
        self.pair_label = [f"{self.cap_label[a]}-{self.cap_label[b]}" for a, b in pairs]
        self.pair_r = self.cap_r[self.pair_i] + self.cap_r[self.pair_j]  # combined radius
        self.gate_step_m = 0.5 * float(np.min(self.pair_r))  # gate sub-step spacing
        # Core segment of each body-capsule cluster (same body and label): along
        # the largest extent of its capsules' endpoints through their box centre.
        # Avoidance pushes an arm point that is INSIDE a body capsule away from
        # the core: inside a union of columns the single pair's normal can
        # point into the neighbouring column instead of out of the body.
        self._core_a = np.zeros((len(caps), 3))
        self._core_b = np.zeros((len(caps), 3))
        for key in {(int(b), lab) for b, lab in zip(self.cap_body, self.cap_label) if lab in BODY_GROUPS}:
            sel = np.array([(int(b), lab) == key for b, lab in zip(self.cap_body, self.cap_label)])
            ends = np.vstack([self.cap_a[sel], self.cap_b[sel]])
            lo, hi = ends.min(axis=0), ends.max(axis=0)
            ax = int(np.argmax(hi - lo))
            a, b = 0.5 * (lo + hi), 0.5 * (lo + hi)
            a[ax], b[ax] = lo[ax], hi[ax]
            self._core_a[sel], self._core_b[sel] = a, b
        # Broad phase: bounding sphere of each capsule (segment midpoint, half length + radius).
        self._cap_mid = 0.5 * (self.cap_a + self.cap_b)
        self._cap_reach = 0.5 * np.linalg.norm(self.cap_b - self.cap_a, axis=1) + self.cap_r
        # Clusters (body frame): sphere around every member capsule's sphere.
        self.cap_cluster = np.zeros(len(caps), dtype=int)
        cl_body: list[int] = []
        cl_centre: list[NDArray[np.float64]] = []
        cl_radius: list[float] = []
        for body in sorted(set(int(b) for b in self.cap_body)):
            todo = [np.flatnonzero(self.cap_body == body)]
            while todo:
                idx = todo.pop(0)
                mids = self._cap_mid[idx]
                if len(idx) > CLUSTER_SIZE:
                    order = idx[np.argsort(mids[:, int(np.argmax(np.ptp(mids, axis=0)))], kind="stable")]
                    todo += [order[:len(order) // 2], order[len(order) // 2:]]
                    continue
                centre = 0.5 * (mids.min(axis=0) + mids.max(axis=0))
                self.cap_cluster[idx] = len(cl_body)
                cl_body.append(body)
                cl_centre.append(centre)
                cl_radius.append(float(np.max(np.linalg.norm(mids - centre, axis=1) + self._cap_reach[idx]))
                                 + 1e-9)
        self.cl_body, self.cl_centre, self.cl_radius = np.array(cl_body), np.array(cl_centre), np.array(cl_radius)
        # Per pair, its cluster pair as a flat index into a cluster x cluster matrix.
        self._pair_cl = self.cap_cluster[self.pair_i] * len(cl_body) + self.cap_cluster[self.pair_j]
        # Groups whose joints move each capsule, and per group the pairs it is in.
        cap_groups = [
            {g for k in self._chain[int(b)] if (g := joint_group(str(self._jname[k]))) is not None}
            for b in self.cap_body
        ]
        # The gate can only hold groups: a capsule moved by a joint of no group
        # could get worse with nothing to hold (gate_check relies on this).
        for b in set(int(x) for x in self.cap_body):
            loose = [str(self._jname[k]) for k in self._chain[b] if joint_group(str(self._jname[k])) is None]
            if loose:
                raise ValueError(f"collision model: joints {loose} move capsules but belong to no "
                                 f"gate group {GROUPS}")
        self.group_pairs: dict[str, NDArray[np.bool_]] = {}
        for g in GROUPS:
            mask = np.array([g in cap_groups[a] or g in cap_groups[b] for a, b in pairs], dtype=bool)
            if mask.any():
                self.group_pairs[g] = mask
        self.group_index = {g: np.flatnonzero(m) for g, m in self.group_pairs.items()}
        # Per joint, the pairs it moves (either capsule's body in its subtree).
        cap_joints = [{str(self._jname[k]) for k in self._chain[int(b)]} for b in self.cap_body]
        self.joint_pairs: dict[str, NDArray[np.bool_]] = {
            j: np.array([j in cap_joints[a] or j in cap_joints[b] for a, b in pairs], dtype=bool)
            for j in self.joint_body
        }
        self.cap_side = np.array([lab[0] if lab[:2] in ("r_", "l_") else "" for lab in self.cap_label])
        self.group_joints: dict[str, tuple[str, ...]] = {
            g: tuple(j for j in self.joint_body if joint_group(j) == g) for g in self.group_pairs
        }

        self.arms: dict[str, ArmSpec] = {}
        f_rest = self.fk({})
        ends_rest = self.capsules_world(f_rest)
        for side, a in data["arms"].items():
            if side not in SIDE_PREFIX:
                raise ValueError(f"collision model: unknown arm {side!r}")
            p = SIDE_PREFIX[side]
            ik = tuple(f"{p}_{j}" for j in IK_JOINTS)
            joints = tuple(str(j) for j in a["joints"])
            missing = [j for j in (*ik, *joints) if j not in self.joint_body]
            if missing:
                raise ValueError(f"collision model: arm {side} joints {missing} not in the chain")
            ik_bodies = {self.joint_body[j] for j in ik}
            moved = tuple(i for i in range(nb) if ik_bodies.intersection(self._chain[i]))
            # Avoidance moves only this arm's capsules (the obstacles stay put).
            for ck in np.flatnonzero(np.isin(self.cap_body, moved)):
                if self.cap_side[ck] != p:
                    raise ValueError(f"collision model: capsule {self.cap_label[ck]} moves with the "
                                     f"{side} arm's joints {ik}")
            # Anchors of consecutive joints are fixed in one rigid body, so their
            # distance is a constant; so is an endpoint's distance to its last joint.
            lever = []
            for j in ik:
                r = 0.0
                for ck in np.flatnonzero(self.cap_side == p):
                    up = self._chain[int(self.cap_body[ck])]
                    if self.joint_body[j] not in up:
                        continue
                    sub = [f_rest.anchor[b] for b in up[up.index(self.joint_body[j]):]]
                    links = sum(float(np.linalg.norm(y - x)) for x, y in zip(sub, sub[1:]))
                    r = max(r, links + max(float(np.linalg.norm(e[ck] - sub[-1])) for e in ends_rest))
                lever.append(r * (1.0 + 1e-9))
            self.arms[side] = ArmSpec(joints=joints, ik_joints=ik,
                                      elbow_body=index[str(a["elbow_body"])],
                                      wrist_body=index[str(a["wrist_body"])],
                                      bodies=moved, lever=tuple(lever))
        if set(self.arms) != set(SIDE_PREFIX):
            raise ValueError("collision model needs both arms")

    @classmethod
    def load(cls, path: str | Path, inflation_m: float = 0.0) -> CollisionModel:
        with Path(path).open(encoding="utf-8") as fh:
            return cls(json.load(fh), inflation_m)

    @property
    def joints(self) -> tuple[str, ...]:
        return tuple(self.joint_body)

    def qpos0(self, joint: str) -> float:
        """Rest value of a joint (used for joints missing from a pose)."""
        return float(self._jq0[self.joint_body[joint]])

    # ------------------------------------------------------------------ kinematics
    def fk(self, pose: Mapping[str, float]) -> Frames:
        """World frames of every body for ``pose`` (canonical joint -> rad;
        missing joints at qpos0). MuJoCo hinge kinematics: the body frame is
        rotated about the joint axis through the joint anchor by q - qpos0."""
        nb = len(self.body_names)
        f = Frames(R=np.empty((nb, 3, 3)), p=np.empty((nb, 3)), axis=np.zeros((nb, 3)),
                   anchor=np.zeros((nb, 3)))
        for i in range(nb):
            self._fk_body(f, i, pose)
        return f

    def moved_bodies(self, joints: frozenset[str]) -> tuple[int, ...]:
        """Bodies (parent first) that any of ``joints`` moves (cached)."""
        if joints not in self._moved:
            ks = {self.joint_body[j] for j in joints if j in self.joint_body}
            self._moved[joints] = tuple(i for i in range(len(self.body_names)) if ks.intersection(self._chain[i]))
        return self._moved[joints]

    def fk_update(self, base: Frames, pose: Mapping[str, float], bodies: tuple[int, ...]) -> Frames:
        """``base`` (fk of some pose) with ``bodies`` recomputed for ``pose``:
        bitwise fk(pose) when ``pose`` differs from that pose only in joints
        whose moved bodies (moved_bodies) are all in ``bodies``."""
        f = Frames(R=base.R.copy(), p=base.p.copy(), axis=base.axis.copy(), anchor=base.anchor.copy())
        for i in bodies:
            self._fk_body(f, i, pose)
        return f

    def _fk_body(self, f: Frames, i: int, pose: Mapping[str, float]) -> None:
        k = self._parent[i]
        if k < 0:
            Ri, pi = self._R0[i].copy(), self._pos[i].copy()
        else:
            Ri, pi = f.R[k] @ self._R0[i], f.p[k] + f.R[k] @ self._pos[i]
        name = self._jname[i]
        if name is not None:
            q = pose.get(name)
            angle = 0.0 if q is None else float(q) - self._jq0[i]
            f.anchor[i] = pi + Ri @ self._jpos[i]
            f.axis[i] = Ri @ self._jaxis[i]
            Ri = Ri @ axis_angle(self._jaxis[i], angle)
            pi = f.anchor[i] - Ri @ self._jpos[i]
        f.R[i], f.p[i] = Ri, pi

    def capsules_world(self, f: Frames) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        R, p = f.R[self.cap_body], f.p[self.cap_body]
        return (p + np.einsum("nij,nj->ni", R, self.cap_a),
                p + np.einsum("nij,nj->ni", R, self.cap_b))

    def pair_clearance(
        self, f: Frames, sel: NDArray[np.intp] | None = None, near_m: float = BROAD_PHASE_M
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Signed clearance of every pair (or of the pairs ``sel`` indexes), m,
        and the closest points (pair_i side, pair_j side). Pairs whose capsules'
        bounding spheres are at least ``near_m`` (default BROAD_PHASE_M) apart
        are not evaluated: they get the sphere distance (a lower bound of the
        clearance, >= near_m) and the sphere centres as points."""
        mid = f.p[self.cap_body] + np.einsum("nij,nj->ni", f.R[self.cap_body], self._cap_mid)
        i, j = (self.pair_i, self.pair_j) if sel is None else (self.pair_i[sel], self.pair_j[sel])
        ci, cj = mid[i], mid[j]
        clear = np.linalg.norm(ci - cj, axis=1) - self._cap_reach[i] - self._cap_reach[j]
        near = np.flatnonzero(clear < near_m)
        if len(near):
            A, B = self.capsules_world(f)
            i, j = i[near], j[near]
            d, ci[near], cj[near] = segment_closest(A[i], B[i], A[j], B[j])
            clear[near] = d - self.cap_r[i] - self.cap_r[j]
        return clear, ci, cj

    # ------------------------------------------------------------------ queries
    def group_clearance(self, pose: Mapping[str, float]) -> dict[str, float]:
        """Min clearance (m) of the pairs each group (right / left / head arm
        joints) is in. Non-finite joint values give NaN."""
        if not all(math.isfinite(float(v)) for v in pose.values()):
            return {g: math.nan for g in self.group_pairs}
        c, _, _ = self.pair_clearance(self.fk(pose))
        return {g: float(np.min(c[m])) for g, m in self.group_pairs.items()}

    def min_clearance(self, pose: Mapping[str, float]) -> float:
        c, _, _ = self.pair_clearance(self.fk(pose))
        return float(np.min(c))

    def labelled_clearance(self, pose: Mapping[str, float]) -> dict[str, float]:
        """Min clearance per pair label (e.g. ``r_hand-pelvis``; analysis)."""
        c, _, _ = self.pair_clearance(self.fk(pose))
        out: dict[str, float] = {}
        for label, v in zip(self.pair_label, c):
            out[label] = min(out.get(label, math.inf), float(v))
        return out

    def core_point(self, f: Frames, cap: int, point: NDArray[np.float64]) -> NDArray[np.float64]:
        """Closest point to ``point`` on the core segment of body capsule ``cap``'s cluster."""
        R, p = f.R[int(self.cap_body[cap])], f.p[int(self.cap_body[cap])]
        a, b = p + R @ self._core_a[cap], p + R @ self._core_b[cap]
        _d, ca, _cb = segment_closest(a[None], b[None], point[None], point[None])
        return ca[0]

    def body_point_jacobian(self, f: Frames, body: int, point: NDArray[np.float64],
                            joints: tuple[str, ...]) -> NDArray[np.float64]:
        """3 x len(joints) Jacobian of a point fixed to ``body`` (world)."""
        J = np.zeros((3, len(joints)))
        chain = self._chain[body]
        for c, name in enumerate(joints):
            k = self.joint_body[name]
            if k in chain:
                J[:, c] = np.cross(f.axis[k], point - f.anchor[k])
        return J

    def pair_state(self, f: Frames, sel: NDArray[np.intp], near_m: float = BROAD_PHASE_M) -> tuple[
            NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Gate state of the pairs ``sel`` indexes: signed clearance, the
        closest-point vector (pair_i side - pair_j side; its sign flips when
        the segment axes cross) and, for pairs in the deep regime (clearance <
        -DEEP_FRACTION x combined radius), the overlap length (0 otherwise):
        length of each segment within the other's combined-radius tube, summed.
        ``near_m`` < BROAD_PHASE_M (gate_check, near_m >= 0): pairs are solved
        as pair_clearance(f, sel, near_m) does, but a pair whose capsule
        clusters' spheres (CLUSTER_SIZE) are already near_m apart gets the
        cluster distance (also a lower bound >= near_m, so never the deep
        regime) and a zero vector, and only the clusters' close pairs are
        looked at."""
        if near_m >= BROAD_PHASE_M:
            c, ci, cj = self.pair_clearance(f, sel, near_m)
            v, deep = ci - cj, np.flatnonzero(c < -DEEP_FRACTION * self.pair_r[sel])
            ci, cj = ci[deep], cj[deep]
        else:
            cc = f.p[self.cl_body] + np.einsum("nij,nj->ni", f.R[self.cl_body], self.cl_centre)
            dcc = (np.linalg.norm(cc[:, None, :] - cc[None, :, :], axis=2)
                   - self.cl_radius[:, None] - self.cl_radius[None, :])
            c = dcc.ravel()[self._pair_cl[sel]]
            v = np.zeros((len(c), 3))
            cand = sel[c < near_m]
            if len(cand):
                ck, ci, cj = self.pair_clearance(f, cand, near_m)
                at = np.flatnonzero(c < near_m)
                c[at], v[at] = ck, ci - cj
                keep = ck < -DEEP_FRACTION * self.pair_r[cand]
                deep, ci, cj = at[keep], ci[keep], cj[keep]
            else:
                deep = np.zeros(0, dtype=np.intp)
        overlap = np.zeros(len(c))
        if len(deep):
            r = self.pair_r[sel][deep]
            A, B = self.capsules_world(f)
            i, j = self.pair_i[sel][deep], self.pair_j[sel][deep]
            overlap[deep] = (_overlap_length(A[i], B[i], A[j], B[j], r, ci)
                             + _overlap_length(A[j], B[j], A[i], B[i], r, cj))
        return c, v, overlap


def _vec(v: Any, n: int, what: str) -> NDArray[np.float64]:
    a = np.asarray(v, dtype=np.float64)
    if a.shape != (n,) or not np.all(np.isfinite(a)):
        raise ValueError(f"collision model: {what} must be {n} finite numbers, got {v!r}")
    return a


def _point_segment_distance(p: NDArray[np.float64], a: NDArray[np.float64],
                            b: NDArray[np.float64]) -> NDArray[np.float64]:
    d = b - a
    dd = np.einsum("ij,ij->i", d, d)
    t = np.clip(np.einsum("ij,ij->i", p - a, d) / np.where(dd > _EPS, dd, 1.0), 0.0, 1.0)
    return np.linalg.norm(p - (a + t[:, None] * d), axis=1)


def _overlap_length(a0: NDArray[np.float64], a1: NDArray[np.float64],
                    b0: NDArray[np.float64], b1: NDArray[np.float64],
                    r: NDArray[np.float64], closest: NDArray[np.float64]) -> NDArray[np.float64]:
    """Length of segment [a0, a1] within distance ``r`` of segment [b0, b1]
    (row-wise). The distance along a segment to another segment is convex, so
    that set is one interval around ``closest`` (the point of [a0, a1] nearest
    [b0, b1]); its ends are bisected (_OVERLAP_BISECTIONS halvings)."""
    d = a1 - a0
    dd = np.einsum("ij,ij->i", d, d)
    s0 = np.clip(np.einsum("ij,ij->i", closest - a0, d) / np.where(dd > _EPS, dd, 1.0), 0.0, 1.0)

    def inside(s: NDArray[np.float64]) -> NDArray[np.bool_]:
        return _point_segment_distance(a0 + s[:, None] * d, b0, b1) < r

    n = len(r)
    lo_in, hi_in = inside(np.zeros(n)), inside(np.ones(n))
    out_lo, in_lo = np.zeros(n), s0.copy()  # lower end in [out_lo, in_lo]
    in_hi, out_hi = s0.copy(), np.ones(n)  # upper end in [in_hi, out_hi]
    for _ in range(_OVERLAP_BISECTIONS):
        m = 0.5 * (out_lo + in_lo)
        k = inside(m)
        in_lo, out_lo = np.where(k, m, in_lo), np.where(k, out_lo, m)
        m = 0.5 * (in_hi + out_hi)
        k = inside(m)
        in_hi, out_hi = np.where(k, m, in_hi), np.where(k, out_hi, m)
    s_lo = np.where(lo_in, 0.0, in_lo)
    s_hi = np.where(hi_in, 1.0, in_hi)
    return np.where(inside(s0), (s_hi - s_lo) * np.sqrt(dd), 0.0)


def check_model_source(model: CollisionModel) -> None:
    """Refuse (ValueError) a collision model whose ``source.sha256_lf`` (sha256
    of its source model file, CRLF normalised to LF, as
    tools/models/export_collision_model.py records it) does not match that file
    now: the capsules were fitted to another revision of the robot."""
    src = model.source
    path, want = src.get("model"), src.get("sha256_lf")
    if not path or not want:
        raise ValueError(f"collision model {model.robot!r} records no source model / sha256_lf")
    p = resolve_model_path(str(path))
    try:
        got = hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    except OSError as exc:
        raise ValueError(f"collision model {model.robot!r}: cannot read its source {p}: {exc}") from exc
    if got != want:
        raise ValueError(
            f"collision model {model.robot!r} was generated from another revision of {path} "
            f"(sha256 {want[:12]}... recorded, {got[:12]}... now); re-export it "
            "(tools/models/export_collision_model.py)"
        )


@dataclass
class GateResult:
    held: tuple[str, ...]  # groups held, in hold order
    pose: dict[str, float]  # the candidate pose with the held groups at the last sent values
    # held group -> (pair label, last sent clearance, worst candidate clearance) of
    # its worst pair that got worse (logging)
    worst: dict[str, tuple[str, float, float]]
    substeps: int  # sub-poses checked in the last pass (endpoint included)


def _pairs_worse(c0: NDArray[np.float64], v0: NDArray[np.float64], l0: NDArray[np.float64],
                 c: NDArray[np.float64], v: NDArray[np.float64], ln: NDArray[np.float64],
                 r: NDArray[np.float64], tolerance_m: float) -> NDArray[np.bool_]:
    """Per pair: below -tolerance_m at the sub-pose AND newly below, deeper
    (clearance down), or — in the deep regime of either pose, where the
    clearance saturates — a longer overlap or crossed segment axes."""
    worse = c < -tolerance_m  # below; the rest only where it is (same result)
    k = np.flatnonzero(worse)
    c0, v0, l0, c, v, ln, r = c0[k], v0[k], l0[k], c[k], v[k], ln[k], r[k]
    newly = ~(c0 < -tolerance_m)
    deeper = c < c0 - _GATE_EPS_C
    deep = (c0 < -DEEP_FRACTION * r) | (c < -DEEP_FRACTION * r)
    longer = ln > l0 + _GATE_EPS_L
    n0, n1 = np.linalg.norm(v0, axis=1), np.linalg.norm(v, axis=1)
    crossed = (n0 > 1e-6) & (n1 > 1e-6) & (np.einsum("ij,ij->i", v0, v) < 0.0)
    worse[k] = newly | deeper | (deep & (longer | crossed))
    return worse


def gate_check(model: CollisionModel, prev: Mapping[str, float], cand: Mapping[str, float],
               tolerance_m: float) -> GateResult:
    """SafetyLayer self-collision backstop on one step from the last sent pose
    ``prev`` to ``cand`` (full poses; joints absent from both at qpos0).

    Per capsule pair, compared with ``prev``: a pair is WORSE when at some
    checked sub-pose its clearance is < -tolerance_m and it was not below
    -tolerance_m in ``prev`` (newly colliding), or its clearance is lower, or
    — when either pose has it in the deep regime (axes closer than
    DEEP_FRACTION x combined radius, where the clearance saturates near
    -(r_i + r_j) and wanders) — its overlap length is longer or the segment
    axes crossed (closest-point vector reversed). Sub-poses: the endpoint, plus
    evenly spaced joint-space interpolations when the largest capsule-endpoint
    displacement exceeds model.gate_step_m (ceil(displacement / gate_step_m),
    at most GATE_MAX_SUBSTEPS): a step that passes through an obstacle is
    caught. Every group (right / left / head) with a changed joint that moves
    either capsule of a worse pair is held (all its joints set back to
    ``prev``); holding changes the candidate, so this repeats until no pair is
    worse — at most len(GROUPS) + 1 passes, deterministic (groups in model
    order). A pair's capsules move only with group joints (CollisionModel
    refuses a capsule-moving joint outside GROUPS), so after the holds no pair
    is worse than in ``prev``.
    A non-finite pose holds every group.

    Cost: pairs are solved exactly only where their bounding spheres are
    closer than max(0, -tolerance_m) (pair_state's ``near_m``); any other pair
    has clearance >= that >= -tolerance_m at every checked pose, so it is
    never below -tolerance_m, never deep, and _pairs_worse is the same as with
    exact values. The previous clearance logged for a held group's worst pair
    is computed with pair_clearance's default broad phase: the result is
    bitwise the same as solving every pair inside BROAD_PHASE_M."""
    every = np.arange(len(model.pair_i))
    near_m = max(0.0, -tolerance_m)
    q0 = {j: model.qpos0(j) for j in model.joints}
    cur = dict(cand)
    if not all(math.isfinite(float(x)) for x in (*prev.values(), *cand.values())):
        held = tuple(model.group_pairs)
        for g in held:
            for j in model.group_joints[g]:
                if j in prev:
                    cur[j] = prev[j]
                else:
                    cur.pop(j, None)
        return GateResult(held, cur, {g: ("non-finite pose", math.nan, math.nan) for g in held}, 0)
    fp = model.fk(prev)
    c0, v0, l0 = model.pair_state(fp, every, near_m)
    A0, B0 = model.capsules_world(fp)
    held: list[str] = []
    worst: dict[str, tuple[str, float, float]] = {}
    n = 0
    for _ in range(len(GROUPS) + 1):
        moved = [j for j in model.joints if float(cur.get(j, q0[j])) != float(prev.get(j, q0[j]))]
        # Per not-yet-held group: the pairs its changed joints move.
        moves = {g: np.any([model.joint_pairs[j] for j in moved if j in model.group_joints[g]], axis=0)
                 for g in model.group_pairs
                 if g not in held and any(j in moved for j in model.group_joints[g])}
        if not moves:
            break
        sel = np.flatnonzero(np.any(list(moves.values()), axis=0))
        bodies = model.moved_bodies(frozenset(moved))  # sub-poses differ from prev only there
        fc = model.fk_update(fp, cur, bodies)
        A1, B1 = model.capsules_world(fc)
        disp = float(max(np.max(np.linalg.norm(A1 - A0, axis=1)), np.max(np.linalg.norm(B1 - B0, axis=1))))
        n = min(GATE_MAX_SUBSTEPS, max(1, math.ceil(disp / model.gate_step_m)))
        worse = np.zeros(len(sel), dtype=bool)
        cmin = np.full(len(sel), math.inf)
        c0s, v0s, l0s, rs = c0[sel], v0[sel], l0[sel], model.pair_r[sel]
        for u in range(1, n + 1):
            if u == n:
                f = fc
            else:
                a = u / n
                f = model.fk_update(fp, {**cur, **{j: float(prev.get(j, q0[j])) + a * (
                    float(cur.get(j, q0[j])) - float(prev.get(j, q0[j]))) for j in moved}}, bodies)
            c, v, ln = model.pair_state(f, sel, near_m)
            worse |= _pairs_worse(c0s, v0s, l0s, c, v, ln, rs, tolerance_m)
            cmin = np.minimum(cmin, c)
        if not worse.any():
            break
        for g, mask in moves.items():
            hit = worse & mask[sel]
            if not hit.any():
                continue
            k = int(np.flatnonzero(hit)[np.argmin(cmin[hit])])
            c_prev = float(model.pair_clearance(fp, sel[k:k + 1])[0][0])
            worst[g] = (model.pair_label[int(sel[k])], c_prev, float(cmin[k]))
            for j in model.group_joints[g]:
                if j in prev:
                    cur[j] = prev[j]
                else:
                    cur.pop(j, None)
            held.append(g)
    return GateResult(tuple(held), cur, worst, n)


@dataclass
class AvoidInfo:
    clearance_in: float  # the arm's min clearance at the raw targets (m)
    clearance_out: float  # at the returned targets (m)
    evaluations: int  # clearance evaluations spent (distinct poses)
    changed: bool  # the returned targets differ from the raw ones


# Step lengths tried per push iteration (fractions of the capped step).
LINE_SEARCH = (1.0, 0.5, 0.25, 0.125)
# Halvings when searching how far a straight joint-space move stays clear.
BISECTIONS = 3
# Slide: the pairs within this of the margin are the ones the step must not enter.
SLIDE_BAND_M = 1e-3


class _ArmClearance:
    """One arm's position joints vs its clearance pairs, other joints fixed.

    The obstacles (body capsules, the other arm, plus the other arm at each of
    ``other_poses``) do not move with this arm's joints (CollisionModel checks),
    so they are placed once; an evaluation recomputes only this arm's bodies
    (fk_update) and capsules. Same-arm pairs (the model's ``self_pairs``) are
    self-terms: both capsules move, both are recomputed, and their gradient
    rows use both points' Jacobians; they come last in the pair order
    (``n_obs`` obstacle pairs first; ``sel_pos``: each group_index pair's
    position). The search reads clearances only below
    margin_m + SLIDE_BAND_M, so its evaluations solve exactly only the pairs
    whose bounding spheres are closer than that (``near_m``); the others get the
    sphere distance, or for pairs whose obstacle's cluster (CLUSTER_SIZE)
    sphere is that far from the arm capsule's sphere the cluster's distance:
    a lower bound >= near_m either way. Closest points are returned for the
    exactly solved pairs only (``near``).
    With ``exact`` the broad phase is pair_clearance's (BROAD_PHASE_M): per pair
    bitwise its clearance (same operand order) — for reported clearances.
    Search evaluations are memoised per joint vector (the search revisits
    poses); ``evals`` counts the distinct ones."""

    def __init__(self, model: CollisionModel, pose: Mapping[str, float], side: str,
                 cfg: AvoidanceConfig, limits: Mapping[str, tuple[float, float]],
                 other_poses: tuple[Mapping[str, float], ...] = ()) -> None:
        self.m, self.cfg = model, cfg
        self.arm = model.arms[side]
        m = model
        self.names = self.arm.ik_joints
        self.cur = dict(pose)
        self.lo = np.array([limits.get(n, (-math.inf, math.inf))[0] for n in self.names])
        self.hi = np.array([limits.get(n, (-math.inf, math.inf))[1] for n in self.names])
        self.evals = 0
        self.blocked_at = np.zeros(len(self.names))  # advance: first point below the margin
        self._memo: dict[bytes, tuple[Frames, NDArray[np.float64], NDArray[np.intp],
                                      NDArray[np.float64], NDArray[np.float64]]] = {}
        self.near_m = min(BROAD_PHASE_M, cfg.margin_m + SLIDE_BAND_M)
        self._f0 = m.fk(self.cur)
        key = (side, len(other_poses))
        if key not in m._arm_layout:
            m._arm_layout[key] = _arm_layout(m, side, len(other_poses))
        (self.on_i, self.cap, self.other, self._io, inst_caps, self._mcaps, self._im,
         self._reach_i, self._reach_j, self._r_i, self._r_j,
         inst_cl, self._pcl, self._crad, self._mreach, self.n_obs, self._si, self._sj,
         self.sel_pos) = m._arm_layout[key]
        inst = [self._f0] + [m.fk_update(self._f0, {**self.cur, **extra}, m.moved_bodies(frozenset(extra)))
                             for extra in other_poses]
        oa, ob, om, oc = [], [], [], []
        for f, caps, cls in zip(inst, inst_caps, inst_cl):
            R, p = f.R[m.cap_body[caps]], f.p[m.cap_body[caps]]
            oa.append(p + np.einsum("nij,nj->ni", R, m.cap_a[caps]))
            ob.append(p + np.einsum("nij,nj->ni", R, m.cap_b[caps]))
            om.append(p + np.einsum("nij,nj->ni", R, m._cap_mid[caps]))
            oc.append(f.p[m.cl_body[cls]] + np.einsum("nij,nj->ni", f.R[m.cl_body[cls]], m.cl_centre[cls]))
        self._oa, self._ob, self._om, self._oc = np.vstack(oa), np.vstack(ob), np.vstack(om), np.vstack(oc)

    def q_of(self, pose: Mapping[str, float]) -> NDArray[np.float64]:
        return np.array([float(pose.get(n, self.m.qpos0(n))) for n in self.names])

    def evaluate(self, q: NDArray[np.float64], exact: bool = False) -> tuple[
            Frames, NDArray[np.float64], NDArray[np.intp], NDArray[np.float64], NDArray[np.float64]]:
        """(frames, clearance per pair, the exactly solved pairs ``near``, their
        closest points on the pair_i / pair_j capsule)."""
        key = np.asarray(q, dtype=np.float64).tobytes()
        if not exact and key in self._memo:
            return self._memo[key]
        for n, v in zip(self.names, q):
            self.cur[n] = float(v)
        self.evals += not exact
        m, mc = self.m, self._mcaps
        f = m.fk_update(self._f0, self.cur, self.arm.bodies)
        R, p = f.R[m.cap_body[mc]], f.p[m.cap_body[mc]]
        mid = p + np.einsum("nij,nj->ni", R, m._cap_mid[mc])
        n = self.n_obs
        r_i, r_j, reach_i, reach_j = self._r_i, self._r_j, self._reach_i, self._reach_j
        # Broad phase as pair_clearance: |mid_i - mid_j| - reach_i - reach_j.
        if exact:
            dist = np.linalg.norm(mid[:, None, :] - self._om[None, :, :], axis=2)
            c = dist[self._im, self._io] - reach_i[:n] - reach_j[:n]
            near = np.flatnonzero(c < BROAD_PHASE_M)
        else:  # first per obstacle cluster (a lower bound of its pairs' sphere distances)
            dcl = (np.linalg.norm(mid[:, None, :] - self._oc[None, :, :], axis=2)
                   - self._mreach[:, None] - self._crad[None, :])
            c = dcl[self._im, self._pcl]
            cand = np.flatnonzero(c < self.near_m)
            im, io = self._im[cand], self._io[cand]
            c[cand] = np.linalg.norm(mid[im] - self._om[io], axis=1) - reach_i[cand] - reach_j[cand]
            near = cand[c[cand] < self.near_m]
        # Self-terms (pair_i, pair_j both this arm's): no clusters, few pairs.
        si, sj = self._si, self._sj
        cs = np.linalg.norm(mid[si] - mid[sj], axis=1) - reach_i[n:] - reach_j[n:]
        near_s = np.flatnonzero(cs < (BROAD_PHASE_M if exact else self.near_m))
        c = np.concatenate([c, cs])
        ci = cj = np.zeros((0, 3))
        if len(near) or len(near_s):
            a = p + np.einsum("nij,nj->ni", R, m.cap_a[mc])
            b = p + np.einsum("nij,nj->ni", R, m.cap_b[mc])
            im, io, oni = self._im[near], self._io[near], self.on_i[near, None]
            ma, mb, oa, ob = a[im], b[im], self._oa[io], self._ob[io]
            d, ci, cj = segment_closest(np.where(oni, ma, oa), np.where(oni, mb, ob),
                                        np.where(oni, oa, ma), np.where(oni, ob, mb))
            c[near] = d - r_i[near] - r_j[near]
            if len(near_s):
                i_s, j_s = si[near_s], sj[near_s]
                d, ci_s, cj_s = segment_closest(a[i_s], b[i_s], a[j_s], b[j_s])
                near_s = near_s + n
                c[near_s] = d - r_i[near_s] - r_j[near_s]
                near, ci, cj = np.concatenate([near, near_s]), np.vstack([ci, ci_s]), np.vstack([cj, cj_s])
        if not exact:
            self._memo[key] = (f, c, near, ci, cj)
        return f, c, near, ci, cj

    def clearance(self, q: NDArray[np.float64]) -> float:
        return float(np.min(self.evaluate(q)[1]))

    def reported(self, q: NDArray[np.float64], c: float) -> float:
        """``c`` (the search's clearance at ``q``) as pair_clearance gives it:
        exact below near_m, else evaluated again with the exact broad phase."""
        return c if c < self.near_m else float(np.min(self.evaluate(q, exact=True)[1]))

    def rows(self, f: Frames, c: NDArray[np.float64], near: NDArray[np.intp], ci: NDArray[np.float64],
             cj: NDArray[np.float64], below: float) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Per arm capsule, its worst pair with clearance < ``below``: gradient row
        n·J_point (n: away from the other capsule; inside a body capsule, away
        from that body's core segment — inside a union of capsules a single
        pair's normal can point into the neighbouring capsule) and the
        clearance. ``below`` <= near_m (pairs below it are in ``near``)."""
        worst: dict[int, tuple[int, int]] = {}
        for i in np.flatnonzero(c[near] < below):
            k = int(near[i])
            a = int(self.cap[k])
            if a not in worst or c[k] < c[worst[a][0]]:
                worst[a] = (k, int(i))
        shoulder = f.anchor[self.m.joint_body[self.names[0]]]
        G, cl = [], []
        for a, (k, i) in sorted(worst.items()):
            pa, pb = (ci[i], cj[i]) if self.on_i[k] else (cj[i], ci[i])
            if c[k] < 0.0 and self.m.cap_label[int(self.other[k])] in BODY_GROUPS:
                pb = self.m.core_point(f, int(self.other[k]), pa)
            J = self.m.body_point_jacobian(f, int(self.m.cap_body[a]), pa, self.names)
            if k >= self.n_obs:  # self-term: the other point moves with the joints too
                J = J - self.m.body_point_jacobian(f, int(self.m.cap_body[int(self.other[k])]), pb, self.names)
            G.append(_push_normal(pa, pb, shoulder) @ J)
            cl.append(float(c[k]))
        return np.array(G).reshape(-1, len(self.names)), np.array(cl)

    def push(self, q: NDArray[np.float64], iters: int) -> tuple[NDArray[np.float64], float]:
        """Least-displacement push of ``q`` to the margin (see push_arm_clear)."""
        cfg, arm, m = self.cfg, self.arm, self.m
        f, c, near, ci, cj = self.evaluate(q)
        cm = float(np.min(c))
        best_q, best_c = q, cm
        for _ in range(iters):
            if cm >= cfg.margin_m:
                break
            G, cl = self.rows(f, c, near, ci, cj, cfg.margin_m)
            Jt = np.vstack([m.body_point_jacobian(f, arm.elbow_body, f.p[arm.elbow_body], self.names),
                            m.body_point_jacobian(f, arm.wrist_body, f.p[arm.wrist_body], self.names)])
            # Conditioning: S below is nearly singular when two rows push along
            # almost the same direction, so dq depends on the LU / BLAS operation
            # order (the C++ port, cpp/src/self_collision.cpp, agrees to <= 6.6e-7
            # on the golden cases). Swapping solve(S, d) for inv(S) @ d changes one
            # step on the same inputs by <= 1.9e-9 rad (ubp), 9.8e-9 (upperbody_sim),
            # 5.3e-6 (g1_upperbody) on the golden inputs; over the golden sequences,
            # where each output feeds back as the next prev, up to 2.3e-3 (ubp).
            # Any retune (the 1e-9 regularisation, damping_m, the solve) must be
            # made in BOTH ports and re-validated on the replay hold / penetration
            # rates (config/self_collision.yaml).
            Winv = np.linalg.inv(Jt.T @ Jt + cfg.damping_m ** 2 * np.eye(len(self.names)))
            S = G @ Winv @ G.T + 1e-9 * np.eye(len(cl))
            dq = Winv @ G.T @ np.linalg.solve(S, cfg.margin_m - cl)
            big = float(np.max(np.abs(dq)))
            if not (math.isfinite(big) and big > 0.0):
                break
            dq *= min(1.0, cfg.max_step_rad / big)
            total = float(np.sum(np.maximum(cfg.margin_m - c, 0.0)))
            for frac in LINE_SEARCH:
                q_try = np.clip(q + frac * dq, self.lo, self.hi)
                f2, c2, near2, ci2, cj2 = self.evaluate(q_try)
                if float(np.sum(np.maximum(cfg.margin_m - c2, 0.0))) < total:
                    q, f, c, near, ci, cj, cm = q_try, f2, c2, near2, ci2, cj2, float(np.min(c2))
                    if cm > best_c:
                        best_q, best_c = q, cm
                    break
            else:
                break  # no step along dq lowers the overlap
        return best_q, best_c

    def path_frac(self, q0: NDArray[np.float64], q1: NDArray[np.float64], floor: float) -> float:
        """How far along the straight joint path q0 -> q1 the clearance stays >=
        ``floor`` at the sampled points: the largest k / n (0..1) whose samples
        1/n .. k/n all do. n as the gate's sub-steps: ceil(largest capsule
        endpoint displacement of this arm / gate_step_m), at most
        GATE_MAX_SUBSTEPS (the filter moves along this path). Returns 1 without
        sampling when no point of the path can be below ``floor``: clearance
        is 1-Lipschitz in the arm's capsule points, which move at most D =
        sum |dq_j| lever_j along the path, so it stays >= (c(q0) + c(q1) - D)
        / 2 (the samples would all pass: same result). A self-term too: a
        joint upstream of both its capsules moves them rigidly together (its
        clearance unchanged), one between them moves only the distal capsule,
        by at most lever_j |dq_j| relative to the proximal one."""
        c0, c1 = self.clearance(q0), self.clearance(q1)
        if 0.5 * (c0 + c1 - float(np.abs(q1 - q0) @ np.array(self.arm.lever))) >= floor:
            return 1.0
        n = _substeps(self.m, self.evaluate(q0)[0], self.evaluate(q1)[0], self._mcaps)
        for k in range(1, n + 1):
            if self.clearance(q1 if k == n else q0 + (k / n) * (q1 - q0)) < floor:
                return (k - 1) / n
        return 1.0

    def advance(self, q: NDArray[np.float64], step: NDArray[np.float64]) -> tuple[NDArray[np.float64], bool]:
        """Move from the clear ``q`` along ``step`` (capped to max_step_rad per
        joint, clamped to the limits) as far as the sampled points stay at the
        margin: the whole (capped) step, else the last clear point of
        BISECTIONS halvings (the first point found below the margin is kept in
        ``blocked_at`` for slide). Returns (new q, blocked before the whole step)."""
        big = float(np.max(np.abs(step)))
        if big <= 0.0:
            return q, False
        step = step * min(1.0, self.cfg.max_step_rad / big)
        if self.clearance(np.clip(q + step, self.lo, self.hi)) >= self.cfg.margin_m:
            return np.clip(q + step, self.lo, self.hi), False
        lo, hi = 0.0, 1.0
        for _ in range(BISECTIONS):
            mid = 0.5 * (lo + hi)
            if self.clearance(np.clip(q + mid * step, self.lo, self.hi)) >= self.cfg.margin_m:
                lo = mid
            else:
                hi = mid
        self.blocked_at = np.clip(q + hi * step, self.lo, self.hi)
        return np.clip(q + lo * step, self.lo, self.hi), True

    def slide(self, step: NDArray[np.float64]) -> NDArray[np.float64]:
        """``step`` without its components into the pairs that blocked the last
        advance: those within SLIDE_BAND_M of the margin at the blocked point
        (``blocked_at``), linearised there. (At the start point a pair can
        still be farther than that from the margin and yet be crossed within
        the first bisection step: the slide then found nothing to slide
        along and the arm stayed put.)"""
        G, _cl = self.rows(*self.evaluate(self.blocked_at), self.cfg.margin_m + SLIDE_BAND_M)
        into = G @ step < 0.0
        if not np.any(into):
            return step
        Ga = G[into]
        return step - Ga.T @ np.linalg.solve(Ga @ Ga.T + 1e-12 * np.eye(len(Ga)), Ga @ step)


def _arm_layout(m: CollisionModel, side: str, n_extra: int) -> tuple[Any, ...]:
    """_ArmClearance's pair layout for ``side`` with ``n_extra`` extra
    instances of the other arm (static per model; cached there): per pair the
    arm-side flag, arm / obstacle capsule, obstacle instance row; the obstacle
    capsules of each instance; the arm's capsules and each pair's row in them;
    reaches and radii in pair_i / pair_j order; the self-terms after them."""
    p = SIDE_PREFIX[side]
    sel_all = m.group_index[side]
    same = (m.cap_side[m.pair_i[sel_all]] == p) & (m.cap_side[m.pair_j[sel_all]] == p)
    sel, sel_self = sel_all[~same], sel_all[same]
    on_i = m.cap_side[m.pair_i[sel]] == p  # arm capsule = pair_i
    cap = np.where(on_i, m.pair_i[sel], m.pair_j[sel])
    other = np.where(on_i, m.pair_j[sel], m.pair_i[sel])
    # Obstacle capsule instances: every obstacle at the base pose, then the other
    # arm's capsules once per extra instance (extra arm-arm pairs).
    obs = np.unique(other)
    arm_arm = np.flatnonzero(m.cap_side[other] != "")
    ocaps = np.unique(other[arm_arm])
    inst_caps = [obs] + [ocaps] * n_extra
    inst_cl = [np.unique(m.cap_cluster[c]) for c in inst_caps]  # whole clusters (one body each)
    pair_obs, pair_cl = [np.searchsorted(obs, other)], [np.searchsorted(inst_cl[0], m.cap_cluster[other])]
    n_obs, n_cl = len(obs), len(inst_cl[0])
    on_i_l, cap_l, other_l = [on_i], [cap], [other]
    for _ in range(n_extra):
        pair_obs.append(n_obs + np.searchsorted(ocaps, other[arm_arm]))
        pair_cl.append(n_cl + np.searchsorted(inst_cl[1], m.cap_cluster[other[arm_arm]]))
        n_obs, n_cl = n_obs + len(ocaps), n_cl + len(inst_cl[1])
        on_i_l.append(on_i[arm_arm])
        cap_l.append(cap[arm_arm])
        other_l.append(other[arm_arm])
    on_i, cap, other = np.concatenate(on_i_l), np.concatenate(cap_l), np.concatenate(other_l)
    n_obs = len(cap)
    s_i, s_j = m.pair_i[sel_self], m.pair_j[sel_self]
    mcaps = np.unique(np.concatenate([cap, s_i, s_j]))
    im = np.searchsorted(mcaps, cap)
    on_i = np.concatenate([on_i, np.ones(len(s_i), dtype=bool)])
    cap, other = np.concatenate([cap, s_i]), np.concatenate([other, s_j])
    pi = np.where(on_i, cap, other)  # pair_i / pair_j side capsules
    pj = np.where(on_i, other, cap)
    sel_pos = np.concatenate([np.arange(len(sel)), n_obs + np.arange(len(sel_self))])
    return (on_i, cap, other, np.concatenate(pair_obs), inst_caps, mcaps, im,
            m._cap_reach[pi], m._cap_reach[pj], m.cap_r[pi], m.cap_r[pj],
            inst_cl, np.concatenate(pair_cl), m.cl_radius[np.concatenate(inst_cl)], m._cap_reach[mcaps],
            n_obs, np.searchsorted(mcaps, s_i), np.searchsorted(mcaps, s_j), sel_pos)


def _finite(pose: Mapping[str, float]) -> bool:
    return all(math.isfinite(float(v)) for v in pose.values())


def _unchanged(model: CollisionModel, pose: Mapping[str, float], side: str) -> tuple[dict[str, float], AvoidInfo]:
    """The raw targets of ``side``'s position joints, untouched (non-finite input)."""
    q = {n: float(pose.get(n, model.qpos0(n))) for n in model.arms[side].ik_joints}
    return q, AvoidInfo(clearance_in=math.nan, clearance_out=math.nan, evaluations=0, changed=False)


def push_arm_clear(
    model: CollisionModel,
    pose: Mapping[str, float],
    side: str,
    cfg: AvoidanceConfig,
    limits: Mapping[str, tuple[float, float]],
) -> tuple[dict[str, float], AvoidInfo]:
    """Stateless avoidance: move ``side``'s position joints (shoulder pitch /
    roll / yaw, elbow; the rest of ``pose`` fixed) so the arm's clearance to
    the body and the other arm reaches ``cfg.margin_m``.

    Each iteration linearises every arm capsule's worst pair below the margin
    (_ArmClearance.rows): row G_k, deficit d_k = margin - clearance_k, and
    takes the direction that meets G dq = d with the least elbow + wrist
    displacement: dq = W⁻¹Gᵀ(GW⁻¹Gᵀ)⁻¹d, W = JᵀJ + λ²I (J = elbow + wrist
    point Jacobians, λ = damping_m), scaled to at most max_step_rad per joint.
    Along it the first of LINE_SEARCH step lengths (clamped to ``limits``,
    joint -> (lo, hi)) that lowers the arm's total overlap Σ max(0, margin -
    clearance) is taken, else the search stops. At most ``max_iters``
    iterations. Returns the evaluated pose with the largest clearance — never
    less than the input's — as ({ik joint: value}, info). A non-finite value
    in ``pose``: the raw targets, unchanged (clearances NaN)."""
    if not _finite(pose):
        return _unchanged(model, pose, side)
    a = _ArmClearance(model, pose, side, cfg, limits)
    q0 = a.q_of(pose)
    c_in = a.clearance(q0)
    q, c = a.push(q0, cfg.max_iters)
    c_in, c = a.reported(q0, c_in), a.reported(q, c)
    return ({n: float(v) for n, v in zip(a.names, q)},
            AvoidInfo(clearance_in=c_in, clearance_out=max(c, c_in), evaluations=a.evals,
                      changed=not np.array_equal(q, q0)))


def track_arm_clear(
    model: CollisionModel,
    pose: Mapping[str, float],
    side: str,
    prev: Mapping[str, float] | None,
    cfg: AvoidanceConfig,
    limits: Mapping[str, tuple[float, float]],
    other_poses: tuple[Mapping[str, float], ...] = (),
    report: bool = True,
) -> tuple[dict[str, float], AvoidInfo]:
    """Self-collision avoidance of one arm's position joints, continuous in time.

    ``pose`` holds this frame's raw targets (and the other joints), ``prev``
    the arm's previous command (TeleopStep: the last filtered command, reseeded
    to the sent pose after an interruption). ``other_poses``: further poses of
    the other arm's joints that this arm keeps the margin to as well (extra
    instances of the other arm; :func:`avoid_arms`).

    The filter and slew move the arm along the straight joint path ("chord")
    from ``prev`` to the result, and the backstop checks that path. A chord
    is clear when its sampled points (:meth:`_ArmClearance.path_frac`) keep
    min(margin_m, 0, prev's clearance): no capsule contact, or none deeper
    than at ``prev`` (dips into the margin band, e.g. rounding a corner, are
    allowed). Targets with clearance >= margin_m and a clear chord are
    returned unchanged (a clear target on the far side of the body or the
    other arm from ``prev`` is not). Otherwise, from ``prev``
    (first pushed to the margin if needed) the arm moves toward the raw targets
    while it stays at the margin: a straight joint-space move as far as it
    stays clear, then the rest of the move with its components into the
    nearest pairs removed (sliding along them), at most ``max_iters`` times,
    each step capped to max_step_rad per joint. The result is near the
    previous command, so consecutive targets do not jump across the body (a
    stateless push from the raw targets can leave on different sides in
    consecutive frames, and the filter's interpolation between them went
    through the body). Without a usable ``prev`` (no previous command of this
    arm, or not pushable to the margin): :func:`push_arm_clear` from the raw
    targets — for a ``prev`` not pushable to the margin only if its chord is
    clear, else prev's best push if that chord is, else ``prev``. From
    ``prev`` the result is the farthest point of that search
    (pushed ``prev``, then each iteration's end) whose chord is clear, else
    ``prev`` itself: the search's straight steps of up to max_step_rad are
    checked at their ends only and can jump over a hand, and its slides bend
    around obstacles the chord cuts through. The result's clearance is at
    least min(raw targets', margin_m, prev's), else the raw targets are
    returned. ``report=False``: AvoidInfo's clearances are the search's (exact
    below margin_m + SLIDE_BAND_M, else a lower bound of at least that),
    sparing up to two evaluations; the targets are the same.

    Non-finite input never raises: a non-finite value in ``pose`` returns the
    raw targets unchanged (clearances NaN); a non-finite ``prev`` of this
    arm's position joints counts as no previous command; an ``other_poses``
    entry with one is ignored."""
    if not _finite(pose):
        return _unchanged(model, pose, side)
    if prev is not None and not _finite({n: prev[n] for n in model.arms[side].ik_joints if n in prev}):
        prev = None
    other_poses = tuple(e for e in other_poses if _finite(e))
    a = _ArmClearance(model, pose, side, cfg, limits, other_poses)
    raw = a.q_of(pose)
    c_raw = a.clearance(raw)
    q: NDArray[np.float64] | None = None
    if prev is not None and all(n in prev for n in a.names):
        q = np.clip(a.q_of(prev), a.lo, a.hi)
    q_prev = q
    c_prev = math.inf if q_prev is None else a.clearance(q_prev)
    floor = min(cfg.margin_m, 0.0, c_prev)  # chord floor
    if c_raw >= cfg.margin_m and (q is None or a.path_frac(q, raw, floor) == 1.0):
        c_raw = a.reported(raw, c_raw) if report else c_raw
        return ({n: float(v) for n, v in zip(a.names, raw)},
                AvoidInfo(clearance_in=c_raw, clearance_out=c_raw, evaluations=a.evals, changed=False))
    short: tuple[NDArray[np.float64], float] | None = None  # prev pushed, short of the margin
    if q is not None:
        c_q = c_prev
        if c_q < cfg.margin_m:
            q, c_q = a.push(q, cfg.max_iters)
        if c_q < cfg.margin_m:
            short, q = (q, c_q), None
    if q is None or q_prev is None:
        q, c = a.push(raw, cfg.max_iters)
        if short is not None and q_prev is not None and a.path_frac(q_prev, q, floor) < 1.0:
            # The stateless push lies across an obstacle from prev: keep prev's
            # best push (or prev) rather than have the filter cross it.
            q, c = short if a.path_frac(q_prev, short[0], floor) == 1.0 else (q_prev, c_prev)
    else:
        reached = [q]
        for _ in range(cfg.max_iters):
            q_was = q
            q, blocked = a.advance(q, raw - q)
            if blocked:
                q, _blocked = a.advance(q, a.slide(raw - q))
            if np.array_equal(q, q_was):  # an iteration depends on q alone: the rest repeat it
                break
            reached.append(q)
        q = next((r for r in reversed(reached) if a.path_frac(q_prev, r, floor) == 1.0), q_prev)
        c = a.clearance(q)
    if not c >= min(c_raw, cfg.margin_m, c_prev):  # never worse than the raw targets (or prev)
        q, c = raw, c_raw
    if report:
        c_raw, c = a.reported(raw, c_raw), a.reported(q, c)
    return ({n: float(v) for n, v in zip(a.names, q)},
            AvoidInfo(clearance_in=c_raw, clearance_out=c, evaluations=a.evals,
                      changed=not np.array_equal(q, raw)))


# avoid_arms' stall kinds: target clear (no clear path to it) / inside the margin.
STALL_CLEAR = "target clear"
STALL_INSIDE = "target inside the margin"


def avoid_arms(
    model: CollisionModel,
    targets: Mapping[str, float],
    prev: Mapping[str, float],
    cfg: AvoidanceConfig,
    limits: Mapping[str, tuple[float, float]],
) -> tuple[dict[str, float], dict[str, str]]:
    """Self-collision avoidance of both arms for one frame (TeleopStep).

    ``targets``: this frame's joint targets; each arm with all four position
    joints in it is avoided (:func:`track_arm_clear`), tracking from ``prev``
    (the previous command). Returns (``targets`` with those joints replaced,
    the arms STALLED this frame -> kind): kept exactly at their previous
    command although their raw targets differ from it, so the arm does not
    follow and the backstop sees no motion to report. Kind STALL_CLEAR: the
    raw targets are themselves clear (>= margin_m) but no clear straight path
    toward them was found (TeleopStep latches the operator HOLD if that
    persists); STALL_INSIDE: they lie inside the margin, the arm rests
    against the obstacle (a hand on the chest; shown, no HOLD).

    The arms are solved in turn so that neither moves into where the other
    is on the way: the first against the other arm at its previous command
    (its raw targets if it has none), the second against the first arm along
    the whole straight joint path from its previous command to its new
    values, sampled as the gate's sub-steps (_substeps; extra instances of
    the first arm). The filter moves each arm part of the way along that path
    per frame, at its own pace, and the backstop checks the step at
    interpolated sub-poses: an arm checked only against the other's new pose
    could step into the space the other has not yet left (seen on G1: both
    hands driven through each other, the SafetyLayer backstop holding both
    arms for ~1 s). With each arm's own path checked from its previous
    command (track_arm_clear), no pair of sampled points of the two paths is
    in contact (or deeper than at the previous commands).

    Order: right, then left, always (the left arm yields where both want the
    same space). Replayed on G1 (wt_sofie / nsl_anthem, two noise samples
    each), a data-dependent order (the arm whose position joints move
    farther first) tracked worse — A11 forearm error max 52-53 vs 37-38 deg,
    frames > 30 deg 107-108 vs 97-98 on nsl_anthem — with the same holds and
    penetration; a fixed order also never swaps which arm yields from one
    frame to the next.

    Non-finite input never raises: any non-finite target returns ``targets``
    unchanged (TeleopStep never passes one: it drops such frames first); a
    non-finite previous value counts as no previous value of that joint."""
    out = dict(targets)
    if not _finite(targets):
        return out, {}
    prev = {j: v for j, v in prev.items() if math.isfinite(float(v))}
    stalled: dict[str, str] = {}
    pose = {**prev, **targets}
    sides = [s for s in ("right", "left") if all(j in targets for j in model.arms[s].ik_joints)]
    path: tuple[dict[str, float], ...] = ()  # the first arm's path, previous command first
    for n, side in enumerate(sides):
        other = model.arms["left" if side == "right" else "right"].joints
        if n == 0:
            pose_s = {**pose, **{j: prev[j] for j in other if j in prev}}
        else:
            pose_s = pose
        q, info = track_arm_clear(model, pose_s, side, prev, cfg, limits, path, report=False)
        if all(j in prev and q[j] == prev[j] for j in q) and any(targets[j] != prev[j] for j in q):
            stalled[side] = STALL_CLEAR if info.clearance_in >= cfg.margin_m else STALL_INSIDE
        out.update(q)
        pose.update(q)
        if n == 0:
            own = [j for j in model.arms[side].joints if j in prev]
            a, b = {**pose_s, **{j: prev[j] for j in own}}, {**pose_s, **q}
            if any(float(a[j]) != float(b[j]) for j in own):
                caps = np.flatnonzero(model.cap_side == SIDE_PREFIX[side])
                k = _substeps(model, model.fk(a), model.fk(b), caps)
                path = tuple({j: float(a[j]) + (i / k) * (float(b[j]) - float(a[j])) for j in own}
                             for i in range(k))
    return out, stalled


def _substeps(model: CollisionModel, f0: Frames, f1: Frames, caps: NDArray[np.intp]) -> int:
    """Gate sub-steps of a move: ceil(largest endpoint displacement of
    ``caps`` / gate_step_m), 1 .. GATE_MAX_SUBSTEPS."""
    R0, p0, R1, p1 = f0.R[model.cap_body[caps]], f0.p[model.cap_body[caps]], f1.R[model.cap_body[caps]],         f1.p[model.cap_body[caps]]
    disp = 0.0
    for e in (model.cap_a[caps], model.cap_b[caps]):
        d = (p1 + np.einsum("nij,nj->ni", R1, e)) - (p0 + np.einsum("nij,nj->ni", R0, e))
        disp = max(disp, float(np.max(np.linalg.norm(d, axis=1))))
    return min(GATE_MAX_SUBSTEPS, max(1, math.ceil(disp / model.gate_step_m)))


def _push_normal(pa: NDArray[np.float64], pb: NDArray[np.float64],
                 shoulder: NDArray[np.float64]) -> NDArray[np.float64]:
    """Unit direction that moves arm point ``pa`` away from obstacle point ``pb``.
    ``pa`` on ``pb`` (axes crossing): from ``pb`` toward the arm's own
    shoulder (back out the way the arm came in), else world +z
    (deterministic fallbacks)."""
    for v in (pa - pb, shoulder - pb):
        n = float(np.linalg.norm(v))
        if n > 1e-9:
            return v / n
    return np.array([0.0, 0.0, 1.0])
