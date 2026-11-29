"""Pure metric + gate functions for the offline video evaluation harness.

numpy only (no mujoco / mediapipe), so tests/test_eval_video_metrics.py runs
offline on synthetic data. ``run_eval.py`` collects per-frame records and calls
these; thresholds live in :data:`CRITERIA` and are documented in CRITERIA.md
(fixed: do not loosen them to make a clip pass).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np

ARM_KEYPOINTS = (
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
)
# name -> (a, b) keypoints whose distance is the segment length.
SEGMENTS: dict[str, tuple[str, str]] = {
    "upper_arm_left": ("left_shoulder", "left_elbow"),
    "upper_arm_right": ("right_shoulder", "right_elbow"),
    "forearm_left": ("left_elbow", "left_wrist"),
    "forearm_right": ("right_elbow", "right_wrist"),
    "shoulder_width": ("left_shoulder", "right_shoulder"),
}
# TeleopStep stages that are NOT usable for A2 (criterion text; source_lost is a
# tick, never a frame stage, but is listed for completeness).
UNUSABLE_STAGES = frozenset({"no_body", "align_err", "nan_hold", "no_arms", "source_lost"})

# Fixed thresholds (CRITERIA.md). Changing these is a criteria change, not a fix.
CRITERIA: dict[str, dict[str, Any]] = {
    "A1": {"desc": "upper-body detection rate (6 arm keypoints present & finite), in-view frames",
           "min": 0.95},
    "A2": {"desc": "TeleopStep usable frames (not no_body/align_err/nan_hold/no_arms), in-view",
           "min": 0.95},
    "A3": {"desc": "hand landmarks present where the wrist is detected and its hand region "
                   "(0.75 x forearm around the wrist) is inside the image",
           "min": 0.85},
    "A4": {"desc": "left/right identity swaps between consecutive frames", "max": 0},
    "A5": {"desc": "bone-length CV (world3d): upper arm, forearm <= 10%, shoulder width <= 5%",
           "max": {"upper_arm": 0.10, "forearm": 0.10, "shoulder_width": 0.05}},
    "A6": {"desc": "analytic FK direction error (elbow & wrist), unsaturated frames, deg",
           "max": {"p50": 2.0, "p95": 5.0}},
    "A7": {"desc": "numik position residual p95 (m) and convergence rate",
           "max_residual_p95_m": 0.010, "min_convergence": 0.99},
    "A8": {"desc": "INFO (decision 2026-11-29): filtered |dq| per frame p95 (rad) and max sent "
                   "velocity (rad/s) -- measures clip content, not gated",
           "max_dq_p95": 0.05, "max_velocity": 3.0},
    "A8b": {"desc": "pipeline-added jitter per joint group vs its own driver (arm joints per side / "
                    "that arm's operator upper-arm+forearm turn rate; wrist joints / operator hand-orientation "
                    "turn rate), commanded max-joint |dq| p95 / driver p95, per mode; and max "
                    "sent velocity (rad/s)",
            "max_ratio": 1.2, "max_velocity": 3.0},
    "A9": {"desc": "per-joint limit saturation fraction", "max": 0.10},
    "A11": {"desc": "commanded (sent) FK wrist speed / (operator wrist speed scaled to the robot + "
                    "0.05 m/s) p95, and FK forearm direction error on every cmd frame incl. "
                    "limit-saturated ones, per mode",
            "max_ratio_p95": 1.5, "max_forearm_err_deg": 30.0},
    "A10": {"desc": "operator hand-frame orientation turn rate p95 (hand wrist / index MCP / pinky "
                    "MCP), rad/frame at 30 fps (scaled by fps/30 for other rates)",
            "max_rad_per_frame_30fps": 0.35},
}

PASS, FAIL, BLOCKED, NA = "PASS", "FAIL", "BLOCKED", "N/A"
INFO, OUT_OF_DOMAIN = "INFO", "OUT_OF_DOMAIN"

# Operating domain (decision 2026-11-29): teleop framing -- one operator, upper
# body, ~1-2 m from the camera, median shoulder width >= 12 % of the image width.
# A clip outside it is evaluated and reported, but every criterion gates as
# OUT_OF_DOMAIN (the in-domain verdict is kept in ``verdict``).
DOMAIN_MIN_SHOULDER_FRAC = 0.12

# Standing BLOCKED decisions (2026-11-29): a FAIL of these becomes BLOCKED.
STANDING_BLOCKED: dict[str, str] = {
    "A5": "decision 2026-11-29: MediaPipe pose_world_landmarks bone lengths are the model's raw "
          "output (lift copies world_xyz); retarget/IK use segment directions only",
}


# A8b joint groups (decision 2026-11-29, 2nd): each group is compared with the
# operator motion that drives it.
ARM_GROUP = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow")
WRIST_GROUP = ("wrist_yaw", "wrist_pitch", "wrist_roll")


def joint_group(joint: str) -> str | None:
    """'arm' / 'wrist' / None for an ``r_*`` / ``l_*`` joint name."""
    if joint[:2] not in ("r_", "l_"):
        return None
    rest = joint[2:]
    return "arm" if rest in ARM_GROUP else ("wrist" if rest in WRIST_GROUP else None)


def hand_frame(kp: Mapping[str, Any], side: str) -> np.ndarray | None:
    """Hand orientation (3x3, columns x/y/z) from the hand wrist, index MCP (5) and
    pinky MCP (17) keypoints -- the landmarks the retarget uses: x = palm across
    (index - pinky), y = wrist -> MCP midpoint orthogonalised, z = x cross y.
    None when a landmark is missing, non-finite or the frame is degenerate."""
    pts = [kp.get(f"{side}_hand_{n}") for n in ("wrist", "index_mcp", "pinky_mcp")]
    if any(p is None for p in pts):
        return None
    w, i, k = (np.asarray(p, dtype=np.float64) for p in pts)
    if not all(np.all(np.isfinite(v)) for v in (w, i, k)):
        return None
    x = i - k
    nx = float(np.linalg.norm(x))
    if nx < 1e-6:
        return None
    x = x / nx
    d = 0.5 * (i + k) - w
    y = d - float(np.dot(d, x)) * x
    ny = float(np.linalg.norm(y))
    if ny < 1e-6:
        return None
    y = y / ny
    return np.column_stack((x, y, np.cross(x, y)))


def rotation_angle(r0: np.ndarray, r1: np.ndarray) -> float:
    """Angle (rad) of the relative rotation r0^T r1."""
    c = (float(np.trace(r0.T @ r1)) - 1.0) / 2.0
    return math.acos(max(-1.0, min(1.0, c)))


def group_ratio(dq: Mapping[str, Sequence[float]], driver: Sequence[float]) -> dict[str, Any]:
    """{per_joint_p95, cmd_dq_p95_max_joint, operator_rate_p95, n_driver, ratio}.
    ratio None when the group has no samples or the driver p95 is 0 / missing."""
    per = {j: stats(v)["p95"] for j, v in dq.items() if v}
    cmd = max((v for v in per.values() if v is not None), default=None)
    op = stats(driver)["p95"]
    return {"per_joint_p95": per, "cmd_dq_p95_max_joint": cmd, "operator_rate_p95": op,
            "n_driver": len(driver),
            "ratio": None if cmd is None or not op else cmd / op}


def group_ratio_per_side(dq: Mapping[str, Sequence[float]],
                         driver: Mapping[str, Sequence[float]]) -> dict[str, Any]:
    """A8b arm group per arm (decision 14, 2026-11-30): each side's max-joint
    ``|dq|`` p95 (``l_*`` / ``r_*`` joints) over THAT side's driver p95.
    ``ratio`` = max over the sides that have both joint deltas and driver
    samples (a side without data is excluded; no side -> None = FAIL). A side
    whose driver p95 is 0 while it has data is inf (or 0 if its joints did not
    move either), never an exclusion. ``per_joint_p95`` = union over sides."""
    per_side: dict[str, dict[str, Any]] = {}
    for side in ("left", "right"):
        g = group_ratio({j: v for j, v in dq.items() if j.startswith(side[0] + "_")}, driver.get(side, ()))
        if g["ratio"] is None and g["cmd_dq_p95_max_joint"] is not None and g["operator_rate_p95"] is not None:
            g["ratio"] = math.inf if g["cmd_dq_p95_max_joint"] > 0 else 0.0
        per_side[side] = g
    ratios = [g["ratio"] for g in per_side.values() if g["ratio"] is not None]
    return {"per_side": per_side, "ratio": max(ratios) if ratios else None,
            "per_joint_p95": {j: v for g in per_side.values() for j, v in g["per_joint_p95"].items()}}


def shoulder_frac(kp2d: Sequence[Mapping[str, Sequence[float]] | None], widths: Sequence[float]) -> float | None:
    """Median over frames of |right_shoulder.x - left_shoulder.x| / image width."""
    vals = [
        abs(f["right_shoulder"][0] - f["left_shoulder"][0]) / w
        for f, w in zip(kp2d, widths)
        if f is not None and "right_shoulder" in f and "left_shoulder" in f and w > 0
    ]
    return float(np.median(vals)) if vals else None


# ------------------------------------------------------------------ basics
def stats(values: Iterable[float]) -> dict[str, Any]:
    """n / mean / std / p50 / p95 / max of the finite values (None when empty)."""
    a = np.asarray([v for v in values if v is not None and math.isfinite(v)], dtype=np.float64)
    if a.size == 0:
        return {"n": 0, "mean": None, "std": None, "p50": None, "p95": None, "max": None}
    return {
        "n": int(a.size),
        "mean": float(a.mean()),
        "std": float(a.std()),
        "p50": float(np.percentile(a, 50)),
        "p95": float(np.percentile(a, 95)),
        "max": float(a.max()),
    }


def angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    """Angle between two 3-vectors in degrees (nan if either is ~zero)."""
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-9 or nb < 1e-9:
        return float("nan")
    c = float(np.dot(a, b)) / (na * nb)
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def _valid_point(p: Any, conf: float | None) -> bool:
    if p is None or (conf is not None and conf <= 0.0):
        return False
    v = np.asarray(p, dtype=np.float64)
    return bool(np.all(np.isfinite(v))) and float(np.linalg.norm(v)) > 1e-9


# ------------------------------------------------------------------ detection
def detection_rates(
    scores: Sequence[Mapping[str, float] | None],
    names: Sequence[str],
    min_score: float,
) -> dict[str, float]:
    """Per keypoint: fraction of frames whose score >= min_score (None frame =
    no body = not detected)."""
    n = len(scores)
    out: dict[str, float] = {}
    for name in names:
        hit = sum(
            1 for s in scores
            if s is not None and name in s and math.isfinite(s[name]) and s[name] >= min_score
        )
        out[name] = hit / n if n else float("nan")
    return out


def upper_body_present(
    keypoints: Mapping[str, Any] | None, confidence: Mapping[str, float] | None
) -> bool:
    """All 6 arm keypoints present, finite, non-zero and confidence > 0."""
    if keypoints is None:
        return False
    conf = confidence or {}
    return all(_valid_point(keypoints.get(n), conf.get(n, 1.0)) for n in ARM_KEYPOINTS)


def rate(flags: Sequence[bool]) -> float:
    return float(sum(1 for f in flags if f)) / len(flags) if flags else float("nan")


# ------------------------------------------------------------------ bone lengths
def bone_length_stats(
    frames: Sequence[tuple[Mapping[str, Any], Mapping[str, float]] | None],
) -> dict[str, dict[str, Any]]:
    """Segment length mean/std/CV over the frames where both endpoints are valid."""
    out: dict[str, dict[str, Any]] = {}
    for seg, (a, b) in SEGMENTS.items():
        lens = []
        for fr in frames:
            if fr is None:
                continue
            kp, conf = fr
            if _valid_point(kp.get(a), conf.get(a, 1.0)) and _valid_point(kp.get(b), conf.get(b, 1.0)):
                lens.append(float(np.linalg.norm(np.asarray(kp[a]) - np.asarray(kp[b]))))
        s = stats(lens)
        s["cv"] = (s["std"] / s["mean"]) if s["n"] and s["mean"] else None
        out[seg] = s
    return out


# ------------------------------------------------------------------ L/R swaps
def lr_swaps(
    kp2d: Sequence[Mapping[str, Sequence[float]] | None],
    min_sep_frac: float = 0.25,
    ratio: float = 0.5,
) -> list[dict[str, Any]]:
    """Identity flips of the arm sides between consecutive detected frames.

    Two independent tests on 2D image keypoints (pixels):
      * shoulders: sign of (right_shoulder.x - left_shoulder.x) flips while the
        shoulder width is >= min_sep_frac of the clip's median width (a real
        turn-around passes through ~0 width; a label flip does not);
      * arms: matching the (elbow, wrist) pairs of frame t to t-1 with the sides
        crossed is cheaper than ``ratio`` x the same-side cost, and the two
        wrists are >= min_sep_frac x median shoulder width apart.
    Returns one event per flagged frame index (index into ``kp2d``).
    """
    widths = [
        abs(f["right_shoulder"][0] - f["left_shoulder"][0])
        for f in kp2d
        if f is not None and "right_shoulder" in f and "left_shoulder" in f
    ]
    if not widths:
        return []
    med_w = float(np.median(widths))
    if med_w <= 0:
        return []
    events: list[dict[str, Any]] = []
    prev: Mapping[str, Sequence[float]] | None = None
    prev_i = -1

    def pt(f: Mapping[str, Sequence[float]], n: str) -> np.ndarray | None:
        v = f.get(n)
        return None if v is None else np.asarray(v[:2], dtype=np.float64)

    for i, f in enumerate(kp2d):
        if f is None:
            continue
        if prev is not None and i - prev_i == 1:
            ls, rs, pls, prs = pt(f, "left_shoulder"), pt(f, "right_shoulder"), pt(prev, "left_shoulder"), pt(prev, "right_shoulder")
            if ls is not None and rs is not None and pls is not None and prs is not None:
                d, pd = rs[0] - ls[0], prs[0] - pls[0]
                if (
                    np.sign(d) != np.sign(pd)
                    and abs(d) >= min_sep_frac * med_w
                    and abs(pd) >= min_sep_frac * med_w
                ):
                    events.append({"frame": i, "kind": "shoulder_flip", "dx": float(d), "prev_dx": float(pd)})
            same = cross = 0.0
            ok = True
            for part in ("elbow", "wrist"):
                a, b = pt(f, f"left_{part}"), pt(f, f"right_{part}")
                pa, pb = pt(prev, f"left_{part}"), pt(prev, f"right_{part}")
                if a is None or b is None or pa is None or pb is None:
                    ok = False
                    break
                same += float(np.linalg.norm(a - pa) + np.linalg.norm(b - pb))
                cross += float(np.linalg.norm(a - pb) + np.linalg.norm(b - pa))
            if ok:
                lw, rw = pt(f, "left_wrist"), pt(f, "right_wrist")
                sep = float(np.linalg.norm(lw - rw))  # type: ignore[operator]
                if sep >= min_sep_frac * med_w and cross < ratio * same:
                    events.append({"frame": i, "kind": "arm_swap", "same_cost": same, "cross_cost": cross})
        prev, prev_i = f, i
    return events


# ------------------------------------------------------------------ joints
def joint_deltas(
    seq: Sequence[Mapping[str, float] | None], joints: Sequence[str] | None = None
) -> dict[str, list[float]]:
    """|q_t - q_{t-1}| per joint over consecutive non-None entries (a None breaks
    the chain: deltas are only taken between adjacent frames)."""
    out: dict[str, list[float]] = {}
    prev: Mapping[str, float] | None = None
    for cur in seq:
        if cur is not None and prev is not None:
            for j, v in cur.items():
                if joints is not None and j not in joints:
                    continue
                if j in prev and math.isfinite(v) and math.isfinite(prev[j]):
                    out.setdefault(j, []).append(abs(v - prev[j]))
        prev = cur
    return out


def max_velocity(
    sent: Sequence[tuple[float, Mapping[str, float]]], joints: Sequence[str] | None = None
) -> dict[str, float]:
    """Per joint max |dq/dt| between consecutive sent commands (dt > 0)."""
    out: dict[str, float] = {}
    for (t0, q0), (t1, q1) in zip(sent, sent[1:]):
        dt = t1 - t0
        if dt <= 0:
            continue
        for j, v in q1.items():
            if (joints is not None and j not in joints) or j not in q0:
                continue
            vel = abs(v - q0[j]) / dt
            if vel > out.get(j, 0.0):
                out[j] = vel
    return out


def saturation(
    seq: Sequence[Mapping[str, float] | None],
    limits: Mapping[str, tuple[float, float]],
    tol: float = 1e-3,
) -> dict[str, float]:
    """Per joint: fraction of entries (that contain the joint) at/beyond a limit."""
    out: dict[str, float] = {}
    for j, (lo, hi) in limits.items():
        vals = [q[j] for q in seq if q is not None and j in q and math.isfinite(q[j])]
        if not vals:
            continue
        hits = sum(1 for v in vals if v <= lo + tol or v >= hi - tol)
        out[j] = hits / len(vals)
    return out


def at_limit(q: Mapping[str, float], limits: Mapping[str, tuple[float, float]], joints: Iterable[str], tol: float = 1e-3) -> bool:
    for j in joints:
        if j in q and j in limits:
            lo, hi = limits[j]
            if q[j] <= lo + tol or q[j] >= hi - tol:
                return True
    return False


# ------------------------------------------------------------------ lag-tolerant (decision 8)
Vec = Any  # np.ndarray (3,) or None


def lag_tolerant_errors(robot: Sequence[Vec], op: Sequence[Vec], max_delay: int) -> list[float | None]:
    """Per frame k: min over d in [0, max_delay] of the angle (deg) between the
    robot direction at k and the operator direction at k - d (frames where
    either is missing are skipped; None if no delay matches)."""
    out: list[float | None] = []
    for k, r in enumerate(robot):
        if r is None:
            out.append(None)
            continue
        best = None
        for d in range(0, max_delay + 1):
            if k - d < 0 or op[k - d] is None:
                continue
            e = angle_deg(r, op[k - d])
            if math.isfinite(e) and (best is None or e < best):
                best = e
        out.append(best)
    return out


def best_delay(robot: Sequence[Vec], op: Sequence[Vec], max_delay: int,
               min_motion_deg: float = 2.0) -> int | None:
    """Delay (frames) maximising the mean cosine between robot[k] and op[k - d]
    -- the cross-correlation peak of the two unit-direction sequences. None when
    the operator direction never moves more than ``min_motion_deg`` from its
    first value (no motion -> no defined lag)."""
    ops = [o for o in op if o is not None]
    if not ops or max(angle_deg(ops[0], o) for o in ops) < min_motion_deg:
        return None
    best_d, best_c = None, -math.inf
    for d in range(0, max_delay + 1):
        cs = []
        for k in range(d, len(robot)):
            r, o = robot[k], op[k - d]
            if r is None or o is None:
                continue
            nr, no = float(np.linalg.norm(r)), float(np.linalg.norm(o))
            if nr > 1e-9 and no > 1e-9:
                cs.append(float(np.dot(r, o)) / (nr * no))
        if cs and float(np.mean(cs)) > best_c:
            best_d, best_c = d, float(np.mean(cs))
    return best_d


def speed_check(
    robot_w: Sequence[Vec], op_w: Sequence[Vec], bound: Sequence[float | None], dt: float,
    max_delay: int, factor: float = 1.5, slack: float = 0.05, cos_min: float = 0.7,
) -> dict[str, list[float]]:
    """Wrist-speed check (decision 8). Per frame k >= 1 with robot wrist positions
    at k-1 and k (relative to the robot shoulder, same frame as ``op_w``), robot
    speed v and operator speed reference

      v_ref = max over d in [0, max_delay] of the operator wrist speed at k - d
              (the best-matching delayed operator speed);
      catching up (not penalised): the robot wrist moves toward the operator's
              CURRENT wrist (cos >= cos_min between its displacement and
              op_w[k] - robot_w[k-1], ending closer to it than it started) no
              faster than ``bound[k]`` + slack, the
              wrist speed the slew-limited joints can produce (FK Jacobian x
              slew limit) -- such a frame's excess is 0 and ratio min(ratio, 1).

    Returns lists: ``excess`` = v - (factor x v_ref + slack), ``ratio`` =
    v / (v_ref + slack), and the zero-lag INFO versions ``excess0`` / ``ratio0``
    (operator speed at k only, no catching-up allowance)."""
    out: dict[str, list[float]] = {"excess": [], "ratio": [], "excess0": [], "ratio0": []}
    for k in range(1, len(robot_w)):
        r0, r1 = robot_w[k - 1], robot_w[k]
        if r0 is None or r1 is None:
            continue
        v = float(np.linalg.norm(r1 - r0)) / dt
        vops = []
        for d in range(0, max_delay + 1):
            j = k - d
            if j - 1 >= 0 and op_w[j] is not None and op_w[j - 1] is not None:
                vops.append(float(np.linalg.norm(op_w[j] - op_w[j - 1])) / dt)
        if op_w[k] is not None and op_w[k - 1] is not None:
            v0 = float(np.linalg.norm(op_w[k] - op_w[k - 1])) / dt
            out["excess0"].append(v - (factor * v0 + slack))
            out["ratio0"].append(v / (v0 + slack))
        v_ref = max(vops) if vops else 0.0
        e, ratio = v - (factor * v_ref + slack), v / (v_ref + slack)
        if e > 0 or ratio > 1.0:
            catching = False
            if op_w[k] is not None and bound[k] is not None:
                to_op, disp = op_w[k] - r0, r1 - r0
                nt, nd = float(np.linalg.norm(to_op)), float(np.linalg.norm(disp))
                catching = (nt > 1e-9 and nd > 1e-9 and float(np.dot(to_op, disp)) / (nt * nd) >= cos_min
                            and float(np.linalg.norm(op_w[k] - r1)) < nt  # got closer, no overshoot
                            and v <= bound[k] + slack)
            if catching:
                e, ratio = min(e, 0.0), min(ratio, 1.0)
        out["excess"].append(e)
        out["ratio"].append(ratio)
    return out


# ------------------------------------------------------------------ gate
def _status(ok: bool | None) -> str:
    return NA if ok is None else (PASS if ok else FAIL)


def evaluate_gate(m: Mapping[str, Any], blocked: Mapping[str, str] | None = None) -> dict[str, dict[str, Any]]:
    """A1..A9 verdicts from the ``gate_inputs`` block of metrics.json.

    ``m`` keys (each optional; missing -> N/A):
      a1_rate, a2_rate{mode: rate}, a3_rate (hand region inside the image),
      a4_swaps, a5_cv{upper_arm, forearm, shoulder_width} (max over sides),
      a6{p50, p95}, a7{residual_p95_m, convergence}, a8{mode: {dq_p95,
      max_velocity}} (INFO), a8b{mode: {groups: {arm: ratio, wrist: ratio}, max_velocity}}
      (a group absent from a mode -- numik has no wrist joints -- is not gated;
      arm = max over the per-side ratios, decision 14; other keys are reported only),
      a9{mode: max_fraction}, a10{p95_rad_per_frame, fps}, shoulder_frac
      (operating-domain check), a11{mode: {ratio_p95, forearm_err_max_deg}}.
      While A10 is not PASS, the wrist group of A8b
      is INVALID (counts as FAIL).
    ``blocked`` maps a criterion id to the evidence of a model limitation: a FAIL
    becomes BLOCKED (recorded with the reason); PASS stays PASS.
    :data:`STANDING_BLOCKED` applies on top. Out of the operating domain every
    status becomes OUT_OF_DOMAIN with the in-domain verdict kept in ``verdict``.
    """
    c = CRITERIA
    g: dict[str, dict[str, Any]] = {}
    standing = dict(STANDING_BLOCKED)
    if m.get("a5_source", "world3d_hip") != "world3d_hip":
        standing.pop("A5")  # decision 3 covers MediaPipe world landmarks only; depth-lifted A5 gates
    blocked = {**standing, **(blocked or {})}

    def put(cid: str, ok: bool | None, value: Any, detail: str = "") -> None:
        st = _status(ok)
        rec: dict[str, Any] = {"status": st, "value": value, "criterion": c[cid]["desc"], "detail": detail}
        if st == FAIL and blocked and cid in blocked:
            rec["status"] = BLOCKED
            rec["blocked_reason"] = blocked[cid]
        g[cid] = rec

    a1 = m.get("a1_rate")
    put("A1", None if a1 is None else a1 >= c["A1"]["min"], a1, f">= {c['A1']['min']}")
    a2 = m.get("a2_rate")
    if a2:
        put("A2", all(v >= c["A2"]["min"] for v in a2.values()), a2, f">= {c['A2']['min']} per mode")
    else:
        put("A2", None, a2)
    a3 = m.get("a3_rate")
    put("A3", None if a3 is None else a3 >= c["A3"]["min"], a3, f">= {c['A3']['min']}")
    a4 = m.get("a4_swaps")
    put("A4", None if a4 is None else a4 <= c["A4"]["max"], a4, "== 0")
    a5 = m.get("a5_cv")
    if a5 and all(a5.get(k) is not None for k in c["A5"]["max"]):
        put("A5", all(a5[k] <= v for k, v in c["A5"]["max"].items()), a5, str(c["A5"]["max"]))
    else:
        put("A5", None, a5)
    a6 = m.get("a6")
    if a6 and "p50" in a6:  # single Mode A run
        a6 = {"analytic": a6}
    if a6 and all(v.get("p50") is not None for v in a6.values()):
        # every Mode A kinematics run (ubp = production, upperbody_sim = sim) must pass
        put("A6", all(v["p50"] <= c["A6"]["max"]["p50"] and v["p95"] <= c["A6"]["max"]["p95"]
                      for v in a6.values()), a6, f"{c['A6']['max']} per kinematics")
    else:
        put("A6", None, a6)
    a7 = m.get("a7")
    if a7 and a7.get("residual_p95_m") is not None:
        put("A7", a7["residual_p95_m"] <= c["A7"]["max_residual_p95_m"]
            and a7["convergence"] >= c["A7"]["min_convergence"], a7,
            f"p95 <= {c['A7']['max_residual_p95_m']} m, conv >= {c['A7']['min_convergence']}")
    else:
        put("A7", None, a7)
    a8 = m.get("a8")
    if a8:
        ok = all(
            v.get("dq_p95") is not None and v["dq_p95"] <= c["A8"]["max_dq_p95"]
            and v.get("max_velocity") is not None and v["max_velocity"] <= c["A8"]["max_velocity"] + 1e-6
            for v in a8.values()
        )
        put("A8", ok, a8, f"dq p95 <= {c['A8']['max_dq_p95']} rad, v <= {c['A8']['max_velocity']} rad/s")
        g["A8"]["verdict"] = g["A8"]["status"]
        g["A8"]["status"] = INFO
    else:
        put("A8", None, a8)
    a10 = m.get("a10")
    a10_ok: bool | None = None
    if a10 and a10.get("p95_rad_per_frame") is not None:
        fps = a10.get("fps") or 30.0
        scaled = a10["p95_rad_per_frame"] * fps / 30.0  # same angular speed at 30 fps
        a10_ok = scaled <= c["A10"]["max_rad_per_frame_30fps"]
    a8b = m.get("a8b")
    if a8b and a10_ok is not True:
        # decision 2026-11-29 (3rd): the wrist group's denominator is not trustworthy
        a8b = {mode: dict(v, groups={g: ("INVALID" if g == "wrist" else r) for g, r in v["groups"].items()})
               for mode, v in a8b.items()}
    if a8b:
        ok = all(
            bool(v.get("groups"))
            and all(isinstance(r, (int, float)) and r <= c["A8b"]["max_ratio"] for r in v["groups"].values())
            and v.get("max_velocity") is not None and v["max_velocity"] <= c["A8b"]["max_velocity"] + 1e-6
            for v in a8b.values()
        )
        put("A8b", ok, a8b, f"each group ratio <= {c['A8b']['max_ratio']}, "
                            f"v <= {c['A8b']['max_velocity']} rad/s")
    else:
        put("A8b", None, a8b)
    a9 = m.get("a9")
    if a9:
        put("A9", all(v <= c["A9"]["max"] for v in a9.values()), a9, f"<= {c['A9']['max']} per joint")
    else:
        put("A9", None, a9)
    if a10_ok is not None:
        put("A10", a10_ok, a10, f"p95 x fps/30 <= {c['A10']['max_rad_per_frame_30fps']} rad/frame")
    else:
        put("A10", None, a10)
    a11 = m.get("a11")
    if a11:
        put("A11", all(
            v.get("ratio_p95") is not None and v["ratio_p95"] <= c["A11"]["max_ratio_p95"]
            and v.get("forearm_err_max_deg") is not None
            and v["forearm_err_max_deg"] <= c["A11"]["max_forearm_err_deg"]
            for v in a11.values()), a11,
            f"ratio p95 <= {c['A11']['max_ratio_p95']}, forearm err <= {c['A11']['max_forearm_err_deg']} deg "
            f"every frame, per mode")
    else:
        put("A11", None, a11)
    sf = m.get("shoulder_frac")
    if sf is not None and sf < DOMAIN_MIN_SHOULDER_FRAC:
        for rec in g.values():
            rec.setdefault("verdict", rec["status"])
            rec["status"] = OUT_OF_DOMAIN
            rec["domain"] = f"median shoulder width {sf:.3f} x image width < {DOMAIN_MIN_SHOULDER_FRAC}"
    return g


def gate_failed(gate: Mapping[str, Mapping[str, Any]]) -> bool:
    return any(v["status"] == FAIL for v in gate.values())
