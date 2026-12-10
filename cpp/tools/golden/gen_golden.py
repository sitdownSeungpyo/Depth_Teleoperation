"""Generate golden reference data from the Python implementation.

Run in the project's 3.11 venv (the one that runs `pytest`). Writes JSON files
under cpp/tests/golden/data/ capturing inputs + expected outputs of the Python
modules. The C++ golden tests read those JSONs and assert numeric equality, so
the port is pinned to the reference bit-for-bit (within tolerance).

    python cpp/tools/golden/gen_golden.py           # (re)write data/*.json + manifest
    python cpp/tools/golden/gen_golden.py --check   # regenerate to a temp dir, diff

The JSON is COMMITTED. Regenerate only intentionally (Python reference change
or a deliberate dependency bump) and say why in the commit message. `--check`
regenerates into a temp directory and compares against the committed files
(numeric tolerance 1e-12, mixed abs/rel), reporting every drifted file/key and
exiting nonzero, so a numpy/mujoco version drift cannot move the baseline
silently. `manifest.json` records the generator's python/numpy/mujoco/pyyaml
versions and a content hash per file (sha256 of the canonical JSON:
sort_keys, compact separators — independent of line endings / git autocrlf).

Deterministic: no timestamps; the synthetic sequences use seeded numpy RNGs
(np.random.default_rng(<fixed seed>)), so the same inputs are produced every run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import platform
import sys
import tempfile
from pathlib import Path

_BLAS_THREAD_VARS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")


def _pin_blas_threads() -> None:
    """Force single-thread BLAS. Must run before numpy's first import.

    The BLAS thread count changes reduction order, which moves results by ~1e-10
    (Apollo self-collision avoidance) against the 1e-12 golden tolerance, so a
    caller that forgot OPENBLAS_NUM_THREADS=1 got a false `--check` mismatch.
    """
    if "numpy" in sys.modules:
        raise RuntimeError(
            "gen_golden.py: numpy was imported before BLAS threads could be pinned to 1; "
            "import this script before numpy (or set OPENBLAS_NUM_THREADS/OMP_NUM_THREADS/"
            "MKL_NUM_THREADS=1 in the environment)")
    for var in _BLAS_THREAD_VARS:
        old = os.environ.get(var)
        if old is not None and old != "1":
            print(f"warning: gen_golden.py overriding {var}={old!r} -> '1'", file=sys.stderr)
        os.environ[var] = "1"


_pin_blas_threads()

import numpy as np  # noqa: E402

# repo root = cpp/tools/golden/ -> up 3
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from core.aligner import align_to_torso  # noqa: E402
from core.filter import OneEuroFilter, OneEuroParams  # noqa: E402
from core.retarget import (  # noqa: E402
    Calibration,
    RobotGeometry,
    retarget_full_upper_body,
)
from core.types import SkeletonFrame  # noqa: E402
from tracker.gravity import GravityEstimator  # noqa: E402

OUT = ROOT / "cpp" / "tests" / "golden" / "data"


def _v(a) -> list[float]:
    return [float(x) for x in np.asarray(a, dtype=np.float64).ravel()]


def gen_mathutil() -> dict:
    median_cases = [[1.0], [3.0, 1.0, 2.0], [4.0, 1.0, 2.0, 3.0], [5.0, 5.0, 1.0, 9.0, 2.0]]
    pct_cases = [([1.0, 2.0, 3.0, 4.0], 40.0), ([0.5, 0.1, 0.9, 0.3, 0.7], 50.0),
                 ([10.0, 20.0], 25.0)]
    circ_cases = [[3.0, -3.0], [0.1, 0.2, -0.1], [np.pi, -np.pi + 0.01], [0.0, 0.0]]
    return {
        "median": [{"input": c, "expected": float(np.median(c))} for c in median_cases],
        "percentile": [
            {"input": c, "p": p, "expected": float(np.percentile(c, p))} for c, p in pct_cases
        ],
        "circular_mean": [
            {
                "input": c,
                "expected": (
                    0.0
                    if abs(float(np.mean(np.sin(c)))) < 1e-12
                    and abs(float(np.mean(np.cos(c)))) < 1e-12
                    else float(np.arctan2(float(np.mean(np.sin(c))), float(np.mean(np.cos(c)))))
                ),
            }
            for c in circ_cases
        ],
    }


def gen_one_euro() -> dict:
    params = OneEuroParams(min_cutoff=0.5, beta=0.05, d_cutoff=1.0)
    f = OneEuroFilter(params)
    samples = [(0.0, 0.0), (1.0, 0.033), (1.2, 0.066), (5.0, 0.099), (5.1, 0.132), (5.0, 0.165)]
    expected = [f.update(x, t) for x, t in samples]
    return {
        "params": {"min_cutoff": 0.5, "beta": 0.05, "d_cutoff": 1.0},
        "samples": [[x, t] for x, t in samples],
        "expected": [float(e) for e in expected],
    }


def gen_gravity() -> dict:
    est = GravityEstimator(lpf_alpha=0.2, warmup_frames=3, norm_tol=0.30, axis_sign=1.0)
    g = 9.80665
    samples = [
        [0.0, -g, 0.0],
        [0.1, -g, 0.05],
        [0.0, 0.0, 0.0],       # zero -> rejected
        [0.0, -g * 2.0, 0.0],  # 2g -> outlier rejected
        [-0.05, -g, 0.0],
        [0.0, -g, 0.1],
    ]
    out = []
    for s in samples:
        up = est.update(np.array(s, dtype=np.float64))
        out.append(None if up is None else _v(up))
    # Longer seeded sequences: tilting camera, shake outliers, zero samples, a
    # flipped axis_sign; per step the update() result, up(), ready and stats.
    from tracker.gravity import tilt_degrees

    rng = np.random.default_rng(1101)
    sequences = []
    for p in (
        {"lpf_alpha": 0.05, "warmup_frames": 5, "norm_tol": 0.20, "axis_sign": -1.0},
        {"lpf_alpha": 0.5, "warmup_frames": 1, "norm_tol": 0.05, "axis_sign": 1.0},
    ):
        e = GravityEstimator(**p)
        steps = []
        for i in range(40):
            tilt = 0.3 * math.sin(i / 7.0)
            a = g * np.array([math.sin(tilt), -math.cos(tilt), 0.1 * math.cos(i / 5.0)])
            a = a + rng.normal(0.0, 0.08, 3)
            if i % 11 == 7:
                a = a * 1.8   # shake -> outlier
            if i == 13:
                a = np.zeros(3)  # dropped sample
            res = e.update(a)
            up = e.up
            steps.append({
                "accel": _v(a),
                "result": None if res is None else _v(res),
                "up": None if up is None else _v(up),
                "ready": bool(e.ready),
                "stats": list(e.stats),
            })
        sequences.append({"params": p, "steps": steps})

    tilt_cases = []
    for up_v, lvl in (([0.0, -1.0, 0.0], [0.0, -1.0, 0.0]), ([1.0, 0.0, 0.0], [0.0, -1.0, 0.0]),
                      ([0.1, -0.98, 0.05], [0.0, -1.0, 0.0]), ([0.0, 2.0, 0.0], [0.0, -1.0, 0.0]),
                      ([0.3, -0.4, 0.5], [0.0, 0.0, 3.0])):
        tilt_cases.append({"up": up_v, "level_up": lvl,
                           "expected": float(tilt_degrees(np.array(up_v), np.array(lvl)))})
    return {
        "params": {"lpf_alpha": 0.2, "warmup_frames": 3, "norm_tol": 0.30, "axis_sign": 1.0},
        "samples": samples,
        "expected_up": out,
        "sequences": sequences,
        "tilt": tilt_cases,
    }


def _pose(name: str) -> SkeletonFrame:
    """Synthetic camera-frame poses (+x right, +y down image convention for a
    MediaPipe-like world frame; we pass gravity_up=[0,-1,0])."""
    if name == "tpose":
        kp = {
            "head": [0.0, -0.55, 0.0],
            "left_shoulder": [0.20, -0.30, 0.0],
            "right_shoulder": [-0.20, -0.30, 0.0],
            "left_elbow": [0.45, -0.30, 0.0],
            "right_elbow": [-0.45, -0.30, 0.0],
            "left_wrist": [0.70, -0.30, 0.0],
            "right_wrist": [-0.70, -0.30, 0.0],
            "left_hip": [0.12, 0.10, 0.0],
            "right_hip": [-0.12, 0.10, 0.0],
        }
    elif name == "bent":
        kp = {
            "head": [0.0, -0.55, 0.0],
            "left_shoulder": [0.20, -0.30, 0.0],
            "right_shoulder": [-0.20, -0.30, 0.0],
            "left_elbow": [0.42, -0.30, 0.05],
            "right_elbow": [-0.42, -0.30, 0.05],
            "left_wrist": [0.42, -0.10, 0.22],
            "right_wrist": [-0.42, -0.10, 0.22],
            "left_hip": [0.12, 0.10, 0.0],
            "right_hip": [-0.12, 0.10, 0.0],
        }
    else:  # "reach" — frontal reach toward camera (+z)
        kp = {
            "head": [0.0, -0.55, 0.0],
            "left_shoulder": [0.20, -0.30, 0.0],
            "right_shoulder": [-0.20, -0.30, 0.0],
            "left_elbow": [0.28, -0.28, 0.22],
            "right_elbow": [-0.28, -0.28, 0.22],
            "left_wrist": [0.30, -0.26, 0.46],
            "right_wrist": [-0.30, -0.26, 0.46],
            "left_hip": [0.12, 0.10, 0.0],
            "right_hip": [-0.12, 0.10, 0.0],
        }
    keypoints = {k: np.array(v, dtype=np.float64) for k, v in kp.items()}
    confidence = {k: 1.0 for k in kp}
    return SkeletonFrame(timestamp=0.0, keypoints=keypoints, confidence=confidence)


def gen_aligner() -> list:
    cases = []
    grav = [0.0, -1.0, 0.0]
    for name in ("tpose", "bent", "reach"):
        frame = _pose(name)
        aligned = align_to_torso(frame, gravity_up=np.array(grav, dtype=np.float64))
        cases.append(
            {
                "name": name,
                "keypoints": {k: _v(v) for k, v in frame.keypoints.items()},
                "confidence": {k: float(c) for k, c in frame.confidence.items()},
                "gravity_up": grav,
                "expected_rotation": [_v(row) for row in aligned.rotation],
                "expected_rpy": list(aligned.rpy),
                "expected_keypoints": {k: _v(v) for k, v in aligned.keypoints.items()},
            }
        )
    return cases


def gen_retarget_sequences() -> list:
    """Noisy sequences at the singular poses (ubp T-pose / straight reach,
    upperbody_sim hanging) retargeted with prev = the previous output: pins
    the branch choice, nearest-representative and cone blends in C++."""
    from core.aligner import AlignedFrame
    from core.retarget import retarget_arm

    rng = np.random.default_rng(31337)
    seqs = []
    down, fwd, out_, up = (np.array([0, -1.0, 0]), np.array([0, 0, 1.0]),
                           np.array([1.0, 0, 0]), np.array([0, 1.0, 0]))
    cases = [("ubp", "right", out_, up), ("ubp", "right", out_, fwd), ("ubp", "left", -out_, fwd),
             ("ubp", "right", fwd, fwd), ("upperbody_sim", "right", down, fwd),
             ("upperbody_sim", "left", down, down), ("ubp", "right", out_, out_)]
    for kin, side, u, f in cases:
        robot = RobotGeometry(0.25, 0.25, (0.0, 0.0, 0.0), kinematics=kin)
        cal = Calibration(operator_arm_length=0.5, rest_offsets={f"{side[0]}_shoulder_yaw": 0.05})
        sh = np.array([0.18 if side == "right" else -0.18, 0.0, 0.0])
        prev = None
        steps = []
        for i in range(40):
            el = sh + 0.28 * u + rng.normal(0, 0.006, 3)
            wr = sh + 0.28 * u + 0.26 * f + rng.normal(0, 0.006, 3)
            kp = {f"{side}_shoulder": sh, f"{side}_elbow": el, f"{side}_wrist": wr}
            o = retarget_arm(AlignedFrame(kp, np.eye(3), (0.0, 0.0, 0.0)), side, robot, cal,
                             prev=prev)
            steps.append({"keypoints": {k: _v(v) for k, v in kp.items()},
                          "prev": None if prev is None else {k: float(v) for k, v in prev.items()},
                          "expected": {k: float(v) for k, v in o.items()}})
            prev = o
        seqs.append({"kinematics": kin, "side": side,
                     "rest_offsets": {k: float(v) for k, v in cal.rest_offsets.items()},
                     "steps": steps})

    # Over-the-top abduction (130 deg) then forward with the soft limits passed:
    # the branch saturates at the roll limit instead of switching mid-motion
    # (hw-safety re-review #3 item 3); limit-driven switches only without prev
    # or near the junction.
    from core.config import load_config

    mech = load_config(ROOT / "config" / "ubp.yaml")["filter"]["mechanical_limits"]
    limits = {j: (lo * 0.9, hi * 0.9) for j, (lo, hi) in mech.items()}
    robot = RobotGeometry(0.25, 0.25, (0.0, 0.0, 0.0), kinematics="ubp")
    cal = Calibration(operator_arm_length=0.5)
    sh = np.array([0.18, 0.0, 0.0])
    fwd_dir = np.array([0.0, 0.0, 1.0])

    def rot(axis, ang):  # noqa: ANN001
        a = np.asarray(axis, float) / np.linalg.norm(axis)
        k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
        return np.eye(3) + math.sin(ang) * k + (1 - math.cos(ang)) * (k @ k)

    us = [rot(fwd_dir, math.radians(130.0 * k / 29)) @ down for k in range(30)]
    a130 = us[-1]
    for k in range(1, 21):
        s_ = k / 20
        v = (1 - s_) * a130 + s_ * fwd_dir
        us.append(v / np.linalg.norm(v))
    prev = None
    steps = []
    for u in us:
        ax = np.cross(u, fwd_dir if abs(float(np.dot(u, fwd_dir))) < 0.9 else up)
        f = rot(ax, math.radians(30.0)) @ u
        kp = {"right_shoulder": sh, "right_elbow": sh + 0.28 * u, "right_wrist": sh + 0.28 * u + 0.26 * f}
        o = retarget_arm(AlignedFrame(kp, np.eye(3), (0.0, 0.0, 0.0)), "right", robot, cal,
                         prev=prev, limits=limits)
        steps.append({"keypoints": {k: _v(v) for k, v in kp.items()},
                      "prev": None if prev is None else {k: float(v) for k, v in prev.items()},
                      "expected": {k: float(v) for k, v in o.items()}})
        prev = o
    seqs.append({"kinematics": "ubp", "side": "right", "rest_offsets": {},
                 "limits": {j: [lo, hi] for j, (lo, hi) in limits.items()}, "steps": steps})
    return seqs


def gen_retarget() -> list:
    cases = []
    for kin in ("ubp", "upperbody_sim"):
        for c in _gen_retarget(kin):
            c["kinematics"] = kin
            c["name"] = f"{kin}:{c['name']}"
            cases.append(c)
    return cases


def _gen_retarget(kinematics: str) -> list:
    robot = RobotGeometry(upper_arm_length=0.25, lower_arm_length=0.25,
                          shoulder_offset=(0.0, 0.0, 0.0), kinematics=kinematics)
    grav = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    cal = Calibration(operator_arm_length=0.50)
    cases = []
    for name in ("tpose", "bent", "reach"):
        aligned = align_to_torso(_pose(name), gravity_up=grav)
        for decouple in (False, True):
            out = retarget_full_upper_body(aligned, robot, cal, decouple_pitch_elbow=decouple)
            cases.append(
                {
                    "name": f"{name}_{'decoupled' if decouple else 'coupled'}",
                    "aligned_keypoints": {k: _v(v) for k, v in aligned.keypoints.items()},
                    "rpy": list(aligned.rpy),
                    "robot": {"upper": 0.25, "lower": 0.25},
                    "calibration": {"operator_arm_length": 0.50, "rest_offsets": {}},
                    "decouple": decouple,
                    "expected": {j: float(v) for j, v in out.items()},
                }
            )

    # Hand keypoints -> wrist yaw/pitch branch, incl. its degenerate exits, a
    # failing arm (zero-vector elbow -> that arm omitted, defaults kept) and a
    # calibration with rest offsets (offset subtraction + _wrap_pi).
    offsets = {"r_shoulder_pitch": 0.1, "r_wrist_yaw": -3.0, "l_wrist_yaw": 3.0,
               "l_wrist_pitch": -0.4, "r_shoulder_yaw": 2.9, "torso_yaw": 0.5}
    for name, mutate, rest in (
        ("bent_hands", None, {}),
        ("reach_hands", None, {}),
        ("bent_hands", "middle_at_wrist", {}),
        ("bent_hands", "palm_collapsed", {}),
        ("hang_hands", None, {}),
        ("reach_hands", "left_elbow_zero", {}),
        ("bent_hands", None, offsets),
        ("reach_hands", None, offsets),
    ):
        aligned = align_to_torso(_hand_pose(name), gravity_up=grav)
        kp = dict(aligned.keypoints)
        if mutate == "middle_at_wrist":  # ||hm - wrist|| <= 1e-4 -> branch skipped
            kp["right_hand_middle_mcp"] = kp["right_wrist"].copy()
            kp["left_hand_middle_mcp"] = kp["left_wrist"] + 5e-5
        elif mutate == "palm_collapsed":  # index == pinky -> (0, 0) but keys present
            kp["right_hand_index_mcp"] = kp["right_hand_pinky_mcp"].copy()
            kp["left_hand_index_mcp"] = kp["left_hand_pinky_mcp"].copy()
        elif mutate == "left_elbow_zero":
            kp["left_elbow"] = np.zeros(3)
        aligned.keypoints = kp
        cal_r = Calibration(operator_arm_length=0.50, rest_offsets=dict(rest))
        for decouple in (False, True):
            out = retarget_full_upper_body(aligned, robot, cal_r, decouple_pitch_elbow=decouple)
            tag = "_".join(x for x in (name, mutate, "offsets" if rest else None) if x)
            cases.append(
                {
                    "name": f"{tag}_{'decoupled' if decouple else 'coupled'}",
                    "aligned_keypoints": {k: _v(v) for k, v in kp.items()},
                    "rpy": list(aligned.rpy),
                    "robot": {"upper": 0.25, "lower": 0.25},
                    "calibration": {"operator_arm_length": 0.50,
                                    "rest_offsets": {k: float(v) for k, v in rest.items()}},
                    "decouple": decouple,
                    "expected": {j: float(v) for j, v in out.items()},
                }
            )
    return cases


_HANDS = {
    # name -> per-side offsets from the wrist (camera frame) for middle/index/pinky MCP.
    "bent_hands": {
        "right": ([-0.02, 0.07, 0.05], [0.02, 0.06, 0.06], [-0.06, 0.06, 0.03]),
        "left": ([0.02, 0.07, 0.05], [-0.02, 0.06, 0.06], [0.06, 0.06, 0.03]),
    },
    "reach_hands": {
        "right": ([0.0, 0.03, 0.08], [0.03, 0.0, 0.07], [-0.04, 0.02, 0.06]),
        "left": ([0.01, -0.02, 0.09], [0.0, -0.04, 0.07], [0.0, 0.04, 0.07]),
    },
    "hang_hands": {  # forearm parallel to gravity -> wrist yaw 0, pitch still set
        "right": ([0.0, 0.08, 0.03], [0.03, 0.07, 0.0], [-0.03, 0.07, 0.01]),
        "left": ([0.02, 0.08, 0.0], [-0.03, 0.07, 0.02], [0.03, 0.07, -0.01]),
    },
}


def _hand_pose(name: str) -> SkeletonFrame:
    """Camera-frame pose with MediaPipe-style hand MCP keypoints."""
    if name == "hang_hands":
        frame = _pose("tpose")
        kp = dict(frame.keypoints)
        kp["right_elbow"] = np.array([-0.22, -0.05, 0.10])
        kp["right_wrist"] = np.array([-0.22, 0.20, 0.10])  # forearm straight down (+y)
        kp["left_elbow"] = np.array([0.22, -0.05, 0.10])
        kp["left_wrist"] = np.array([0.22, 0.20, 0.10])
    else:
        frame = _pose("bent" if name == "bent_hands" else "reach")
        kp = dict(frame.keypoints)
    for side, (mid, idx, pinky) in _HANDS[name].items():
        w = kp[f"{side}_wrist"]
        kp[f"{side}_hand_middle_mcp"] = w + np.array(mid)
        kp[f"{side}_hand_index_mcp"] = w + np.array(idx)
        kp[f"{side}_hand_pinky_mcp"] = w + np.array(pinky)
    return SkeletonFrame(timestamp=0.0, keypoints=kp, confidence={k: 1.0 for k in kp})


def gen_calibration() -> dict:
    """CalibrationCollector over a seeded noisy hand pose (deque cap, a frame with a
    failing right arm), finalise with/without robot, then retarget with the
    resulting rest offsets; plus estimate_arm_length."""
    from core.retarget import CalibrationCollector, estimate_arm_length

    rng = np.random.default_rng(4242)
    grav = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    robot = RobotGeometry(upper_arm_length=0.25, lower_arm_length=0.25,
                          shoulder_offset=(0.0, 0.0, 0.0))
    target = 10
    frames = []
    for i in range(13):  # 13 > target -> the first 3 are evicted
        base = _hand_pose("bent_hands" if i % 2 else "reach_hands")
        kp = {k: v + rng.normal(0.0, 0.006, 3) for k, v in base.keypoints.items()}
        aligned = align_to_torso(SkeletonFrame(timestamp=0.0, keypoints=kp,
                                               confidence=base.confidence), gravity_up=grav)
        if i == 8:
            aligned.keypoints = dict(aligned.keypoints, right_elbow=np.zeros(3))
        frames.append(aligned)

    def fr(a) -> dict:
        return {"keypoints": {k: _v(v) for k, v in a.keypoints.items()}, "rpy": list(a.rpy)}

    def with_robot(seq: list) -> list:
        results = []
        for decouple in (False, True):
            col = CalibrationCollector(target_frames=target)
            for f in seq:
                col.push(f)
            cal = col.finalise(robot=robot, decouple_pitch_elbow=decouple)
            after = []
            for f in seq[-4:]:
                out = retarget_full_upper_body(f, robot, cal, decouple_pitch_elbow=decouple)
                after.append({j: float(v) for j, v in out.items()})
            results.append({
                "decouple": decouple,
                "operator_arm_length": float(cal.operator_arm_length),
                "rest_offsets": {k: float(v) for k, v in cal.rest_offsets.items()},
                "retarget_last4": after,
            })
        return results

    results = with_robot(frames)  # mixed poses: elbow/wrist spread too large -> no offsets
    # Arms hanging (calibration pose) + 6 mm noise: elbow / wrist-pitch offsets
    # are well-conditioned and captured; shoulder joints never are.
    rest = []
    for i in range(target):
        base = _hand_pose("hang_hands")
        kp = {k: v + rng.normal(0.0, 0.006, 3) for k, v in base.keypoints.items()}
        rest.append(align_to_torso(SkeletonFrame(timestamp=0.0, keypoints=kp,
                                                 confidence=base.confidence), gravity_up=grav))
    rest_results = with_robot(rest)
    col = CalibrationCollector(target_frames=target)
    for f in frames:
        col.push(f)
    no_robot = col.finalise()
    return {
        "target_frames": target,
        "robot": {"upper": 0.25, "lower": 0.25},
        "frames": [fr(f) for f in frames],
        "no_robot": {"operator_arm_length": float(no_robot.operator_arm_length),
                     "rest_offsets": {k: float(v) for k, v in no_robot.rest_offsets.items()}},
        "with_robot": results,
        "rest_frames": [fr(f) for f in rest],
        "rest_with_robot": rest_results,
        "arm_length": [{"keypoints": {k: _v(v) for k, v in f.keypoints.items()},
                        "expected": float(estimate_arm_length(f.keypoints))}
                       for f in frames[:3]],
    }


def gen_numik() -> dict:
    """Numerical IK on the real robot model. Needs `mujoco` installed; the model
    + arm config come from config/ubp.yaml so C++ replays the identical setup."""
    from core.config import load_config
    from core.robot_model import RobotModel

    cfg = load_config(ROOT / "config" / "ubp.yaml")
    rc = dict(cfg["robot"])
    rc["model_path"] = str((ROOT / rc["model_path"]).resolve())  # absolutize for both sides
    rm = RobotModel(rc)

    # Operator points in the torso frame T (+x right, +y up, +z fwd). Only the
    # directions matter (the shoulder offsets are arbitrary; solve_arm uses the
    # robot's own link lengths), but the sequence matters (warm-start).
    poses = [
        ("right", [-0.18, 0.0, 0.0], [-0.18, -0.26, 0.0], [-0.18, -0.52, 0.0]),   # hang
        # straight backward from the hang: the q = 0 stall (stall nudge)
        ("right", [-0.18, 0.0, 0.0], [-0.18, 0.0, -0.26], [-0.18, 0.0, -0.52]),
        ("right", [-0.18, 0.0, 0.0], [-0.18, -0.26, 0.0], [-0.18, -0.52, 0.0]),   # hang
        ("right", [-0.18, 0.0, 0.0], [-0.18, 0.0, 0.26], [-0.18, 0.0, 0.52]),     # reach fwd
        ("right", [-0.18, 0.0, 0.0], [-0.18, -0.26, 0.0], [-0.18, -0.26, 0.26]),  # bent
        ("left", [0.18, 0.0, 0.0], [0.18, -0.26, 0.0], [0.18, -0.52, 0.0]),
        ("left", [0.18, 0.0, 0.0], [0.18, 0.0, 0.26], [0.18, 0.0, 0.52]),
        ("left", [0.18, 0.0, 0.0], [0.18, -0.26, 0.0], [0.18, -0.26, 0.26]),
    ]
    calls = []
    for side, sh, el, wr in poses:
        sol = rm.solve_arm(side, np.array(sh), np.array(el), np.array(wr))
        call = {
            "side": side, "shoulder": sh, "elbow": el, "wrist": wr,
            "expected": (None if sol is None else {k: float(v) for k, v in sol.items()}),
        }
        if sol is not None:
            call["status"] = rm.arms[side].ik.last_status
        calls.append(call)

    ik = rc.get("ik", {})
    return {
        "config": {
            # Repo-relative (posix) so the committed file is machine-independent;
            # the C++ test resolves it against the repo root.
            "model_path": Path(rc["model_path"]).relative_to(ROOT).as_posix(),
            "operator_to_robot_R": rc.get("operator_to_robot_R", [[1, 0, 0], [0, 1, 0], [0, 0, 1]]),
            "ik": {
                "damping": float(ik.get("damping", 0.08)),
                "max_iters": int(ik.get("max_iters", 16)),
                "pos_tol": float(ik.get("pos_tol", 2e-3)),
                "step_clip": float(ik.get("step_clip", 0.35)),
                "max_target_step_m": float(ik.get("max_target_step_m", 0.0)),
            },
            "joint_limits": {k: [float(v[0]), float(v[1])]
                             for k, v in (rc.get("joint_limits") or {}).items()},
            "arms": rc["arms"],
        },
        "link_lengths": {s: [float(v[0]), float(v[1])] for s, v in rm.link_lengths().items()},
        "calls": calls,
    }


def _cmd_json(c) -> dict:
    return {"timestamp": float(c.timestamp), "source_frame_ts": float(c.source_frame_ts),
            "positions": {k: float(v) for k, v in c.positions.items()}}


def gen_publisher() -> dict:
    """InterpolatingPublisherBase._interpolate + Dynamixel rad->unit conversion.

    The publisher clock (``_clock``: set_target arrival times) is a fake driven
    by the script; every set_target records its arrival so the C++ test replays
    it through set_clock()."""
    from core.types import JointCommand
    from publisher.dynamixel_publisher import angle_rad_to_dxl_unit
    from publisher.mock_publisher import MockPublisher

    def fake_clock_pub() -> tuple[MockPublisher, list[float]]:
        clk = [0.0]
        p = MockPublisher()
        p._clock = lambda: clk[0]  # noqa: SLF001 (test seam)
        return p, clk

    a = JointCommand(timestamp=0.0, positions={"j1": 0.0, "j2": 1.0}, source_frame_ts=0.0)
    b = JointCommand(timestamp=0.1, positions={"j1": 1.0, "j2": -1.0, "j3": 0.5},
                     source_frame_ts=0.05)
    arr_a, warm_now, arr_b = 0.001, 0.005, 0.102
    mp, clk = fake_clock_pub()
    clk[0] = arr_a
    mp.set_target(a)
    warm = _cmd_json(mp._interpolate(warm_now))  # noqa: SLF001 first target: a exactly
    clk[0] = arr_b
    mp.set_target(b)  # ramp a -> b over 0.1 s from arrival 0.102; j3 carried
    # before arrival (hold), u = 0, 0.48, >= 1 (b exactly), stale (age 0.3) -> b
    nows = [0.05, 0.102, 0.15, 0.25, 0.4]
    interp = []
    for now in nows:
        c = mp._interpolate(now)  # noqa: SLF001 (pinning the reference behaviour)
        interp.append(None if c is None else _cmd_json(c))

    mp1, clk1 = fake_clock_pub()
    clk1[0] = 0.0
    mp1.set_target(a)  # first target after start -> a exactly
    single = _cmd_json(mp1._interpolate(0.2))  # noqa: SLF001

    angles = [0.0, 1.5707963267948966, -1.5707963267948966, 3.14159, -3.14159, 0.5, 10.0, -10.0]
    dxl = [{"angle": ang, "unit": int(angle_rad_to_dxl_unit(ang))} for ang in angles]
    from publisher.dynamixel_publisher import JointDirection

    dirs = [JointDirection(), JointDirection(-1.0, 0.25, -1.0, 1.0), JointDirection(1.0, -0.4, 0.0, 2.5)]
    dxl_dir = [{"sign": d.sign, "zero_offset_rad": d.zero_offset_rad, "min_rad": d.min_rad,
                "max_rad": d.max_rad, "angle": ang, "servo": d.to_servo(ang),
                "model": d.to_model(ang), "unit": int(angle_rad_to_dxl_unit(d.to_servo(ang)))}
               for d in dirs for ang in angles if abs(ang) < 5.0]

    # Interleaved set_target (at an arrival time on the fake publisher clock) /
    # _interpolate sequence: none-yet, first target exact, ramp from the last
    # emitted value (u = 0, clock behind arrival -> hold, mid-ramp), mid-ramp
    # retarget (ramp restarts from the emitted value; joint only in the old
    # target dropped, only in the new one carried), the snap cases (span 0 with
    # new positions, span < 0, span > stale threshold, re-sent current target),
    # a target already stale on arrival, stale mid-ramp, and a clock step back
    # after a stale snap (never moves back toward the ramp start).
    def J(ts: float, pos: dict, sft: float) -> JointCommand:
        return JointCommand(timestamp=ts, positions=pos, source_frame_ts=sft)

    h = J(1.47, {"j1": 1.0}, 1.46)
    script = [
        ("interp", 0.0),
        ("set", J(1.0, {"j1": 0.0, "j2": 1.0}, 0.95), 1.002),
        ("interp", 1.005),                                       # first target: exact
        ("set", J(1.1, {"j1": 1.0, "j2": -1.0, "j3": 0.5}, 1.05), 1.103),  # span 0.1
        ("interp", 1.103), ("interp", 1.09), ("interp", 1.133), ("interp", 1.153),
        ("set", J(1.15, {"j1": -1.0, "j2": 0.5}, 1.12), 1.155),  # retarget, span 0.05
        ("interp", 1.155), ("interp", 1.17), ("interp", 1.2), ("interp", 1.21),
        ("set", J(1.2, {"j1": 2.0, "j4": 3.0}, 1.18), 1.212),    # span 0.05
        ("interp", 1.222),
        ("set", J(1.2, {"j1": 0.3, "j4": 3.0}, 1.19), 1.225),    # span 0: snap
        ("interp", 1.226),
        ("set", J(1.19, {"j1": -0.4}, 1.2), 1.23),               # span < 0: snap
        ("interp", 1.231),
        ("set", J(1.44, {"j1": 0.6}, 1.43), 1.441),              # span 0.25 > 0.2: snap
        ("interp", 1.442),
        ("set", h, 1.471),                                       # span 0.03
        ("interp", 1.48),
        ("set", h, 1.482),                                       # re-sent: snap
        ("interp", 1.483),
        ("set", J(1.5, {"j1": 0.0}, 1.49), 1.75),                # stale on arrival
        ("interp", 1.751), ("interp", 2.0),
        ("set", J(1.6, {"j1": -1.0}, 1.59), 2.001),              # span 0.1, ts old
        ("interp", 2.002),
        ("set", J(2.1, {"j1": 1.0}, 2.09), 2.101),               # span 0.5, never emitted
        ("set", J(2.2, {"j1": 0.5}, 2.19), 2.201),               # span 0.1 from -1.0
        ("interp", 2.22), ("interp", 2.41), ("interp", 2.25),    # stale, then clock back
    ]
    mp2, clk2 = fake_clock_pub()
    ops = []
    for kind, arg, *rest in script:
        if kind == "set":
            clk2[0] = rest[0]
            mp2.set_target(arg)
            ops.append({"op": "set", "cmd": _cmd_json(arg), "arrival": rest[0]})
        else:
            c = mp2._interpolate(arg)  # noqa: SLF001
            ops.append({"op": "interp", "now": arg,
                        "expected": None if c is None else _cmd_json(c)})

    return {
        "ops": ops,
        "cmdA": _cmd_json(a),
        "cmdB": _cmd_json(b),
        "arrivalA": arr_a,
        "arrivalB": arr_b,
        "warm": {"now": warm_now, "expected": warm},
        "nows": nows,
        "interp": interp,
        "single": {"cmd": _cmd_json(a), "arrival": 0.0, "now": 0.2, "expected": single},
        "dxl": dxl,
        "dxl_dir": dxl_dir,
    }


def _enc(v: float):
    """JSON has no NaN/Inf: encode non-finite values as strings."""
    if v != v:
        return "nan"
    if v in (float("inf"), float("-inf")):
        return "inf" if v > 0 else "-inf"
    return float(v)


def gen_safety() -> dict:
    """Scripted SafetyLayer scenarios (injected clock, no watchdog thread).

    Each step sets the clock to ``t`` then applies ``ops`` in order:
    ["press"|"release", key], ["update", positions, conf], ["estop"], ["reset"],
    ["tick"]. Recorded per step: every set_target's positions, the estopped flag,
    the on_estop call count and the result of each reset.
    """
    from core.safety import SafetyConfig, SafetyLayer
    from core.types import JointCommand

    class Hot:
        def __init__(self) -> None:
            self.held: set[str] = set()

        def is_pressed(self, key: str) -> bool:
            return key in self.held

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

    class Pub:
        def __init__(self, pose: dict[str, float]) -> None:
            self.sent: list[dict[str, float]] = []
            self.estop_calls = 0
            self.pose = pose

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def set_target(self, c: JointCommand) -> None:
            self.sent.append(dict(c.positions))

        def current(self):
            return None

        def on_estop(self) -> None:
            self.estop_calls += 1

        def current_joint_state(self) -> dict[str, float]:
            return dict(self.pose)

    def run(name: str, cfg_d: dict, pose: dict | None, use_hotkey: bool,
            script: list) -> dict:
        t = [0.0]
        pub, hot = Pub(pose or {}), Hot()
        cfg = SafetyConfig(watchdog_thread=False, **cfg_d)
        s = SafetyLayer(publisher=pub, config=cfg, hotkey=hot if use_hotkey else None,
                        clock=lambda: t[0])
        steps = []
        for ops in script:
            dt = 0.05
            if ops and ops[0] == "gap":
                dt, ops = 1.0, ops[1:]
            t[0] += dt
            n0 = len(pub.sent)
            resets = []
            enc_ops = []
            for op in ops:
                kind = op[0]
                if kind == "press":
                    hot.held.add(op[1])
                elif kind == "release":
                    hot.held.discard(op[1])
                elif kind == "update":
                    s.update(JointCommand(timestamp=t[0], positions=dict(op[1]),
                                          source_frame_ts=t[0]), mean_confidence=op[2])
                elif kind == "estop":
                    s.trigger_estop("golden")
                elif kind == "reset":
                    resets.append(bool(s.reset_estop()))
                elif kind == "tick":
                    s.watchdog_tick()
                if kind == "update":
                    enc_ops.append(["update", {k: _enc(v) for k, v in op[1].items()},
                                    _enc(op[2])])
                else:
                    enc_ops.append(list(op))
            steps.append({
                "t": t[0],
                "ops": enc_ops,
                "sent": [{k: float(v) for k, v in p.items()} for p in pub.sent[n0:]],
                "estopped": bool(s.estopped),
                "estop_calls": pub.estop_calls,
                "resets": resets,
            })
        return {
            "name": name,
            "config": cfg_d,
            "pose": None if pose is None else {k: _enc(v) for k, v in pose.items()},
            "hotkey": use_hotkey,
            "steps": steps,
        }

    nan, inf = float("nan"), float("inf")
    base = {
        "confidence_threshold": 0.5, "loss_grace_period_s": 0.1, "ramp_to_safe_s": 0.3,
        "watchdog_factor": 3, "cycle_dt_s": 0.05, "max_output_velocity_rad_s": 1.5,
        "safe_pose": {"a": 0.0, "b": 0.2},
        "require_reference": False, "allow_without_deadman": False,
    }
    track = {"a": 1.0, "b": -0.5}
    U = lambda p, c=1.0: ["update", p, c]  # noqa: E731

    # 1) main: feedback for "a" only -> "b" passes through first (require_reference
    #    False); full deadman / loss / estop / reset / joint drop-out sequence.
    script: list[list] = [[["press", "space"], U(track)]]
    script += [[U(track)] for _ in range(8)]                    # converge under slew
    script += [[U(track, 0.0)] for _ in range(10)]              # loss -> ramp to safe
    script += [[U(track, nan)] for _ in range(2)]               # NaN conf == loss
    script += [[U(track, 1.0)] for _ in range(4)]               # recovery: slewed
    script += [[["release", "space"], U({"a": -1.0, "b": 1.0})]]
    script += [[U({"a": -1.0, "b": 1.0})] for _ in range(2)]    # deadman released: hold
    script += [[["press", "space"], U({"a": -1.0, "b": 1.0})]]  # re-press: slewed
    script += [[U({"a": nan, "b": 0.0})], [U({"a": 0.0, "b": inf})]]  # non-finite: hold
    script += [[U({"a": -1.0, "b": 1.0}, inf)]]                 # inf conf (>= thr): ok
    script += [[U({"a": -1.0})] for _ in range(3)]              # b drops out: held
    script += [[U({"a": -1.0, "b": -1.5})] for _ in range(2)]   # b back far: slewed
    script += [[["estop"], U({"a": 2.0, "b": 2.0})]]            # estop: hold last sent
    script += [[["reset"], U({"a": 2.0, "b": 2.0})]]            # refused: deadman held
    script += [[["release", "space"], ["reset"], U({"a": 2.0, "b": 2.0})]]
    script += [[["press", "space"], U({"a": 2.0, "b": 2.0})]]   # resume: slewed
    script += [[U({"a": 2.0, "b": 2.0})]]
    script += [["gap", U({"a": -2.0, "b": -2.0})]]              # dt capped
    script += [[["press", "esc"], U({"a": 0.0, "b": 0.0})]]     # estop hotkey
    script += [[["release", "esc"], ["release", "space"], ["reset"], ["press", "space"],
                U({"a": 0.0, "b": 0.0})]]
    script += [["gap", ["tick"]]]                               # stall -> watchdog
    scenarios = [run("main", base, {"a": 0.3}, True, script)]

    # 2) require_reference: "a" has feedback, "c" has NaN feedback (== none), "b"
    #    has none -> only "a" is ever sent; "b"/"c" omitted.
    rr = dict(base, require_reference=True)
    script = [[["press", "space"], U({"a": 1.0, "b": 1.0, "c": 1.0})]]
    script += [[U({"a": 1.0, "b": 1.0, "c": 1.0})] for _ in range(4)]
    script += [[U({"b": 1.0})]]                                 # only no-ref joint: hold
    scenarios.append(run("require_reference", rr, {"a": 0.0, "c": nan}, True, script))

    # 3) no hotkey, allow_without_deadman False -> fail-closed: nothing sent.
    script = [[U(track)] for _ in range(4)]
    scenarios.append(run("no_hotkey_fail_closed", base, {"a": 0.3}, False, script))

    # 4) no hotkey, allow_without_deadman True, no feedback at all -> first command
    #    passes through, then slew-limited.
    aw = dict(base, allow_without_deadman=True)
    script = [[U({"a": 0.5, "b": 0.5})]]
    script += [[U({"a": -1.0, "b": 2.0})] for _ in range(4)]
    scenarios.append(run("no_hotkey_allowed", aw, None, False, script))
    return {"scenarios": scenarios}


def gen_filter() -> dict:
    """OneEuro multi-channel sequences with varying dt (incl. repeated / backward
    timestamps and reset()), KeypointSmoother, and the full FilterAndLimiter
    pipeline: velocity violations, non-finite samples (also on the first frame),
    joint drop-out / reappear, long gaps (max_dt_s cap), ±π unwrap, soft clamps."""
    from core.filter import (
        FilterAndLimiter,
        JointLimiterConfig,
        JointLimits,
        KeypointSmoother,
        default_limits_from_mechanical,
    )

    rng = np.random.default_rng(777)

    # --- OneEuro channels -------------------------------------------------
    one_euro = []
    for params in ((0.5, 0.05, 1.0), (1.0, 0.5, 2.0), (2.0, 0.0, 1.0)):
        p = OneEuroParams(*params)
        for ch in range(3):
            f = OneEuroFilter(p)
            t = 0.0
            samples, expected = [], []
            for i in range(60):
                if i == 30 and ch == 1:
                    f.reset()
                    samples.append("reset")
                    expected.append(None)
                    continue
                if i == 20:
                    dt = 0.0          # repeated timestamp -> dt clamps to 1e-6
                elif i == 40:
                    dt = -0.01        # backward timestamp -> dt clamps to 1e-6
                else:
                    dt = float(rng.uniform(0.005, 0.08))
                t += dt
                x = math.sin(1.3 * t + ch) + (0.8 if i >= 45 else 0.0) + float(rng.normal(0, 0.02))
                samples.append([x, t])
                expected.append(float(f.update(x, t)))
            one_euro.append({"params": list(params), "samples": samples, "expected": expected})

    # --- KeypointSmoother -------------------------------------------------
    sm_params = (1.2, 0.3, 1.0)
    sm = KeypointSmoother(OneEuroParams(*sm_params))
    sm_frames = []
    t = 0.0
    for i in range(25):
        t += float(rng.uniform(0.02, 0.05))
        kp = {
            "p": np.array([0.1 * i, -0.2, 1.0]) + rng.normal(0, 0.01, 3),
            "q": np.array([0.3, 0.05 * i, 0.9]) + rng.normal(0, 0.01, 3),
            "r": np.array([-0.4, 0.1, 1.1]) + rng.normal(0, 0.01, 3),  # never has conf
        }
        conf = {"p": 1.0, "q": 0.0 if i in (8, 9) else 0.9}
        if i == 15:
            conf["p"] = 1e-7  # below 1e-6 -> rejected, filter reset
        frame = SkeletonFrame(timestamp=t, keypoints=kp, confidence=conf)
        out = sm.smooth(frame)
        sm_frames.append({
            "timestamp": t,
            "keypoints": {k: _v(v) for k, v in kp.items()},
            "confidence": conf,
            "expected": {k: _v(v) for k, v in out.keypoints.items()},
        })

    # --- FilterAndLimiter scenarios ---------------------------------------
    nan, inf = float("nan"), float("inf")

    def run(name, oe, limits_json, cfg, frames) -> dict:
        fl = FilterAndLimiter(one_euro=OneEuroParams(*oe), limiter=cfg)
        steps = []
        for ts, pos in frames:
            cmd = fl(dict(pos), ts, ts - 0.01)
            steps.append({
                "t": ts,
                "raw": {k: _enc(v) for k, v in pos.items()},
                "timestamp": float(cmd.timestamp),
                "source_frame_ts": float(cmd.source_frame_ts),
                "positions": {k: float(v) for k, v in cmd.positions.items()},
            })
        return {"name": name, "one_euro": list(oe), "limiter": limits_json, "steps": steps}

    lim = {"a": (-1.0, 1.0, 2.0), "b": (-0.5, 0.5, 1.0), "c": (-4.0, 4.0, 3.0)}
    cfg = JointLimiterConfig(limits={k: JointLimits(*v) for k, v in lim.items()},
                             velocity_violation_factor=5.0, max_dt_s=0.15)
    lim_json = {"limits": {k: list(v) for k, v in lim.items()},
                "velocity_violation_factor": 5.0, "max_dt_s": 0.15}
    frames = []
    t, a, b = 0.0, 0.0, 0.0
    for i in range(50):
        t += 0.5 if i == 32 else float(rng.uniform(0.02, 0.05))  # one long gap
        a = min(a + float(rng.normal(0.02, 0.03)), 1.4)            # drifts past soft_max
        b = b + float(rng.normal(0.0, 0.02))
        c = math.pi + 0.4 * math.sin(i / 3.0)
        c = (c + math.pi) % (2.0 * math.pi) - math.pi              # oscillates across ±π
        d = 0.5 * math.sin(i / 4.0)                                # no limits: never output
        pos = {"a": a, "b": b, "c": c, "d": d}
        if i == 10:
            pos["a"] = a + 1.5          # 5x velocity violation -> a held
        if i == 15:
            pos["b"] = nan              # whole frame held (returns last command)
        if i == 16:
            pos["d"] = inf              # joint without limits: dropped first, frame NOT held
        if 20 <= i < 28:
            del pos["b"]                # drop-out, reappears at 28 far away
        if i == 28:
            pos["b"] = 0.45
        if i >= 40:
            pos["e"] = 0.1 * (i - 40)   # new joint without limits mid-sequence (dropped)
        frames.append((t, pos))
    scenarios = [run("main", (1.5, 0.3, 1.0), lim_json, cfg, frames)]

    lim2 = {"x": (0.2, 1.0, 1.0)}
    cfg2 = JointLimiterConfig(limits={k: JointLimits(*v) for k, v in lim2.items()},
                              velocity_violation_factor=3.0, max_dt_s=0.1)
    frames2 = [(0.0, {"x": nan, "y": 0.3})]  # no prior command -> zeros, clamped; y unlimited
    frames2 += [(0.03 * i, {"x": 0.5 + 0.01 * i, "y": 0.3 - 0.02 * i}) for i in range(1, 12)]
    scenarios.append(run("nan_first", (1.0, 0.05, 1.0),
                         {"limits": {k: list(v) for k, v in lim2.items()},
                          "velocity_violation_factor": 3.0, "max_dt_s": 0.1},
                         cfg2, frames2))

    mech = {"x": (-1.0, 1.0), "y": (-2.0, 0.5)}
    cfg3 = default_limits_from_mechanical(mech, 0.9, 1.5)
    frames3 = [(0.04 * i, {"x": 1.2 * math.sin(i / 5.0), "y": -0.1 * i}) for i in range(20)]
    sc3 = run("mechanical", (0.8, 0.1, 1.0), None, cfg3, frames3)
    sc3["mechanical"] = {"joints": {k: list(v) for k, v in mech.items()},
                         "factor": 0.9, "max_velocity": 1.5}
    sc3["expected_limits"] = {k: [v.soft_min, v.soft_max, v.max_velocity]
                              for k, v in cfg3.limits.items()}
    scenarios.append(sc3)

    # Arm group (coordinated limiting): big steps across the r_ arm joints, a
    # soft-limit hit, a velocity violation (whole arm holds) and a dropout
    # (held joints stay in the command).
    lim4 = {j: (-2.0, 2.0, 2.5) for j in ("r_shoulder_pitch", "r_shoulder_roll",
                                          "r_shoulder_yaw", "r_elbow", "r_wrist_yaw")}
    cfg4 = JointLimiterConfig(limits={k: JointLimits(*v) for k, v in lim4.items()},
                              velocity_violation_factor=8.0, max_dt_s=0.15)
    frames4 = []
    for i in range(30):
        t4 = 0.033 * i
        pos = {"r_shoulder_pitch": 2.4 * math.sin(i / 6.0), "r_shoulder_roll": 0.8 * math.cos(i / 4.0),
               "r_shoulder_yaw": -1.5 * math.sin(i / 3.0), "r_elbow": 1.0 + 0.6 * math.sin(i / 5.0),
               "r_wrist_yaw": 1.2 * math.sin(i / 2.0)}
        if i == 12:
            pos["r_shoulder_yaw"] += 3.0  # violation -> the whole arm holds this frame
        if 18 <= i < 22:
            del pos["r_wrist_yaw"]  # dropout -> held
            del pos["r_elbow"]
        frames4.append((t4, pos))
    scenarios.append(run("arm_group", (2.0, 0.05, 1.0),
                         {"limits": {k: list(v) for k, v in lim4.items()},
                          "velocity_violation_factor": 8.0, "max_dt_s": 0.15},
                         cfg4, frames4))

    # Arm group with the speed-up limit (max_acceleration) and an elbow target
    # straddling its 0 soft limit by +-1e-16 (hw-safety F-A: the arm must move,
    # continuously, whichever side of the limit the elbow lands).
    lim5 = {j: (-2.0, 2.0, 3.0) for j in ("l_shoulder_pitch", "l_shoulder_roll", "l_shoulder_yaw")}
    lim5["l_elbow"] = (0.0, 2.5, 3.0)
    cfg5 = JointLimiterConfig(limits={k: JointLimits(*v) for k, v in lim5.items()},
                              velocity_violation_factor=50.0, max_dt_s=0.15, max_acceleration=30.0)
    frames5 = []
    for i in range(40):
        t5 = i / 30.0
        tgt = 0.0 if i < 3 else (1.8 if i < 25 else -0.6)  # step out, then reverse
        frames5.append((t5, {"l_shoulder_pitch": 0.1 + 0.5 * tgt, "l_shoulder_roll": 0.1,
                             "l_shoulder_yaw": tgt, "l_elbow": (1e-16 if i % 2 else -1e-16)}))
    scenarios.append(run("arm_group_accel", (3.0, 0.07, 1.0),
                         {"limits": {k: list(v) for k, v in lim5.items()},
                          "velocity_violation_factor": 50.0, "max_dt_s": 0.15,
                          "max_acceleration": 30.0},
                         cfg5, frames5))

    # +inf / -inf (not only NaN) on limited joints: the first frame (no prior
    # command -> zeros, clamped), then whole frames held (last command
    # returned), both signs on both joints at once; -inf on a joint without
    # limits is dropped first and does NOT hold the frame.
    lim6 = {"a": (-1.0, 1.0, 2.0), "b": (-0.5, 0.5, 1.0)}
    cfg6 = JointLimiterConfig(limits={k: JointLimits(*v) for k, v in lim6.items()},
                              velocity_violation_factor=5.0, max_dt_s=0.15)
    frames6 = [(0.03 * i, {"a": 0.4 * math.sin(i / 3.0), "b": 0.02 * i}) for i in range(12)]
    frames6[0][1]["a"] = inf          # first frame: no prior command
    frames6[4][1]["a"] = inf          # held
    frames6[5][1]["b"] = -inf         # held
    frames6[6][1].update(a=-inf, b=inf)
    frames6[7][1]["u"] = -inf         # unlimited: dropped, frame not held
    scenarios.append(run("nonfinite_inf", (1.5, 0.3, 1.0),
                         {"limits": {k: list(v) for k, v in lim6.items()},
                          "velocity_violation_factor": 5.0, "max_dt_s": 0.15},
                         cfg6, frames6))

    return {
        "one_euro": one_euro,
        "smoother": {"params": list(sm_params), "frames": sm_frames},
        "limiter": scenarios,
    }


def gen_depth_lift() -> dict:
    """Seeded synthetic depth frames + keypoint pixel sequences through
    foreground_depth, RobustDepthLifter (hole fill / stale drop / spike hold /
    confirm), TemporalMedianFilter, BoneLengthStabilizer, SegmentConsistencyGate."""
    from tracker.depth_lift import (
        ARM_SEGMENTS,
        BoneLengthStabilizer,
        RobustDepthLifter,
        SegmentConsistencyGate,
        TemporalMedianFilter,
        foreground_depth,
    )

    rng = np.random.default_rng(20261129)
    H, W = 24, 32

    def make(body_raw: int | None) -> np.ndarray:
        img = 3000 + rng.integers(-40, 41, size=(H, W))
        if body_raw is None:
            return np.zeros((H, W), dtype=np.uint16)
        body = np.zeros((H, W), dtype=bool)
        body[6:18, 10:22] = True
        img[body] = body_raw + rng.integers(-15, 16, size=int(body.sum()))
        img[rng.random((H, W)) < 0.06] = 0       # holes
        img[rng.random((H, W)) < 0.03] = 6000    # beyond depth_max
        return img.astype(np.uint16)

    images = [make(1000), make(1080), make(None), make(2000), make(2050)]
    scale, dmax = 0.001, 4.0

    fg_cases = []
    for idx in (0, 1, 3):
        img = images[idx]
        for _ in range(14):
            # >= -1: numpy would wrap a negative slice end (px + r + 1 < 0) — see report.
            px, py = int(rng.integers(-1, W + 2)), int(rng.integers(-1, H + 2))
            win = int(rng.choice([1, 3, 4, 5, 7, 9]))
            pct = float(rng.choice([0.0, 25.0, 40.0, 50.0, 100.0]))
            for dm in (dmax, 1.5):
                fg_cases.append({"image": idx, "px": px, "py": py, "window": win,
                                 "percentile": pct, "depth_max_m": dm,
                                 "expected": foreground_depth(img, px, py, win, pct, scale, dm)})

    lp = {"window": 5, "foreground_percentile": 40.0, "max_jump_m": 0.25, "max_stale_frames": 3}
    lifter = RobustDepthLifter(scale, dmax, **lp)
    points = {"wrist": (16, 12), "elbow": (10, 8), "corner": (0, 0), "far": (31, 23)}
    seq = [0, 0, 1, 3, 1, 3, 4, 4, 2, 2, 2, 2, 2, 0, 3, 3, 0, 1]
    lift_frames = []
    for fi, idx in enumerate(seq):
        lifter.begin_frame()
        names = [n for n in points if not (n == "elbow" and fi in (5, 6))]  # elbow skipped
        res = {}
        for n in names:
            px, py = points[n]
            d = lifter.lift(n, images[idx], px, py)
            res[n] = None if d is None else float(d)
        lift_frames.append({"image": idx, "lifts": [[n, *points[n]] for n in names],
                            "expected": res})

    # 3D keypoint sequences (torso-ish metric coords, never near the origin).
    base = {
        "left_shoulder": [0.18, -0.30, 1.20], "left_elbow": [0.30, -0.10, 1.15],
        "left_wrist": [0.35, 0.12, 1.05], "right_shoulder": [-0.18, -0.30, 1.20],
        "right_elbow": [-0.30, -0.10, 1.15], "right_wrist": [-0.35, 0.12, 1.05],
        "head": [0.0, -0.55, 1.22],
    }

    def noisy(i: int) -> dict:
        kp = {k: np.array(v) + rng.normal(0, 0.008, 3) for k, v in base.items()}
        kp["left_wrist"] = kp["left_wrist"] + np.array([0.0, 0.0, -0.01 * i])
        return kp

    def enc_kp(kp: dict) -> dict:
        return {k: _v(v) for k, v in kp.items()}

    tm_cases = []
    for window in (3, 4, 1):
        tm = TemporalMedianFilter(window=window)
        frames = []
        for i in range(14):
            kp = noisy(i)
            if i == 5:
                kp["right_wrist"] = kp["right_wrist"] + np.array([0.0, 0.0, 0.6])  # spike
            if i == 7:
                kp["left_elbow"] = np.zeros(3)                   # rejected -> history reset
            if i == 9:
                del kp["head"]                                    # absent this frame
            out = tm(kp)
            frames.append({"input": enc_kp(kp), "expected": enc_kp(out)})
        tm_cases.append({"window": window, "frames": frames})

    bs = BoneLengthStabilizer(ARM_SEGMENTS, history=5, ratio_min=0.8, ratio_max=1.25)
    bs_frames = []
    for i in range(16):
        kp = noisy(i)
        if i == 6:
            kp["right_elbow"] = kp["right_shoulder"] + 2.0 * (kp["right_elbow"] - kp["right_shoulder"])
        if i == 9:
            kp["left_elbow"] = np.zeros(3)
        if i == 11:
            del kp["right_wrist"]
        if i == 12:
            kp["left_wrist"] = kp["left_elbow"] + 0.4 * (kp["left_wrist"] - kp["left_elbow"])
        out = bs(kp)
        bs_frames.append({"input": enc_kp(kp), "expected": enc_kp(out)})

    gp = {"history": 12, "ratio_tol": 0.35, "confirm_frames": 3, "min_history": 4}
    gate = SegmentConsistencyGate(ARM_SEGMENTS, **gp)
    gate_frames = []
    for i in range(30):
        kp = noisy(0)
        if i == 6:   # lone right upper-arm spike -> held
            kp["right_elbow"] = kp["right_shoulder"] + 2.0 * (kp["right_elbow"] - kp["right_shoulder"])
        if 9 <= i <= 13:  # persistent left forearm scale change -> confirmed after 3
            kp["left_wrist"] = kp["left_elbow"] + 1.6 * (kp["left_wrist"] - kp["left_elbow"])
        if i == 14:
            kp["right_wrist"] = np.zeros(3)
        if i == 15:
            del kp["right_shoulder"]
        if i in (21, 22):  # inconsistent spikes -> pending restarts, both held
            s = 2.2 if i == 21 else 0.3
            kp["right_wrist"] = kp["right_elbow"] + s * (kp["right_wrist"] - kp["right_elbow"])
        out = gate(kp)
        gate_frames.append({"input": enc_kp(kp), "expected": enc_kp(out),
                            "rejected": int(gate.rejected)})

    return {
        "height": H,
        "width": W,
        "depth_scale": scale,
        "depth_max_m": dmax,
        "images": [[int(x) for x in img.ravel()] for img in images],
        "foreground": fg_cases,
        "lifter": {"params": lp, "frames": lift_frames},
        "temporal_median": tm_cases,
        "bone_stabilizer": {"params": {"history": 5, "ratio_min": 0.8, "ratio_max": 1.25},
                            "frames": bs_frames},
        "segment_gate": {"params": gp, "frames": gate_frames},
    }


def gen_assembler() -> dict:
    """SkeletonAssembler parity (P5.5): the Python post-backend chain on seeded
    synthetic 2D keypoints + depth, no device.

    Body: RTMPoseBodyBackend.detect() with a stand-in for the rtmlib model
    (`_body`), so the real gating / rounding / depth lift / temporal median /
    segment gate / bone stabilizer / neck+torso code runs (detect() = lift() of
    detect_2d(); detect() is the stable entry point across the detect_2d split).
    The C++ side gets what the sidecar sends for pixel2d: raw subpixel px + raw
    score of the COCO joints the backend forwards. Hands:
    RealSenseTracker._inject_hand_keypoints on a tracker built without a device
    (stand-in hand backend), called exactly as _process_one calls it. Also
    median_depth_3x3 directly (tracker.body_backend._median_depth_3x3, the
    legacy / MediaPipe path). Deprojector: undistorted pinhole, float64."""
    from tracker.body_backend import _median_depth_3x3
    from tracker.hand_backend import HandDetection
    from tracker.realsense_tracker import RealSenseTracker
    from tracker.rtmpose_body_backend import RTMPoseBodyBackend

    rng = np.random.default_rng(20261130)
    H, W = 48, 64
    K = {"fx": 60.0, "fy": 61.0, "cx": 31.5, "cy": 23.25}
    scale, dmax, min_vis = 0.001, 4.0, 0.5

    def deproject(px: float, py: float, d: float):
        return ((px - K["cx"]) / K["fx"] * d, (py - K["cy"]) / K["fy"] * d, d)

    # COCO-17 base pixels of the forwarded joints; the others are filler.
    base = {0: (32.0, 6.0), 5: (24.0, 14.0), 6: (40.0, 14.0), 7: (18.0, 22.0),
            8: (46.0, 22.0), 9: (14.0, 30.0), 10: (50.0, 30.0), 11: (27.0, 34.0),
            12: (37.0, 34.0)}

    def make_depth(i: int, kind: str):
        img = 3500 + rng.integers(-40, 41, size=(H, W))
        body = np.zeros((H, W), dtype=bool)
        body[3:40, 10:55] = True
        img[body] = 1500 + 6 * i + rng.integers(-12, 13, size=int(body.sum()))
        img[rng.random((H, W)) < 0.05] = 0      # holes
        img[rng.random((H, W)) < 0.02] = 4500   # beyond depth_max
        if kind == "spike":                       # near object at the right wrist
            img[27:34, 47:54] = 600
        if kind == "hole_lw":                     # no depth around the left wrist
            img[26:35, 10:19] = 0
        return img.astype(np.uint16)

    def frame_2d(i: int):
        kpts = np.zeros((17, 2))
        scrs = rng.uniform(0.6, 0.99, size=17)
        for idx in range(17):
            u, v = base.get(idx, (5.0 + idx, 44.0))
            sign = 1.0 if idx % 2 else -1.0
            kpts[idx] = (u + 0.04 * i * sign + rng.normal(0, 0.3), v + 0.05 * i + rng.normal(0, 0.3))
        if i % 7 == 3:
            scrs[7] = 0.3                     # left elbow below min_visibility
        if i == 5:
            kpts[0] = (-0.6, 3.0)             # rounds to -1: outside
        if i == 6:
            kpts[10] = (63.5, 30.0)           # round(63.5) = 64 (half to even): outside
        if i == 8:
            kpts[9] = (14.5, 30.5)            # ties -> (14, 30)
            kpts[8] = (45.5, 21.5)            # ties -> (46, 22)
        if i == 9:
            scrs[5] = 0.5                     # == min_visibility: kept
        if i == 10:
            scrs[9] = 0.1                     # left wrist rejected -> its hand is skipped
        return kpts, scrs

    class _FakeBody:  # rtmlib Body stand-in: (keypoints[N,17,2], scores[N,17])
        def __init__(self) -> None:
            self.next = None

        def __call__(self, bgr):
            k, s = self.next
            return k[None, ...], s[None, ...]

    class _FakeHands:  # HandBackend stand-in
        def __init__(self) -> None:
            self.dets: list = []

        def detect(self, rgb, ts, wrist_xy):
            return self.dets

    def hand_dets(i: int) -> list:
        out = []
        for side in ("left", "right"):
            if (i + (side == "right")) % 3 == 0:
                continue  # no hand for this side
            lm = {0: np.zeros(3)}
            for idx in (5, 9, 17, 8):  # 8 (index tip) is not merged
                lm[idx] = rng.normal(0, 0.04, 3)
            out.append(HandDetection(side=side, landmarks=lm,
                                     confidence=float(rng.uniform(0.5, 1.0))))
        if i % 5 == 4 and out:  # a second detection for the same side overwrites
            d = out[0]
            out.append(HandDetection(side=d.side,
                                     landmarks={0: np.zeros(3), 5: rng.normal(0, 0.04, 3)},
                                     confidence=0.42))
        return out

    names = RTMPoseBodyBackend._COCO_TO_NAME
    # One depth image per frame index, shared by all cases (None = no depth).
    images = [None if i == 15 else make_depth(i, {12: "spike", 17: "hole_lw"}.get(i, ""))
              for i in range(24)]

    def run(depth_lift, n: int) -> list:
        be = RTMPoseBodyBackend(device="cpu", min_visibility=min_vis, depth_max_m=dmax,
                                depth_lift=depth_lift)
        be.set_deprojector(deproject, scale)
        be._body = _FakeBody()
        hands = _FakeHands()
        trk = RealSenseTracker(color_resolution=(W, H), depth_resolution=(W, H),
                               body_backend=be, hand_backend=hands)
        rgb = np.zeros((H, W, 3), dtype=np.uint8)
        frames = []
        for i in range(n):
            depth = images[i]
            kpts, scrs = frame_2d(i)
            be._body.next = (kpts, scrs)
            hands.dets = hand_dets(i)
            det = be.detect(rgb, 1000 + 33 * i, depth)
            # RealSenseTracker._process_one, after body detection:
            keypoints = dict(det.keypoints)
            confidence = dict(det.confidence)
            if det.wrist_image_xy:
                trk._inject_hand_keypoints(rgb, 1000 + 33 * i, det.wrist_image_xy,
                                           keypoints, confidence)
            frames.append({
                "depth": None if depth is None else i,
                "body": {names[j]: [float(kpts[j, 0]), float(kpts[j, 1])] for j in names},
                "score": {names[j]: float(scrs[j]) for j in names},
                "hands": [{"side": d.side, "confidence": float(d.confidence),
                           "landmarks": {str(k): _v(v) for k, v in d.landmarks.items()}}
                          for d in hands.dets],
                "expected": {"keypoints": {k: _v(v) for k, v in keypoints.items()},
                             "confidence": {k: float(v) for k, v in confidence.items()}},
            })
        return frames

    custom = {"window": 5, "foreground_percentile": 30.0, "max_jump_m": 0.2,
              "max_stale_frames": 2, "temporal_median": {"window": 4},
              "segment_gate": {"history": 12, "ratio_tol": 0.3, "confirm_frames": 2,
                               "min_history": 4},
              "bone_history": 10, "bone_ratio_min": 0.8, "bone_ratio_max": 1.25}
    legacy = {"enabled": False, "temporal_median": {"enabled": False},  # == MediaPipe
              "segment_gate": {"enabled": False}, "bone_stabilize": False}
    cases = [
        {"name": "rtmpose_default", "depth_lift": None, "frames": run(None, 24)},
        {"name": "rtmpose_custom", "depth_lift": custom, "frames": run(custom, 20)},
        {"name": "legacy_3x3", "depth_lift": legacy, "frames": run(legacy, 20)},
    ]

    med_img = make_depth(0, "")
    med_img[0:3, 0:3] = 0                                                    # no valid depth
    med_img[10:13, 20:23] = [[0, 1000, 0], [1001, 0, 1004], [0, 0, 1010]]   # even count
    pts = [(0, 0), (1, 1), (W - 1, H - 1), (0, H - 1), (21, 11), (W - 1, 0)]
    pts += [(int(rng.integers(0, W)), int(rng.integers(0, H))) for _ in range(30)]
    med = [{"px": px, "py": py, "expected": _median_depth_3x3(med_img, px, py)} for px, py in pts]

    return {
        "height": H, "width": W, "intrinsics": K, "depth_scale": scale,
        "depth_max_m": dmax, "min_visibility": min_vis,
        # Row-major uint16 images, 4 hex digits per pixel.
        "images": [None if im is None else "".join(f"{int(x):04x}" for x in im.ravel())
                   for im in images],
        "median_image": "".join(f"{int(x):04x}" for x in med_img.ravel()), "median": med,
        "cases": cases,
    }


# ---------------------------------------------------------------------------
# Self-collision (core/self_collision.py + the SafetyLayer backstop)
# ---------------------------------------------------------------------------

# apollo_upperbody / booster_t1_upperbody: sim-only profiles (config/apollo.yaml,
# config/booster_t1.yaml). The mesh-derived models (G1, Apollo, Booster T1) get the reduced
# case counts (_SC_BIG) and ~38 sampled capsules / ~290 sampled pairs each.
SC_ROBOTS = ("ubp", "upperbody_sim", "g1_upperbody", "booster_t1_upperbody", "apollo_upperbody")
_SC_BIG = ("g1_upperbody", "booster_t1_upperbody", "apollo_upperbody")
# capsule stride (G1 266, Booster T1 425, Apollo 1052 capsules)
_SC_CAP_STRIDE = {"g1_upperbody": 7, "booster_t1_upperbody": 11, "apollo_upperbody": 28}
# pair stride (G1 17696, Booster T1 43483, Apollo 356369 pairs)
_SC_PAIR_STRIDE = {"ubp": 1, "upperbody_sim": 2, "g1_upperbody": 61, "booster_t1_upperbody": 150,
                   "apollo_upperbody": 1229}
SC_IK = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow")
# Robots whose push / track / avoid_arms golden cases must be numerically stable in Python
# (new robots only; the existing robots' cases and bytes are unchanged). Apollo's push solve
# is ill-conditioned: Python alone, solve(A, b) -> inv(A) @ b, moves its golden avoid_arms
# outputs by up to 8.9e-6 rad (Booster T1: 1.4e-8), and, before this filter existed, one
# drawn track case sat on a branch edge (a 1e-12 input perturbation switched it by
# 0.048 rad, between the Python and the C++ result); with the filter that case is no longer
# drawn. A candidate case is accepted only if (a) re-running it with every input perturbed
# by N(0, _SC_STAB_EPS) (_SC_STAB_REPEATS fixed-seed repeats) and (b) re-running it with the
# linear solves done as inv(A) @ b both keep every joint output and clearance within
# _SC_STAB_TOL and changed / stalled identical; else it is redrawn (main rng), at most
# _SC_STAB_MAX_DRAWS draws per case. A function with < 3 stable cases is left out for that
# robot. Rejections per function are recorded in the golden file ("stability"), so the
# selection bias is visible: Apollo's parity covers stable cases only.
_SC_STABLE_ONLY = ("booster_t1_upperbody", "apollo_upperbody")
_SC_STAB_EPS, _SC_STAB_TOL, _SC_STAB_REPEATS, _SC_STAB_MAX_DRAWS = 1e-12, 1e-7, 10, 25


def _sc_stable(call, inputs: list, seed: int) -> bool:
    """call(*inputs) -> (floats, discrete); inputs are joint dicts, None or tuples of dicts.
    True if every perturbed re-run stays within _SC_STAB_TOL (floats) and equal (discrete)."""
    ref_f, ref_d = call(*inputs)
    prng = np.random.default_rng(seed)

    def pert(x):  # noqa: ANN001, ANN202
        if x is None:
            return None
        if isinstance(x, tuple):
            return tuple(pert(y) for y in x)
        return {k: (v + float(prng.normal(0.0, _SC_STAB_EPS)) if math.isfinite(v) else v)
                for k, v in x.items()}

    def same(got) -> bool:  # noqa: ANN001
        got_f, got_d = got
        return got_d == ref_d and len(got_f) == len(ref_f) and all(
            abs(a - b) <= _SC_STAB_TOL or (a != a and b != b) for a, b in zip(got_f, ref_f, strict=True))

    if not all(same(call(*[pert(x) for x in inputs])) for _ in range(_SC_STAB_REPEATS)):
        return False
    # Same inputs, linear solves as inv(A) @ b instead of LAPACK gesv (operation order only).
    solve = np.linalg.solve
    np.linalg.solve = lambda a, b: np.linalg.inv(a) @ b
    try:
        return same(call(*inputs))
    finally:
        np.linalg.solve = solve


def _jd(d) -> dict:
    """Joint dict, key-sorted, non-finite values encoded (_enc)."""
    return {str(k): _enc(float(v)) for k, v in sorted(d.items())}


def _sc_limits(m) -> dict:
    lim = {j: (-2.6, 2.6) for j in m.joints}
    for p in "rl":
        lim[f"{p}_elbow"] = (-0.2, 2.6)
    return lim


def _sc_model_summary(m) -> dict:
    pairs = "\n".join(f"{int(i)},{int(j)},{lab}" for i, j, lab in zip(m.pair_i, m.pair_j, m.pair_label))
    return {
        "robot": m.robot,
        "joints": list(m.joints),
        "qpos0": [m.qpos0(j) for j in m.joints],
        "cap_label": list(m.cap_label),
        "cap_body": [int(b) for b in m.cap_body],
        "cap_r": _v(m.cap_r),
        "cap_cluster": [int(c) for c in m.cap_cluster],
        "cl_body": [int(b) for b in m.cl_body],
        "cl_radius": _v(m.cl_radius),
        "n_pairs": int(len(m.pair_i)),
        "n_cross_pairs": int(m.n_cross_pairs),
        # sha256 of "i,j,label" lines (pair order is part of the contract).
        "pairs_sha256": hashlib.sha256(pairs.encode("utf-8")).hexdigest(),
        "gate_step_m": float(m.gate_step_m),
        "groups": list(m.group_pairs),
        "group_joints": {g: list(js) for g, js in m.group_joints.items()},
        "arms": {side: {"joints": list(a.joints), "ik_joints": list(a.ik_joints),
                        "elbow_body": int(a.elbow_body), "wrist_body": int(a.wrist_body),
                        "bodies": [int(b) for b in a.bodies], "lever": _v(a.lever)}
                 for side, a in sorted(m.arms.items())},
    }


def gen_self_collision() -> dict:
    """Per robot (ubp, upperbody_sim, g1_upperbody, booster_t1_upperbody,
    apollo_upperbody): model summary, FK,
    pair clearances (both broad phases), pair_state at the gate's near_m,
    group / labelled clearance, gate_check on random steps (both tolerances,
    missing joints, a non-finite pose), push_arm_clear / track_arm_clear cases
    and avoid_arms sequences (outputs + stall kinds); plus scripted SafetyLayer
    backstop scenarios on ubp (holds, C1a / C1b / D8 escalation, status)."""
    from core.self_collision import (
        BROAD_PHASE_M,
        AvoidanceConfig,
        CollisionModel,
        avoid_arms,
        check_model_source,
        gate_check,
        joint_group,
        push_arm_clear,
        track_arm_clear,
    )

    robots = {}
    for ri, robot in enumerate(SC_ROBOTS):
        path = f"models/collision/{robot}.json"
        m = CollisionModel.load(ROOT / path)
        check_model_source(m)  # golden data only from a model matching its source
        big = robot in _SC_BIG
        rng = np.random.default_rng(100 + ri)
        lim = _sc_limits(m)
        nc, npairs = len(m.cap_r), len(m.pair_i)
        cap_stride = _SC_CAP_STRIDE.get(robot, 1)

        # FK + capsule endpoints.
        poses = [{}, {j: float(rng.uniform(-1.2, 1.2)) for j in m.joints},
                 {j: float(rng.uniform(-1.0, 1.0)) for j in m.joints if j.startswith("r_")}]
        fk = []
        for pose in poses:
            f = m.fk(pose)
            A, B = m.capsules_world(f)
            caps = list(range(0, nc, cap_stride))
            fk.append({"pose": _jd(pose),
                       "R": [_v(r) for r in f.R], "p": [_v(x) for x in f.p],
                       "axis": [_v(x) for x in f.axis], "anchor": [_v(x) for x in f.anchor],
                       "caps": caps, "A": [_v(A[k]) for k in caps], "B": [_v(B[k]) for k in caps]})

        # Clearance: a random pose and a deeply penetrating one (deep regime).
        deep_pose = None
        for _ in range(4000):
            cand = {j: float(rng.uniform(-2.0, 2.0)) for j in m.joints}
            c = m.pair_clearance(m.fk(cand))[0]
            if np.any(c < -0.5 * m.pair_r - 0.002):
                deep_pose = cand
                break
        assert deep_pose is not None, robot
        clear = []
        for pose in (poses[1], deep_pose):
            f = m.fk(pose)
            c, ci, cj = m.pair_clearance(f)
            stride = _SC_PAIR_STRIDE[robot]
            deepest = [int(k) for k in np.argsort(c / m.pair_r, kind="stable")[:24]]
            sel = sorted({k for k in range(npairs) if k % stride == 0} | set(deepest))
            near = [k for k in sel if c[k] < BROAD_PHASE_M][:30]
            c0, ci0, cj0 = m.pair_clearance(f, np.array(sel, dtype=np.intp), 0.0)
            st = m.pair_state(f, np.array(sel, dtype=np.intp), 0.0)
            stb = m.pair_state(f, np.array(sel, dtype=np.intp))
            clear.append({
                "pose": _jd(pose), "pairs": sel,
                "c": _v(c[sel]), "near": near,
                "ci": [_v(ci[k]) for k in near], "cj": [_v(cj[k]) for k in near],
                "c_near0": _v(c0),
                "state0": {"c": _v(st[0]), "v": [_v(x) for x in st[1]], "overlap": _v(st[2])},
                "state_broad": {"c": _v(stb[0]), "v": [_v(x) for x in stb[1]], "overlap": _v(stb[2])},
                "group": {g: float(x) for g, x in m.group_clearance(pose).items()},
                "labelled": {k: float(x) for k, x in sorted(m.labelled_clearance(pose).items())},
                "min": float(m.min_clearance(pose)),
            })
        assert any(x > 0.0 for x in clear[1]["state0"]["overlap"]), robot  # deep regime covered

        # gate_check on random steps (test_gate_check_equals_the_reference_on_random_steps).
        gate = []
        n_held = 0
        # booster_t1_upperbody: its arms rarely reach the body from these random steps (1 hold
        # in the first 8), so more steps for the n_held >= 3 below.
        for t in range({"booster_t1_upperbody": 40}.get(robot, 8 if big else 24)):
            prev = {j: float(rng.uniform(-1.4, 1.4)) for j in m.joints}
            scale = (0.02, 0.15, 0.6)[t % 3]
            moving = [j for j in m.joints if t % 4 == 0 or joint_group(j) == ("right", "left")[t % 2]]
            cand = {**prev, **{j: prev[j] + float(rng.normal(0.0, scale)) for j in moving}}
            if t % 5 == 4:  # joints missing from a pose are at qpos0; others pass through
                prev.pop(m.joints[-1])
                cand.pop(m.joints[0])
                cand["torso_yaw"] = 0.25
            tol = (0.005, 0.0)[t % 2]
            r = gate_check(m, prev, cand, tol)
            n_held += bool(r.held)
            gate.append({"prev": _jd(prev), "cand": _jd(cand), "tol": tol, "held": list(r.held),
                         "pose": _jd(r.pose), "substeps": r.substeps,
                         "worst": {g: [w[0], _enc(w[1]), _enc(w[2])] for g, w in r.worst.items()}})
        assert n_held >= 3, (robot, n_held)
        prev = {j: 0.1 for j in m.joints}
        r = gate_check(m, prev, {**prev, m.joints[1]: float("nan")}, 0.005)
        gate.append({"prev": _jd(prev), "cand": _jd({**prev, m.joints[1]: float("nan")}), "tol": 0.005,
                     "held": list(r.held), "pose": _jd(r.pose), "substeps": r.substeps,
                     "worst": {g: [w[0], _enc(w[1]), _enc(w[2])] for g, w in r.worst.items()}})

        # Avoidance.
        cfgs = [AvoidanceConfig(margin_m=0.015, max_iters=6, damping_m=0.05, max_step_rad=0.3),
                AvoidanceConfig(margin_m=-0.01, max_iters=3, damping_m=0.08, max_step_rad=0.2)]

        def info(i) -> list:
            return [_enc(i.clearance_in), _enc(i.clearance_out), i.evaluations, bool(i.changed)]

        # Stability filter (_SC_STABLE_ONLY robots; see _sc_stable). Without it every candidate
        # is accepted at its first draw, exactly as before.
        stable = robot in _SC_STABLE_ONLY
        draws = _SC_STAB_MAX_DRAWS if stable else 1
        stab = {"push": [0, 0], "track": [0, 0], "avoid_arms": [0, 0]}  # [accepted, rejected]
        stab_seed = [9000 + ri * 100000]

        def accept(kind: str, call, inputs: list, stable=stable, stab=stab,  # noqa: ANN001
                   stab_seed=stab_seed) -> bool:
            if not stable:
                return True
            stab_seed[0] += 1
            ok = _sc_stable(call, inputs, stab_seed[0])
            stab[kind][0 if ok else 1] += 1
            return ok

        def arm_call(fn, *a, **kw):  # noqa: ANN001, ANN202
            def call(*inp):  # noqa: ANN002, ANN202
                q, i = fn(*inp, *a, **kw)
                return [q[x] for x in sorted(q)] + [i.clearance_in, i.clearance_out], (sorted(q), i.changed)
            return call

        push, track = [], []
        k = 0
        n_draw = 0
        while len(push) < (4 if big else 8) and n_draw < draws:
            pose = {j: float(rng.uniform(-1.6, 1.6)) for j in m.joints}
            side = ("right", "left")[k % 2]
            k += 1
            if m.group_clearance(pose)[side] >= 0.015:
                continue
            ci_ = len(push) % 2
            q, i = push_arm_clear(m, pose, side, cfgs[ci_], lim)
            if not accept("push", arm_call(lambda p_, s_=side, c_=ci_, m_=m, cf_=cfgs, l_=lim:
                                           push_arm_clear(m_, p_, s_, cf_[c_], l_)), [pose]):
                n_draw += 1
                continue
            n_draw = 0
            push.append({"pose": _jd(pose), "side": side, "cfg": ci_, "q": _jd(q), "info": info(i)})
        for t in range(6 if big else 14):
            for _draw in range(draws):
                side = ("right", "left")[t % 2]
                p = side[0]
                pose = {j: float(rng.uniform(-1.4, 1.4)) for j in m.joints}
                prev_d = {j: v + float(rng.normal(0.0, 0.35)) if j.startswith(p + "_") else v
                          for j, v in pose.items()}
                if t % 7 == 6:
                    prev_d = None  # no previous command
                other = []
                if t % 3 == 1:  # extra instances of the other arm (avoid_arms' path)
                    o = "l" if p == "r" else "r"
                    other = [{j: v + float(rng.normal(0.0, 0.2)) for j, v in pose.items() if j.startswith(o + "_")}
                             for _ in range(2)]
                report = t % 4 != 3
                ci_ = t % 2 if t % 5 == 4 else 0
                q, i = track_arm_clear(m, pose, side, prev_d, cfgs[ci_], lim, tuple(other), report=report)
                if accept("track", arm_call(lambda p_, pr_, o_, s_=side, c_=ci_, r_=report, m_=m, cf_=cfgs,
                                            l_=lim: track_arm_clear(m_, p_, s_, pr_, cf_[c_], l_, o_, report=r_)),
                          [pose, prev_d, tuple(other)]):
                    track.append({"pose": _jd(pose), "side": side,
                                  "prev": None if prev_d is None else _jd(prev_d),
                                  "other": [_jd(o) for o in other], "report": report, "cfg": ci_,
                                  "q": _jd(q), "info": info(i)})
                    break

        # avoid_arms sequences: mean-reverting walks of both arms' targets. With the stability
        # filter a rejected frame is redrawn from the same walk state; a frame with no stable
        # draw ends its sequence (later frames depend on it).
        seqs = []
        for si_ in range(2):
            base = {j: 0.0 for j in m.joints}
            for p in "rl":
                base[f"{p}_elbow"] = 1.2
                base[f"{p}_shoulder_pitch"] = -0.4
            tgt = dict(base)
            prev_d: dict = {}
            frames = []
            for t in range(12 if big else 30):
                tgt0 = dict(tgt)
                ok = False
                for _draw in range(draws):
                    tgt = dict(tgt0)
                    for j in m.joints:
                        if j.endswith(SC_IK):
                            tgt[j] = float(np.clip(base[j] + 0.85 * (tgt[j] - base[j]) + rng.normal(0.0, 0.3),
                                                   *lim[j]))
                    targets = dict(tgt)
                    if t % 9 == 8:  # left arm absent this frame: only the right arm is avoided
                        for j in SC_IK:
                            targets.pop(f"l_{j}")
                    if t == 5:
                        targets["torso_yaw"] = 0.0  # a joint outside the model passes through
                    c_ = si_ % 2 if t % 6 else 0
                    out, stalled = avoid_arms(m, targets, prev_d, cfgs[c_], lim)

                    def call(tg, pv, c_=c_, m_=m, cf_=cfgs, l_=lim):  # noqa: ANN001, ANN202
                        o_, s_ = avoid_arms(m_, tg, pv, cf_[c_], l_)
                        return [o_[x] for x in sorted(o_)], (sorted(o_), sorted(s_.items()))

                    if accept("avoid_arms", call, [targets, prev_d]):
                        ok = True
                        break
                if not ok:
                    break
                frames.append({"targets": _jd(targets), "prev": _jd(prev_d),
                               "cfg": c_, "out": _jd(out), "stalled": dict(stalled)})
                prev_d = {**prev_d, **out}
            seqs.append(frames)
        bad = {**base, "r_elbow": float("nan")}
        out, stalled = avoid_arms(m, bad, {}, cfgs[0], lim)
        seqs.append([{"targets": _jd(bad), "prev": {}, "cfg": 0, "out": _jd(out), "stalled": dict(stalled)}])

        robots[robot] = {
            "model_path": path, "model": _sc_model_summary(m), "fk": fk, "clearance": clear,
            "gate": gate, "limits": {j: list(v) for j, v in sorted(lim.items())},
            "avoid_cfg": [{"margin_m": c.margin_m, "max_iters": c.max_iters, "damping_m": c.damping_m,
                           "max_step_rad": c.max_step_rad} for c in cfgs],
            "push": push, "track": track, "avoid_arms": seqs,
        }
        if stable:
            # < 3 stable cases: the function is left out for this robot (fallback; the
            # avoid_arms NaN-target case is kept, it needs no conditioning).
            n_walk = sum(len(s) for s in seqs[:-1])
            dropped = [f for f, n in (("push", len(push)), ("track", len(track)), ("avoid_arms", n_walk)) if n < 3]
            for f in dropped:
                robots[robot][f] = seqs[-1:] if f == "avoid_arms" else []
            robots[robot]["stability"] = {
                "eps": _SC_STAB_EPS, "tol": _SC_STAB_TOL, "repeats": _SC_STAB_REPEATS,
                "max_draws": _SC_STAB_MAX_DRAWS, "dropped": dropped,
                **{f: {"accepted": a, "rejected": r_} for f, (a, r_) in stab.items()}}
    return {"robots": robots, "safety": _gen_sc_safety()}


def _gen_sc_safety() -> dict:
    """Scripted SafetyLayer scenarios with the self-collision backstop on ubp
    (injected clock, no watchdog thread). Ops as gen_safety plus ["start"].
    Per step: sent poses, update() results, estopped / on_estop count, reset
    results and status() (estop_reason, hold_latched, collision_held,
    arm_refused)."""
    from core.safety import SafetyConfig, SafetyLayer
    from core.self_collision import CollisionModel, SelfCollisionGateConfig
    from core.types import JointCommand

    m = CollisionModel.load(ROOT / "models" / "collision" / "ubp.json")
    rng = np.random.default_rng(57)
    tol = 0.005
    rik = [f"r_{j}" for j in SC_IK]
    S = {j: 0.0 for j in m.joints}
    S.update({"r_elbow": 0.6, "l_elbow": 0.6, "r_shoulder_pitch": 0.3, "l_shoulder_pitch": 0.3})
    assert min(m.group_clearance(S).values()) > 0.02

    def right_c(pose: dict) -> float:
        return m.group_clearance(pose)["right"]

    def path_min(a: dict, b: dict, n: int = 24) -> float:
        return min(right_c({j: a[j] + (u / n) * (b[j] - a[j]) for j in a}) for u in range(n + 1))

    T = None  # S -> T ends penetrating the right arm
    while T is None:
        cand = {**S, **{j: S[j] + float(rng.uniform(-1.6, 1.6)) for j in rik}}
        if right_c(cand) < -0.03:
            T = cand
    A = B = None  # both clear, straight path between them penetrates
    while A is None:
        a = {**S, **{j: float(rng.uniform(-1.6, 1.6)) for j in rik}}
        b = {**S, **{j: float(rng.uniform(-1.6, 1.6)) for j in rik}}
        if right_c(a) > 0.03 and right_c(b) > 0.03 and min(m.group_clearance(b).values()) > 0.0 \
                and path_min(a, b) < -0.04:
            A, B = a, b
    P = None  # penetrating start pose (C1a)
    while P is None:
        cand = {**S, **{j: float(rng.uniform(-1.6, 1.6)) for j in rik}}
        if right_c(cand) < -0.03:
            P = cand

    class Hot:
        def __init__(self) -> None:
            self.held: set[str] = set()

        def is_pressed(self, key: str) -> bool:
            return key in self.held

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

    class Pub:
        def __init__(self, pose: dict[str, float]) -> None:
            self.sent: list[dict[str, float]] = []
            self.estop_calls = 0
            self.pose = pose

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def set_target(self, c: JointCommand) -> None:
            self.sent.append(dict(c.positions))

        def on_estop(self) -> None:
            self.estop_calls += 1

        def current_joint_state(self) -> dict[str, float]:
            return dict(self.pose)

    def run(name: str, cfg_d: dict, pose: dict | None, use_hotkey: bool, script: list) -> dict:
        t = [0.0]
        pub, hot = Pub(pose or {}), Hot()
        gate = SelfCollisionGateConfig(robot="ubp", model_path="models/collision/ubp.json",
                                       tolerance_m=tol, check_first_pose=cfg_d["check_first_pose"])
        kw = {k: v for k, v in cfg_d.items() if k != "check_first_pose"}
        s = SafetyLayer(publisher=pub, config=SafetyConfig(watchdog_thread=False, self_collision=gate, **kw),
                        hotkey=hot if use_hotkey else None, clock=lambda: t[0])
        steps = []
        for ops in script:
            t[0] += 0.05
            n0 = len(pub.sent)
            resets, tracked = [], []
            for op in ops:
                kind = op[0]
                if kind == "press":
                    hot.held.add(op[1])
                elif kind == "release":
                    hot.held.discard(op[1])
                elif kind == "start":
                    s.start()
                elif kind == "update":
                    tracked.append(bool(s.update(JointCommand(timestamp=t[0], positions=dict(op[1]),
                                                              source_frame_ts=t[0]), mean_confidence=op[2])))
                elif kind == "reset":
                    resets.append(bool(s.reset_estop()))
            st = s.status()
            steps.append({
                "t": t[0],
                "ops": [list(op) if op[0] != "update" else ["update", _jd(op[1]), op[2]] for op in ops],
                "sent": [_jd(p) for p in pub.sent[n0:]],
                "tracked": tracked, "resets": resets,
                "estopped": bool(st["estopped"]), "estop_calls": pub.estop_calls,
                "estop_reason": st["estop_reason"], "hold_latched": st["hold_latched"],
                "collision_held": list(st["collision_held"]), "arm_refused": st["arm_refused"],
            })
        return {"name": name, "config": cfg_d, "pose": None if pose is None else _jd(pose),
                "hotkey": use_hotkey, "steps": steps}

    base = {"confidence_threshold": 0.5, "loss_grace_period_s": 0.1, "ramp_to_safe_s": 0.6,
            "watchdog_factor": 3, "cycle_dt_s": 0.05, "max_output_velocity_rad_s": 1.5,
            "safe_pose": dict(S), "require_reference": False, "allow_without_deadman": True,
            "ramp_blocked_estop_s": 0.3, "check_first_pose": True}
    U = lambda p, c=1.0: ["update", p, c]  # noqa: E731
    L_move = {**S, "l_shoulder_roll": 0.4, "l_elbow": 0.9}  # the left arm moves freely meanwhile
    scen = []
    # 1) The right arm driven into the body is held (left arm keeps moving), then backs out.
    script = [[["start"], U(S)]] + [[U({**L_move, **{j: T[j] for j in rik}})] for _ in range(30)]
    script += [[U(S)] for _ in range(25)]
    scen.append(run("gate_hold_release", dict(base, ramp_blocked_estop_s=30.0), None, False, script))
    # 2) C1a: the pose feedback at start penetrates -> refuse to arm, resets refused.
    script = [[["press", "space"], ["start"], U(S)]] + [[U(S)] for _ in range(3)]
    script += [[["release", "space"], ["reset"], U(S)], [["press", "space"], U(S)]]
    scen.append(run("c1a_feedback_refused", dict(base, allow_without_deadman=False), P, True, script))
    # 3) No feedback: the first pose that would be sent penetrates -> refused, nothing sent.
    script = [[["start"], U(P)]] + [[U(S)] for _ in range(3)]
    scen.append(run("first_pose_refused", base, None, False, script))
    # 4) C1b: a tracked hold that persists latches the operator HOLD; release + press clears it.
    script = [[["press", "space"], ["start"], U(S)]] + [[U({**S, **{j: T[j] for j in rik}})] for _ in range(24)]
    script += [[["release", "space"], U(S)], [["press", "space"], U(S)]] + [[U(S)] for _ in range(4)]
    scen.append(run("c1b_tracked_hold_latch", dict(base, allow_without_deadman=False), None, True, script))
    # 5) D8 ramp from A to safe_pose B through the body: held, then E-stop.
    script = [[["start"], U(A)]] + [[U(A)] for _ in range(3)] + [[U(A, 0.0)] for _ in range(30)]
    scen.append(run("d8_ramp_blocked_estop", dict(base, safe_pose=dict(B)), None, False, script))
    return {"scenarios": scen}


# ---------------------------------------------------------------------------
# Generation, manifest, --check
# ---------------------------------------------------------------------------

TOL = 1e-12  # --check: |a-b| <= TOL * max(1, |a|, |b|)


def generate_all() -> dict:
    return {
        "mathutil.json": gen_mathutil(),
        "one_euro.json": gen_one_euro(),
        "filter.json": gen_filter(),
        "gravity.json": gen_gravity(),
        "aligner.json": gen_aligner(),
        "retarget.json": gen_retarget(),
        "retarget_seq.json": gen_retarget_sequences(),
        "calibration.json": gen_calibration(),
        "depth_lift.json": gen_depth_lift(),
        "assembler.json": gen_assembler(),
        "publisher.json": gen_publisher(),
        "safety.json": gen_safety(),
        "self_collision.json": gen_self_collision(),
        # Needs `mujoco` (same version as the C++ MuJoCo SDK). Golden data is
        # committed, so a partial regeneration is an error, not a skip.
        "numik.json": gen_numik(),
    }


def canonical_hash(payload) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def versions() -> dict:
    from importlib import metadata

    def ver(pkg: str):
        try:
            return metadata.version(pkg)
        except metadata.PackageNotFoundError:
            return None

    return {"python": platform.python_version(), "numpy": np.__version__,
            "mujoco": ver("mujoco"), "pyyaml": ver("PyYAML")}


def write_all(out_dir: Path, data: dict) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    for fname in sorted(data):
        text = json.dumps(data[fname], indent=2, allow_nan=False) + "\n"
        (out_dir / fname).write_text(text, encoding="utf-8", newline="\n")
        files[fname] = {"sha256": canonical_hash(data[fname]), "bytes": len(text.encode("utf-8"))}
    manifest = {
        "generator": "cpp/tools/golden/gen_golden.py",
        "hash": "sha256 of json.dumps(payload, sort_keys=True, separators=(',', ':'))",
        "versions": versions(),
        "files": files,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n",
                                           encoding="utf-8", newline="\n")
    return manifest


def _num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def diff(a, b, path: str, out: list) -> None:
    """Collect differences between regenerated `a` and committed `b`."""
    if _num(a) and _num(b):
        if not abs(a - b) <= TOL * max(1.0, abs(a), abs(b)):
            out.append(f"{path}: committed {b!r} -> regenerated {a!r} (|d|={abs(a - b):.3g})")
    elif isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in b:
                out.append(f"{path}.{k}: only in regenerated")
            elif k not in a:
                out.append(f"{path}.{k}: only in committed")
            else:
                diff(a[k], b[k], f"{path}.{k}", out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: length committed {len(b)} -> regenerated {len(a)}")
        for i, (x, y) in enumerate(zip(a, b)):
            diff(x, y, f"{path}[{i}]", out)
    elif type(a) is not type(b) or a != b:
        out.append(f"{path}: committed {b!r} -> regenerated {a!r}")


def check(data_dir: Path) -> int:
    problems: list[str] = []
    man_path = data_dir / "manifest.json"
    committed_man = json.loads(man_path.read_text(encoding="utf-8")) if man_path.exists() else None
    if committed_man is None:
        problems.append(f"{man_path}: missing manifest")
    with tempfile.TemporaryDirectory() as td:
        regen_man = write_all(Path(td), generate_all())
        if committed_man is not None and committed_man.get("versions") != regen_man["versions"]:
            print(f"note: generator versions differ: committed {committed_man.get('versions')} "
                  f"vs this environment {regen_man['versions']}")
        committed = {p.name for p in data_dir.glob("*.json") if p.name != "manifest.json"}
        regen = set(regen_man["files"])
        for name in sorted(committed - regen):
            problems.append(f"{name}: committed but no longer generated")
        for name in sorted(regen - committed):
            problems.append(f"{name}: generated but not committed")
        for name in sorted(regen & committed):
            cur = json.loads((data_dir / name).read_text(encoding="utf-8"))
            if committed_man is not None:
                want = committed_man.get("files", {}).get(name, {}).get("sha256")
                if want != canonical_hash(cur):
                    problems.append(f"{name}: content hash != manifest (hand-edited or "
                                    f"manifest stale)")
            new = json.loads((Path(td) / name).read_text(encoding="utf-8"))
            drift: list[str] = []
            diff(new, cur, name, drift)
            if drift:
                problems.append(f"{name}: {len(drift)} value(s) drifted beyond tol {TOL:g}")
                problems.extend("    " + d for d in drift[:20])
                if len(drift) > 20:
                    problems.append(f"    ... {len(drift) - 20} more")
            else:
                same = regen_man["files"][name]["sha256"] == canonical_hash(cur)
                print(f"ok   {name}{'' if same else ' (within tolerance, not bit-identical)'}")
    total = sum(p.stat().st_size for p in data_dir.glob("*.json"))
    print(f"golden data: {len(committed)} files + manifest, {total} bytes in {data_dir}")
    if problems:
        print("GOLDEN CHECK FAILED:")
        for p in problems:
            print("  " + p)
        return 1
    print("GOLDEN CHECK OK (regenerated == committed within tol "
          f"{TOL:g})")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true",
                    help="regenerate into a temp dir and diff against the committed data")
    ap.add_argument("--data-dir", type=Path, default=OUT,
                    help=f"golden data directory (default: {OUT})")
    args = ap.parse_args()
    # The reference modules log expected warnings (velocity violation, stale
    # input, E-stop, missing slew reference ...) while the scripted scenarios run;
    # they are pinned behaviour, not generator errors (those raise).
    logging.disable(logging.CRITICAL)
    print("BLAS threads: " + ", ".join(f"{v}={os.environ[v]}" for v in _BLAS_THREAD_VARS))
    if args.check:
        return check(args.data_dir)
    manifest = write_all(args.data_dir, generate_all())
    for fname, info in manifest["files"].items():
        print(f"wrote {args.data_dir / fname} ({info['bytes']} bytes)")
    print(f"wrote {args.data_dir / 'manifest.json'}  versions={manifest['versions']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
