"""Synthetic ground truth (criteria B1-B3, CRITERIA.md): known robot joint configs
-> robot FK -> human keypoints -> (world3d_hip | pixel2d + depth image) -> the
real lift/assembly code -> TeleopStep -> joints, compared with the known config.

Deterministic (seeded), no model weights, no download. Needs mujoco (RobotModel).

GT convention (the one this harness asserts; see CRITERIA.md "B ground truth"):
the robot model's local frame is ``+x right, +y up, +z forward`` (as
models/upperbody_sim.xml documents; its elbows flex toward +z, which is where a
human elbow flexes). A joint config is turned into a HUMAN pose by reading the
model-local FK points in that anatomical frame (r_* arm = operator's right arm).
The human faces a pinhole camera at ``distance`` m: operator right -> camera -x,
up -> camera -y, forward (toward the camera) -> camera -z. MediaPipe world
landmarks are the same axes, hip-centred.

Selfie mirror: the image is flipped horizontally; a 2D model then reports the
mirrored person, i.e. pixel u -> W-1-u AND left/right names swapped. Expected
output: the mirror image of the GT config (side-swapped; joints whose axis is
reversed by the x-reflection negate — derived numerically from the model, not
hard-coded, see ``mirror_rule``).

    python tools/eval_video/synth_gt.py [--config ...] [--n 24] [--out metrics.json] [--gate]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "cpp" / "tools" / "e2e")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402

from core.config import load_config  # noqa: E402
from core.self_collision import CollisionModel  # noqa: E402
from core.types import SkeletonFrame  # noqa: E402

try:
    from tools.eval_video import metrics as M  # noqa: E402
    from tools.eval_video.run_eval import (  # noqa: E402
        DEFAULT_CONFIG,
        analytic_kinematics,
        fk_model_cfg,
        run_teleop,
    )
except ImportError:  # pragma: no cover - script run
    import metrics as M  # type: ignore[no-redef]  # noqa: E402
    from run_eval import (  # type: ignore[no-redef]  # noqa: E402
        DEFAULT_CONFIG,
        analytic_kinematics,
        fk_model_cfg,
        run_teleop,
    )

SIDES = ("right", "left")
ARM_JOINTS = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow")
B_THRESH = {"B1_joint_deg": 0.5, "B1_wrist_m": 0.001, "B2_joint_p95_deg": 5.0,
            "B3_other_arm_deg": 0.5, "B3_min_gain": 0.5}
# forward_sign: +1 = model +z is the human's front (the GT convention above);
# -1 = model -z is the front (harness self-check: the convention the current
# aligner/model pair implies -- see CRITERIA.md). Only --gt-forward-sign changes it.
CAM = {"w": 1280, "h": 960, "f": 1200.0, "distance": 2.0, "forward_sign": 1.0}
HOLD = 40  # frames per config (keypoint smoother + temporal filters settle)


def load_eval_config(path: Path | str = DEFAULT_CONFIG) -> dict[str, Any]:
    cfg = load_config(path)
    p = Path(cfg["robot"]["model_path"])
    if not p.is_absolute():
        cfg["robot"]["model_path"] = str((REPO_ROOT / p).resolve())
    cfg.setdefault("tracker", {}).setdefault("realsense", {})["fps"] = 30
    return cfg


# ------------------------------------------------------------------ GT skeleton
class Scene:
    """Robot model used to turn joint configs into GT human keypoints.
    ``robot_cfg``: a ``cfg["robot"]``-style dict (model_path, operator_to_robot_R,
    arms) -- the numik model, or ``run_eval.fk_model_cfg(kinematics)`` for Mode A."""

    def __init__(self, robot_cfg: dict[str, Any]) -> None:
        import mujoco

        from core.robot_model import RobotModel

        self._mj = mujoco
        self.rm = RobotModel(dict(robot_cfg))
        # Self-collision model of the GT robot (core/self_collision.py), if any.
        cm_path = REPO_ROOT / "models" / "collision" / f"{Path(str(robot_cfg['model_path'])).stem}.json"
        self.collision = CollisionModel.load(cm_path) if cm_path.is_file() else None
        self.qadr: dict[str, int] = {}
        self.limits: dict[str, tuple[float, float]] = {}
        for arm in self.rm.arms.values():
            for n, a, lo, hi in zip(arm.ik.joint_names, arm.ik.qadr, arm.ik.lo, arm.ik.hi):
                c = n[:-6] if n.endswith("_joint") else n
                self.qadr[c] = int(a)
                self.limits[c] = (float(lo), float(hi))

    def fk(self, q: dict[str, float]) -> dict[str, np.ndarray]:
        """Model-local (= anatomical right/up/forward) shoulder/elbow/wrist."""
        rm = self.rm
        rm.data.qpos[:] = rm.model.qpos0
        for j, v in q.items():
            rm.data.qpos[self.qadr[j]] = v
        self._mj.mj_forward(rm.model, rm.data)
        out = {}
        for side, arm in rm.arms.items():
            for w in ("shoulder", "elbow", "wrist"):
                out[f"{side}_{w}"] = rm.frame_R.T @ arm.ik.body_pos(rm.data, w)
        return out

    def human(self, q: dict[str, float]) -> dict[str, np.ndarray]:
        """Full anatomical skeleton: arms from FK + head / hips around them."""
        kp = self.fk(q)
        ls, rs = kp["left_shoulder"], kp["right_shoulder"]
        mid = 0.5 * (ls + rs)
        kp["head"] = mid + np.array([0.0, 0.25, 0.03])
        kp["left_hip"] = mid + np.array([-0.10, -0.50, 0.0])
        kp["right_hip"] = mid + np.array([0.10, -0.50, 0.0])
        return kp


def to_camera(anat: dict[str, np.ndarray], distance: float) -> dict[str, np.ndarray]:
    """Anatomical (right, up, forward) -> camera (x right, y down, z away),
    person facing the camera, the shoulder midpoint on the optical axis at ``distance``."""
    c = 0.5 * (anat["left_shoulder"] + anat["right_shoulder"])
    fs = CAM["forward_sign"]
    return {n: np.array([-(p - c)[0], -(p - c)[1], distance - fs * (p - c)[2]])
            for n, p in anat.items()}


def project(cam: dict[str, np.ndarray]) -> dict[str, tuple[float, float]]:
    f, cx, cy = CAM["f"], (CAM["w"] - 1) / 2.0, (CAM["h"] - 1) / 2.0
    return {n: (f * p[0] / p[2] + cx, f * p[1] / p[2] + cy) for n, p in cam.items()}


def render_depth(cam: dict[str, np.ndarray], px: dict[str, tuple[float, float]],
                 rng: np.random.Generator | None, sigma_m: float, radius: int = 9) -> np.ndarray:
    """Depth image (uint16 mm): a z-buffered disc per keypoint at its depth;
    background 0 (no depth). Optional Gaussian per-pixel depth noise."""
    h, w = CAM["h"], CAM["w"]
    img = np.full((h, w), np.inf)
    yy, xx = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    disc = (xx ** 2 + yy ** 2) <= radius ** 2
    for n, (u, v) in px.items():
        x0, y0 = int(round(u)), int(round(v))
        ys, xs = y0 + yy[disc], x0 + xx[disc]
        ok = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
        z = float(cam[n][2])
        cur = img[ys[ok], xs[ok]]
        img[ys[ok], xs[ok]] = np.minimum(cur, z)
    valid = np.isfinite(img)
    if rng is not None and sigma_m > 0:
        img[valid] += rng.normal(0.0, sigma_m, int(valid.sum()))
    out = np.zeros((h, w), dtype=np.uint16)
    out[valid] = np.clip(np.round(img[valid] * 1000.0), 1, 65535).astype(np.uint16)
    return out


def mirror_names(d: dict[str, Any]) -> dict[str, Any]:
    sw = {"left": "right", "right": "left"}
    out = {}
    for n, v in d.items():
        side, _, rest = n.partition("_")
        out[f"{sw[side]}_{rest}" if side in sw else n] = v
    return out


# ------------------------------------------------------------------ pipeline drivers
class _FakeRtm:  # rtmlib Body stand-in: (keypoints[N,17,2], scores[N,17])
    def __init__(self) -> None:
        self.next: tuple[np.ndarray, np.ndarray] | None = None

    def __call__(self, bgr: Any) -> tuple[np.ndarray, np.ndarray]:
        k, s = self.next  # type: ignore[misc]
        return k[None, ...], s[None, ...]


def frames_world3d(cfg: dict[str, Any], cams: list[dict[str, np.ndarray]],
                   rng: np.random.Generator | None, sigma_m: float) -> list[dict[str, Any]]:
    """MediaPipe world-landmark path: Raw2D(world_xyz) -> MediaPipeBodyBackend.lift
    (gating + neck/torso) -> sidecar adapter (validated) -> SkeletonFrame."""
    from itu_sidecar import adapters
    from tracker.body_backend import MediaPipeBodyBackend, Raw2D

    min_vis = float(cfg["tracker"]["pose"]["min_visibility"])
    be = MediaPipeBodyBackend("unused.task", min_visibility=min_vis, use_world_landmarks=True)
    names = list(MediaPipeBodyBackend._LANDMARK_TO_NAME.values())
    out = []
    for k, cam in enumerate(cams):
        mid = 0.5 * (cam["left_hip"] + cam["right_hip"])
        px = project(cam)
        world = {}
        for n in names:
            p = cam[n] - mid
            if rng is not None and sigma_m > 0:
                p = p + rng.normal(0.0, sigma_m, 3)
            world[n] = tuple(float(x) for x in p)
        raw = Raw2D(keypoints_px={n: px[n] for n in names}, score={n: 0.99 for n in names},
                    image_wh=(CAM["w"], CAM["h"]), world_xyz=world,
                    wrist_image_xy={s: (px[f"{s}_wrist"][0] / CAM["w"], px[f"{s}_wrist"][1] / CAM["h"])
                                    for s in SIDES})
        det = be.lift(raw, None)
        adapters.validate(adapters.result(k, k, 0.0, adapters.body_3d(det, "world3d_hip")))
        t = k / 30.0
        out.append({"k": k, "src": k, "t": t,
                    "skeleton": SkeletonFrame(timestamp=t, keypoints=dict(det.keypoints),
                                              confidence=dict(det.confidence))})
    return out


def frames_pixel2d(cfg: dict[str, Any], cams: list[dict[str, np.ndarray]],
                   rng: np.random.Generator | None, sigma_px: float, sigma_m: float,
                   mirror: bool = False) -> list[dict[str, Any]]:
    """RTMPose path: detect_2d (stand-in model) -> sidecar pixel2d adapter
    (validated) -> RTMPoseBodyBackend.lift with the config's depth_lift chain on a
    rendered depth image + pinhole deprojector -> SkeletonFrame."""
    from itu_sidecar import adapters
    from tracker.rtmpose_body_backend import RTMPoseBodyBackend

    rs = cfg["tracker"]["realsense"]
    be = RTMPoseBodyBackend(device="cpu", min_visibility=float(cfg["tracker"]["pose"]["min_visibility"]),
                            depth_max_m=float(rs.get("depth_max_m", 4.0)), depth_lift=rs.get("depth_lift"))
    f, cx, cy = CAM["f"], (CAM["w"] - 1) / 2.0, (CAM["h"] - 1) / 2.0
    be.set_deprojector(lambda u, v, d: ((u - cx) / f * d, (v - cy) / f * d, d), 0.001)
    be._body = _FakeRtm()
    coco = RTMPoseBodyBackend._COCO_TO_NAME
    rgb = np.zeros((CAM["h"], CAM["w"], 3), dtype=np.uint8)
    out = []
    for k, cam in enumerate(cams):
        px = project(cam)
        depth = render_depth(cam, px, rng, sigma_m)
        if mirror:
            px = mirror_names({n: (CAM["w"] - 1 - u, v) for n, (u, v) in px.items()})
            depth = depth[:, ::-1].copy()
        kpts = np.zeros((17, 2))
        for i in range(17):
            n = coco.get(i)
            u, v = px[n] if n else (5.0, 5.0)
            if n and rng is not None and sigma_px > 0:
                u, v = u + rng.normal(0, sigma_px), v + rng.normal(0, sigma_px)
            kpts[i] = (u, v)
        be._body.next = (kpts, np.full(17, 0.95))
        raw = be.detect_2d(rgb, k)
        adapters.validate(adapters.result(k, k, 0.0, adapters.body_pixel2d(raw)))
        det = be.lift(raw, depth)
        t = k / 30.0
        out.append({"k": k, "src": k, "t": t,
                    "skeleton": SkeletonFrame(timestamp=t, keypoints=dict(det.keypoints),
                                              confidence=dict(det.confidence))})
    return out


# ------------------------------------------------------------------ configs
# Shoulder-roll sampling range per GT model: inside the analytic decomposition's
# canonical range (core/retarget.py: upperbody_sim roll = arccos in [0, pi],
# ubp roll = arcsin in [-pi/2, pi/2]) so GT joints are the unique answer.
ROLL_RANGE = {"ubp": (0.3, 1.4), "upperbody_sim": (0.5, 2.3)}
# A GT config must be a pose the robot can take: its self-collision clearance
# (core/self_collision.py) at least this, above config/self_collision.yaml's
# avoidance margin, so the avoidance never alters a GT pose.
GT_MIN_CLEARANCE_M = 0.03


def random_configs(scene: Scene, n: int, seed: int,
                   roll: tuple[float, float] = ROLL_RANGE["upperbody_sim"]) -> list[dict[str, float]]:
    """Random arm configs away from documented singularities: upper arm >= 25 deg
    from vertical, elbow flex in [0.35, 2.2] rad, inside the joint limits, no
    self-collision of the robot (clearance >= GT_MIN_CLEARANCE_M), and no
    two keypoint discs overlapping in the image (no self-occlusion), all
    keypoints >= 20 px inside the image."""
    rng = np.random.default_rng(seed)
    out: list[dict[str, float]] = []
    while len(out) < n:
        q: dict[str, float] = {}
        for p in ("r", "l"):
            q[f"{p}_shoulder_pitch"] = float(rng.uniform(-1.2, 1.2))
            q[f"{p}_shoulder_roll"] = float(rng.uniform(*roll))
            q[f"{p}_shoulder_yaw"] = float(rng.uniform(-1.2, 1.2))
            q[f"{p}_elbow"] = float(rng.uniform(0.35, 2.2))
        if not all(scene.limits[j][0] < v < scene.limits[j][1] for j, v in q.items()):
            continue
        if scene.collision is not None and scene.collision.min_clearance(q) < GT_MIN_CLEARANCE_M:
            continue
        kp = scene.fk(q)
        ok = True
        for s in SIDES:
            up = kp[f"{s}_elbow"] - kp[f"{s}_shoulder"]
            if M.angle_deg(up, np.array([0.0, 1.0, 0.0])) < 25 or M.angle_deg(up, np.array([0.0, -1.0, 0.0])) < 25:
                ok = False
            # wrist must stay out of the torso slab between the shoulders
            # (avoids self-occlusion in the rendered depth image)
            w = kp[f"{s}_wrist"]
            if abs(w[0]) < abs(kp[f"{s}_shoulder"][0]) and abs(w[2]) < 0.12:
                ok = False
        # no self-occlusion in the image: every pair of rendered keypoint discs
        # apart (a wrist hidden behind its elbow is unobservable for any depth
        # camera -- not a pipeline property)
        px = project(to_camera(scene.human(q), CAM["distance"]))
        pts = [np.asarray(v) for v in px.values()]
        if not all(20 <= u < CAM["w"] - 20 and 20 <= v < CAM["h"] - 20 for u, v in pts):
            ok = False
        if any(np.linalg.norm(a - b) < 2 * 9 + 4 for i, a in enumerate(pts) for b in pts[i + 1:]):
            ok = False
        if ok:
            out.append(q)
    return out


REST = {f"{p}_{j}": v for p in ("r", "l") for j, v in
        (("shoulder_pitch", 0.0), ("shoulder_roll", 0.15), ("shoulder_yaw", 0.0), ("elbow", 0.3))}


def held(scene: Scene, configs: list[dict[str, float]], calib: int) -> tuple[list[dict[str, np.ndarray]], list[int]]:
    """Camera keypoints: ``calib`` rest frames, then HOLD frames per config.
    Returns (cams, index of the LAST frame of each config's hold)."""
    cams = [to_camera(scene.human(REST), CAM["distance"])] * calib
    ends = []
    for q in configs:
        cams += [to_camera(scene.human(q), CAM["distance"])] * HOLD
        ends.append(len(cams) - 1)
    return cams, ends


def mirror_rule(scene: Scene) -> dict[str, tuple[str, float]]:
    """joint -> (mirrored joint, sign) such that FK(mirror(q)) is the x-reflection
    of FK(q) with sides swapped. Derived numerically from the model."""
    rule: dict[str, tuple[str, float]] = {}
    base = {j: 0.4 for j in scene.qadr}
    ref = scene.fk(base)
    for j in scene.qadr:
        p, rest = j.split("_", 1)
        mj = ("l_" if p == "r" else "r_") + rest
        best = None
        for sgn in (1.0, -1.0):
            q = dict(base)
            q[j] = base[j] + 0.5
            q2 = dict(base)
            q2[mj] = base[mj] + sgn * 0.5
            a, b = scene.fk(q), scene.fk(q2)
            side = "right" if p == "r" else "left"
            oside = "left" if p == "r" else "right"
            da = a[f"{side}_wrist"] - ref[f"{side}_wrist"]
            db = b[f"{oside}_wrist"] - ref[f"{oside}_wrist"]
            err = float(np.linalg.norm(da * np.array([-1, 1, 1]) - db))
            if best is None or err < best[0]:
                best = (err, sgn)
        assert best is not None
        rule[j] = (mj, best[1])
    return rule


# ------------------------------------------------------------------ evaluation
def _joint_err_deg(out: dict[str, float] | None, gt: dict[str, float]) -> list[float]:
    if out is None:
        return [float("nan")] * len(gt)
    return [math.degrees(abs(math.remainder(out.get(j, float("nan")) - v, 2 * math.pi)))
            if j in out else float("nan") for j, v in gt.items()]


def _wrist_err_m(scene: Scene, out: dict[str, float] | None, gt: dict[str, float]) -> list[float]:
    if out is None or not all(j in out for j in gt):
        return [float("nan"), float("nan")]
    a, b = scene.fk({j: out[j] for j in gt}), scene.fk(gt)
    return [float(np.linalg.norm(a[f"{s}_wrist"] - b[f"{s}_wrist"])) for s in SIDES]


def run_case(cfg: dict[str, Any], scene: Scene, configs: list[dict[str, float]], path: str,
             noise: bool, seed: int, mode: str, mirror: bool = False,
             label: str | None = None) -> dict[str, Any]:
    calib = int(cfg["retarget"].get("calibration_frames", 30)) + 2
    cams, ends = held(scene, configs, calib)
    rng = np.random.default_rng(seed) if noise else None
    if path == "world3d":
        frames = frames_world3d(cfg, cams, rng, 0.005 if noise else 0.0)
    else:
        frames = frames_pixel2d(cfg, cams, rng, 1.0 if noise else 0.0, 0.005 if noise else 0.0, mirror)
    tr = run_teleop(cfg, frames, mode)
    rule = mirror_rule(scene) if mirror else None
    jerr, werr, stages = [], [], []
    for q, e in zip(configs, ends):
        r = tr["results"][e]
        stages.append(None if r is None else r.stage)
        gt = q if rule is None else {rule[j][0]: rule[j][1] * v for j, v in q.items()}
        out = None if r is None or r.raw_targets is None else r.raw_targets
        jerr += _joint_err_deg(out, gt)
        werr += _wrist_err_m(scene, out, gt)
    return {"path": path, "noise": noise, "mode": label or mode, "mirror": mirror,
            "joint_err_deg": M.stats(jerr), "wrist_err_m": M.stats(werr),
            "non_cmd": sum(1 for s in stages if s != "cmd"),
            "nan_results": sum(1 for x in jerr if not math.isfinite(x))}


def run_b3(cfg: dict[str, Any], scene: Scene, mode: str, delta: float = 0.3,
           label: str | None = None) -> dict[str, Any]:
    """Single-joint table: each joint of one arm +delta from a base pose; the
    output must move that joint with the GT sign (>= B3_min_gain x delta) and the
    other arm by < B3_other_arm_deg."""
    base = {f"{p}_{j}": v for p in ("r", "l") for j, v in
            (("shoulder_pitch", 0.3), ("shoulder_roll", 1.0), ("shoulder_yaw", 0.3), ("elbow", 0.9))}
    rows = []
    for p in ("l", "r"):
        for j in ARM_JOINTS:
            jn = f"{p}_{j}"
            moved = dict(base)
            moved[jn] = base[jn] + delta
            res = run_case_raw(cfg, scene, [base, moved], mode)
            a, b = res
            row: dict[str, Any] = {"joint": jn, "delta": delta}
            if a is None or b is None:
                row.update({"ok": False, "why": "no cmd output"})
                rows.append(row)
                continue
            dj = b.get(jn, float("nan")) - a.get(jn, float("nan"))
            other = "r" if p == "l" else "l"
            d_other = max((abs(b[k] - a[k]) for k in a if k.startswith(other + "_") and k in b), default=0.0)
            sign_ok = math.isfinite(dj) and np.sign(dj) == np.sign(delta) and abs(dj) >= B_THRESH["B3_min_gain"] * delta
            iso_ok = math.degrees(d_other) < B_THRESH["B3_other_arm_deg"]
            row.update({"d_joint": dj, "d_other_arm_max_deg": math.degrees(d_other),
                        "sign_ok": bool(sign_ok), "isolated": bool(iso_ok), "ok": bool(sign_ok and iso_ok)})
            rows.append(row)
    return {"mode": label or mode, "rows": rows, "pass": all(r["ok"] for r in rows)}


def run_case_raw(cfg: dict[str, Any], scene: Scene, configs: list[dict[str, float]], mode: str) -> list[dict[str, float] | None]:
    calib = int(cfg["retarget"].get("calibration_frames", 30)) + 2
    cams, ends = held(scene, configs, calib)
    tr = run_teleop(cfg, frames_world3d(cfg, cams, None, 0.0), mode)
    return [None if tr["results"][e] is None else tr["results"][e].raw_targets for e in ends]


def lanes(cfg: dict[str, Any]) -> list[tuple[str, str, dict[str, Any], dict[str, Any], tuple[float, float]]]:
    """(label, TeleopStep mode, cfg, GT robot cfg, roll range): Mode A once per
    kinematics table, GT from THAT table's model (ubp = production target,
    upperbody_sim = sim); Mode N with GT from the numik model (cfg.robot)."""
    out = []
    for kin in analytic_kinematics():
        cfg_k = json.loads(json.dumps(cfg))
        cfg_k["retarget"]["robot"]["kinematics"] = kin
        out.append((f"analytic_{kin}", "analytic", cfg_k, fk_model_cfg(kin), ROLL_RANGE[kin]))
    out.append(("numik", "numik", cfg, dict(cfg["robot"]), ROLL_RANGE["upperbody_sim"]))
    return out


def evaluate(cfg: dict[str, Any], n: int = 24, seed: int = 7) -> dict[str, Any]:
    cases, b3, all_configs = [], [], {}
    for label, mode, cfg_l, robot_cfg, roll in lanes(cfg):
        scene = Scene(robot_cfg)
        configs = random_configs(scene, n, seed, roll)
        all_configs[label] = configs
        for path in ("world3d", "pixel2d"):
            for noise in (False, True):
                cases.append(run_case(cfg_l, scene, configs, path, noise, seed + 1, mode, label=label))
        cases.append(run_case(cfg_l, scene, configs, "pixel2d", False, seed + 1, mode, mirror=True,
                              label=label))
        b3.append(run_b3(cfg_l, scene, mode, label=label))

    def st(ok: bool) -> str:
        return M.PASS if ok else M.FAIL

    def p(c: dict[str, Any], key: str, q: str) -> float:
        v = c[key][q]
        return float("inf") if v is None or c["nan_results"] else v

    clean = [c for c in cases if not c["noise"]]
    noisy = [c for c in cases if c["noise"]]
    gate = {}
    b1a = [c for c in clean if c["mode"].startswith("analytic")]
    b1n = [c for c in clean if c["mode"] == "numik"]
    gate["B1_analytic"] = {"status": st(all(p(c, "joint_err_deg", "max") <= B_THRESH["B1_joint_deg"] for c in b1a)),
                           "value": {f"{c['mode']}_{c['path']}{'_mirror' if c['mirror'] else ''}": c["joint_err_deg"]["max"]
                                     for c in b1a},
                           "detail": f"max joint err <= {B_THRESH['B1_joint_deg']} deg"}
    gate["B1_numik"] = {"status": st(all(p(c, "wrist_err_m", "max") <= B_THRESH["B1_wrist_m"] for c in b1n)),
                        "value": {f"{c['path']}{'_mirror' if c['mirror'] else ''}": c["wrist_err_m"]["max"] for c in b1n},
                        "detail": f"max wrist err <= {B_THRESH['B1_wrist_m']} m"}
    gate["B2"] = {"status": st(all(p(c, "joint_err_deg", "p95") <= B_THRESH["B2_joint_p95_deg"] for c in noisy)),
                  "value": {f"{c['mode']}_{c['path']}": c["joint_err_deg"]["p95"] for c in noisy},
                  "detail": f"joint err p95 <= {B_THRESH['B2_joint_p95_deg']} deg (1 px, 5 mm)"}
    gate["B3"] = {"status": st(all(b["pass"] for b in b3)),
                  "value": {b["mode"]: [r["joint"] for r in b["rows"] if not r["ok"]] for b in b3},
                  "detail": "failing joints listed (sign / isolation)"}
    return {"configs": all_configs, "cases": cases, "b3": b3, "gate": gate, "thresholds": B_THRESH, "camera": CAM}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Synthetic-GT pipeline check (criteria B1-B3)")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--gate", action="store_true")
    ap.add_argument("--gt-forward-sign", type=float, choices=(1.0, -1.0), default=1.0,
                    help="-1: harness self-check in the current code's implicit convention")
    args = ap.parse_args(argv)
    CAM["forward_sign"] = args.gt_forward_sign
    import logging

    logging.basicConfig(level="ERROR")
    res = evaluate(load_eval_config(args.config), args.n, args.seed)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        from tools.eval_video.run_eval import _jsonable

        args.out.write_text(json.dumps(_jsonable(res), indent=2, sort_keys=True), encoding="utf-8")
    for c in res["cases"]:
        print(f"  {c['mode']:22s} {c['path']:8s} noise={int(c['noise'])} mirror={int(c['mirror'])} "
              f"joint err p50/p95/max {c['joint_err_deg']['p50']:.3g}/{c['joint_err_deg']['p95']:.3g}/"
              f"{c['joint_err_deg']['max']:.3g} deg  wrist max {c['wrist_err_m']['max']:.3g} m  "
              f"non-cmd {c['non_cmd']}")
    for b in res["b3"]:
        for r in b["rows"]:
            print(f"  B3 {b['mode']:22s} {r['joint']:18s} " + " ".join(
                f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items() if k != "joint"))
    for cid, g in res["gate"].items():
        print(f"  {cid:12s} {g['status']:5s} {g['value']}  ({g['detail']})")
    return 1 if (args.gate and any(g["status"] == M.FAIL for g in res["gate"].values())) else 0


if __name__ == "__main__":
    sys.exit(main())
