"""Offline video evaluation: public RGB video -> sidecar engine -> SkeletonFrame ->
TeleopStep (Mode A analytic and/or Mode N numik) -> metrics + PASS/FAIL gate.

    python tools/eval_video/run_eval.py --video PATH --backend mediapipe \\
        --mode both --out DIR [--clip NAME] [--gate] [--overlay-video]

Reuses the repo's own code end to end; nothing below reimplements pipeline math:

* body/hand inference: ``itu_sidecar.pipeline.build_engine`` + ``PipelineEngine.infer``
  (the exact sidecar path: RGB FRAME in, RESULT payload out, schema-validated by
  ``itu_sidecar.adapters.validate``). A "tap" wraps the engine's backend
  instances to keep what ``infer`` computed (``Raw2D``, the lifted
  ``BodyDetection`` for world3d_hip, the ``HandDetection`` list) — no second
  inference call (MediaPipe VIDEO mode / RTMPose lift are stateful).
* assembly: ``BodyDetection`` (lift(): neck/torso) + ``RealSenseTracker.
  _inject_hand_keypoints`` — the Python reference the C++ SkeletonAssembler
  mirrors (as cpp/tools/golden/gen_golden.py::gen_assembler drives it).
* teleop: ``core.teleop_step.TeleopStep`` on the lockstep virtual clock with the
  synchronous ``CapturePublisher`` (cpp/tools/e2e/replay_io.py, the same sim
  publisher path as run_reference.py: ``publisher_kind=mock``, no hotkey).
* FK: a separate ``core.robot_model.RobotModel`` (MuJoCo) built from ``cfg.robot``.

RGB video has no depth: ``--backend rtmpose`` (kind pixel2d) is evaluated on 2D
detection only, unless ``--rtmpose-const-depth M`` is given — then every pixel
gets the same depth (a fronto-parallel plane, SYNTHETIC, labelled as such in the
report) and the real RTMPose lift + pipeline run on it.

The default config is tools/eval_video/eval.yaml (config/ubp.yaml + documented
evaluation overrides: output_gain 1.0 and zero rest offsets, so FK of the
command is comparable with the operator pose). ``--config config/ubp.yaml``
evaluates the production mapping instead.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
E2E_DIR = REPO_ROOT / "cpp" / "tools" / "e2e"
for _p in (str(REPO_ROOT), str(E2E_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402

import replay_io  # noqa: E402
from core.config import load_config  # noqa: E402
from core.gripper import gripper_config  # noqa: E402
from core.safety import SafetyLayer  # noqa: E402
from core.teleop_step import (  # noqa: E402
    StepResult,
    TeleopStep,
    build_safety_config,
    cycle_dt_from_cfg,
    default_loop_dt,
)
from core.types import JointCommand, SkeletonFrame  # noqa: E402

try:  # package import (tests) or script run
    from tools.eval_video import metrics as M  # noqa: E402
except ImportError:  # pragma: no cover
    import metrics as M  # type: ignore[no-redef]  # noqa: E402

log = logging.getLogger("eval_video")

DEFAULT_CONFIG = HERE / "eval.yaml"
CLIPS_FILE = HERE / "clips.json"
SIDES = ("right", "left")


# ===================================================================== video
def iter_video(path: Path, target_fps: float, max_side: int = 0):
    """Yield (src_index, t_rebased, rgb) resampled to ``target_fps`` (at most one
    output frame per source frame, so target_fps must be <= the source fps;
    t = k / target_fps)."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video {path}")
    src_fps = float(cap.get(cv2.CAP_PROP_FPS)) or target_fps
    step = src_fps / target_fps if target_fps > 0 else 1.0
    next_src = 0.0
    k = 0
    idx = 0
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if idx + 1e-9 >= next_src:
                if max_side and max(bgr.shape[:2]) > max_side:
                    s = max_side / max(bgr.shape[:2])
                    bgr = cv2.resize(bgr, (round(bgr.shape[1] * s), round(bgr.shape[0] * s)),
                                     interpolation=cv2.INTER_AREA)
                yield idx, k / target_fps, np.ascontiguousarray(bgr[..., ::-1])
                k += 1
                next_src += step
            idx += 1
    finally:
        cap.release()


class FrameSource:
    """What run_detection / write_visuals iterate: a video file (RGB only) or an
    aligned RGB-D sequence (``rgbd_source.TumRgbdSource`` + its intrinsics).
    ``frames()`` yields (src_index, t, rgb, depth or None)."""

    def __init__(self, video: Path, target_fps: float, max_side: int = 0,
                 rgbd: Any = None, intrinsics: Any = None) -> None:
        self.video, self.target_fps, self.max_side = video, target_fps, max_side
        self.rgbd, self.intrinsics = rgbd, intrinsics

    def frames(self) -> Any:
        if self.rgbd is not None:
            yield from self.rgbd
        else:
            for i, t, rgb in iter_video(self.video, self.target_fps, self.max_side):
                yield i, t, rgb, None


# ===================================================================== tap
class _Tap:
    """Instance-level wrappers on the engine's backends recording what one
    ``PipelineEngine.infer`` call computed. Evaluation shim only."""

    def __init__(self, engine: Any) -> None:
        self.raw = None  # Raw2D as the engine used it (after the L/R guard, if any)
        self.raw_pre = None  # model output before the guard
        self.guard = "none"
        self.det = None
        self.hands: list[Any] = []
        body, hand = engine.body, engine.hand
        d2, lift = body.detect_2d, body.lift

        def detect_2d(rgb: Any, ts: int) -> Any:
            self.raw = self.raw_pre = d2(rgb, ts)
            return self.raw

        guard = getattr(engine, "lr_guard", None)
        if guard is not None:
            g_apply = guard.apply

            def apply(raw: Any) -> Any:
                self.raw = g_apply(raw)
                self.guard = guard.last_decision
                return self.raw

            guard.apply = apply

        def lift_(raw: Any, depth: Any = None) -> Any:
            self.det = lift(raw, depth)
            return self.det

        body.detect_2d = detect_2d
        body.lift = lift_
        if hand is not None:
            hd = hand.detect

            def hand_detect(rgb: Any, ts: int, wrists: Any, **kw: Any) -> Any:
                self.hands = list(hd(rgb, ts, wrists, **kw))
                return self.hands

            hand.detect = hand_detect

    def reset(self) -> None:
        self.raw, self.raw_pre, self.det, self.hands, self.guard = None, None, None, [], "none"


class _ReplayHands:
    """HandBackend stand-in returning the detections the engine already made."""

    def __init__(self) -> None:
        self.dets: list[Any] = []

    def detect(self, rgb: Any, ts: int, wrist_xy: Any) -> list[Any]:
        return self.dets


# ===================================================================== detection
def run_detection(
    cfg: dict[str, Any],
    source: FrameSource,
    backend: str,
    hands: str,
    const_depth_m: float | None,
    max_frames: int = 0,
    world3d_gate: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Per output frame: sidecar RESULT + assembled SkeletonFrame (or None).
    pixel2d with a real depth frame (RGB-D source): the backend's own lift with
    the source's pinhole deprojector and depth scale -- the production
    RTMPose + depth path (tracker/depth_lift chain), as RealSenseTracker feeds it."""
    from itu_sidecar import adapters
    from itu_sidecar import protocol as P
    from itu_sidecar.connection import InFrame
    from itu_sidecar.pipeline import build_engine
    from tracker.realsense_tracker import RealSenseTracker

    engine = build_engine(cfg, engine=backend, hand=hands)
    if engine.body_backend != backend:
        raise RuntimeError(f"engine fell back to {engine.body_backend} (wanted {backend})")
    engine.world3d_consistency = world3d_gate
    load = engine.load()
    tap = _Tap(engine)
    replay_hands = _ReplayHands()
    trk = RealSenseTracker(body_backend=None, hand_backend=replay_hands)  # no device opened
    trk.forward_gripper_landmarks = gripper_config(cfg) is not None  # WP4(a) tips
    if trk.forward_gripper_landmarks:
        from tracker.hand_backend import warn_if_no_gripper_landmarks

        warn_if_no_gripper_landmarks(getattr(engine, "hand", None), "run_eval sidecar engine")
    info: dict[str, Any] = {
        "body_kind": engine.body_kind, "body_backend": engine.body_backend,
        "hand_backend": engine.hand_backend, "device": engine.device, "load": load,
        "synthetic_depth_m": const_depth_m,
    }
    depth_img = None
    frames: list[dict[str, Any]] = []
    wire_mismatch = 0
    t0 = time.perf_counter()
    try:
        if engine.body_kind == "pixel2d" and source.intrinsics is not None:
            engine.body.set_deprojector(source.intrinsics.deproject, source.intrinsics.depth_scale)
            info["depth_source"] = "rgbd file"
        for k, (src_idx, t, rgb, depth_frame) in enumerate(source.frames()):
            if engine.body_kind == "pixel2d" and depth_frame is not None:
                depth_img = depth_frame
            if max_frames and k >= max_frames:
                break
            h, w = rgb.shape[:2]
            if engine.body_kind == "pixel2d" and const_depth_m is not None and depth_img is None:
                # SYNTHETIC: constant depth plane + pinhole with fx = fy = image width.
                f, cx, cy = float(w), (w - 1) / 2.0, (h - 1) / 2.0
                engine.body.set_deprojector(
                    lambda px, py, d: ((px - cx) / f * d, (py - cy) / f * d, d), 0.001
                )
                depth_img = np.full((h, w), int(round(const_depth_m * 1000)), dtype=np.uint16)
            tap.reset()
            header = P.FrameHeader(frame_id=k, capture_ns=int(round(t * 1e9)), w=w, h=h, stride=w * 3)
            res = engine.infer(InFrame(header=header, pixels=rgb.tobytes(), index=k))
            adapters.validate(res)  # exactly as it goes on the wire
            det = tap.det
            if engine.body_kind == "pixel2d" and tap.raw is not None and depth_img is not None:
                det = engine.body.lift(tap.raw, depth_img)
            skel = None
            if res["status"] == "ok" and det is not None:
                kp = dict(det.keypoints)
                conf = dict(det.confidence)
                if engine.body_kind != "pixel2d":
                    for n, v in res["body"]["keypoints"].items():
                        a = np.asarray([np.nan if x is None else x for x in v], dtype=np.float64)
                        if not np.array_equal(a, kp[n], equal_nan=True):
                            wire_mismatch += 1
                if det.wrist_image_xy:
                    replay_hands.dets = tap.hands
                    trk._inject_hand_keypoints(rgb, header.capture_ns // 1_000_000,
                                               det.wrist_image_xy, kp, conf)
                # operator_reacquired is NOT forwarded: core latches a HOLD on it
                # that only a deadman release -> press clears, which this offline
                # harness has no operator for; it is recorded per frame instead
                skel = SkeletonFrame(timestamp=t, keypoints=kp, confidence=conf)
            raw = tap.raw
            frames.append({
                "k": k, "src": src_idx, "t": t, "wh": (w, h), "status": res["status"],
                "infer_ms": res["infer_ms"],
                "kp2d": None if raw is None else {n: list(v) for n, v in raw.keypoints_px.items()},
                "kp2d_pre": None if tap.raw_pre is None else {n: list(v) for n, v in tap.raw_pre.keypoints_px.items()},
                "guard": tap.guard,
                "world3d_rejects": dict(getattr(engine, "last_world3d_rejects", {}) or {}),
                "operator": getattr(getattr(engine.body, "operator_lock", None), "last_decision", None),
                "operator_reacquired": bool((res.get("body") or {}).get("operator_reacquired", False)),
                "score": None if raw is None else dict(raw.score),
                "wrist_xy": None if raw is None else {s: list(v) for s, v in raw.wrist_image_xy.items()},
                "hands": [{"side": d.side, "conf": float(d.confidence),
                           "finite": bool(all(np.all(np.isfinite(v)) for v in d.landmarks.values())),
                           "n_landmarks": len(d.landmarks), "source": getattr(d, "source", "")}
                          for d in tap.hands]
                if res["status"] == "ok" else [],
                "skeleton": skel,
            })
            if k % 100 == 0:
                log.info("frame %d (src %d) %.1f ms", k, src_idx, res["infer_ms"])
    finally:
        engine.stop()
    info["wall_s"] = time.perf_counter() - t0
    info["wire_mismatch"] = wire_mismatch
    info["hand_failures"] = engine.hand_failures
    info["world3d_gate"] = world3d_gate
    info["world3d_rejects"] = dict(getattr(engine, "world3d_rejects", {}))
    info["reacquisitions"] = getattr(engine, "reacquisitions", None)
    lock = getattr(engine.body, "operator_lock", None)
    info["operator_lock"] = None if lock is None else dict(lock.counts)
    return frames, info


# ===================================================================== teleop
class _TimedCapture(replay_io.CapturePublisher):
    def __init__(self, clock: replay_io.VirtualClock) -> None:
        super().__init__(None)
        self._clock = clock
        self.times: list[float] = []

    def set_target(self, command: JointCommand) -> None:
        super().set_target(command)
        self.times.append(self._clock.t)


def run_teleop(cfg: dict[str, Any], frames: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    """TeleopStep over the assembled frames, run_reference.py-style (lockstep)."""
    loop_dt = default_loop_dt(cfg)
    cycle_dt = cycle_dt_from_cfg(cfg, loop_dt)
    safety_cfg = replace(build_safety_config(cfg, loop_dt, False, "mock", mode=mode),
                         watchdog_thread=False)
    vclock = replay_io.VirtualClock(0.0)
    pub = _TimedCapture(vclock)
    safety = SafetyLayer(publisher=pub, config=safety_cfg, hotkey=None, clock=vclock.now)
    step = TeleopStep(cfg, safety, cycle_dt=cycle_dt, mode=mode, publisher_kind="mock")
    g = cfg.get("tracker", {}).get("realsense", {}).get("gravity_up")
    gravity = np.asarray(g, dtype=np.float64) if g else None

    ik_rec: dict[str, dict[str, Any]] = {}
    if mode == "numik":
        rm = step._rm
        pos_tol = float(cfg["robot"].get("ik", {}).get("pos_tol", 2e-3))
        for side, arm in rm.arms.items():
            orig = arm.ik.solve

            def solve(data: Any, et: Any, wt: Any, _o=orig, _a=arm, _s=side) -> Any:
                q = _o(data, et, wt)
                ee = float(np.linalg.norm(et - _a.ik.body_pos(data, "elbow")))
                ew = float(np.linalg.norm(wt - _a.ik.body_pos(data, "wrist")))
                qa = np.array([q[n] for n in _a.ik.joint_names])
                at_lim = bool(np.any(qa <= _a.ik.lo + 1e-4) or np.any(qa >= _a.ik.hi - 1e-4))
                ik_rec[_s] = {"elbow_res": ee, "wrist_res": ew,
                              "converged": math.hypot(ee, ew) < pos_tol, "at_limit": at_lim}
                return q

            arm.ik.solve = solve

    results: list[StepResult | None] = [None] * len(frames)
    ik_per_frame: list[dict[str, Any]] = [{} for _ in frames]
    lost_ticks = [0]

    class _Adapter:
        cur = 0

        def on_frame(self, item: replay_io.ReplayItem, now: float) -> None:
            ik_rec.clear()
            results[self.cur] = step.on_frame(item.frame, now=now, gravity_up=gravity)
            ik_per_frame[self.cur] = dict(ik_rec)

        def on_source_timeout(self, now: float) -> None:
            if step.on_source_timeout(now) is not None:
                lost_ticks[0] += 1

    adapter = _Adapter()
    items = [replay_io.ReplayItem(kind="frame", raw_t=f["t"], t=f["t"], frame=f["skeleton"],
                                  frame_id=f["k"]) for f in frames]

    def done(i: int, _item: Any) -> None:
        adapter.cur = i + 1

    safety.start()
    step.start(vclock.t)
    try:
        replay_io.lockstep_schedule(items, clock=vclock, safety=safety, step=adapter, hotkey=None,
                                    cycle_dt=cycle_dt, on_item_done=done)
    finally:
        safety.stop()
    dbg = safety.debug_state()
    return {
        "results": results, "ik": ik_per_frame, "sent": list(zip(pub.times, [c.positions for c in pub.sent])),
        "source_lost_ticks": lost_ticks[0], "estopped": bool(dbg["estopped"]), "cycle_dt": cycle_dt,
        "calibration": None if step.calibration is None else {
            "operator_arm_length": step.calibration.operator_arm_length,
            "rest_offsets": step.calibration.rest_offsets},
    }


# ===================================================================== FK
def _arm(p: str, shoulder_body: str) -> dict[str, Any]:
    return {"joints": [f"{p}_shoulder_pitch_joint", f"{p}_shoulder_roll_joint",
                       f"{p}_shoulder_yaw_joint", f"{p}_elbow_joint"],
            "shoulder_body": shoulder_body, "elbow_body": f"{p}_elbow_link", "wrist_body": f"{p}_hand_link"}


# FK model per Mode A kinematics table (core/retarget.py KINEMATICS):
# operator_to_robot_R maps the aligner's torso frame T (+x right, +y up, +z
# forward) into the model's world frame. FkEvaluator(..., kinematics=k)
# asserts at load that every pitch/roll/yaw/elbow joint of both arms is mapped
# and that its axis, mapped back into T, equals the table's axis.
ANALYTIC_FK_MODELS: dict[str, dict[str, Any]] = {
    # models/ubp.xml: x_ubp = -z_T (forward = -x_ubp), y_ubp = -x_T, z_ubp = y_T
    "ubp": {"model_path": "models/ubp.xml",
            "operator_to_robot_R": [[0, 0, -1], [-1, 0, 0], [0, 1, 0]],
            "arms": {"right": _arm("r", "r_shoulder_pr_link"), "left": _arm("l", "l_shoulder_pr_link")}},
    # models/upperbody_sim.xml: local frame == T, root euler (pi/2, 0, 0) -> world
    "upperbody_sim": {"model_path": "models/upperbody_sim.xml",
                      "operator_to_robot_R": [[1, 0, 0], [0, 0, -1], [0, 1, 0]],
                      "arms": {"right": _arm("r", "r_shoulder_pitch_link"),
                               "left": _arm("l", "l_shoulder_pitch_link")}},
}


def analytic_kinematics() -> list[str]:
    """Kinematics tables Mode A can target in this tree (production 'ubp' first)."""
    try:
        from core.retarget import KINEMATICS
    except ImportError:  # pre-table code: Mode A angles were tuned for upperbody_sim
        return ["upperbody_sim"]
    return [k for k in ANALYTIC_FK_MODELS if k in KINEMATICS]


def fk_model_cfg(kinematics: str) -> dict[str, Any]:
    cfg = json.loads(json.dumps(ANALYTIC_FK_MODELS[kinematics]))
    cfg["model_path"] = str((REPO_ROOT / cfg["model_path"]).resolve())
    return cfg


class FkEvaluator:
    """Robot FK of a joint dict vs the aligned operator arm (robot world frame)."""

    def __init__(self, robot_cfg: dict[str, Any], kinematics: str | None = None) -> None:
        import mujoco

        from core.robot_model import RobotModel

        self._mj = mujoco
        self.rm = RobotModel(robot_cfg)
        self.model_path = str(robot_cfg["model_path"])
        self.limits: dict[str, tuple[float, float]] = {}
        self._qadr: dict[str, dict[str, int]] = {}
        for side, arm in self.rm.arms.items():
            self._qadr[side] = {}
            for n, adr, lo, hi in zip(arm.ik.joint_names, arm.ik.qadr, arm.ik.lo, arm.ik.hi):
                c = n[:-6] if n.endswith("_joint") else n
                self._qadr[side][c] = int(adr)
                self.limits[c] = (float(lo), float(hi))
        self.kinematics = kinematics
        if kinematics is not None:
            self.check_kinematics(kinematics)

    def check_kinematics(self, name: str) -> None:
        """Assert the model matches ``core.retarget.KINEMATICS[name]``: per arm the
        4 joints map by name to pitch/roll/yaw/elbow, each axis (zero pose, mapped
        back into T) equals the table's axis, and the arm hangs along -y_T."""
        try:
            from core.retarget import KINEMATICS
        except ImportError:
            return  # no table in this tree
        mj, rm = self._mj, self.rm
        rm.data.qpos[:] = rm.model.qpos0
        mj.mj_forward(rm.model, rm.data)
        for side, arm in rm.arms.items():
            chain = getattr(KINEMATICS[name], side)
            p = side[0]
            want = {f"{p}_shoulder_pitch_joint": chain.pitch, f"{p}_shoulder_roll_joint": chain.roll,
                    f"{p}_shoulder_yaw_joint": chain.yaw, f"{p}_elbow_joint": chain.elbow}
            if sorted(arm.ik.joint_names) != sorted(want):
                raise AssertionError(f"{name}/{side}: joints {arm.ik.joint_names} != {sorted(want)}")
            for jn, axis_t in want.items():
                jid = mj.mj_name2id(rm.model, mj.mjtObj.mjOBJ_JOINT, jn)
                got = rm.frame_R.T @ np.asarray(rm.data.xaxis[jid], dtype=np.float64)
                if float(np.dot(got, np.asarray(axis_t, dtype=np.float64))) < 1.0 - 1e-6:
                    raise AssertionError(f"{name}/{jn}: model axis in T {np.round(got, 4)} != table {axis_t}")
            rest = rm.frame_R.T @ (arm.ik.body_pos(rm.data, "wrist") - arm.ik.body_pos(rm.data, "shoulder"))
            if M.angle_deg(rest, np.array([0.0, -1.0, 0.0])) > 1e-3:
                raise AssertionError(f"{name}/{side}: zero-pose arm not along -y_T: {np.round(rest, 4)}")

    def joints(self, side: str) -> list[str]:
        return list(self._qadr[side])

    def points(self, side: str, q: dict[str, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """Robot shoulder / elbow / wrist (world frame) at joint values ``q`` (the
        side's 4 arm joints; others at qpos0). None if a joint is missing."""
        names = self._qadr[side]
        if not all(j in q and math.isfinite(q[j]) for j in names):
            return None
        rm, arm = self.rm, self.rm.arms[side]
        rm.data.qpos[:] = rm.model.qpos0
        for j, adr in names.items():
            rm.data.qpos[adr] = q[j]
        self._mj.mj_forward(rm.model, rm.data)
        sh, el, wr = (arm.ik.body_pos(rm.data, w) for w in ("shoulder", "elbow", "wrist"))
        return sh, el, wr

    def wrist_speed_bound(self, side: str, q: dict[str, float], qdot_max: float) -> float | None:
        """Largest wrist speed (m/s) the side's 4 arm joints can produce at ``q``
        when each moves at most ``qdot_max`` rad/s: qdot_max x sum_j |J_j| (FK
        Jacobian of the wrist body, MuJoCo)."""
        if self.points(side, q) is None:  # also runs mj_forward at q
            return None
        rm, arm = self.rm, self.rm.arms[side]
        jac = np.zeros((3, rm.model.nv))
        self._mj.mj_jacBody(rm.model, rm.data, jac, None, arm.ik.wb)
        return float(qdot_max * sum(np.linalg.norm(jac[:, d]) for d in arm.ik.dof))

    def arm_lengths(self, side: str) -> tuple[float, float]:
        a = self.rm.arms[side]
        return a.upper_len, a.lower_len

    def evaluate(self, side: str, kp: dict[str, np.ndarray], q: dict[str, float]) -> dict[str, float] | None:
        names = self._qadr[side]
        if not all(j in q for j in names):
            return None
        pts = [kp.get(f"{side}_{n}") for n in ("shoulder", "elbow", "wrist")]
        if any(p is None or not np.all(np.isfinite(p)) or np.linalg.norm(p) < 1e-6 for p in pts):
            return None
        sh, el, wr = (np.asarray(p, dtype=np.float64) for p in pts)
        rm, arm = self.rm, self.rm.arms[side]
        rm.data.qpos[:] = rm.model.qpos0
        for j, adr in names.items():
            rm.data.qpos[adr] = q[j]
        self._mj.mj_forward(rm.model, rm.data)
        rs, re_, rw = (arm.ik.body_pos(rm.data, w) for w in ("shoulder", "elbow", "wrist"))
        du, df = rm.frame_R @ (el - sh), rm.frame_R @ (wr - el)
        nu, nf = np.linalg.norm(du), np.linalg.norm(df)
        if nu < 1e-6 or nf < 1e-6:
            return None
        et = rs + arm.upper_len * du / nu
        wt = et + arm.lower_len * df / nf
        return {
            "elbow_dir_deg": M.angle_deg(re_ - rs, du),
            "wrist_dir_deg": M.angle_deg(rw - re_, df),
            "elbow_res_m": float(np.linalg.norm(re_ - et)),
            "wrist_res_m": float(np.linalg.norm(rw - wt)),
        }


# ===================================================================== A11
A11_SLACK_MPS = 0.05  # same slack as B4a: ratio = fk speed / (operator speed + 0.05 m/s)


def _sent_at_frames(frames: list[dict[str, Any]], sent: list[tuple[float, dict[str, float]]]) -> list[dict[str, float]]:
    """Pose SENT at or before each frame's time (what the robot is commanded)."""
    out: list[dict[str, float]] = []
    j, cur = 0, {}
    for f in frames:
        while j < len(sent) and sent[j][0] <= f["t"] + 1e-9:
            cur = dict(sent[j][1])
            j += 1
        out.append(cur)
    return out


A11_MAX_DELAY_S = 0.250  # decision 8: signing clips exceed the 3 rad/s slew
LAG_SEARCH_S = 0.5       # L1 (INFO) cross-correlation window


def _a11(frames: list[dict[str, Any]], res: list[Any], sent: list[tuple[float, dict[str, float]]],
         fk: FkEvaluator, view_k: set[int], vmax: float,
         blocked: dict[str, Any] | None = None) -> dict[str, Any]:
    """A11 (decision 8, lag-tolerant): on EVERY cmd frame (limit-saturated ones
    included), per side: FK forearm direction of the SENT pose vs the operator's
    at t - d, min over d in [0, 250 ms] (no frame > 30 deg); wrist speed ratio =
    FK wrist speed / (best-matching delayed operator wrist speed, scaled by
    robot / operator arm length, + 0.05 m/s), a robot catching up toward the
    operator at slew-limited joint speed counting as ratio <= 1 (p95 <= 1.5).
    Zero-lag versions as INFO; L1 = cross-correlation lag of the forearm
    direction (ms, INFO)."""
    q_at = _sent_at_frames(frames, sent)
    ts = [f["t"] for f in frames]
    fps = 1.0 / float(np.median(np.diff(ts))) if len(ts) > 1 else 30.0
    dt = 1.0 / fps
    dmax = math.ceil(A11_MAX_DELAY_S * fps - 1e-9)
    out: dict[str, Any] = {"max_delay_frames": dmax, "fps": fps}
    errs: list[tuple[float, int, str]] = []
    raw: list[float] = []
    ratios: list[float] = []
    ratios0: list[float] = []
    lags: dict[str, float | None] = {}
    op_len: dict[str, float] = {}
    for side in SIDES:
        rob_f: list[Any] = []
        op_f: list[Any] = []
        rob_w: list[Any] = []
        op_w: list[Any] = []
        bound: list[Any] = []
        ls = []
        ops = []
        for f, r in zip(frames, res):
            p = None
            if r is not None and r.aligned is not None and f["k"] in view_k:
                kp = r.aligned.keypoints
                p = [kp.get(f"{side}_{n}") for n in ("shoulder", "elbow", "wrist")]
                if not all(x is not None and np.all(np.isfinite(x)) and np.linalg.norm(x) > 1e-6 for x in p):
                    p = None
            ops.append(p)
            if p is not None:
                ls.append(float(np.linalg.norm(p[1] - p[0]) + np.linalg.norm(p[2] - p[1])))
        op_len[side] = float(np.median(ls)) if ls else math.nan
        scale = sum(fk.arm_lengths(side)) / op_len[side] if op_len[side] > 0 else math.nan
        rot = fk.rm.frame_R
        for i, (f, r) in enumerate(zip(frames, res)):
            p = ops[i]
            op_f.append(None if p is None else rot @ (p[2] - p[1]))
            op_w.append(None if p is None else rot @ ((p[2] - p[0]) * scale))
            ok = r is not None and r.stage == "cmd" and f["k"] in view_k
            pts = fk.points(side, q_at[i]) if ok else None
            if pts is None:
                rob_f.append(None)
                rob_w.append(None)
                bound.append(None)
                continue
            sh, el, wr = pts
            rob_f.append(wr - el)
            rob_w.append(wr - sh)
            bound.append(fk.wrist_speed_bound(side, q_at[i], vmax))
        for k, e in enumerate(M.lag_tolerant_errors(rob_f, op_f, dmax)):
            if rob_f[k] is None or op_f[k] is None:
                continue
            errs.append((math.inf if e is None else e, frames[k]["k"], side))
            raw.append(M.angle_deg(rob_f[k], op_f[k]))
        sp = M.speed_check(rob_w, op_w, bound, dt, dmax, 1.5, A11_SLACK_MPS)
        ratios += sp["ratio"]
        ratios0 += sp["ratio0"]
        lag = M.best_delay(rob_f, op_f, math.ceil(LAG_SEARCH_S * fps))
        lags[side] = None if lag is None else lag * 1000.0 / fps
    errs.sort(reverse=True)
    # decision 9: evidence-backed per-clip exclusions (clips.json "blocked" -> "A11").
    # Excluded side-frames leave the gated forearm-error statistics; they are
    # listed with their errors (never silent) and every other frame still gates.
    excl_set = set()
    if blocked:
        excl_set = {(int(k), blocked["side"]) for k in blocked["frames"]}
    excluded = [e for e in errs if (e[1], e[2]) in excl_set]
    errs = [e for e in errs if (e[1], e[2]) not in excl_set]
    out.update({
        "ratio": M.stats(ratios),
        "forearm_err_deg": M.stats([e[0] for e in errs]),
        "frames_forearm_err_gt_30deg": sum(1 for e in errs if e[0] > 30.0),
        "worst_forearm_frames": [{"deg": e[0], "frame": e[1], "side": e[2]} for e in errs[:10]],
        "blocked": None if not blocked else {
            "reason": blocked.get("reason"), "side": blocked["side"],
            "frames": [{"frame": e[1], "side": e[2], "deg": e[0]} for e in sorted(excluded, key=lambda x: x[1])],
        },
        "info_zero_lag": {"ratio": M.stats(ratios0), "forearm_err_deg": M.stats(raw),
                          "frames_forearm_err_gt_30deg": sum(1 for x in raw if x > 30.0)},
        "lag_ms": lags,
        "operator_arm_length_m": op_len,
    })
    return out


# ===================================================================== metrics
def _jsonable(v: Any) -> Any:
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, np.ndarray):
        return _jsonable(v.tolist())
    if isinstance(v, (np.floating, float)):
        f = float(v)
        return f if math.isfinite(f) else None
    if isinstance(v, np.integer):
        return int(v)
    return v


def compute_metrics(
    cfg: dict[str, Any],
    frames: list[dict[str, Any]],
    teleop: dict[str, dict[str, Any]],
    in_view: tuple[int, int],
    fk: dict[str, FkEvaluator] | None,
    body_kind: str,
    blocked: dict[str, Any] | None = None,
) -> dict[str, Any]:
    min_vis = float(cfg.get("tracker", {}).get("pose", {}).get("min_visibility", 0.5))
    lo, hi = in_view
    view = [f for f in frames if lo <= f["src"] <= hi]
    out: dict[str, Any] = {"frames_total": len(frames), "frames_in_view": len(view),
                           "in_view_src_range": [lo, hi], "min_visibility": min_vis}

    # ---- detection
    names = sorted({n for f in frames if f["score"] for n in f["score"]})
    out["detection_rate_2d"] = M.detection_rates([f["score"] for f in view], names, min_vis)
    out["body_detected_rate"] = M.rate([f["status"] == "ok" for f in view])
    if body_kind == "pixel2d" and not any(f["skeleton"] for f in view):
        ub = [f["score"] is not None and all(f["score"].get(n, 0.0) >= min_vis for n in M.ARM_KEYPOINTS)
              for f in view]
        out["a1_basis"] = "2D scores >= min_visibility (no depth)"
    else:
        ub = [f["skeleton"] is not None and M.upper_body_present(f["skeleton"].keypoints, f["skeleton"].confidence)
              for f in view]
        out["a1_basis"] = "assembled SkeletonFrame: 6 arm keypoints finite, non-zero, conf > 0"
    out["upper_body_rate"] = M.rate(ub)
    out["upper_body_missing_frames"] = [f["k"] for f, ok in zip(view, ub) if not ok][:200]

    # ---- hands (A3)
    hand_den = hand_num = 0
    hand_by_side: dict[str, list[int]] = {s: [0, 0] for s in SIDES}
    for f in view:
        if not f["score"] or not f["wrist_xy"]:
            continue
        for s in SIDES:
            wx = f["wrist_xy"].get(s)
            sc = f["score"].get(f"{s}_wrist", 0.0)
            if wx is None or sc < min_vis or not (0.0 <= wx[0] <= 1.0 and 0.0 <= wx[1] <= 1.0):
                continue
            hand_den += 1
            hand_by_side[s][1] += 1
            if any(h["side"] == s and h["finite"] for h in f["hands"]):
                hand_num += 1
                hand_by_side[s][0] += 1
    out["hand_rate"] = hand_num / hand_den if hand_den else None
    # A3 context (not gated): same rate restricted to wrists whose hand region
    # (0.75 x forearm around the wrist) lies inside the image -- separates "hand
    # cut off by the frame edge" from "hand visible but not detected".
    rin = [0, 0]
    for f in view:
        if not f["score"] or not f["kp2d"]:
            continue
        w_img, h_img = f["wh"]
        for s in SIDES:
            kw, ke = f["kp2d"].get(f"{s}_wrist"), f["kp2d"].get(f"{s}_elbow")
            if kw is None or ke is None or f["score"].get(f"{s}_wrist", 0.0) < min_vis:
                continue
            r = 0.75 * math.dist(kw, ke)
            if r <= kw[0] <= w_img - r and r <= kw[1] <= h_img - r:
                rin[1] += 1
                rin[0] += any(h["side"] == s and h["finite"] for h in f["hands"])
    out["hand_rate_region_inside"] = {"rate": rin[0] / rin[1] if rin[1] else None, "n": rin[1]}
    out["hand_rate_by_side"] = {s: (a / b if b else None) for s, (a, b) in hand_by_side.items()}
    out["hand_dup_side_frames"] = sum(
        1 for f in view if len({h["side"] for h in f["hands"]}) < len(f["hands"]))

    # ---- swaps (2D)
    swaps = M.lr_swaps([f["kp2d"] for f in view])
    out["lr_swaps"] = swaps  # A4: what downstream sees (after the sidecar's L/R guard)
    out["lr_swaps_pre_guard"] = M.lr_swaps([f.get("kp2d_pre") for f in view])
    out["lr_guard"] = {d: [f["k"] for f in view if f.get("guard") == d] for d in ("swap", "reject")}
    # ---- bone lengths
    out["bone_length"] = M.bone_length_stats(
        [None if f["skeleton"] is None else (f["skeleton"].keypoints, f["skeleton"].confidence) for f in view])

    # ---- teleop per mode
    _fac = float(cfg["filter"]["joint_limits_factor"])  # soft = x factor ∩ mechanical (build_filter)
    soft = {j: (max(lo_ * _fac, lo_), min(hi_ * _fac, hi_))
            for j, (lo_, hi_) in cfg["filter"]["mechanical_limits"].items()}
    view_k = {f["k"] for f in view}
    modes: dict[str, Any] = {}
    for mode, tr in teleop.items():
        res: list[StepResult | None] = tr["results"]
        stages: dict[str, int] = {}
        for f, r in zip(frames, res):
            if f["k"] in view_k:
                st = "none" if r is None else r.stage
                stages[st] = stages.get(st, 0) + 1
        nview = max(1, len(view))
        usable = sum(v for s, v in stages.items() if s not in M.UNUSABLE_STAGES and s != "none")
        md: dict[str, Any] = {"stages": stages, "usable_rate": usable / nview,
                              "source_lost_ticks": tr["source_lost_ticks"], "estopped": tr["estopped"],
                              "calibration": tr["calibration"]}
        raw_seq = [r.raw_targets if (r is not None and r.stage == "cmd") else None for r in res]
        filt_seq = [r.filtered.positions if (r is not None and r.stage == "cmd" and r.filtered) else None for r in res]
        arm_joints = sorted({j for q in filt_seq if q for j in q if j[:2] in ("r_", "l_")})
        md["arm_coverage"] = {
            s: M.rate([q is not None and f"{s[0]}_elbow" in q for q in raw_seq if q is not None]) for s in SIDES}
        d = M.joint_deltas(filt_seq, arm_joints)
        md["jitter_filtered"] = {j: M.stats(v) for j, v in d.items()}
        md["jitter_raw"] = {j: M.stats(v) for j, v in M.joint_deltas(raw_seq, arm_joints).items()}
        md["max_sent_velocity"] = M.max_velocity(tr["sent"], arm_joints)
        # A8 context: how fast the OPERATOR's segments turn (smoothed, aligned
        # input of the IK), rad/frame. A joint |dq| p95 near this is motion, not jitter.
        seg_rate: list[float] = []
        seg_rate_side: dict[str, list[float]] = {s: [] for s in SIDES}  # A8b arm, decision 14
        prev_al = None
        for r in res:
            al = r.aligned.keypoints if (r is not None and r.aligned is not None) else None
            if al is not None and prev_al is not None:
                for s in SIDES:
                    for a, b in (("shoulder", "elbow"), ("elbow", "wrist")):
                        try:
                            d0 = prev_al[f"{s}_{b}"] - prev_al[f"{s}_{a}"]
                            d1 = al[f"{s}_{b}"] - al[f"{s}_{a}"]
                        except KeyError:
                            continue
                        seg_rate.append(math.radians(M.angle_deg(d0, d1)))
                        seg_rate_side[s].append(seg_rate[-1])
            prev_al = al
        md["operator_segment_rate_rad_per_frame"] = M.stats(seg_rate)
        # Supplement to A8 (not gated): commanded |dq| p95 against the operator's
        # own segment turn rate p95. ratio ~1 = the command moves as fast as the
        # arm does; > 1 = the pipeline adds motion (jitter, flips, limit hops).
        cmd_p95 = max((v["p95"] for v in md["jitter_filtered"].values() if v["p95"] is not None), default=None)
        op_p95 = md["operator_segment_rate_rad_per_frame"]["p95"]
        # A8b (decision 2026-11-29, 2nd): per joint group vs its own driver, over
        # consecutive cmd frames. Wrist joints and the hand-orientation driver use
        # only side-frames where the hand frame exists in BOTH frames. Also the
        # fraction of wrist deltas sitting at the filter's velocity cap.
        vcap = float(cfg["filter"]["max_velocity_rad_s"])
        dq_grp: dict[str, dict[str, list[float]]] = {"arm": {}, "wrist": {}}
        hand_rate: list[float] = []
        hand_rate_fresh: list[float] = []  # pairs without a sidecar-held hand (info)
        at_cap: dict[str, list[bool]] = {}
        prev_i = None
        for i, r in enumerate(res):
            ok = r is not None and r.stage == "cmd" and r.filtered is not None and frames[i]["k"] in view_k
            if not ok:
                prev_i = None
                continue
            if prev_i is not None:
                r0 = res[prev_i]
                q0, q1 = r0.filtered.positions, r.filtered.positions
                dt = frames[i]["t"] - frames[prev_i]["t"]
                for j, v in q1.items():
                    if M.joint_group(j) == "arm" and j in q0:
                        dq_grp["arm"].setdefault(j, []).append(abs(v - q0[j]))
                for s in SIDES:
                    h0 = M.hand_frame(r0.aligned.keypoints, s) if r0.aligned is not None else None
                    h1 = M.hand_frame(r.aligned.keypoints, s) if r.aligned is not None else None
                    if h0 is None or h1 is None:
                        continue
                    hand_rate.append(M.rotation_angle(h0, h1))
                    held = any(h["side"] == s and h.get("source") == "held"
                               for f in (frames[prev_i], frames[i]) for h in f["hands"])
                    if not held:
                        hand_rate_fresh.append(hand_rate[-1])
                    for j, v in q1.items():
                        if j.startswith(s[0] + "_") and M.joint_group(j) == "wrist" and j in q0:
                            d = abs(v - q0[j])
                            dq_grp["wrist"].setdefault(j, []).append(d)
                            at_cap.setdefault(j, []).append(dt > 0 and d >= 0.999 * vcap * dt)
            prev_i = i
        # decision 14: the arm group is gated per side (each arm against its own
        # segments); the pooled two-arm ratio of decision 5 stays as INFO.
        md["a8b_groups"] = {
            "arm": dict(M.group_ratio_per_side(dq_grp["arm"], seg_rate_side),
                        info_pooled=M.group_ratio(dq_grp["arm"], seg_rate)),
            "wrist": M.group_ratio(dq_grp["wrist"], hand_rate),
        }
        md["operator_hand_rate_rad_per_frame"] = M.stats(hand_rate)
        md["operator_hand_rate_fresh_rad_per_frame"] = M.stats(hand_rate_fresh)
        md["wrist_at_velocity_cap"] = {"cap_rad_s": vcap,
                                       "fraction": {j: M.rate(v) for j, v in sorted(at_cap.items())}}
        md["a8_supplement"] = {
            "cmd_dq_p95_max_joint": cmd_p95, "operator_rate_p95": op_p95,
            "ratio": None if not (cmd_p95 is not None and op_p95) else cmd_p95 / op_p95,
            "pipeline_added_p95": None if cmd_p95 is None or op_p95 is None else max(0.0, cmd_p95 - op_p95),
        }
        md["saturation_filtered_soft"] = M.saturation(filt_seq, {j: soft[j] for j in arm_joints if j in soft})
        sat_lim = dict(soft)
        fkm = None if fk is None else fk.get(mode)
        if fkm is not None and mode == "numik":
            sat_lim.update(fkm.limits)  # IK clamps to robot.joint_limits
            md["saturation_ik_limits"] = M.saturation(raw_seq, {j: fkm.limits[j] for j in fkm.limits})
        md["saturation_raw_soft"] = M.saturation(raw_seq, {j: soft[j] for j in arm_joints if j in soft})

        # ---- FK consistency
        if fkm is not None:
            md["fk_model"] = {"kinematics": fkm.kinematics, "model": fkm.model_path}
            fkr: dict[str, dict[str, list[float]]] = {}
            worst: list[tuple[float, int, str, str]] = []
            for variant, seq in (("raw", raw_seq), ("filtered", filt_seq)):
                acc: dict[str, list[float]] = {"elbow_dir_deg": [], "wrist_dir_deg": [],
                                               "elbow_res_m": [], "wrist_res_m": []}
                excl = 0
                for f, r, q in zip(frames, res, seq):
                    if q is None or f["k"] not in view_k or r is None or r.aligned is None:
                        continue
                    for s in SIDES:
                        js = fkm.joints(s)
                        if M.at_limit(q, {**soft, **fkm.limits}, js):
                            excl += 1
                            continue
                        e = fkm.evaluate(s, r.aligned.keypoints, q)
                        if e is None:
                            continue
                        for key, v in e.items():
                            acc[key].append(v)
                        if variant == "raw":
                            worst.append((max(e["elbow_dir_deg"], e["wrist_dir_deg"]), f["k"], s, mode))
                fkr[variant] = {k_: M.stats(v) for k_, v in acc.items()}
                fkr[variant]["excluded_saturated_arm_frames"] = excl
            worst.sort(reverse=True)
            fkr["worst_raw"] = [{"deg": w[0], "frame": w[1], "side": w[2]} for w in worst[:10]]
            md["fk"] = fkr
        if fkm is not None:
            md["a11"] = _a11(frames, res, tr["sent"], fkm, view_k,
                             float(cfg.get("safety", {}).get("max_output_velocity_rad_s", 3.0)),
                             (blocked or {}).get("A11"))
        if mode == "numik":
            rec = [(f["k"], s, v) for f, ik in zip(frames, tr["ik"]) if f["k"] in view_k for s, v in ik.items()]
            reach = [v for _, _, v in rec if not v["at_limit"]]
            md["ik"] = {
                "solves": len(rec), "at_limit": len(rec) - len(reach),
                "residual_m": M.stats([x for v in reach for x in (v["elbow_res"], v["wrist_res"])]),
                "convergence_reachable": M.rate([v["converged"] for v in reach]),
                "convergence_all": M.rate([v["converged"] for _, _, v in rec]),
                "nonconverged_frames": [k_ for k_, _, v in rec if not v["converged"] and not v["at_limit"]][:50],
            }
        modes[mode] = md
    out["modes"] = modes

    # ---- gate inputs
    # A3 (decision 2026-11-29): only wrists whose hand region is inside the image;
    # the all-wrists rate stays in out["hand_rate"] as info.
    out["shoulder_frac"] = M.shoulder_frac([f["kp2d"] for f in view], [f["wh"][0] for f in view])
    out["in_domain"] = None if out["shoulder_frac"] is None else out["shoulder_frac"] >= M.DOMAIN_MIN_SHOULDER_FRAC
    gi: dict[str, Any] = {"a1_rate": out["upper_body_rate"], "a3_rate": out["hand_rate_region_inside"]["rate"],
                          "a4_swaps": len(swaps), "shoulder_frac": out["shoulder_frac"]}
    if modes:
        gi["a2_rate"] = {m: v["usable_rate"] for m, v in modes.items()}
        gi["a8"] = {m: {"dq_p95": max((s["p95"] for s in v["jitter_filtered"].values() if s["p95"] is not None),
                                      default=None),
                        "max_velocity": max(v["max_sent_velocity"].values(), default=None)}
                    for m, v in modes.items()}
        gi["a8b"] = {}
        for mname, v in modes.items():
            groups = {}
            for gname in ("arm", "wrist"):
                grp = v["a8b_groups"][gname]
                if grp["per_joint_p95"]:  # group present in this mode (numik: no wrist joints)
                    groups[gname] = grp["ratio"]
            arm = v["a8b_groups"]["arm"]
            gi["a8b"][mname] = {"groups": groups,
                                "max_velocity": max(v["max_sent_velocity"].values(), default=None),
                                "arm_per_side": {s: g["ratio"] for s, g in arm["per_side"].items()},
                                "info_arm_pooled": arm["info_pooled"]["ratio"]}
        gi["a9"] = {m: max(v["saturation_filtered_soft"].values(), default=0.0) for m, v in modes.items()}
        # A10: operator hand-orientation turn rate (what the wrist retarget consumes)
        p95s = [v["operator_hand_rate_rad_per_frame"]["p95"] for v in modes.values()
                if v["operator_hand_rate_rad_per_frame"]["p95"] is not None]
        ts = [f["t"] for f in view]
        fps = 1.0 / float(np.median(np.diff(ts))) if len(ts) > 1 else None
        gi["a10"] = {"p95_rad_per_frame": max(p95s) if p95s else None, "fps": fps}
        gi["a11"] = {m: {"ratio_p95": v["a11"]["ratio"]["p95"],
                         "forearm_err_max_deg": v["a11"]["forearm_err_deg"]["max"],
                         **({"excluded_frames": len(v["a11"]["blocked"]["frames"])}
                            if v["a11"].get("blocked") else {})}
                     for m, v in modes.items() if "a11" in v}
    bl = out["bone_length"]
    if bl["shoulder_width"]["n"]:  # world3d_hip, or pixel2d lifted with (real or synthetic) depth
        gi["a5_source"] = body_kind
        gi["a5_cv"] = {
            "upper_arm": max(bl["upper_arm_left"]["cv"] or 0, bl["upper_arm_right"]["cv"] or 0),
            "forearm": max(bl["forearm_left"]["cv"] or 0, bl["forearm_right"]["cv"] or 0),
            "shoulder_width": bl["shoulder_width"]["cv"],
        }
    a6 = {}
    for mode, md in modes.items():  # every Mode A kinematics run (analytic_ubp, analytic_upperbody_sim)
        if mode.startswith("analytic") and "fk" in md and md["fk"]["raw"]["elbow_dir_deg"]["n"]:
            r = md["fk"]["raw"]
            a6[mode] = {"p50": max(r["elbow_dir_deg"]["p50"], r["wrist_dir_deg"]["p50"]),
                        "p95": max(r["elbow_dir_deg"]["p95"], r["wrist_dir_deg"]["p95"])}
    if a6:
        gi["a6"] = a6
    if "numik" in modes and "ik" in modes["numik"]:
        ik = modes["numik"]["ik"]
        if ik["residual_m"]["n"]:
            gi["a7"] = {"residual_p95_m": ik["residual_m"]["p95"], "convergence": ik["convergence_reachable"]}
    out["gate_inputs"] = gi
    return out


# ===================================================================== output
_BONES = [("left_shoulder", "right_shoulder"), ("left_shoulder", "left_elbow"), ("left_elbow", "left_wrist"),
          ("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"), ("left_shoulder", "left_hip"),
          ("right_shoulder", "right_hip"), ("left_hip", "right_hip")]


def _draw(rgb: np.ndarray, f: dict[str, Any], label: str) -> np.ndarray:
    import cv2

    img = np.ascontiguousarray(rgb[..., ::-1])
    kp = f.get("kp2d") or {}
    for a, b in _BONES:
        if a in kp and b in kp:
            col = (60, 60, 255) if a.startswith("right") or b.startswith("right") else (255, 160, 40)
            cv2.line(img, tuple(int(x) for x in kp[a]), tuple(int(x) for x in kp[b]), col, 3)
    for n, v in kp.items():
        cv2.circle(img, (int(v[0]), int(v[1])), 6, (0, 255, 0) if f["score"].get(n, 0) >= 0.5 else (0, 0, 255), -1)
    cv2.putText(img, label, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 4)
    cv2.putText(img, label, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    return img


def write_visuals(source: FrameSource, frames: list[dict[str, Any]], teleop: dict[str, Any], out: Path,
                  target_fps: float, keyframes: list[int], mp4: bool) -> None:
    import cv2

    stage = {m: [None if r is None else r.stage for r in tr["results"]] for m, tr in teleop.items()}
    writer = None
    want = set(keyframes)
    for k, (src, t, rgb, _depth) in enumerate(source.frames()):
        if k >= len(frames):
            break
        if not mp4 and k not in want:
            continue
        lab = f"k={k} src={src} " + " ".join(f"{m}:{stage[m][k]}" for m in stage)
        img = _draw(rgb, frames[k], lab)
        if k in want:
            cv2.imwrite(str(out / f"key_{k:05d}.png"), img)
        if mp4:
            if writer is None:
                h, w = img.shape[:2]
                writer = cv2.VideoWriter(str(out / "overlay.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), target_fps, (w, h))
            writer.write(img)
    if writer is not None:
        writer.release()


def frames_jsonl(frames: list[dict[str, Any]], teleop: dict[str, Any]) -> str:
    lines = []
    for i, f in enumerate(frames):
        sk = f["skeleton"]
        rec: dict[str, Any] = {
            "k": f["k"], "src": f["src"], "t": f["t"], "status": f["status"], "kp2d": f["kp2d"],
            "score": f["score"], "hands": f["hands"], "kp2d_pre": f.get("kp2d_pre"), "guard": f.get("guard"),
            "operator": f.get("operator"), "operator_reacquired": f.get("operator_reacquired"),
            "world3d_rejects": f.get("world3d_rejects"),
            "skeleton": None if sk is None else {"keypoints": sk.keypoints, "confidence": sk.confidence},
        }
        for m, tr in teleop.items():
            r = tr["results"][i]
            rec[m] = None if r is None else {
                "stage": r.stage,
                "aligned": None if r.aligned is None else {
                    n: r.aligned.keypoints[n] for n in r.aligned.keypoints
                    if n.endswith(("shoulder", "elbow", "wrist")) or "hand_" in n},
                "raw": r.raw_targets, "filtered": None if r.filtered is None else r.filtered.positions,
                "ik": tr["ik"][i] or None,
            }
        lines.append(json.dumps(_jsonable(rec), sort_keys=True))
    return "\n".join(lines) + "\n"


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.4g}"
    if isinstance(v, dict):
        return "{" + ", ".join(f"{k}: {_fmt(x)}" for k, x in v.items()) + "}"
    return str(v)


def report_md(meta: dict[str, Any], m: dict[str, Any], gate: dict[str, Any]) -> str:
    L = [f"# Video eval — {meta.get('clip') or Path(meta['video']).name}", ""]
    L.append(f"- video: `{meta['video']}`")
    if meta.get("source_url"):
        L.append(f"- source: {meta['source_url']} ({meta.get('license')}, {meta.get('author')})")
    L.append(f"- backend: {meta['info']['body_backend']} (kind {meta['info']['body_kind']}), hands: "
             f"{meta['info']['hand_backend']}, config: `{meta['config']}`")
    if meta.get("rgbd"):
        L.append(f"- **RGB-D source** (measured depth, aligned): preset {meta['rgbd']['preset']}, "
                 f"intrinsics {_fmt(meta['rgbd']['intrinsics'])}, {meta['rgbd']['pairs']} RGB-D pairs")
    inf = meta["info"]
    L.append(f"- sidecar: operator lock {inf.get('operator_lock')}, re-acquisitions {inf.get('reacquisitions')}; "
             f"world3d arm consistency gate {'on' if inf.get('world3d_gate') else 'OFF'}, "
             f"arm-frames rejected {inf.get('world3d_rejects')}")
    if meta["info"].get("synthetic_depth_m") is not None:
        L.append(f"- **SYNTHETIC DEPTH**: constant {meta['info']['synthetic_depth_m']} m plane (not a measurement)")
    g = meta.get("git") or {}
    L.append(f"- code: HEAD {g.get('head', '?')[:10]}, tracked diff sha256 {g.get('diff_sha256', '?')[:16]}, "
             f"pipeline diff sha256 {g.get('pipeline_diff_sha256', '?')[:16]}")
    L.append(f"- frames: {m['frames_total']} @ {meta['target_fps']} fps, in view {m['frames_in_view']} "
             f"(src range {m['in_view_src_range']}; {meta.get('in_view_note', '')})")
    sf = m.get("shoulder_frac")
    L.append(f"- operating domain: median shoulder width {_fmt(sf)} x image width "
             f"(>= {M.DOMAIN_MIN_SHOULDER_FRAC} required) -> {'in domain' if m.get('in_domain') else 'OUT OF DOMAIN'}")
    L += ["", "## Gate", "", "| id | status | value | threshold |", "|---|---|---|---|"]
    for cid, g in gate.items():
        verdict = f" (in-domain verdict {g['verdict']})" if "verdict" in g else ""
        L.append(f"| {cid} | **{g['status']}**{verdict} | {_fmt(g['value'])} | {g['detail']} |")
        if g.get("blocked_reason"):
            L.append(f"|  | reason | {g['blocked_reason']} | |")
    L += ["", "## Detection", ""]
    L.append(f"- body detected: {_fmt(m['body_detected_rate'])}; upper body (A1 basis: {m['a1_basis']}): "
             f"{_fmt(m['upper_body_rate'])}")
    L.append(f"- per keypoint (2D score >= {m['min_visibility']}): {_fmt(m['detection_rate_2d'])}")
    L.append(f"- hands: {_fmt(m['hand_rate'])} by side {_fmt(m['hand_rate_by_side'])}; frames with two "
             f"hands on one side: {m['hand_dup_side_frames']}; hand region fully inside the image only: "
             f"{_fmt(m['hand_rate_region_inside'])}")
    L.append(f"- L/R swaps (after guard, A4): {len(m['lr_swaps'])} {m['lr_swaps'][:5]}")
    L.append(f"- L/R swaps in the raw model output (before guard): {len(m['lr_swaps_pre_guard'])} "
             f"at {sorted({e['frame'] for e in m['lr_swaps_pre_guard']})[:30]}")
    L.append(f"- L/R guard: swapped frames {m['lr_guard']['swap'][:40]}, rejected {m['lr_guard']['reject'][:40]}")
    L += ["", "## Bone length (assembled SkeletonFrame)", "", "| segment | n | mean | std | CV |", "|---|---|---|---|---|"]
    for s, v in m["bone_length"].items():
        L.append(f"| {s} | {v['n']} | {_fmt(v['mean'])} | {_fmt(v['std'])} | {_fmt(v['cv'])} |")
    for mode, md in m["modes"].items():
        L += ["", f"## TeleopStep — {mode}", ""]
        L.append(f"- stages: {md['stages']}; usable {_fmt(md['usable_rate'])}; arm coverage {_fmt(md['arm_coverage'])}")
        L.append(f"- source_lost ticks {md['source_lost_ticks']}, estopped {md['estopped']}")
        if "fk" in md:
            for var in ("raw", "filtered"):
                v = md["fk"][var]
                L.append(f"- FK {var}: elbow dir p50/p95 {_fmt(v['elbow_dir_deg']['p50'])}/{_fmt(v['elbow_dir_deg']['p95'])} deg, "
                         f"wrist dir {_fmt(v['wrist_dir_deg']['p50'])}/{_fmt(v['wrist_dir_deg']['p95'])} deg, "
                         f"wrist res p95 {_fmt(v['wrist_res_m']['p95'])} m (excluded saturated {v['excluded_saturated_arm_frames']})")
            L.append(f"- worst raw FK frames: {md['fk']['worst_raw'][:5]}")
        if "ik" in md:
            ik = md["ik"]
            L.append(f"- IK: solves {ik['solves']}, at limit {ik['at_limit']}, residual p95 {_fmt(ik['residual_m']['p95'])} m, "
                     f"convergence reachable {_fmt(ik['convergence_reachable'])} / all {_fmt(ik['convergence_all'])}")
        L.append("- jitter filtered |dq| p95 (rad): " + _fmt({j: s["p95"] for j, s in md["jitter_filtered"].items()}))
        L.append("- operator segment turn rate (rad/frame): " + _fmt(
            {k: md["operator_segment_rate_rad_per_frame"][k] for k in ("p50", "p95")}))
        L.append("- A8 supplement (commanded |dq| p95 vs operator turn rate p95): " + _fmt(md["a8_supplement"]))
        for gname, grp in md["a8b_groups"].items():
            if gname == "arm":  # decision 14: per side, pooled = INFO
                L.append(f"- A8b arm (per side, decision 14): ratio {_fmt(grp['ratio'])}; " + "; ".join(
                    f"{s} {_fmt(g['ratio'])} = cmd {_fmt(g['cmd_dq_p95_max_joint'])} / driver "
                    f"{_fmt(g['operator_rate_p95'])} (n {g['n_driver']})" for s, g in grp["per_side"].items())
                    + "; per joint p95 " + _fmt(grp["per_joint_p95"]))
                p = grp["info_pooled"]
                L.append(f"- A8b arm INFO pooled (decision 5 definition): {_fmt(p['ratio'])} = cmd "
                         f"{_fmt(p['cmd_dq_p95_max_joint'])} / driver {_fmt(p['operator_rate_p95'])} "
                         f"(n {p['n_driver']})")
                continue
            L.append(f"- A8b {gname}: ratio {_fmt(grp['ratio'])} = cmd {_fmt(grp['cmd_dq_p95_max_joint'])} / "
                     f"driver {_fmt(grp['operator_rate_p95'])} (n {grp['n_driver']}); per joint p95 "
                     + _fmt(grp["per_joint_p95"]))
        if "a11" in md:
            a = md["a11"]
            z = a["info_zero_lag"]
            L.append(f"- A11 (lag-tolerant <= {A11_MAX_DELAY_S * 1000:.0f} ms): wrist speed ratio p50/p95 "
                     f"{_fmt(a['ratio']['p50'])}/{_fmt(a['ratio']['p95'])}; FK forearm err p95/max "
                     f"{_fmt(a['forearm_err_deg']['p95'])}/{_fmt(a['forearm_err_deg']['max'])} deg, frames > 30 deg "
                     f"{a['frames_forearm_err_gt_30deg']}, worst {a['worst_forearm_frames'][:3]}")
            if a.get("blocked"):
                L.append(f"- A11 EXCLUDED (decision 9, clips.json; {a['blocked']['reason']}): "
                         + ", ".join(f"{x['frame']}/{x['side']}: {x['deg']:.1f} deg" for x in a["blocked"]["frames"]))
            L.append(f"- A11 INFO zero-lag: ratio p95 {_fmt(z['ratio']['p95'])}, forearm err max "
                     f"{_fmt(z['forearm_err_deg']['max'])} deg, frames > 30 deg {z['frames_forearm_err_gt_30deg']}; "
                     f"L1 command lag (ms) {_fmt(a['lag_ms'])}")
        L.append("- operator hand-orientation turn rate (rad/frame): all " + _fmt(
            {k: md["operator_hand_rate_rad_per_frame"][k] for k in ("n", "p50", "p95")}) + ", without held hands "
            + _fmt({k: md["operator_hand_rate_fresh_rad_per_frame"][k] for k in ("n", "p50", "p95")}))
        L.append(f"- wrist deltas at the filter cap ({md['wrist_at_velocity_cap']['cap_rad_s']} rad/s): "
                 + _fmt(md["wrist_at_velocity_cap"]["fraction"]))
        L.append("- max sent velocity (rad/s): " + _fmt(md["max_sent_velocity"]))
        L.append("- saturation (filtered vs soft limits): " + _fmt(md["saturation_filtered_soft"]))
    return "\n".join(L) + "\n"


# ===================================================================== CLI
def git_state() -> dict[str, Any]:
    """HEAD + sha256 of the tracked working-tree diff (``git diff HEAD --binary``)
    and of the pipeline dirs alone, so a run can be tied to the exact code."""
    import hashlib
    import subprocess

    def run(*a: str) -> bytes:
        try:
            return subprocess.run(["git", *a], cwd=REPO_ROOT, capture_output=True, check=True).stdout
        except (OSError, subprocess.CalledProcessError):
            return b""

    pipe = ("core", "tracker", "itu_sidecar", "config", "models", "tools/eval_video")
    return {
        "head": run("rev-parse", "HEAD").decode().strip(),
        "diff_sha256": hashlib.sha256(run("diff", "HEAD", "--binary")).hexdigest(),
        "pipeline_diff_sha256": hashlib.sha256(run("diff", "HEAD", "--binary", "--", *pipe)).hexdigest(),
        "dirty_paths": run("status", "--porcelain", "--", *pipe).decode().splitlines()[:60],
    }


def _parse_blocked(items: list[str]) -> dict[str, str]:
    out = {}
    for it in items:
        cid, _, reason = it.partition("=")
        out[cid.strip()] = reason.strip()
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Offline public-video evaluation of the teleop pipeline")
    ap.add_argument("--video", type=Path)
    ap.add_argument("--clip", help="name in tools/eval_video/clips.json (video path from --videos-root)")
    ap.add_argument("--videos-root", type=Path)
    ap.add_argument("--backend", choices=("mediapipe", "rtmpose"), default="mediapipe")
    ap.add_argument("--hands", choices=("mediapipe", "none"), default="mediapipe")
    ap.add_argument("--mode", choices=("analytic", "numik", "both"), default="both")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--pose-model", type=Path, help="pose_landmarker_*.task (overrides config)")
    ap.add_argument("--hand-model", type=Path, help="hand_landmarker.task (overrides config)")
    ap.add_argument("--target-fps", type=float, default=30.0)
    ap.add_argument("--max-side", type=int, default=0, help="downscale so max(w,h) <= this (0 = native)")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--in-view", help="source frame range a:b (inclusive) where the upper body is in view")
    ap.add_argument("--rtmpose-const-depth", type=float, help="SYNTHETIC constant depth (m) for rtmpose")
    ap.add_argument("--rgbd-dir", type=Path, help="aligned RGB-D sequence directory (TUM layout)")
    ap.add_argument("--world3d-gate", action="store_true",
                    help="enable the sidecar's world3d arm self-consistency gate (off by default; "
                         "measurement only, see itu_sidecar/pipeline.py)")
    ap.add_argument("--ignore-blocked", action="store_true",
                    help="ignore clips.json exclusion lists (measurement only; printed)")
    ap.add_argument("--rgbd-preset", choices=("tum-fr3", "tum-fr2", "camera.json"),
                    help="intrinsics + depth scale preset (camera.json: read from the --rgbd-dir capture; "
                         "the default when that file exists)")
    ap.add_argument("--rgbd-fx", type=float)
    ap.add_argument("--rgbd-fy", type=float)
    ap.add_argument("--rgbd-cx", type=float)
    ap.add_argument("--rgbd-cy", type=float)
    ap.add_argument("--rgbd-depth-scale", type=float, help="metres per depth unit")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gate", action="store_true", help="exit 1 if any criterion FAILs")
    ap.add_argument("--blocked", action="append", default=[], help="ID=reason: FAIL -> BLOCKED (evidence!)")
    ap.add_argument("--keyframes", type=int, default=6)
    ap.add_argument("--overlay-video", action="store_true")
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args(argv)
    logging.basicConfig(level=args.log_level, format="%(levelname)s %(name)s: %(message)s")

    meta: dict[str, Any] = {"clip": args.clip}
    clip: dict[str, Any] = {}
    if args.clip:
        clip = json.loads(CLIPS_FILE.read_text(encoding="utf-8"))[args.clip]
        meta.update({k: clip.get(k) for k in ("source_url", "license", "author", "in_view_note")})
    video = args.video or (args.videos_root / args.clip / clip["file"] if args.clip and args.videos_root else None)
    if args.rgbd_dir is not None:
        video = args.rgbd_dir
    if video is None:
        ap.error("--video, --rgbd-dir or --clip with --videos-root is required")
    meta["video"] = str(video)
    meta["config"] = str(args.config)
    preset = args.rgbd_preset or clip.get("rgbd_preset")
    if preset is None and args.rgbd_dir is not None and (args.rgbd_dir / "camera.json").is_file():
        preset = "camera.json"  # a capture_realsense.py recording
    rgbd = intr = None
    if preset or args.rgbd_dir is not None:
        from tools.eval_video.rgbd_source import TumRgbdSource, intrinsics_from

        intr = intrinsics_from(preset, args.rgbd_fx, args.rgbd_fy, args.rgbd_cx, args.rgbd_cy,
                               args.rgbd_depth_scale, root=video)
        rgbd = TumRgbdSource(video, args.target_fps)
        src_fps = rgbd.source_fps
        args.target_fps = rgbd.target_fps
        meta["rgbd"] = {"preset": preset, "intrinsics": vars(intr), "pairs": len(rgbd.pairs)}
    else:
        import cv2

        cap = cv2.VideoCapture(str(video))
        src_fps = float(cap.get(cv2.CAP_PROP_FPS)) or args.target_fps
        cap.release()
        # never upsample: a 25 fps source evaluated "at 30 fps" would play 1.2x fast
        args.target_fps = min(args.target_fps, src_fps)
    meta["source_fps"] = src_fps
    meta["git"] = git_state()
    meta["target_fps"] = args.target_fps

    cfg = load_config(args.config)
    rs = cfg.setdefault("tracker", {}).setdefault("realsense", {})
    if args.pose_model:
        rs["model_asset_path"] = str(args.pose_model)
    if args.hand_model:
        rs["hand_model_asset_path"] = str(args.hand_model)
    rs["fps"] = args.target_fps  # control cycle = video frame period
    robot_path = Path(cfg["robot"]["model_path"])
    if not robot_path.is_absolute():
        cfg["robot"]["model_path"] = str((REPO_ROOT / robot_path).resolve())

    in_view_s = args.in_view or clip.get("in_view")
    lo, hi = (0, 1 << 30)
    if in_view_s:
        a, _, b = str(in_view_s).partition(":")
        lo, hi = int(a or 0), int(b) if b else (1 << 30)

    args.out.mkdir(parents=True, exist_ok=True)
    source = FrameSource(video, args.target_fps, args.max_side, rgbd, intr)
    frames, info = run_detection(cfg, source, args.backend, args.hands, args.rtmpose_const_depth,
                                 args.max_frames, world3d_gate=args.world3d_gate)
    meta["info"] = info
    teleop: dict[str, Any] = {}
    if info["body_kind"] != "pixel2d" or args.rtmpose_const_depth is not None or rgbd is not None:
        fk: dict[str, FkEvaluator] | None = {}
        if args.mode in ("analytic", "both"):
            # Mode A on every kinematics table (ubp = production target,
            # upperbody_sim = sim), each checked with ITS model's FK.
            for kin in analytic_kinematics():
                cfg_k = json.loads(json.dumps(cfg))
                cfg_k["retarget"]["robot"]["kinematics"] = kin
                teleop[f"analytic_{kin}"] = run_teleop(cfg_k, frames, "analytic")
                fk[f"analytic_{kin}"] = FkEvaluator(fk_model_cfg(kin), kinematics=kin)
        if args.mode in ("numik", "both"):
            teleop["numik"] = run_teleop(cfg, frames, "numik")
            fk["numik"] = FkEvaluator(cfg["robot"])
    else:
        fk = None
    blocked = {} if args.ignore_blocked else (clip.get("blocked") or {})
    if args.ignore_blocked and clip.get("blocked"):
        print(f"  NOTE: --ignore-blocked: clips.json exclusions {sorted(clip['blocked'])} NOT applied")
    m = compute_metrics(cfg, frames, teleop, (lo, hi), fk, info["body_kind"], blocked)
    gate = M.evaluate_gate(m["gate_inputs"], _parse_blocked(args.blocked))

    (args.out / "metrics.json").write_text(
        json.dumps(_jsonable({"meta": meta, "metrics": m, "gate": gate}), indent=2, sort_keys=True), encoding="utf-8")
    (args.out / "report.md").write_text(report_md(meta, m, gate), encoding="utf-8")
    (args.out / "frames.jsonl").write_text(frames_jsonl(frames, teleop), encoding="utf-8")
    if args.keyframes or args.overlay_video:
        n = len(frames)
        keys = [int(i * (n - 1) / max(1, args.keyframes - 1)) for i in range(args.keyframes)] if n else []
        for md in m["modes"].values():
            keys += [w["frame"] for w in md.get("fk", {}).get("worst_raw", [])[:2]]
        keys += [e["frame"] for e in m["lr_swaps"][:3]]
        write_visuals(source, frames, teleop, args.out, args.target_fps, sorted(set(keys)),
                      args.overlay_video)

    print(f"{args.out / 'metrics.json'}: {m['frames_total']} frames, in view {m['frames_in_view']}, "
          f"wall {info['wall_s']:.1f} s")
    print(f"  domain: shoulder width {_fmt(m.get('shoulder_frac'))} x image width, "
          f"{'in domain' if m.get('in_domain') else 'OUT OF DOMAIN'}")
    for cid, g in gate.items():
        verdict = f" [{g['verdict']}]" if "verdict" in g else ""
        print(f"  {cid:3s} {g['status']:8s}{verdict} {_fmt(g['value'])}  ({g['detail']})")
    for cid, b in blocked.items():  # decision 9: never silent
        print(f"  {cid} exclusions (clips.json, {b.get('decision', '')}): side {b['side']} frames {b['frames']} "
              f"-- {b.get('reason', '')}")
        for mode, md in m["modes"].items():
            fr = (md.get(cid.lower()) or {}).get("blocked") or {}
            if fr:
                print(f"      {mode}: excluded " + ", ".join(f"{x['frame']}:{x['deg']:.1f}deg" for x in fr["frames"]))
    return 1 if (args.gate and M.gate_failed(gate)) else 0


if __name__ == "__main__":
    sys.exit(main())
