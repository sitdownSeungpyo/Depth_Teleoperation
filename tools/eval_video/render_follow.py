"""Side-by-side "person vs robot" follow video from a run_eval.py output dir.

Offline eval tooling only (drives nothing). Left: the source frame of each
record's ``src`` with the MediaPipe skeleton (run_eval._draw). Right: a MuJoCo
offscreen render of the robot model posed with the command of that frame,
seen from the front (the robot faces the viewer like the person does).

Which command is shown (``--command``):
* ``sent`` (default): frames.jsonl does not store what SafetyLayer SENT, so the
  record's skeletons are replayed through run_eval.run_teleop (TeleopStep +
  SafetyLayer, same lockstep clock, same config) and the publisher's sent
  stream is used. The replay is checked against frames.jsonl (stage and
  filtered command of every frame); on any mismatch the script falls back to
  ``filtered`` and says so in the banner.
* ``filtered``: the filter output stored in frames.jsonl (BEFORE SafetyLayer:
  no slew limit, no ramp to safe pose, no E-stop). Kept on non-cmd frames.

    python tools/eval_video/render_follow.py --eval-dir OUT/wt_sofie \
        --video videos/wt_sofie/video.webm --mode numik --out wt_sofie_follow.mp4
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

import run_eval as RE  # noqa: E402  (also puts the repo root on sys.path)
from core.config import load_config  # noqa: E402
from core.types import SkeletonFrame  # noqa: E402

OUT_FPS = 30.0
PANEL_H = 720
BANNER_H = 92
RED_STAGES = {"align_err", "nan_hold"}
# BGR
GREEN, YELLOW, RED = (60, 200, 60), (40, 210, 240), (50, 50, 230)


# ===================================================================== input
def load_records(eval_dir: Path) -> list[dict[str, Any]]:
    with (eval_dir / "frames.jsonl").open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_meta(eval_dir: Path) -> dict[str, Any]:
    p = eval_dir / "metrics.json"
    if not p.is_file():
        return {}
    return json.loads(p.read_text(encoding="utf-8")).get("meta", {})


def mode_key(mode: str) -> str:
    """CLI mode -> frames.jsonl key (run_eval writes Mode A per kinematics table)."""
    return "analytic_ubp" if mode == "analytic" else mode


def load_cfg(config: Path, target_fps: float) -> dict[str, Any]:
    """The config exactly as run_eval.main prepares it for run_teleop."""
    cfg = load_config(config)
    cfg.setdefault("tracker", {}).setdefault("realsense", {})["fps"] = target_fps
    robot_path = Path(cfg["robot"]["model_path"])
    if not robot_path.is_absolute():
        cfg["robot"]["model_path"] = str((RE.REPO_ROOT / robot_path).resolve())
    return cfg


def robot_cfg_for(cfg: dict[str, Any], key: str) -> dict[str, Any]:
    if key == "numik":
        return cfg["robot"]
    return RE.fk_model_cfg(key[len("analytic_"):])


# ===================================================================== commands
def _skeleton(r: dict[str, Any]) -> SkeletonFrame | None:
    sk = r.get("skeleton")
    if sk is None:
        return None
    kp = {n: np.array([np.nan if x is None else x for x in v], dtype=np.float64)
          for n, v in sk["keypoints"].items()}
    conf = {n: float("nan") if c is None else float(c) for n, c in sk["confidence"].items()}
    return SkeletonFrame(timestamp=r["t"], keypoints=kp, confidence=conf)


def replay_sent(cfg: dict[str, Any], recs: list[dict[str, Any]], key: str
                ) -> tuple[list[dict[str, float]], list[dict[str, Any]], int]:
    """Re-run TeleopStep + SafetyLayer (run_eval.run_teleop) on the recorded
    skeletons. Returns (sent pose per frame, safety state per frame, number of
    frames whose stage / filtered command differ from frames.jsonl)."""
    frames = [{"k": r["k"], "t": r["t"], "skeleton": _skeleton(r)} for r in recs]
    log: list[tuple[float, dict[str, Any]]] = []
    base = RE.SafetyLayer

    class _Recording(base):  # type: ignore[misc,valid-type]  # records state, no behaviour change
        def update(self, *a: Any, **kw: Any) -> bool:
            ok = super().update(*a, **kw)
            log.append((self._clock(), self.debug_state()))
            return ok

        def note_alive(self) -> None:
            super().note_alive()
            log.append((self._clock(), self.debug_state()))

        def watchdog_tick(self) -> None:
            super().watchdog_tick()
            log.append((self._clock(), self.debug_state()))

    if key == "numik":
        run_cfg, run_mode = cfg, "numik"
    else:
        run_cfg = copy.deepcopy(cfg)
        run_cfg["retarget"]["robot"]["kinematics"] = key[len("analytic_"):]
        run_mode = "analytic"
    RE.SafetyLayer = _Recording
    try:
        tr = RE.run_teleop(run_cfg, frames, run_mode)
    finally:
        RE.SafetyLayer = base

    mismatch = 0
    for r, res in zip(recs, tr["results"]):
        want = r.get(key) or {}
        got_stage = None if res is None else res.stage
        got_f = None if res is None or res.filtered is None else res.filtered.positions
        want_f = want.get("filtered")
        same = got_stage == want.get("stage") and (got_f is None) == (want_f is None)
        if same and got_f is not None:
            same = set(got_f) == set(want_f) and all(
                (want_f[j] is None and not math.isfinite(got_f[j]))
                or (want_f[j] is not None and abs(got_f[j] - want_f[j]) <= 1e-9) for j in got_f)
        mismatch += not same

    sent = RE._sent_at_frames(frames, tr["sent"])
    states, j, cur = [], 0, {"estopped": False, "ramping": False}
    for f in frames:
        while j < len(log) and log[j][0] <= f["t"] + 1e-9:
            cur = log[j][1]
            j += 1
        states.append(dict(cur))
    return sent, states, mismatch


def filtered_poses(recs: list[dict[str, Any]], key: str) -> list[dict[str, float]]:
    """Filtered command per frame; the last one is kept on frames without one."""
    out, cur = [], {}
    for r in recs:
        f = (r.get(key) or {}).get("filtered")
        if f:
            cur = {**cur, **{j: v for j, v in f.items() if v is not None}}
        out.append(dict(cur))
    return out


# ===================================================================== robot render
class RobotView:
    """MuJoCo offscreen render of the robot from a fixed front camera."""

    def __init__(self, robot_cfg: dict[str, Any], size: int, lr: str = "auto") -> None:
        import mujoco

        self.mj = mujoco
        self.model = mujoco.MjModel.from_xml_path(str(robot_cfg["model_path"]))
        self.model.vis.global_.offwidth = max(int(self.model.vis.global_.offwidth), size)
        self.model.vis.global_.offheight = max(int(self.model.vis.global_.offheight), size)
        self.model.vis.headlight.active = 1
        self.model.vis.headlight.ambient[:] = (0.35, 0.35, 0.35)
        self.model.vis.headlight.diffuse[:] = (0.45, 0.45, 0.45)
        self.data = mujoco.MjData(self.model)
        self.qadr: dict[str, int] = {}
        for j in range(self.model.njnt):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, j)
            if name:
                canon = name[:-6] if name.endswith("_joint") else name
                self.qadr[canon] = int(self.model.jnt_qposadr[j])
        self.unknown: set[str] = set()
        self.arms = robot_cfg["arms"]
        self.cam = self._front_camera()
        self.renderer = mujoco.Renderer(self.model, height=size, width=size)
        # A body facing the viewer shows its right arm on the viewer's LEFT. The
        # sim models live in the aligner's torso frame T, which is the front/back
        # mirror of a proper frame (core/aligner.py), so their front view can be
        # a mirror image; "auto" flips the rendered image only in that case.
        x = self.camera_check(flipped=False)["shoulder_image_x"]
        self.flip = lr == "flip" or (lr == "auto" and x["right"] > x["left"])

    def _body(self, name: str) -> np.ndarray:
        bid = self.mj.mj_name2id(self.model, self.mj.mjtObj.mjOBJ_BODY, name)
        if bid < 0:
            raise KeyError(f"body {name!r} not in the robot model")
        return np.array(self.data.xpos[bid], dtype=np.float64)

    def _front_camera(self) -> Any:
        """Front = where the forearms swing when the elbows flex (a human elbow
        flexes forward); the camera sits on that side looking back at the
        shoulders, world z up."""
        mj = self.mj
        self.data.qpos[:] = self.model.qpos0
        mj.mj_forward(self.model, self.data)
        sh = np.mean([self._body(a["shoulder_body"]) for a in self.arms.values()], axis=0)
        w0 = {s: self._body(a["wrist_body"]) for s, a in self.arms.items()}
        for a in self.arms.values():
            elbow = next(j for j in a["joints"] if "elbow" in j)
            canon = elbow[:-6] if elbow.endswith("_joint") else elbow
            jid = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_JOINT, elbow)
            lo, hi = self.model.jnt_range[jid]
            q = 1.2 if hi >= 1.2 else (lo if lo < -1.0 else hi)
            self.data.qpos[self.qadr[canon]] = q
        mj.mj_forward(self.model, self.data)
        d = np.mean([self._body(a["wrist_body"]) - w0[s] for s, a in self.arms.items()], axis=0)
        self.data.qpos[:] = self.model.qpos0
        mj.mj_forward(self.model, self.data)
        front = np.array([d[0], d[1], 0.0])
        if np.linalg.norm(front) < 1e-6:
            raise RuntimeError("cannot find the robot's front from elbow flexion")
        self.front = front / np.linalg.norm(front)
        self.shoulder_mid = sh
        cam = mj.MjvCamera()
        cam.type = mj.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = sh + np.array([0.0, 0.0, -0.02])
        cam.distance = 1.7
        # MuJoCo free camera looks along (cos el cos az, cos el sin az, sin el)
        cam.azimuth = math.degrees(math.atan2(-self.front[1], -self.front[0]))
        cam.elevation = -6.0
        return cam

    def camera_check(self, flipped: bool | None = None) -> dict[str, Any]:
        """Where the rendered camera actually is: on the robot's front side, and
        which image side the r_ / l_ shoulders land on (camera right axis)."""
        self.data.qpos[:] = self.model.qpos0
        self.mj.mj_forward(self.model, self.data)
        self.renderer.update_scene(self.data, camera=self.cam)
        gl = self.renderer.scene.camera
        pos = np.mean([np.array(gl[i].pos) for i in range(2)], axis=0)
        fwd = np.array(gl[0].forward)
        up = np.array(gl[0].up)
        right = np.cross(fwd, up)
        flip = self.flip if flipped is None else flipped
        sign = -1.0 if flip else 1.0
        side_x = {s: sign * float(np.dot(self._body(a["shoulder_body"]) - pos, right))
                  for s, a in self.arms.items()}
        return {"camera_on_front": float(np.dot(pos - self.shoulder_mid, self.front)) > 0.0,
                "image_flipped_lr": flip, "shoulder_image_x": side_x}

    def render(self, pose: dict[str, float]) -> np.ndarray:
        self.data.qpos[:] = self.model.qpos0
        for j, v in pose.items():
            adr = self.qadr.get(j)
            if adr is None:
                self.unknown.add(j)
            elif v is not None and math.isfinite(v):
                self.data.qpos[adr] = v
        self.mj.mj_kinematics(self.model, self.data)
        self.renderer.update_scene(self.data, camera=self.cam)
        rgb = self.renderer.render()[..., ::-1]  # BGR
        return np.ascontiguousarray(rgb[:, ::-1] if self.flip else rgb)

    def close(self) -> None:
        self.renderer.close()


# ===================================================================== compose
def stage_chip(stage: str | None, state: dict[str, Any] | None, has_pose: bool) -> tuple[str, tuple[int, int, int]]:
    st = stage or "none"
    if state is not None and state.get("estopped"):
        return f"ESTOP ({st})", RED
    if st in RED_STAGES:
        return f"{st.upper()} - holding", RED
    if state is not None and state.get("ramping"):
        return f"RAMP TO SAFE POSE ({st})", YELLOW
    if st == "cmd" and has_pose:
        return "CMD - moving", GREEN
    return f"HOLD ({st})", YELLOW


def _text(img: np.ndarray, s: str, org: tuple[int, int], scale: float, col: tuple[int, int, int],
          thick: int = 2) -> None:
    """Text on a dark box (readable on any background)."""
    import cv2

    (w, h), base = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    x, y = org
    cv2.rectangle(img, (x - 4, y - h - 5), (x + w + 4, y + base + 3), (20, 20, 20), -1)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, col, thick, cv2.LINE_AA)


def compose(left: np.ndarray, right: np.ndarray, width: int, k: int, t: float, mode: str,
            chip: tuple[str, tuple[int, int, int]], cmd_label: str, flipped: bool) -> np.ndarray:
    import cv2

    canvas = np.full((BANNER_H + PANEL_H, width, 3), 28, dtype=np.uint8)
    canvas[BANNER_H:, :left.shape[1]] = left
    canvas[BANNER_H:, left.shape[1]:left.shape[1] + right.shape[1]] = right
    cv2.line(canvas, (left.shape[1], BANNER_H), (left.shape[1], BANNER_H + PANEL_H), (28, 28, 28), 3)
    _text(canvas, f"k={k}  t={t:6.2f} s  mode={mode}", (14, 34), 0.85, (255, 255, 255))
    label, col = chip
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.85, 2)
    x0 = 14 + cv2.getTextSize(f"k={k}  t={t:6.2f} s  mode={mode}", cv2.FONT_HERSHEY_SIMPLEX, 0.85, 2)[0][0] + 24
    cv2.rectangle(canvas, (x0, 8), (x0 + tw + 20, 8 + th + 18), col, -1)
    cv2.putText(canvas, label, (x0 + 10, 8 + th + 9), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 0), 2, cv2.LINE_AA)
    _text(canvas, "left: person (MediaPipe skeleton)   right: robot command (sim)   "
          "red = right arm, blue = left arm", (14, 70), 0.6, (220, 220, 220), 1)
    _text(canvas, "PERSON", (12, BANNER_H + 30), 0.8, (255, 255, 255))
    rx = left.shape[1] + 12
    _text(canvas, "ROBOT (sim, front view)", (rx, BANNER_H + 30), 0.8, (255, 255, 255))
    _text(canvas, cmd_label, (rx, BANNER_H + PANEL_H - 14), 0.55, (230, 230, 230), 1)
    if flipped:
        _text(canvas, "image flipped L/R: sim model is built in the mirrored torso frame",
              (rx, BANNER_H + PANEL_H - 40), 0.5, (200, 200, 200), 1)
    return canvas


# ===================================================================== output
def _h264_ok(path: Path, frames: int) -> bool:
    import cv2

    if not path.is_file() or path.stat().st_size < 512:
        return False
    with path.open("rb") as fh:  # moov is at the start (+faststart) or the end
        head = fh.read(4 << 20)
        fh.seek(max(0, path.stat().st_size - (4 << 20)))
        tail = fh.read()
    if b"avcC" not in head and b"avcC" not in tail:
        return False
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return n == frames


class VideoOut:
    """H.264 mp4: cv2 'avc1' when it really produces H.264 (probed), else the
    imageio-ffmpeg binary with libx264 / yuv420p / crf 23 / +faststart."""

    def __init__(self, path: Path, w: int, h: int, fps: float, kind: str = "auto") -> None:
        import cv2

        self.path, self.kind, self.n = path, kind, 0
        if kind == "auto":
            kind = "cv2" if self._probe_cv2(w, h, fps) else "ffmpeg"
        self.kind = kind
        if kind == "cv2":
            self.w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"avc1"), fps, (w, h))
            if not self.w.isOpened():
                raise RuntimeError("cv2 avc1 writer did not open")
        else:
            import imageio_ffmpeg

            exe = imageio_ffmpeg.get_ffmpeg_exe()
            self.p = subprocess.Popen(
                [exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                 "-s", f"{w}x{h}", "-r", f"{fps:g}", "-i", "-", "-c:v", "libx264",
                 "-pix_fmt", "yuv420p", "-crf", "23", "-movflags", "+faststart", str(path)],
                stdin=subprocess.PIPE)

    @staticmethod
    def _probe_cv2(w: int, h: int, fps: float) -> bool:
        import cv2

        tmp = Path(tempfile.mkdtemp())
        try:
            p = tmp / "probe.mp4"
            wr = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"avc1"), fps, (w, h))
            if not wr.isOpened():
                return False
            for i in range(5):
                wr.write(np.full((h, w, 3), 40 * i, dtype=np.uint8))
            wr.release()
            return _h264_ok(p, 5)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def write(self, img: np.ndarray) -> None:
        if self.kind == "cv2":
            self.w.write(img)
        else:
            assert self.p.stdin is not None
            self.p.stdin.write(img.tobytes())
        self.n += 1

    def close(self) -> None:
        if self.kind == "cv2":
            self.w.release()
        else:
            assert self.p.stdin is not None
            self.p.stdin.close()
            if self.p.wait() != 0:
                raise RuntimeError(f"ffmpeg exited {self.p.returncode}")
        if not _h264_ok(self.path, self.n):
            raise RuntimeError(f"{self.path}: not a valid H.264 mp4 with {self.n} frames")


# ===================================================================== main
def main(argv: list[str] | None = None) -> int:
    import cv2

    ap = argparse.ArgumentParser(description="Person vs robot side-by-side video from a run_eval output dir")
    ap.add_argument("--eval-dir", type=Path, required=True)
    ap.add_argument("--video", type=Path, required=True, help="the source video run_eval read")
    ap.add_argument("--mode", default="numik", choices=("numik", "analytic", "analytic_ubp",
                                                        "analytic_upperbody_sim"),
                    help="analytic = analytic_ubp (production kinematics)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--config", type=Path, help="default: the config run_eval recorded in metrics.json")
    ap.add_argument("--command", choices=("sent", "filtered"), default="sent")
    ap.add_argument("--max-seconds", type=float, default=0.0)
    ap.add_argument("--writer", choices=("auto", "cv2", "ffmpeg"), default="auto")
    ap.add_argument("--lr", choices=("auto", "flip", "none"), default="auto",
                    help="flip the robot render left/right (auto: only if the model's front view "
                         "shows its r_ arm on the viewer's right, i.e. a mirror image)")
    args = ap.parse_args(argv)

    meta = load_meta(args.eval_dir)
    config = args.config or Path(meta.get("config") or RE.DEFAULT_CONFIG)
    recs = load_records(args.eval_dir)
    cap = cv2.VideoCapture(str(args.video))
    src_fps = float(cap.get(cv2.CAP_PROP_FPS)) or OUT_FPS
    cap.release()
    target_fps = float(meta.get("target_fps") or min(OUT_FPS, src_fps))
    key = mode_key(args.mode)
    if not any(r.get(key) for r in recs):
        raise SystemExit(f"frames.jsonl has no {key!r} results")
    cfg = load_cfg(config, target_fps)
    print(f"config {config}, target fps {target_fps:g}, {len(recs)} records, mode {key}")

    states: list[dict[str, Any]] | None = None
    cmd_label = "filtered command (filter output, BEFORE SafetyLayer)"
    if args.command == "sent":
        poses, states, mismatch = replay_sent(cfg, recs, key)
        print(f"replay: {mismatch} / {len(recs)} frames differ from frames.jsonl (stage or filtered)")
        if mismatch:
            print("  -> replay does not reproduce the recorded run; showing FILTERED commands instead")
            states = None
            poses = filtered_poses(recs, key)
            cmd_label = "filtered command (replay mismatch; BEFORE SafetyLayer)"
        else:
            cmd_label = "sent command (SafetyLayer output, replayed from frames.jsonl)"
    else:
        poses = filtered_poses(recs, key)

    if args.max_seconds > 0:
        recs = [r for r in recs if r["t"] < args.max_seconds]
    n = len(recs)

    rcfg = robot_cfg_for(cfg, key)
    view = RobotView(rcfg, PANEL_H, args.lr)
    chk = view.camera_check()
    print(f"robot {rcfg['model_path']}: front {np.round(view.front, 3).tolist()}, camera check {chk}")
    if not chk["camera_on_front"]:
        raise SystemExit("camera is not on the robot's front side")

    # output frame j (30 fps) shows record floor(j * target / 30): real time
    reps = [0] * n
    j = 0
    while True:
        k = int(math.floor(j * target_fps / OUT_FPS + 1e-9))
        if k >= n:
            break
        reps[k] += 1
        j += 1
    n_out = j

    if not n:
        raise SystemExit("no records")
    writer = None
    out_j = 0
    for i, ((src, _t, rgb), r) in enumerate(zip(RE.iter_video(args.video, target_fps), recs)):
        if src != r["src"]:
            raise SystemExit(f"record k={r['k']}: video frame {src} != src {r['src']} (wrong --video?)")
        img = RE._draw(rgb, r, "")
        h, w = img.shape[:2]
        lw = int(round(w * PANEL_H / h))
        left = cv2.resize(img, (lw, PANEL_H), interpolation=cv2.INTER_AREA)
        pose = poses[i]
        right = view.render(pose)
        if not pose:
            _text(right, "no command sent yet (zero pose)", (12, 76), 0.6, (230, 230, 230), 1)
        stage = (r.get(key) or {}).get("stage")
        st = None if states is None else states[i]
        width = lw + PANEL_H + ((lw + PANEL_H) % 2)
        frame = compose(left, right, width, r["k"], r["t"], key, stage_chip(stage, st, bool(pose)), cmd_label,
                        view.flip)
        if writer is None:
            writer = VideoOut(args.out, frame.shape[1], frame.shape[0], OUT_FPS, args.writer)
            print(f"writer {writer.kind}, {frame.shape[1]}x{frame.shape[0]} @ {OUT_FPS:g} fps, {n_out} frames")
        for _ in range(reps[i]):
            writer.write(frame)
            out_j += 1
    view.close()
    if writer is None:
        raise SystemExit("nothing rendered")
    writer.close()
    if out_j != n_out:
        raise SystemExit(f"wrote {out_j} frames, expected {n_out} (video shorter than frames.jsonl?)")
    if view.unknown:
        print(f"NOTE: command joints not in the robot model (not shown): {sorted(view.unknown)}")
    print(f"{args.out}: {out_j} frames, {out_j / OUT_FPS:.2f} s, writer {writer.kind}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
