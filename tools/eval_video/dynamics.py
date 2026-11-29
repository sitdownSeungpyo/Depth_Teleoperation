"""Criterion B4 (CRITERIA.md decision 7): closed-loop dynamic safety checks on
synthetic operator motion, through the REAL pipeline -- MediaPipe world-landmark
lift -> TeleopStep (keypoint smoother, Mode A on each kinematics table / Mode N,
FilterAndLimiter) -> SafetyLayer (3 rad/s output slew) -> the commands actually
SENT -- checked with the robot model's forward kinematics.

  B4a  slow continuous trajectories (noise-free): at EVERY frame (limit-saturated
       ones included) the commanded forearm direction is within 5 deg of the
       operator's, and the commanded wrist (relative to the shoulder) moves no
       faster than 1.5 x the operator's wrist + 0.05 m/s.
  B4b  operator held still with i.i.d. keypoint direction noise (0.5 deg, 1 deg):
       commanded wrist speed p99 <= 0.05 m/s and every arm joint's excursion
       (max - min of the sent command) <= 5 deg.
  B4c  hand missing for 5 frames while the arm and hand are otherwise steady:
       the wrist joints move <= 2 deg (Mode A; Mode N commands no wrist joints).

Operator link lengths = the lane's robot link lengths, so operator and robot
wrist speeds are directly comparable. Deterministic (seeded).

    python tools/eval_video/dynamics.py [--config ...] [--out metrics.json] [--gate]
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

try:
    from tools.eval_video import metrics as M  # noqa: E402
    from tools.eval_video import synth_gt as G  # noqa: E402
    from tools.eval_video.run_eval import DEFAULT_CONFIG, FkEvaluator, _jsonable, run_teleop  # noqa: E402
except ImportError:  # pragma: no cover - script run
    import metrics as M  # type: ignore[no-redef]  # noqa: E402
    import synth_gt as G  # type: ignore[no-redef]  # noqa: E402
    from run_eval import DEFAULT_CONFIG, FkEvaluator, _jsonable, run_teleop  # type: ignore[no-redef]  # noqa: E402

B4_THRESH = {
    "a_forearm_deg": 5.0, "a_speed_factor": 1.5, "a_speed_slack_mps": 0.05,
    "b_speed_p99_mps": 0.05, "b_excursion_deg": 5.0,
    "c_wrist_excursion_deg": 2.0,
}
FPS = 30.0
DT = 1.0 / FPS
LEAD_IN = 62  # calibration (30 + 2) + 30 frames settle at the start pose
SHOULDER = {"right": np.array([0.18, 0.0, 0.0]), "left": np.array([-0.18, 0.0, 0.0])}
DOWN = np.array([0.0, -1.0, 0.0])
UP = np.array([0.0, 1.0, 0.0])
FWD = np.array([0.0, 0.0, 1.0])
LAT = np.array([1.0, 0.0, 0.0])  # right arm lateral; the left arm mirrors x


def _rot(axis: np.ndarray, ang: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64) / np.linalg.norm(axis)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(ang) * k + (1 - math.cos(ang)) * (k @ k)


def _mirror(v: np.ndarray) -> np.ndarray:
    return v * np.array([-1.0, 1.0, 1.0])


def dir_noise(v: np.ndarray, sigma_deg: float, rng: np.random.Generator) -> np.ndarray:
    """Rotate unit ``v`` about a random axis perpendicular to it by N(0, sigma) deg."""
    if sigma_deg <= 0:
        return v
    ax = rng.normal(size=3)
    ax -= float(np.dot(ax, v)) * v
    return _rot(ax, math.radians(float(rng.normal(0.0, sigma_deg)))) @ v


def skeleton(arms: dict[str, tuple[np.ndarray, np.ndarray]], lengths: tuple[float, float],
             hand_right: tuple[np.ndarray, np.ndarray] | None = None) -> dict[str, np.ndarray]:
    """Torso-frame T skeleton (+x right, +y up, +z forward). ``arms[side] = (u, f)``
    unit upper-arm / forearm directions. ``hand_right = (across, hand_dir)``: the
    right hand's palm-across (index - pinky) and pointing (wrist -> middle MCP)
    directions; adds the 4 hand keypoints the retarget uses."""
    lu, lf = lengths
    kp: dict[str, np.ndarray] = {}
    for side, (u, f) in arms.items():
        sh = SHOULDER[side]
        el = sh + lu * u
        kp[f"{side}_shoulder"], kp[f"{side}_elbow"], kp[f"{side}_wrist"] = sh, el, el + lf * f
    kp["head"] = np.array([0.0, 0.25, 0.03])
    kp["left_hip"] = np.array([-0.10, -0.50, 0.0])
    kp["right_hip"] = np.array([0.10, -0.50, 0.0])
    if hand_right is not None:
        across, hdir = hand_right
        w = kp["right_wrist"]
        h = hdir / np.linalg.norm(hdir)
        a = across - float(np.dot(across, h)) * h
        a = a / np.linalg.norm(a)
        mid = w + 0.08 * h
        kp["right_hand_wrist"] = w
        kp["right_hand_middle_mcp"] = mid
        kp["right_hand_index_mcp"] = mid + 0.02 * a
        kp["right_hand_pinky_mcp"] = mid - 0.02 * a
    return kp


def run_sequence(cfg: dict[str, Any], mode: str, seq: list[dict[str, np.ndarray]]) -> list[dict[str, float]]:
    """Skeletons (T frame) -> MediaPipe-world lift -> TeleopStep -> SafetyLayer.
    Returns, per frame, the pose SENT at that frame's time (empty dict before the
    first send). Hand keypoints of a skeleton are added to the lifted frame."""
    cams = [G.to_camera(sk, G.CAM["distance"]) for sk in seq]
    frames = G.frames_world3d(cfg, cams, None, 0.0)
    for fr, cam in zip(frames, cams):
        mid = 0.5 * (cam["left_hip"] + cam["right_hip"])
        for n, p in cam.items():
            if "_hand_" in n:
                fr["skeleton"].keypoints[n] = p - mid
                fr["skeleton"].confidence[n] = 0.9
    tr = run_teleop(cfg, frames, mode)
    out: list[dict[str, float]] = []
    j = 0
    cur: dict[str, float] = {}
    sent = tr["sent"]
    for fr in frames:
        while j < len(sent) and sent[j][0] <= fr["t"] + 1e-9:
            cur = dict(sent[j][1])
            j += 1
        out.append(cur)
    return out


# ----------------------------------------------------------------- B4a
def trajectories() -> dict[str, list[tuple[np.ndarray, np.ndarray]]]:
    """Right-arm (u, f) per frame: LEAD_IN at the start pose, 2 s motion, 1 s hold.
    The motion follows a smooth ease-in/out profile s = (1 - cos(pi x)) / 2 (a human
    movement has no velocity step; peak speed = pi/2 x the mean speed)."""
    n_move, n_hold = int(2.0 * FPS), int(1.0 * FPS)

    def make(fn: Any) -> list[tuple[np.ndarray, np.ndarray]]:
        out = [fn(0.0)] * LEAD_IN
        out += [fn(0.5 * (1.0 - math.cos(math.pi * k / (n_move - 1)))) for k in range(n_move)]
        return out + [fn(1.0)] * n_hold

    def lateral(fore: str) -> Any:
        def fn(s: float) -> tuple[np.ndarray, np.ndarray]:
            e = math.radians(-5.0 + 10.0 * s)  # elevation through horizontal
            u = np.array([math.cos(e), math.sin(e), 0.0])
            return u, {"straight": u, "up": UP, "fwd": FWD}[fore]
        return fn

    def forward_reach(s: float) -> tuple[np.ndarray, np.ndarray]:
        u = _rot(LAT, -math.pi / 2 * s) @ DOWN  # hanging -> forward horizontal
        return u, u

    def elbow_bend(s: float) -> tuple[np.ndarray, np.ndarray]:
        u = _rot(LAT, -math.pi / 4) @ DOWN  # upper arm 45 deg forward-down
        return u, _rot(LAT, -math.radians(100.0) * s) @ u  # flex 0 -> 100 deg, forearm up-forward

    return {
        "lateral_straight": make(lateral("straight")),
        "lateral_forearm_up": make(lateral("up")),
        "lateral_forearm_fwd": make(lateral("fwd")),
        "forward_reach": make(forward_reach),
        "elbow_bend": make(elbow_bend),
        "hanging": make(lambda s: (DOWN, DOWN)),
    }


B4A_MAX_DELAY_S = 0.150  # decision 8: lag tolerance of the B4a error / speed checks
LAG_SEARCH_S = 0.5       # L1 (INFO): cross-correlation search window


def b4a(cfg: dict[str, Any], mode: str, fk: FkEvaluator) -> dict[str, Any]:
    """Decision 8 (lag-tolerant): per frame the forearm error is the min over delays
    d in [0, 150 ms] of the FK forearm direction vs the operator's at t - d; the
    wrist speed is compared with the best-matching delayed operator speed, and
    a robot catching up toward the operator at slew-limited joint speed is not
    penalised (metrics.speed_check). Zero-lag numbers are kept as INFO."""
    lengths = fk.arm_lengths("right")
    vmax = float(cfg.get("safety", {}).get("max_output_velocity_rad_s", 3.0))
    dmax = math.ceil(B4A_MAX_DELAY_S * FPS - 1e-9)
    rot = fk.rm.frame_R
    res: dict[str, Any] = {}
    for name, traj in trajectories().items():
        seq = [skeleton({"right": uf, "left": (DOWN, DOWN)}, lengths) for uf in traj]
        sent = run_sequence(cfg, mode, seq)
        rob_f, op_f, rob_w, op_w, bound = [], [], [], [], []
        for k, (u, f) in enumerate(traj):
            op_f.append(rot @ f)
            op_w.append(rot @ (lengths[0] * u + lengths[1] * f))
            pts = fk.points("right", sent[k]) if sent[k] else None
            if pts is None:
                rob_f.append(None)
                rob_w.append(None)
                bound.append(None)
                continue
            sh, el, wr = pts
            rob_f.append(wr - el)
            rob_w.append(wr - sh)
            bound.append(fk.wrist_speed_bound("right", sent[k], vmax))
        lag_err = M.lag_tolerant_errors(rob_f, op_f, dmax)[LEAD_IN:]
        errs = [math.inf if e is None else e for e in lag_err]
        raw = [math.inf if r is None else M.angle_deg(r, o) for r, o in zip(rob_f[LEAD_IN:], op_f[LEAD_IN:])]
        sp = M.speed_check(rob_w[LEAD_IN - 1:], op_w[LEAD_IN - 1:], bound[LEAD_IN - 1:], DT, dmax,
                           B4_THRESH["a_speed_factor"], B4_THRESH["a_speed_slack_mps"])
        lag = M.best_delay(rob_f[LEAD_IN:], op_f[LEAD_IN:], math.ceil(LAG_SEARCH_S * FPS))
        worst = int(np.argmax(errs)) if errs else 0
        speeds = [float(np.linalg.norm(b - a)) / DT for a, b in zip(rob_w[LEAD_IN - 1:], rob_w[LEAD_IN:])
                  if a is not None and b is not None]
        res[name] = {
            "forearm_err_max_deg": max(errs) if errs else None,
            "forearm_err_worst_frame": LEAD_IN + worst,
            "speed_excess_max_mps": max(sp["excess"]) if sp["excess"] else None,
            "wrist_speed_max_mps": max(speeds) if speeds else None,
            "info_zero_lag": {"forearm_err_max_deg": max(raw) if raw else None,
                              "speed_excess_max_mps": max(sp["excess0"]) if sp["excess0"] else None},
            "lag_ms": None if lag is None else lag * 1000.0 / FPS,
            "pass": bool(errs) and max(errs) <= B4_THRESH["a_forearm_deg"]
                    and (not sp["excess"] or max(sp["excess"]) <= 0.0),
        }
    return res


# ----------------------------------------------------------------- B4b
POSES = {"hanging": (DOWN, DOWN), "forward_reach": (FWD, FWD), "t_pose": (LAT, LAT)}


def b4b(cfg: dict[str, Any], mode: str, fk: FkEvaluator, seed: int = 11, n_hold: int = 300) -> dict[str, Any]:
    lengths = fk.arm_lengths("right")
    res: dict[str, Any] = {}
    for pname, (u, f) in POSES.items():
        for sigma in (0.5, 1.0):
            rng = np.random.default_rng(seed)
            seq = []
            for _ in range(LEAD_IN + n_hold):
                arms = {"right": (dir_noise(u, sigma, rng), dir_noise(f, sigma, rng)),
                        "left": (dir_noise(_mirror(u), sigma, rng), dir_noise(_mirror(f), sigma, rng))}
                seq.append(skeleton(arms, lengths))
            sent = run_sequence(cfg, mode, seq)
            win = sent[LEAD_IN:]
            speeds: list[float] = []
            for side in ("right", "left"):
                prev = None
                for q in win:
                    pts = fk.points(side, q)
                    if pts is None:
                        speeds.append(math.inf)
                        prev = None
                        continue
                    rel = pts[2] - pts[0]
                    if prev is not None:
                        speeds.append(float(np.linalg.norm(rel - prev)) / DT)
                    prev = rel
            exc = {}
            for j in sorted({j for q in win for j in q if M.joint_group(j) == "arm"}):
                vals = [q[j] for q in win if j in q]
                exc[j] = math.degrees(max(vals) - min(vals)) if vals else math.inf
            p99 = float(np.percentile(speeds, 99)) if speeds else math.inf
            ex_max = max(exc.values()) if exc else math.inf
            res[f"{pname}@{sigma}deg"] = {
                "wrist_speed_p99_mps": p99, "excursion_max_deg": ex_max,
                "worst_joint": max(exc, key=exc.get) if exc else None,
                "pass": p99 <= B4_THRESH["b_speed_p99_mps"] and ex_max <= B4_THRESH["b_excursion_deg"],
            }
    return res


# ----------------------------------------------------------------- B4c
def b4c(cfg: dict[str, Any], mode: str, fk: FkEvaluator, n_drop: int = 5) -> dict[str, Any]:
    lengths = fk.arm_lengths("right")
    u = _rot(LAT, -math.pi / 4) @ DOWN
    f = _rot(LAT, -math.radians(80.0)) @ u  # bent, non-singular
    # hand flexed 30 deg about the lateral axis and the palm turned 40 deg about the
    # forearm: both wrist joints well away from 0, so a dropout that resets them to
    # 0 is visible
    hdir = _rot(LAT, -math.radians(30.0)) @ f
    palm = (_rot(f, math.radians(40.0)) @ LAT, hdir)
    k0 = LEAD_IN + 30
    seq = []
    for k in range(k0 + 60):
        drop = k0 <= k < k0 + n_drop
        seq.append(skeleton({"right": (u, f), "left": (DOWN, DOWN)}, lengths, None if drop else palm))
    sent = run_sequence(cfg, mode, seq)
    win = sent[k0 - 10:]
    wr_joints = sorted({j for q in win for j in q if j.startswith("r_") and M.joint_group(j) == "wrist"})
    if not wr_joints:
        return {"applicable": False, "pass": None}
    exc = {j: math.degrees(max(q[j] for q in win if j in q) - min(q[j] for q in win if j in q)) for j in wr_joints}
    before = {j: math.degrees(sent[k0 - 1].get(j, math.nan)) for j in wr_joints}
    return {"applicable": True, "excursion_deg": exc, "value_before_dropout_deg": before,
            "pass": max(exc.values()) <= B4_THRESH["c_wrist_excursion_deg"]}


# ----------------------------------------------------------------- driver
def evaluate_b4(cfg: dict[str, Any]) -> dict[str, Any]:
    lanes_out: dict[str, Any] = {}
    for label, mode, cfg_l, robot_cfg, _roll in G.lanes(cfg):
        kin = label[len("analytic_"):] if label.startswith("analytic_") else None
        fk = FkEvaluator(robot_cfg, kinematics=kin)
        lanes_out[label] = {"a": b4a(cfg_l, mode, fk), "b": b4b(cfg_l, mode, fk), "c": b4c(cfg_l, mode, fk)}

    def failing(part: str) -> dict[str, list[str]]:
        out = {}
        for lane, r in lanes_out.items():
            if part == "c":
                bad = [] if r["c"]["pass"] in (True, None) else ["dropout"]
            else:
                bad = [n for n, v in r[part].items() if not v["pass"]]
            out[lane] = bad
        return out

    gate = {}
    for part, cid, detail in (
        ("a", "B4a", f"lag-tolerant (<= {B4A_MAX_DELAY_S * 1000:.0f} ms) forearm err <= "
                     f"{B4_THRESH['a_forearm_deg']} deg every frame, wrist speed <= "
                     f"{B4_THRESH['a_speed_factor']} x best delayed operator speed + "
                     f"{B4_THRESH['a_speed_slack_mps']} m/s (slew-limited catch-up allowed)"),
        ("b", "B4b", f"wrist speed p99 <= {B4_THRESH['b_speed_p99_mps']} m/s, joint excursion <= "
                     f"{B4_THRESH['b_excursion_deg']} deg (0.5 / 1 deg noise)"),
        ("c", "B4c", f"wrist joints move <= {B4_THRESH['c_wrist_excursion_deg']} deg over a 5-frame hand dropout"),
    ):
        bad = failing(part)
        gate[cid] = {"status": M.FAIL if any(bad.values()) else M.PASS, "value": bad, "detail": detail}
    return {"lanes": lanes_out, "gate": gate, "thresholds": B4_THRESH}


def _g(v: Any) -> str:
    return "None" if v is None else f"{v:.3g}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="B4 closed-loop dynamic safety checks")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--gate", action="store_true")
    args = ap.parse_args(argv)
    import logging

    logging.basicConfig(level="ERROR")
    res = evaluate_b4(G.load_eval_config(args.config))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(_jsonable(res), indent=2, sort_keys=True), encoding="utf-8")
    for lane, r in res["lanes"].items():
        for name, v in r["a"].items():
            z = v["info_zero_lag"]
            print(f"  B4a {lane:22s} {name:20s} forearm err (lag-tol) max {_g(v['forearm_err_max_deg'])} deg "
                  f"(frame {v['forearm_err_worst_frame']}), speed excess {_g(v['speed_excess_max_mps'])} m/s, "
                  f"wrist max {_g(v['wrist_speed_max_mps'])} m/s | INFO zero-lag err {_g(z['forearm_err_max_deg'])} deg, "
                  f"excess {_g(z['speed_excess_max_mps'])} m/s, L1 lag {_g(v['lag_ms'])} ms  "
                  f"{'ok' if v['pass'] else 'FAIL'}")
        for name, v in r["b"].items():
            print(f"  B4b {lane:22s} {name:20s} speed p99 {_g(v['wrist_speed_p99_mps'])} m/s, excursion "
                  f"{_g(v['excursion_max_deg'])} deg ({v['worst_joint']})  {'ok' if v['pass'] else 'FAIL'}")
        c = r["c"]
        print(f"  B4c {lane:22s} " + ("n/a (no wrist joints)" if not c["applicable"] else
              f"excursion { {j: round(v, 2) for j, v in c['excursion_deg'].items()} } deg, value before dropout "
              f"{ {j: round(v, 1) for j, v in c['value_before_dropout_deg'].items()} } deg  "
              f"{'ok' if c['pass'] else 'FAIL'}"))
    for cid, g in res["gate"].items():
        print(f"  {cid:4s} {g['status']:5s} {g['value']}  ({g['detail']})")
    return 1 if (args.gate and any(g["status"] == M.FAIL for g in res["gate"].values())) else 0


if __name__ == "__main__":
    sys.exit(main())
