"""Generate golden reference data from the Python implementation.

Run in the project's 3.11 venv (the one that runs `pytest`). Writes JSON files
under cpp/tests/golden/data/ capturing inputs + expected outputs of the Python
modules. The C++ golden tests read those JSONs and assert numeric equality, so
the port is pinned to the reference bit-for-bit (within tolerance).

    python cpp/tools/golden/gen_golden.py

Deterministic: no RNG, no timestamps — same inputs every run.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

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
    return {
        "params": {"lpf_alpha": 0.2, "warmup_frames": 3, "norm_tol": 0.30, "axis_sign": 1.0},
        "samples": samples,
        "expected_up": out,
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


def gen_retarget() -> list:
    robot = RobotGeometry(upper_arm_length=0.25, lower_arm_length=0.25,
                          shoulder_offset=(0.0, 0.0, 0.0))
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
    return cases


def gen_numik() -> dict:
    """Numerical IK on the real robot model. Needs `mujoco` installed; the model
    + arm config come from config/ubp.yaml so C++ replays the identical setup."""
    from core.config import load_config
    from core.robot_model import RobotModel

    cfg = load_config(ROOT / "config" / "ubp.yaml")
    rc = dict(cfg["robot"])
    rc["model_path"] = str((ROOT / rc["model_path"]).resolve())  # absolutize for both sides
    rm = RobotModel(rc)

    # Operator points in the torso frame (+x right, +y up, +z fwd). Right side is
    # -x, left is +x. Magnitudes are irrelevant (solve_arm uses directions + the
    # robot's own link lengths), but the sequence matters (warm-start).
    poses = [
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
        calls.append({
            "side": side, "shoulder": sh, "elbow": el, "wrist": wr,
            "expected": (None if sol is None else {k: float(v) for k, v in sol.items()}),
        })

    ik = rc.get("ik", {})
    return {
        "config": {
            "model_path": rc["model_path"],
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
    """InterpolatingPublisherBase._interpolate + Dynamixel rad->unit conversion."""
    from core.types import JointCommand
    from publisher.dynamixel_publisher import angle_rad_to_dxl_unit
    from publisher.mock_publisher import MockPublisher

    a = JointCommand(timestamp=0.0, positions={"j1": 0.0, "j2": 1.0}, source_frame_ts=0.0)
    b = JointCommand(timestamp=0.1, positions={"j1": 1.0, "j2": -1.0, "j3": 0.5},
                     source_frame_ts=0.05)
    mp = MockPublisher()
    mp.set_target(a)
    mp.set_target(b)
    nows = [0.0, 0.05, 0.1, 0.4]  # last one is stale (age 0.3 > 0.2) -> hold b
    interp = []
    for now in nows:
        c = mp._interpolate(now)  # noqa: SLF001 (pinning the reference behaviour)
        interp.append(None if c is None else _cmd_json(c))

    mp1 = MockPublisher()
    mp1.set_target(a)  # single setpoint -> prev is next -> hold a
    single = _cmd_json(mp1._interpolate(0.2))  # noqa: SLF001

    angles = [0.0, 1.5707963267948966, -1.5707963267948966, 3.14159, -3.14159, 0.5, 10.0, -10.0]
    dxl = [{"angle": ang, "unit": int(angle_rad_to_dxl_unit(ang))} for ang in angles]

    return {
        "cmdA": _cmd_json(a),
        "cmdB": _cmd_json(b),
        "nows": nows,
        "interp": interp,
        "single": {"cmd": _cmd_json(a), "now": 0.2, "expected": single},
        "dxl": dxl,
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


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    data = {
        "mathutil.json": gen_mathutil(),
        "one_euro.json": gen_one_euro(),
        "gravity.json": gen_gravity(),
        "aligner.json": gen_aligner(),
        "retarget.json": gen_retarget(),
        "publisher.json": gen_publisher(),
        "safety.json": gen_safety(),
    }
    # numik needs the optional `mujoco` dependency; skip cleanly if unavailable.
    try:
        data["numik.json"] = gen_numik()
    except Exception as exc:  # noqa: BLE001
        print(f"skipping numik golden (mujoco unavailable?): {exc}")
    for fname, payload in data.items():
        (OUT / fname).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"wrote {OUT / fname}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
