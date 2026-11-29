"""hw-safety re-review #3 (20b89d4..3ab379a) regressions, built from the
reviewer's probes (scratchpad rr3/probe: deadman, firstmotion, branchsweep,
lock). Items: (2) output acceleration after a deadman press / E-stop reset /
first command; (3) no mid-motion shoulder-branch swing at a roll limit; (1)
operator HOLD latch on re-acquisition / source loss, cleared only by a
deadman release -> press edge."""

from __future__ import annotations

import logging
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cpp" / "tools" / "e2e"))

import replay_io  # noqa: E402
from core.config import load_config  # noqa: E402
from core.retarget import KINEMATICS, _REST_DIR, _rot, _vec  # noqa: E402
from core.safety import SafetyLayer  # noqa: E402
from core.teleop_step import TeleopStep, build_safety_config, cycle_dt_from_cfg, default_loop_dt  # noqa: E402
from tools.eval_video import dynamics as D  # noqa: E402
from tools.eval_video import synth_gt as G  # noqa: E402
from tools.eval_video.run_eval import DEFAULT_CONFIG, _TimedCapture, run_teleop  # noqa: E402

ARM = ["r_shoulder_pitch", "r_shoulder_roll", "r_shoulder_yaw", "r_elbow"]
ACC = 30.0  # filter / safety max_acceleration_rad_s2


def _cfg() -> dict:
    cfg = load_config(DEFAULT_CONFIG)
    cfg["retarget"]["robot"]["kinematics"] = "ubp"
    cfg["retarget"]["rest_offsets"] = None
    return cfg


def _frames(cfg: dict, seq: list) -> list:
    sk = [D.skeleton({"right": uf, "left": (D.DOWN, D.DOWN)}, (0.25, 0.25)) for uf in seq]
    return G.frames_world3d(cfg, [G.to_camera(s, G.CAM["distance"]) for s in sk], None, 0.0)


class _HK:
    def __init__(self) -> None:
        self.held = {"space": True, "esc": False}

    def is_pressed(self, k: str) -> bool:
        return self.held.get(k, False)

    def start(self) -> None: ...
    def stop(self) -> None: ...


def _rig(cfg: dict, hotkey: _HK | None, publisher_kind: str = "mock", feedback=None):
    loop_dt = default_loop_dt(cfg)
    cdt = cycle_dt_from_cfg(cfg, loop_dt)
    scfg = replace(build_safety_config(cfg, loop_dt, hotkey is not None, publisher_kind),
                   watchdog_thread=False)
    clk = replay_io.VirtualClock(0.0)
    pub = _TimedCapture(clk) if feedback is None else replay_io.CapturePublisher(feedback)
    saf = SafetyLayer(publisher=pub, config=scfg, hotkey=hotkey, clock=clk.now)
    step = TeleopStep(cfg, saf, cycle_dt=cdt, publisher_kind="mock")
    saf.start()
    step.start(0.0)
    return clk, pub, saf, step


def _reach_seq() -> list:
    n0, seq = D.LEAD_IN, []
    for k in range(n0 + 200):
        s = 0.0 if k < n0 + 20 else 0.5 * (1 - math.cos(math.pi * min(k - n0 - 20, 29) / 29))
        u = D._rot(D.LAT, -math.pi / 2 * s) @ D.DOWN
        seq.append((u, D._rot(D.LAT, -math.radians(20)) @ u))
    return seq


# ------------------------------------------------------ item 2 (deadman.py)
@pytest.mark.parametrize("scen", ["deadman", "estop"])
def test_item2_no_full_speed_step_after_deadman_press_or_estop_reset(scen: str) -> None:
    logging.disable(logging.WARNING)
    try:
        cfg = _cfg()
        seq = _reach_seq()
        frames = _frames(cfg, seq)
        hk = _HK()
        clk, pub, saf, step = _rig(cfg, hk)
        rel, press = D.LEAD_IN + 10, D.LEAD_IN + 60
        log = []
        for i, f in enumerate(frames):
            clk.t = f["t"]
            if scen == "deadman":
                hk.held["space"] = not (rel <= i < press)
            else:
                if i == rel:
                    saf.trigger_estop("test")
                hk.held["space"] = not (rel + 5 <= i < press)
                if i == press - 10:
                    assert saf.reset_estop()
            step.on_source_timeout(clk.t)
            step.on_frame(f["skeleton"], now=clk.t, gravity_up=None)
            if pub.sent:
                log.append((clk.t, pub.sent[-1].positions.get("r_shoulder_pitch")))
        saf.stop()
    finally:
        logging.disable(logging.NOTSET)
    ts, ps = [t for t, _ in log], [p for _, p in log]
    v = [(ps[i + 1] - ps[i]) / (ts[i + 1] - ts[i]) for i in range(len(ps) - 1)]
    # before: 0 -> 3 rad/s in one cycle (~90 rad/s^2) on the press
    dt = 1.0 / 30.0
    assert max(abs(b) - abs(a) for a, b in zip(v, v[1:])) <= ACC * dt + 1e-6
    assert max(abs(x) for x in v) <= 3.0 + 1e-6  # slew bound unchanged


# --------------------------------------------------- item 2 (firstmotion.py)
def test_item2_first_command_starts_from_feedback_and_accelerates() -> None:
    logging.disable(logging.WARNING)
    try:
        cfg = _cfg()
        seq = [(D.DOWN, D._rot(D.LAT, -math.radians(20)) @ D.DOWN) for _ in range(D.LEAD_IN + 60)]
        frames = _frames(cfg, seq)
        joints = list(cfg["safety"]["safe_pose"])
        fb = {j: 0.0 for j in joints}
        fb["r_shoulder_pitch"] = -0.6  # robot arm resting 34 deg forward
        loop_dt = default_loop_dt(cfg)
        cdt = cycle_dt_from_cfg(cfg, loop_dt)
        scfg = replace(build_safety_config(cfg, loop_dt, False, "dynamixel"), watchdog_thread=False)
        clk = replay_io.VirtualClock(0.0)
        times: list[float] = []

        class Pub(replay_io.CapturePublisher):
            def set_target(self, c):  # noqa: ANN001
                super().set_target(c)
                times.append(clk.t)

        pub = Pub(fb)
        saf = SafetyLayer(publisher=pub, config=scfg, hotkey=None, clock=clk.now)
        step = TeleopStep(cfg, saf, cycle_dt=cdt, publisher_kind="mock")
        saf.start()
        step.start(0.0)
        for f in frames:
            clk.t = f["t"]
            step.on_source_timeout(clk.t)
            step.on_frame(f["skeleton"], now=clk.t, gravity_up=None)
        saf.stop()
    finally:
        logging.disable(logging.NOTSET)
    ps = [c.positions.get("r_shoulder_pitch") for c in pub.sent]
    v = [(b - a) / (t1 - t0) for a, b, t0, t1 in zip(ps, ps[1:], times, times[1:])]
    assert abs(ps[0] - (-0.6)) <= 3.0 / 30.0 + 1e-9  # first send within one step of the robot
    # before: 3, 3, 3 rad/s from the first send
    assert abs(v[0]) <= ACC / 30.0 + 1e-6
    assert max(abs(b) - abs(a) for a, b in zip(v, v[1:])) <= ACC / 30.0 + 1e-6
    assert abs(ps[-1]) < 0.1  # reaches the operator's hanging arm (from -0.6)


# ---------------------------------------------------- item 3 (branchsweep.py)
_C = KINEMATICS["ubp"].right


def _fk(q):  # noqa: ANN001
    p, r, y, e = q
    r12 = _rot(_vec(_C.pitch), p) @ _rot(_vec(_C.roll), r)
    return r12 @ _REST_DIR, r12 @ _rot(_vec(_C.yaw), y) @ _rot(_vec(_C.elbow), e) @ _REST_DIR


def _ang(a, b) -> float:  # noqa: ANN001
    return math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(a, b))))))


def _withflex(u: np.ndarray, deg: float = 30.0):
    ax = np.cross(u, D.FWD if abs(np.dot(u, D.FWD)) < 0.9 else D.UP)
    ax /= np.linalg.norm(ax)
    return u, D._rot(ax, math.radians(deg)) @ u


def _slerp(a: np.ndarray, b: np.ndarray, s: float) -> np.ndarray:
    w = math.acos(max(-1.0, min(1.0, float(np.dot(a, b)))))
    return (math.sin((1 - s) * w) * a + math.sin(s * w) * b) / math.sin(w)


@pytest.mark.parametrize("abd", [130.0, 150.0])
def test_item3_no_branch_swing_mid_motion_at_the_roll_limit(abd: float) -> None:
    cfg = _cfg()
    seq = [(D.DOWN, D.DOWN) if k < 40 else _withflex(D.DOWN) for k in range(D.LEAD_IN)]
    a = D._rot(D.FWD, math.radians(abd)) @ D.DOWN
    seq += [_withflex(D._rot(D.FWD, math.radians(abd * 0.5 * (1 - math.cos(math.pi * k / 89)))) @ D.DOWN)
            for k in range(90)]
    seq += [_withflex(_slerp(a, D.FWD, 0.5 * (1 - math.cos(math.pi * k / 59)))) for k in range(60)]
    seq += [_withflex(D.FWD) for _ in range(30)]
    seq = [(u / np.linalg.norm(u), f / np.linalg.norm(f)) for u, f in seq]
    frames = _frames(cfg, seq)
    tr = run_teleop(cfg, frames, "analytic")
    lim = {j: (lo * 0.9, hi * 0.9) for j, (lo, hi) in cfg["filter"]["mechanical_limits"].items()}
    fts = [f["t"] for f in frames]
    worst_hand = 0.0
    prev_q = prev_t = None
    for t, pos in tr["sent"]:
        if not all(j in pos for j in ARM):
            continue
        q = [pos[j] for j in ARM]
        k = max(0, min(len(seq) - 1, int(np.searchsorted(fts, t, side="right")) - 1))
        if k >= D.LEAD_IN:
            u, f = _fk(q)
            uo, fo = seq[k]
            worst_hand = max(worst_hand, float(np.linalg.norm(0.25 * (u + f) - 0.25 * (uo + fo))))
            r = tr["results"][k]
            if r is not None and r.raw_targets is not None:
                # clamp-at-limit reference: the continuous branch saturated at the soft limits
                qr = [min(max(r.raw_targets[j], lim[j][0]), lim[j][1]) for j in ARM]
                ur, _fr = _fk(qr)
                assert _ang(u, uo) <= _ang(ur, uo) + 15.0, (k, q, qr)
        if prev_q is not None and t > prev_t:
            step = max(abs(b - c) for b, c in zip(q, prev_q))
            assert step <= 3.0 * min(t - prev_t, 4 / 30) + 1e-6  # no joint-space jump
        prev_q, prev_t = q, t
    # before: 0.62 m hand / 88 deg upper-arm deviation during the crossing (abd 130)
    assert worst_hand < 0.25, worst_hand


def test_item3_limit_warning_is_rate_limited(caplog: pytest.LogCaptureFixture) -> None:
    import core.retarget as R

    R._limit_warned_at[0] = -math.inf
    with caplog.at_level(logging.WARNING, logger="core.retarget"):
        for _ in range(50):
            R._warn_limited("shoulder branch outside the soft limits (%.3f rad); saturating", 0.1)
    assert sum("saturating" in r.getMessage() for r in caplog.records) == 1


# --------------------------------------------- item 1 (bystander, lock.py)
def test_item1_reacquisition_and_source_loss_latch_hold_until_deadman_edge() -> None:
    logging.disable(logging.WARNING)
    try:
        cfg = _cfg()
        seq = _reach_seq()
        frames = _frames(cfg, seq)
        hk = _HK()
        clk, pub, saf, step = _rig(cfg, hk)
        n0 = D.LEAD_IN
        switch, release, press, gap = n0 + 25, n0 + 70, n0 + 75, n0 + 120
        sent_at: dict[int, dict] = {}
        for i, f in enumerate(frames):
            if gap <= i < gap + 20:
                continue  # operator lock lost: no frames for 0.67 s (>= hold_after_loss_s)
            clk.t = f["t"]
            sk = f["skeleton"]
            sk.operator_reacquired = i in (switch, gap + 20)  # bystander takes over / re-acquired
            hk.held["space"] = not (release <= i < press)
            step.on_source_timeout(clk.t)
            step.on_frame(sk, now=clk.t, gravity_up=None)
            sent_at[i] = dict(pub.sent[-1].positions) if pub.sent else {}
        saf.stop()
    finally:
        logging.disable(logging.NOTSET)
    p = {i: s.get("r_shoulder_pitch") for i, s in sent_at.items()}
    # latched at `switch`: the operator raises the arm, the robot holds ...
    assert all(p[i] == p[switch] for i in range(switch, press))
    assert p[press + 20] < p[switch] - 0.5  # ... until release -> press; then it follows
    # source lost >= hold_after_loss_s at `gap` -> latched again; no deadman edge afterwards
    last = max(sent_at)
    assert saf.hold_latched() is not None
    assert p[last] == p[gap - 1]


def test_item1_hold_not_enforced_without_hotkey(caplog: pytest.LogCaptureFixture) -> None:
    cfg = _cfg()
    clk, pub, saf, step = _rig(cfg, None)
    with caplog.at_level(logging.WARNING, logger="core.safety"):
        saf.latch_hold("operator re-acquired")
        saf.latch_hold("operator re-acquired")
    assert saf.hold_latched() is None
    assert sum("not enforced" in r.getMessage() for r in caplog.records) == 1
    saf.stop()


@pytest.mark.parametrize("stall_s, held", [(0.3, False), (0.6, True)])
def test_item1_hold_after_loss_threshold(stall_s: float, held: bool) -> None:
    """safety.hold_after_loss_s (0.5 s): a 0.3 s stall resumes by itself, a
    0.6 s one latches the HOLD (needs a deadman release -> press)."""
    logging.disable(logging.WARNING)
    try:
        cfg = _cfg()
        assert TeleopStep(cfg, SafetyLayer(replay_io.CapturePublisher(None), build_safety_config(
            cfg, default_loop_dt(cfg), False, "mock")), publisher_kind="mock").hold_after_loss_s == 0.5
        frames = _frames(cfg, _reach_seq())
        clk, pub, saf, step = _rig(cfg, _HK())
        stall_at = D.LEAD_IN + 5
        t_shift = 0.0
        for i, f in enumerate(frames):
            if i == stall_at:
                # the loop keeps polling the D8 rule during the stall
                t0 = f["t"]
                for k in range(1, int(stall_s * 30) + 1):
                    clk.t = t0 + k / 30.0
                    step.on_source_timeout(clk.t)
                t_shift = stall_s
            clk.t = f["t"] + t_shift
            sk = f["skeleton"]
            sk.timestamp += t_shift
            step.on_source_timeout(clk.t)
            step.on_frame(sk, now=clk.t, gravity_up=None)
        saf.stop()
    finally:
        logging.disable(logging.NOTSET)
    assert (saf.hold_latched() is not None) == held
