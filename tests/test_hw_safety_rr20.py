"""hw-safety re-review of 20b89d4 (findings F-A .. F-F): regressions built from
the reviewer's probes (scratchpad rr20probe: lim, lurch, reach2, stale, cont,
fkq, wy). Each drives the real TeleopStep (analytic, ubp kinematics, no rest
offsets from config) through tools/eval_video's synthetic operator."""

from __future__ import annotations

import logging
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cpp" / "tools" / "e2e"))

from core.config import load_config  # noqa: E402
from core.filter import FilterAndLimiter, OneEuroParams, default_limits_from_mechanical  # noqa: E402
from core.retarget import KINEMATICS, _REST_DIR, _rot, _vec  # noqa: E402
from tools.eval_video import dynamics as D  # noqa: E402
from tools.eval_video import synth_gt as G  # noqa: E402
from tools.eval_video.run_eval import DEFAULT_CONFIG, run_teleop  # noqa: E402

ARM = ["r_shoulder_pitch", "r_shoulder_roll", "r_shoulder_yaw", "r_elbow"]


def _cfg(kin: str = "ubp") -> dict:
    cfg = load_config(DEFAULT_CONFIG)
    cfg["retarget"]["robot"]["kinematics"] = kin
    cfg["retarget"]["rest_offsets"] = None
    return cfg


def _run(cfg: dict, seq: list, gap_after: int | None = None, gap_s: float = 0.0) -> dict:
    sk = [D.skeleton({"right": uf, "left": (D.DOWN, D.DOWN)}, (0.25, 0.25)) for uf in seq]
    frames = G.frames_world3d(cfg, [G.to_camera(s, G.CAM["distance"]) for s in sk], None, 0.0)
    if gap_after is not None:
        for fr in frames[gap_after:]:
            fr["t"] += gap_s
            fr["skeleton"].timestamp += gap_s
    return run_teleop(cfg, frames, "analytic")


def _fk_dirs(q_deg: tuple[float, float, float, float]) -> tuple[np.ndarray, np.ndarray]:
    c = KINEMATICS["ubp"].right
    p, r, y, e = (math.radians(v) for v in q_deg)
    r12 = _rot(_vec(c.pitch), p) @ _rot(_vec(c.roll), r)
    return r12 @ _REST_DIR, r12 @ _rot(_vec(c.yaw), y) @ _rot(_vec(c.elbow), e) @ _REST_DIR


def _ang(a: np.ndarray, b: np.ndarray) -> float:
    return math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(a, b))))))


# ------------------------------------------------------------------ F-A (lim.py)
@pytest.mark.parametrize("elbow", [1e-16, -1e-16, -0.01, -0.2])
def test_fa_elbow_at_or_past_its_limit_does_not_freeze_the_arm(elbow: float) -> None:
    mech = {"r_shoulder_pitch": (-3.14, 3.14), "r_shoulder_roll": (-3.14, 3.14),
            "r_shoulder_yaw": (-3.14, 3.14), "r_elbow": (0.0, 2.79)}
    f = FilterAndLimiter(OneEuroParams(3.0, 0.07, 1.0), default_limits_from_mechanical(mech, 0.9, 8.0))
    f.limiter.velocity_violation_factor = 50.0
    f.limiter.max_acceleration = 30.0
    f({j: 0.0 for j in mech}, 0.0, 0.0)
    out = None
    for k in range(1, 31):
        out = f({"r_shoulder_pitch": -0.05 * k, "r_shoulder_roll": 0.0, "r_shoulder_yaw": 0.0,
                 "r_elbow": elbow}, k / 30, k / 30).positions
    # before the fix: 0.0 for every negative-epsilon case (whole arm frozen)
    assert out["r_shoulder_pitch"] < -1.3
    assert out["r_elbow"] == pytest.approx(0.0, abs=1e-9)


# ---------------------------------------------------- F-A (reach2.py / lurch.py)
def _carry_reach(carry_deg: float, bend_after: bool) -> tuple[list, dict]:
    seq, n_move = [], 60
    for k in range(D.LEAD_IN + n_move + 45):
        s = 0.0 if k < D.LEAD_IN else 0.5 * (1 - math.cos(math.pi * min(k - D.LEAD_IN, n_move - 1)
                                                         / (n_move - 1)))
        u = D._rot(D.LAT, -math.pi / 2 * s) @ D.DOWN
        if k < 40:
            flex = math.radians(carry_deg)  # relaxed, slightly bent during calibration
        elif bend_after and k >= D.LEAD_IN + n_move + 10:
            flex = math.radians(20)
        else:
            flex = 0.0
        seq.append((u, D._rot(D.LAT, -flex) @ u))
    return seq, _run(_cfg(), seq)


def test_fa_straight_reach_after_carry_angle_calibration_tracks_and_ramps() -> None:
    _seq, tr = _carry_reach(8.0, bend_after=True)
    assert math.degrees(tr["calibration"]["rest_offsets"]["r_elbow"]) == pytest.approx(8.0, abs=0.5)
    res = [r for r in tr["results"] if r is not None and r.filtered is not None]
    # pitch follows the reach (was: stuck at 0 for the whole reach)
    mid = res[len(res) // 2].filtered.positions["r_shoulder_pitch"]
    assert math.degrees(mid) < -30.0
    sent = tr["sent"]
    assert math.degrees(sent[-1][1]["r_shoulder_pitch"]) == pytest.approx(-90.0, abs=1.0)
    ts = [t for t, _ in sent]
    ps = [p["r_shoulder_pitch"] for _, p in sent]
    v = [(ps[i + 1] - ps[i]) / (ts[i + 1] - ts[i]) for i in range(len(ps) - 1) if ts[i + 1] > ts[i]]
    assert max(abs(x) for x in v) <= 3.0 + 1e-6  # safety slew
    # no instant full-slew step: speed-up between sends bounded by the filter's
    # acceleration limit (30 rad/s^2 x one 1/30 s step = 1 rad/s, + rounding)
    assert max(abs(b) - abs(a) for a, b in zip(v, v[1:])) < 1.2


# --------------------------------------------------------------- F-B (stale.py)
def _abduct_then_gap(final: str) -> tuple[dict, int]:
    def pose(abd: float, flex: float) -> tuple[np.ndarray, np.ndarray]:
        u = D._rot(D.FWD, math.radians(abd)) @ D.DOWN
        f = D._rot(D.FWD, math.radians(abd)) @ (D._rot(D.LAT, -math.radians(flex)) @ D.DOWN)
        return u, f

    seq = [pose(0, 0 if k < 40 else 30) for k in range(D.LEAD_IN)]
    seq += [pose(130 * 0.5 * (1 - math.cos(math.pi * k / 89)), 30) for k in range(90)]
    seq += [pose(130, 30) for _ in range(15)]
    n_before = len(seq)
    for _ in range(60):
        if final == "hang":
            seq.append(pose(0, 30))
        else:
            u = D._rot(D.LAT, -math.pi / 2) @ D.DOWN
            seq.append((u, D._rot(D.LAT, -math.radians(30)) @ u))
    return _run(_cfg(), seq, gap_after=n_before, gap_s=2.0), n_before


@pytest.mark.parametrize("final, q_op", [("hang", (0, 0, 0, 30)), ("fwd", (-90, 0, 0, 30))])
def test_fb_stale_reference_after_d8_gap_resumes_on_the_operator_pose(final: str, q_op: tuple) -> None:
    tr, n_before = _abduct_then_gap(final)
    assert not tr["estopped"]
    q = tuple(math.degrees(tr["sent"][-1][1][j]) for j in ARM)
    uo, fo = _fk_dirs(q_op)
    ur, fr = _fk_dirs(q)
    # before the fix: roll 162 / pitch 120 / yaw 119 -> upper arm 62 deg off, frozen
    assert _ang(uo, ur) < 2.0 and _ang(fo, fr) < 2.0, q
    assert abs(q[1]) < 5.0  # canonical branch, not the over-the-top one


# ---------------------------------------------------------------- F-B (cont.py)
def test_fb_over_the_top_abduction_saturates_and_press_keeps_the_branch() -> None:
    fwd = D.FWD

    def slerp(a: np.ndarray, b: np.ndarray, s: float) -> np.ndarray:
        w = math.acos(max(-1.0, min(1.0, float(np.dot(a, b)))))
        return (math.sin((1 - s) * w) * a + math.sin(s * w) * b) / math.sin(w)

    def withflex(u: np.ndarray, deg: float = 30) -> tuple[np.ndarray, np.ndarray]:
        ax = np.cross(u, fwd if abs(np.dot(u, fwd)) < 0.9 else D.UP)
        ax /= np.linalg.norm(ax)
        return u, D._rot(ax, math.radians(deg)) @ u

    seq = [(D.DOWN, D.DOWN) if k < 40 else withflex(D.DOWN) for k in range(D.LEAD_IN)]
    a130 = D._rot(fwd, math.radians(130)) @ D.DOWN
    seq += [withflex(D._rot(fwd, math.radians(130 * 0.5 * (1 - math.cos(math.pi * k / 89)))) @ D.DOWN)
            for k in range(90)]
    seq += [withflex(slerp(a130, fwd, 0.5 * (1 - math.cos(math.pi * k / 59)))) for k in range(60)]
    end = D.DOWN * 0.999 + fwd * 0.0447
    end = end / np.linalg.norm(end)
    seq += [withflex(slerp(fwd, end, 0.5 * (1 - math.cos(math.pi * k / 59)))) for k in range(60)]
    seq += [withflex(end) for _ in range(30)]
    seq = [(u / np.linalg.norm(u), f / np.linalg.norm(f)) for u, f in seq]
    # Re-review #3 item 3 / #4 F1 superseded "switch branch to escape the
    # limit": the arm saturates on its branch mid-motion and a deadman
    # release -> press resumes on the SAME branch (continuity from the sent
    # pose) — no joint-space swing at any time; it changes branch only at the
    # junction.
    from dataclasses import replace

    import replay_io
    from core.safety import SafetyLayer
    from core.teleop_step import TeleopStep, build_safety_config, cycle_dt_from_cfg, default_loop_dt

    class HK:
        held = True

        def is_pressed(self, k: str) -> bool:
            return k == "space" and self.held

        def start(self) -> None: ...
        def stop(self) -> None: ...

    cfg = _cfg()
    seq += [seq[-1]] * 60
    sk = [D.skeleton({"right": uf, "left": (D.DOWN, D.DOWN)}, (0.25, 0.25)) for uf in seq]
    frames = G.frames_world3d(cfg, [G.to_camera(s_, G.CAM["distance"]) for s_ in sk], None, 0.0)
    loop_dt = default_loop_dt(cfg)
    scfg = replace(build_safety_config(cfg, loop_dt, True, "mock"), watchdog_thread=False)
    clk = replay_io.VirtualClock(0.0)
    pub = replay_io.CapturePublisher(None)
    hk = HK()
    saf = SafetyLayer(publisher=pub, config=scfg, hotkey=hk, clock=clk.now)
    step = TeleopStep(cfg, saf, cycle_dt=cycle_dt_from_cfg(cfg, loop_dt), publisher_kind="mock")
    saf.start()
    step.start(0.0)
    n = len(frames)
    prev = None
    for i, fr in enumerate(frames):
        clk.t = fr["t"]
        hk.held = not (n - 55 <= i < n - 50)  # release -> press near the end
        step.on_source_timeout(clk.t)
        step.on_frame(fr["skeleton"], now=clk.t, gravity_up=None)
        q = [pub.sent[-1].positions[j] for j in ARM] if pub.sent else None
        if prev is not None and q is not None:
            assert max(abs(a - b) for a, b in zip(q, prev)) <= 3.0 / 30.0 * 4 + 1e-6, i
        prev = q
    saf.stop()
    q = tuple(math.degrees(pub.sent[-1].positions[j]) for j in ARM)
    # still on the over-the-top branch, saturated at the roll limit (not swung
    # through joint space to the canonical one by the press)
    assert q[1] > 150.0, q


# -------------------------------------------------------------- F-E (wy.py docs)
def test_fe_calibration_logs_the_rest_offsets_prominently(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="core.teleop_step"):
        _carry_reach(8.0, bend_after=False)
    msgs = [r.getMessage() for r in caplog.records if "calibration done" in r.getMessage()]
    assert msgs and r"rest offsets (deg)" in msgs[0] and "r_elbow" in msgs[0]
    assert "NOT captured" in msgs[0] and "r_wrist_yaw" in msgs[0]  # no hands in this sequence
