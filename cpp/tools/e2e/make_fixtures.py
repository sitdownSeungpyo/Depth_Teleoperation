"""Generate the P4 E2E replay fixtures and the shared reader/schedule vectors.

Deterministic: no RNG, no clock, no environment input. Coordinates are rounded
to 6 decimals (absorbs last-ulp libm differences of sin/cos across platforms).
Outputs (all COMMITTED; ``--check`` fails on drift, like gen_golden.py):

  cpp/tools/e2e/fixtures/{hands_wave,conf_dropout,align_fail,nan_frame,gap,operator}.jsonl
  cpp/tools/e2e/schedule_vectors.json   (§3.3 tick-order traces; C++ test_lockstep_driver)
  cpp/tools/e2e/replay_vectors.json     (§2.2 reader rules; for C++ test_replay)

arm_circle / tpose stay where they are (tests/fixtures/, v0, from
tests/generate_fixtures.py). New fixtures cannot live there: the frozen P4.1
golden test requires every tests/fixtures/*.jsonl to be a pre-refactor scenario.

Timing (rebased): frame 0 at 0; frame i >= 1 at i/30 + 1/60 + 0.8 ms * ((7 i) mod 4).
The half-cycle offset keeps every frame >= 14 ms away from a tick instant k/30,
so no D8 comparison (tick - last usable frame vs 66.7 ms / 3.0 s) is a tie
(§3.5: fixtures stay away from thresholds); the jitter breaks the 15-frame
= 0.5 s grace-period tie between frames. Raw timestamps are 1000 + t (the
reader rebases them). Events are placed at x.x1 s, away from frames and ticks.

Usage (repo root):
    python cpp/tools/e2e/make_fixtures.py           # (re)write everything
    python cpp/tools/e2e/make_fixtures.py --check   # exit 1 if anything differs
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
for p in (str(REPO_ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import replay_io  # noqa: E402
from core.safety import SafetyConfig, SafetyLayer  # noqa: E402

FIXTURE_DIR = HERE / "fixtures"
SCHEDULE_VECTORS = HERE / "schedule_vectors.json"
REPLAY_VECTORS = HERE / "replay_vectors.json"
HAND_VECTORS = REPO_ROOT / "cpp" / "tests" / "vectors" / "schedule_vectors.json"

FPS = 30
BASE_TS = 1000.0
CONF = 0.95
LOW_CONF = 0.3

# Geometry (metres, +y up, same as tests/generate_fixtures.py)
SH_HALF = 0.18
SH_Y = 1.40
HIP_HALF = 0.10
HIP_Y = 1.00
HEAD_Y = 1.65
UPPER = 0.28
LOWER = 0.27
BODY_KEYS = (
    "head", "neck", "torso", "left_shoulder", "right_shoulder", "left_elbow",
    "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip",
)
HAND_SUFFIXES = ("wrist", "index_mcp", "middle_mcp", "pinky_mcp")

Vec = list[float]


def frame_time(i: int) -> float:
    if i == 0:
        return 0.0
    return i / FPS + 0.5 / FPS + 0.0008 * ((7 * i) % 4)


def _r(v: Vec) -> Vec:
    return [round(x, 6) + 0.0 for x in v]  # + 0.0: no "-0.0" in the files


def _add(a: Vec, b: Vec, s: float = 1.0) -> Vec:
    return [a[k] + s * b[k] for k in range(3)]


def _body(t: float) -> dict[str, Vec]:
    """Both arms move: right wrist traces a 0.5 Hz circle in front of the chest,
    left arm swings slowly forward/back. Elbow = shoulder-wrist midpoint pushed
    outward (no straight-arm singularity)."""
    kp: dict[str, Vec] = {
        "head": [0.0, HEAD_Y, 0.0],
        "neck": [0.0, SH_Y + 0.05, 0.0],
        "torso": [0.0, 0.5 * (SH_Y + HIP_Y), 0.0],
        "left_shoulder": [-SH_HALF, SH_Y, 0.0],
        "right_shoulder": [SH_HALF, SH_Y, 0.0],
        "left_hip": [-HIP_HALF, HIP_Y, 0.0],
        "right_hip": [HIP_HALF, HIP_Y, 0.0],
    }
    a = 2.0 * math.pi * 0.5 * t
    rw = [SH_HALF + 0.22 * math.cos(a), SH_Y - 0.12 + 0.22 * math.sin(a), 0.42]
    b = 0.6 * math.sin(2.0 * math.pi * 0.2 * t)
    lw = [-SH_HALF - 0.05, SH_Y - 0.45 * math.cos(b), 0.45 * math.sin(b) + 0.1]
    for side, sh, wr, out in (("right", kp["right_shoulder"], rw, 0.06),
                              ("left", kp["left_shoulder"], lw, -0.06)):
        mid = [0.5 * (sh[k] + wr[k]) for k in range(3)]
        kp[f"{side}_elbow"] = [mid[0] + out, mid[1] - 0.04, mid[2] - 0.03]
        kp[f"{side}_wrist"] = wr
    return kp


def _rest(t: float) -> dict[str, Vec]:
    """Calibration-friendly rest pose (arms hanging) used for the first 1.2 s,
    then blended into the moving pose over 0.5 s."""
    kp = _body(0.0)
    for side, sx in (("right", SH_HALF), ("left", -SH_HALF)):
        kp[f"{side}_elbow"] = [sx + (0.03 if sx > 0 else -0.03), SH_Y - UPPER, 0.04]
        kp[f"{side}_wrist"] = [sx + (0.04 if sx > 0 else -0.04), SH_Y - UPPER - LOWER, 0.10]
    return kp


def _pose(t: float) -> dict[str, Vec]:
    if t < 1.2:
        return _rest(t)
    rest, mov = _rest(t), _body(t - 1.2)
    w = min(1.0, (t - 1.2) / 0.5)
    w = 0.5 - 0.5 * math.cos(math.pi * w)
    return {k: [rest[k][j] * (1 - w) + mov[k][j] * w for j in range(3)] for k in rest}


def _hands(kp: dict[str, Vec], t: float, sides: tuple[str, ...]) -> dict[str, Vec]:
    """Hand landmarks (merged like RealSenseTracker: body wrist + wrist-relative
    vector). The palm direction yaws/pitches about the forearm."""
    out: dict[str, Vec] = {}
    for side in sides:
        el, wr = kp[f"{side}_elbow"], kp[f"{side}_wrist"]
        f = [wr[k] - el[k] for k in range(3)]
        n = math.sqrt(sum(x * x for x in f))
        f = [x / n for x in f]
        # lateral axis: f x up, normalised
        up = [0.0, 1.0, 0.0]
        lat = [f[1] * up[2] - f[2] * up[1], f[2] * up[0] - f[0] * up[2], f[0] * up[1] - f[1] * up[0]]
        ln = math.sqrt(sum(x * x for x in lat))
        lat = [x / ln for x in lat]
        nrm = [f[1] * lat[2] - f[2] * lat[1], f[2] * lat[0] - f[0] * lat[2], f[0] * lat[1] - f[1] * lat[0]]
        sgn = 1.0 if side == "right" else -1.0
        yaw = 0.5 * math.sin(2.0 * math.pi * 0.5 * t) * sgn
        pitch = 0.4 * math.sin(2.0 * math.pi * 0.3 * t + 0.7)
        d = [math.cos(pitch) * (math.cos(yaw) * f[k] + math.sin(yaw) * lat[k])
             + math.sin(pitch) * nrm[k] for k in range(3)]
        l2 = [math.cos(yaw) * lat[k] - math.sin(yaw) * f[k] for k in range(3)]
        out[f"{side}_hand_wrist"] = list(wr)
        out[f"{side}_hand_middle_mcp"] = _add(wr, d, 0.085)
        out[f"{side}_hand_index_mcp"] = _add(_add(wr, d, 0.08), l2, 0.022)
        out[f"{side}_hand_pinky_mcp"] = _add(_add(wr, d, 0.075), l2, -0.022)
    return out


def _frame(i: int, kp: dict[str, Vec], conf: dict[str, float | None] | float,
           extra: dict[str, Any] | None = None, with_id: bool = False) -> dict[str, Any]:
    t = frame_time(i)
    c = conf if isinstance(conf, dict) else {k: conf for k in kp}
    rec: dict[str, Any] = {"timestamp": BASE_TS + t}
    if with_id:
        rec["frame_id"] = i
    rec["keypoints"] = {k: (v if v is None or any(x is None for x in v) else _r(v))
                        for k, v in kp.items()}
    rec["confidence"] = c
    if extra:
        rec.update(extra)
    return rec


def _header(name: str, notes: str) -> dict[str, Any]:
    return {"itu_replay": 1, "kind": "skeleton3d", "source": "make_fixtures.py",
            "fixture": name, "fps": FPS, "notes": notes}


def _event(key: str, pressed: bool, t: float) -> dict[str, Any]:
    return {"event": key, "pressed": pressed, "t": BASE_TS + t}


def _gap(t: float, duration: float) -> dict[str, Any]:
    return {"event": "gap", "t": BASE_TS + t, "duration_s": duration}


def _merge(frames: list[dict[str, Any]], events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """File order: by time (events after frames of equal time is irrelevant —
    fixture times never tie)."""
    keyed = [(f["timestamp"], 1, f) for f in frames] + [(e["t"], 0, e) for e in events]
    keyed.sort(key=lambda x: (x[0], x[1]))
    return [x[2] for x in keyed]


# ------------------------------------------------------------------ fixtures
def fx_hands_wave() -> list[dict[str, Any]]:
    lines = [_header("hands_wave", "hand keys -> wrist yaw/pitch; gravity_up per frame; "
                     "left hand absent 5.0-6.0 s")]
    for i in range(240):
        t = frame_time(i)
        kp = _pose(t)
        sides = ("right",) if 5.0 <= t < 6.0 else ("right", "left")
        hands = _hands(kp, t, sides)
        conf: dict[str, float | None] = {k: CONF for k in kp}
        conf.update({k: 0.9 for k in hands})
        kp.update(hands)
        lines.append(_frame(i, kp, conf, {"gravity_up": [0.0, 1.0, 0.0]}))
    return lines


def fx_conf_dropout() -> list[dict[str, Any]]:
    lines = [_header("conf_dropout", "conf 0.3 for 3.0-3.3 s (grace only) and "
                     "5.0-7.5 s (grace, ramp, recover)")]
    for i in range(300):
        t = frame_time(i)
        low = 3.0 <= t < 3.3 or 5.0 <= t < 7.5
        lines.append(_frame(i, _pose(t), LOW_CONF if low else CONF))
    return lines


def _degenerate(kp: dict[str, Vec]) -> tuple[dict[str, Vec], dict[str, float | None]]:
    """Backends write [0,0,0] with conf 0 on rejection: shoulders + head lost ->
    the smoother passes them through, the torso basis is rank-deficient."""
    conf: dict[str, float | None] = {k: CONF for k in kp}
    for k in ("head", "left_shoulder", "right_shoulder"):
        kp[k] = [0.0, 0.0, 0.0]
        conf[k] = 0.0
    return kp, conf


def fx_align_fail() -> list[dict[str, Any]]:
    lines = [_header("align_fail", "degenerate torso: 0.3-0.6 s (calibrating), one frame "
                     "at 2.0 s, 3.0-4.0 s (ramp), 5.5-9.0 s (E-stop at 3 s)")]
    for i in range(330):
        t = frame_time(i)
        kp = _pose(t)
        bad = 0.3 <= t < 0.6 or i == 60 or 3.0 <= t < 4.0 or 5.5 <= t < 9.0
        if bad:
            kp, conf = _degenerate(kp)
            lines.append(_frame(i, kp, conf))
        else:
            lines.append(_frame(i, kp, CONF))
    return lines


def fx_nan_frame() -> list[dict[str, Any]]:
    lines = [_header("nan_frame", "null coords (-> NaN): right_wrist all null, conf null at "
                     "2.0 s; head.x with conf 0.9 at 2.5 s (torso NaN -> align_err); "
                     "left_elbow.x, conf 0 at 3.0-3.1 s; right_elbow.x with conf 0.9 at "
                     "3.5 s (transient, smoother not poisoned); right_wrist.x with conf 0.9 "
                     "from 4.0 s for 3.5 s (persistent: nan_hold -> D8 ramp -> E-stop)")]
    for i in range(240):
        t = frame_time(i)
        kp: dict[str, Any] = _pose(t)
        conf: dict[str, float | None] = {k: CONF for k in kp}

        def null_x(name: str, c: float | None) -> None:
            kp[name] = [None, kp[name][1], kp[name][2]]
            conf[name] = c

        if i == 60:
            kp["right_wrist"] = [None, None, None]
            conf["right_wrist"] = None
        if i == 75:
            null_x("head", 0.9)
        if i in (90, 91):
            null_x("left_elbow", 0.0)
        if i == 105:
            null_x("right_elbow", 0.9)
        if 4.0 <= t < 7.5:
            null_x("right_wrist", 0.9)
        rec = _frame(i, kp, conf)
        for k, v in kp.items():
            if any(x is None for x in v):
                rec["keypoints"][k] = [None if x is None else round(x, 6) + 0.0 for x in v]
        lines.append(rec)
    return lines


def fx_gap() -> list[dict[str, Any]]:
    lines: list[dict[str, Any]] = [_header(
        "gap", "source silent: one frame at 1.5 s, 1.0 s from 2.0 s (ramp), "
        "3.5 s from 5.0 s (E-stop at 3 s)")]
    frames, events = [], []
    silent = ((1.5, 1.52), (2.0, 3.0), (5.0, 8.5))
    for i in range(285):
        t = frame_time(i)
        if any(a <= t < b for a, b in silent):
            continue
        frames.append(_frame(i, _pose(t), CONF, with_id=True))
    events.append(_gap(1.5, 1.0 / FPS))
    events.append(_gap(2.0, 1.0))
    events.append(_gap(5.0, 3.5))
    return lines + _merge(frames, events)


def fx_operator() -> list[dict[str, Any]]:
    lines: list[dict[str, Any]] = [_header(
        "operator", "deadman, deadman release/re-press, estop, reset refused while held, "
        "reset, resume slew-limited, final estop")]
    frames = [_frame(i, _pose(frame_time(i)), CONF, with_id=True) for i in range(300)]
    script = [
        ("deadman", True, 0.51),
        ("deadman", False, 3.01), ("deadman", True, 3.51),
        ("estop", True, 5.01), ("estop", False, 5.11),
        ("reset", True, 6.01), ("reset", False, 6.11),   # refused: deadman held
        ("deadman", False, 6.51),
        ("reset", True, 7.01), ("reset", False, 7.11),   # accepted
        ("deadman", True, 7.51),                         # resume from the held pose
        ("estop", True, 9.01), ("estop", False, 9.11),
    ]
    events = [_event(k, p, t) for k, p, t in script]
    return lines + _merge(frames, events)


FIXTURES: dict[str, Callable[[], list[dict[str, Any]]]] = {
    "hands_wave": fx_hands_wave,
    "conf_dropout": fx_conf_dropout,
    "align_fail": fx_align_fail,
    "nan_frame": fx_nan_frame,
    "gap": fx_gap,
    "operator": fx_operator,
}


def render_jsonl(lines: list[dict[str, Any]]) -> bytes:
    return "".join(json.dumps(x, separators=(",", ":"), allow_nan=False) + "\n"
                   for x in lines).encode("utf-8")


# ---------------------------------------------------------- schedule vectors
class _NullStep:
    def on_frame(self, item: replay_io.ReplayItem, now: float) -> None:
        pass

    def on_source_timeout(self, now: float) -> None:
        pass


def schedule_trace(case: dict[str, Any]) -> list[dict[str, Any]]:
    """Trace of the Python twin, set up exactly like the C++ vector runner:
    default SafetyConfig (watchdog_thread off, cycle_dt from the case),
    ScriptedHotkey, NullStep, optional E-stop latched before the run."""
    data = replay_io.parse_replay(json.dumps(x) for x in case["lines"])
    clock = replay_io.VirtualClock()
    hotkey = replay_io.ScriptedHotkey()
    safety = SafetyLayer(
        publisher=replay_io.CapturePublisher(),
        config=replace(SafetyConfig(), watchdog_thread=False, cycle_dt_s=case["cycle_dt"]),
        hotkey=hotkey,
        clock=clock.now,
    )
    if case.get("estopped_at_start", False):
        safety.trigger_estop("vector setup")
    trace: list[dict[str, Any]] = []
    replay_io.lockstep_schedule(
        data.items, clock=clock, safety=safety, step=_NullStep(), hotkey=hotkey,
        cycle_dt=case["cycle_dt"], proc_delay=case["proc_delay"], trace=trace.append,
    )
    return trace


def _f(t: float) -> dict[str, Any]:
    return {"timestamp": t, "keypoints": {}, "confidence": {}}


SCHEDULE_CASES: list[dict[str, Any]] = [
    {
        "name": "thirty_hz_accumulated_ticks_and_long_silence",
        "notes": "cycle_dt = 1/30 (not binary-exact): tick times are the running sum "
                 "next_tick += cycle_dt, never k*cycle_dt; 0.2 s silence -> 6 ticks",
        "cycle_dt": 1.0 / 30.0, "proc_delay": 0.0, "estopped_at_start": False,
        "lines": [_f(10.0), _f(10.05), _f(10.1), _f(10.3), _f(10.31)],
    },
    {
        "name": "tick_equal_to_event_and_gap_time",
        "notes": "an event or gap at exactly a tick instant runs after that tick",
        "cycle_dt": 0.125, "proc_delay": 0.0, "estopped_at_start": False,
        "lines": [_f(0.0), {"event": "deadman", "pressed": True, "t": 0.125},
                  {"event": "gap", "t": 0.25, "duration_s": 0.25}, _f(0.5)],
    },
    {
        "name": "equal_time_events_keep_file_order_gap_before_frame",
        "notes": "frame, gap and two events at t=0.5: gap/events first in file order, "
                 "then the frame; the frame line comes first in the file",
        "cycle_dt": 0.25, "proc_delay": 0.0, "estopped_at_start": True,
        "lines": [_f(0.0), _f(0.5),
                  {"event": "reset", "pressed": True, "t": 0.5},
                  {"event": "gap", "t": 0.5, "duration_s": 0.0},
                  {"event": "deadman", "pressed": True, "t": 0.5}],
    },
    {
        "name": "reset_edges_estop_deadman_cycle",
        "notes": "reset press edges only: held reset is no edge; refused while deadman "
                 "held; accepted after release; reset while not estopped returns true",
        "cycle_dt": 0.5, "proc_delay": 0.0, "estopped_at_start": True,
        "lines": [_f(0.0),
                  {"event": "deadman", "pressed": True, "t": 0.1},
                  {"event": "reset", "pressed": True, "t": 0.2},
                  {"event": "reset", "pressed": True, "t": 0.3},
                  {"event": "reset", "pressed": False, "t": 0.4},
                  {"event": "deadman", "pressed": False, "t": 0.6},
                  {"event": "reset", "pressed": True, "t": 0.7},
                  {"event": "reset", "pressed": False, "t": 0.8},
                  {"event": "reset", "pressed": True, "t": 0.9},
                  {"event": "estop", "pressed": True, "t": 1.0},
                  _f(1.25)],
    },
    {
        "name": "proc_delay_past_next_tick",
        "notes": "proc_delay moves on_frame's clock past the next tick instant; that "
                 "tick still runs before the NEXT item (vclock goes back to it)",
        "cycle_dt": 0.25, "proc_delay": 0.375, "estopped_at_start": False,
        "lines": [_f(0.0), _f(0.125), _f(0.75)],
    },
    {
        "name": "rebase_v1_header_ids_nonmonotonic_and_malformed",
        "notes": "items rebased by the first ACCEPTED frame; equal and decreasing "
                 "timestamps rejected; a malformed line and an unknown event are skipped",
        "cycle_dt": 0.25, "proc_delay": 0.0, "estopped_at_start": False,
        "lines": [{"itu_replay": 1, "kind": "skeleton3d"},
                  {"event": "deadman", "pressed": True, "t": 99.0},
                  _f(100.0), _f(100.0), _f(99.5),
                  {"timestamp": "bad", "keypoints": {}, "confidence": {}},
                  {"event": "hotkey_x", "pressed": True, "t": 100.1},
                  _f(100.5)],
    },
]


def build_schedule_vectors() -> dict[str, Any]:
    cases = []
    for c in SCHEDULE_CASES:
        cases.append({**c, "trace": schedule_trace(c)})
    return {
        "schema": "itu-lockstep-schedule",
        "version": 1,
        "notes": "Generated by cpp/tools/e2e/make_fixtures.py from the Python twin "
                 "(replay_io.lockstep_schedule). Same schema as "
                 "cpp/tests/vectors/schedule_vectors.json (whose traces the Python twin "
                 "also reproduces, see tests/test_e2e_tools.py). lines = replay JSONL "
                 "objects in file order; trace = driver calls with a no-op step, default "
                 "SafetyConfig (watchdog_thread=false, cycle_dt_s=cycle_dt), "
                 "ScriptedHotkey; estopped_at_start latches E-stop before run().",
        "cases": cases,
    }


# ------------------------------------------------------------ replay vectors
def _expect(lines: list[str]) -> dict[str, Any]:
    """Expected reader output of the Python twin (NaN encoded as null)."""
    try:
        d = replay_io.parse_replay(lines)
    except replay_io.ReplayError as exc:
        return {"error": exc.code}
    items = []
    for it in d.items:
        e: dict[str, Any] = {"kind": it.kind, "raw_t": it.raw_t, "t": it.t}
        if it.kind == "frame":
            assert it.frame is not None
            e["frame_id"] = it.frame_id
            e["keypoints"] = {k: [float(x) for x in v] for k, v in it.frame.keypoints.items()}
            e["confidence"] = dict(it.frame.confidence)
            e["gravity_up"] = None if it.gravity_up is None else [float(x) for x in it.gravity_up]
        elif it.kind == "event":
            e["key"] = it.key
            e["pressed"] = it.pressed
        else:
            e["duration_s"] = it.duration_s
        items.append(e)
    h = d.header
    return replay_io.json_value({
        "header": {"version": h.version, "kind": h.kind, "source": h.source, "fps": h.fps},
        "first_ts": d.first_ts,
        "stats": {"data_lines": d.stats.data_lines, "frames": d.stats.frames,
                  "events": d.stats.events, "gaps": d.stats.gaps,
                  "malformed": d.stats.malformed, "nonmonotonic": d.stats.nonmonotonic,
                  "ignored_events": d.stats.ignored_events},
        "items": items,
    })


F0 = '{"timestamp": 1.0, "keypoints": {"a": [1, 2, 3]}, "confidence": {"a": 0.5}}'
F1 = '{"timestamp": 1.5, "keypoints": {"a": [1, 2, 3]}, "confidence": {"a": 0.5}}'
F2 = '{"timestamp": 2.0, "keypoints": {"a": [1, 2, 3]}, "confidence": {"a": 0.5}}'

REPLAY_CASES: list[tuple[str, list[str]]] = [
    ("v0_basic_ids_and_rebase", [F0, F1, F2]),
    ("blank_lines_crlf_and_whitespace", ["", "   ", F0 + "\r", "\t" + F1 + "  ", ""]),
    ("v1_header", ['{"itu_replay": 1, "kind": "skeleton3d", "source": "s", "fps": 30, "x": 1}',
                   F0, F1]),
    ("header_version_2_unsupported", ['{"itu_replay": 2}', F0]),
    ("header_version_0_bad", ['{"itu_replay": 0}', F0]),
    ("header_version_float_bad", ['{"itu_replay": 1.0}', F0]),
    ("header_version_string_bad", ['{"itu_replay": "1"}', F0]),
    ("header_version_bool_bad", ['{"itu_replay": true}', F0]),
    ("header_kind_bad", ['{"itu_replay": 1, "kind": "keypoint_raw"}', F0]),
    ("header_after_blank_line_is_header", ["", '{"itu_replay": 1}', F0]),
    ("header_not_first_is_malformed", [F0, '{"itu_replay": 1}', F1]),
    ("no_frames_rejected", ['{"itu_replay": 1}', '{"event": "deadman", "pressed": true, "t": 0}']),
    ("empty_file_rejected", []),
    ("null_coords_nan_null_conf_zero",
     ['{"timestamp": 0.0, "keypoints": {"a": [null, 2, null]}, "confidence": {"a": null}}']),
    ("gravity_up_null_component_and_whole_null",
     ['{"timestamp": 0.0, "keypoints": {}, "confidence": {}, "gravity_up": [0, null, 1]}',
      '{"timestamp": 1.0, "keypoints": {}, "confidence": {}, "gravity_up": null}']),
    ("nonmonotonic_equal_and_decreasing", [F1, F1, F0, F2]),
    ("frame_ids_skip_events_count_rejected",
     ['{"itu_replay": 1}', '{"event": "gap", "t": 0.5, "duration_s": 0.1}', F0,
      '{"event": "deadman", "pressed": true, "t": 1.2}', F0, "not json", F1,
      '{"timestamp": 3.0, "frame_id": 77, "keypoints": {}, "confidence": {}}', F2]),
    ("explicit_frame_id_bad_is_malformed",
     ['{"timestamp": 0.0, "frame_id": -1, "keypoints": {}, "confidence": {}}',
      '{"timestamp": 0.1, "frame_id": 1.5, "keypoints": {}, "confidence": {}}',
      '{"timestamp": 0.2, "frame_id": 9223372036854775808, "keypoints": {}, "confidence": {}}',
      '{"timestamp": 0.3, "frame_id": 5, "keypoints": {}, "confidence": {}}']),
    ("malformed_frames",
     ['{"timestamp": 0.0, "keypoints": {"a": [1, 2]}, "confidence": {}}',
      '{"timestamp": 0.0, "keypoints": {"a": [1, 2, "x"]}, "confidence": {}}',
      '{"timestamp": 0.0, "keypoints": {}, "confidence": {"a": "x"}}',
      '{"timestamp": 0.0, "keypoints": {}, "confidence": {"a": true}}',
      '{"timestamp": true, "keypoints": {}, "confidence": {}}',
      '{"timestamp": 0.0, "keypoints": [], "confidence": {}}',
      '{"timestamp": 0.0, "confidence": {}}',
      '{"timestamp": 0.0, "keypoints": {}, "confidence": {}, "gravity_up": [0, 1]}',
      '{"timestamp": NaN, "keypoints": {}, "confidence": {}}',
      '{"timestamp": 1e999, "keypoints": {}, "confidence": {}}',
      "[1, 2, 3]",
      '{"timestamp": 5.0, "keypoints": {}, "confidence": {}}']),
    ("events_good_bad_ignored",
     [F0,
      '{"event": "estop", "pressed": true, "t": 1.0}',
      '{"event": "reset", "pressed": 1, "t": 1.1}',
      '{"event": "deadman", "pressed": true}',
      '{"event": 3, "t": 1.2}',
      '{"event": "gap", "t": 1.3}',
      '{"event": "gap", "t": 1.3, "duration_s": -0.1}',
      '{"event": "wave", "t": "whatever"}',
      '{"event": "gap", "t": 1.3, "duration_s": 0}',
      F1]),
    ("merge_order_ties_events_first_file_order",
     [F0, F1, '{"event": "reset", "pressed": true, "t": 1.5}',
      '{"event": "gap", "t": 1.5, "duration_s": 0.2}',
      '{"event": "deadman", "pressed": false, "t": 1.5}',
      '{"event": "estop", "pressed": true, "t": 0.25}']),
    ("event_window_before_first_malformed",
     [F0, F1, '{"event": "deadman", "pressed": true, "t": -59.5}']),
    ("event_window_at_first_minus_60_kept",
     [F0, F1, '{"event": "deadman", "pressed": true, "t": -59.0}']),
    ("event_window_after_last_malformed",
     [F0, F1, '{"event": "deadman", "pressed": true, "t": 62.0}']),
    ("event_window_at_last_plus_60_kept",
     [F0, F1, '{"event": "deadman", "pressed": true, "t": 61.5}']),
    ("event_window_gap_end_past_limit_malformed",
     [F0, F1, '{"event": "gap", "t": 61.0, "duration_s": 1.0}']),
    ("event_window_gap_end_at_limit_kept",
     [F0, F1, '{"event": "gap", "t": 61.0, "duration_s": 0.5}']),
    ("event_window_huge_t_malformed",
     [F0, F1, '{"event": "deadman", "pressed": true, "t": 1e300}',
      '{"event": "gap", "t": 1.0, "duration_s": 1e300}']),
    ("unknown_keys_ignored",
     ['{"timestamp": 0.0, "keypoints": {}, "confidence": {}, "foo": {"bar": [1]}}',
      '{"event": "deadman", "pressed": true, "t": 0.5, "extra": null}']),
]


def build_replay_vectors() -> dict[str, Any]:
    return {
        "schema": "itu-replay-reader",
        "version": 1,
        "notes": "Generated by cpp/tools/e2e/make_fixtures.py from replay_io.parse_replay "
                 "(APP_LOOP_AND_IPC.md §2.2). Each case: raw JSONL lines (joined with \\n) "
                 "-> expected {error: bad_header|unsupported_version|no_frames} or "
                 "{header, first_ts, stats, items}. null in expected keypoints/gravity_up "
                 "= NaN. Items are in merged schedule order.",
        "cases": [{"name": n, "lines": ls, "expected": _expect(ls)} for n, ls in REPLAY_CASES],
    }


def render_json(obj: Any) -> bytes:
    return (json.dumps(obj, indent=1, allow_nan=False) + "\n").encode("utf-8")


def outputs() -> dict[Path, bytes]:
    out = {FIXTURE_DIR / f"{name}.jsonl": render_jsonl(fn()) for name, fn in FIXTURES.items()}
    out[SCHEDULE_VECTORS] = render_json(build_schedule_vectors())
    out[REPLAY_VECTORS] = render_json(build_replay_vectors())
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="compare, exit 1 on drift")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.ERROR)
    bad = 0
    for path, data in outputs().items():
        rel = path.relative_to(REPO_ROOT).as_posix()
        if args.check:
            if not path.exists() or path.read_bytes() != data:
                print(f"DRIFT {rel}")
                bad += 1
            else:
                print(f"ok    {rel} ({len(data)} B)")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            print(f"wrote {rel} ({len(data)} B)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
