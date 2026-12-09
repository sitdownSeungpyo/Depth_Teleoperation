"""Pure metrics of the cross-robot benchmark (docs/EXTENSION_SPEC.md WP2 §2).

numpy only (no mujoco / mediapipe), so tests run on synthetic sequences. Every
metric is a cell ``{"value", "unit", "status", "reason"}``: ``status`` is ``OK``
with a number in ``value``, or ``NA`` with ``value`` None and a non-empty
``reason``. A missing value is never written as 0 (spec §6 rule 3).

All new metrics are INFO: the A1-A11 gate of metrics.py is not changed.

Denominators: ``selfcol.min_clearance_m.*`` / ``selfcol.penetration_frac`` are
over the cmd frames on which something had been SENT (``sent_frames``; a sent
pose is what the clearance is of); ``selfcol.backstop_hold_frac`` and
``avoid.stall_frac`` over all cmd frames (``cmd_frames``); ``safety.hold_frac``
over every ``on_frame`` call. Offline (run_eval.run_teleop: no deadman hotkey)
SafetyLayer.latch_hold() logs and ignores the operator HOLD, so
``safety.hold_*`` stay 0 / N/A there by construction; the E-stop latch never
clears without an operator, so ``safety.estop_events`` saturates at 1.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

OK, NA = "OK", "NA"

# avoid.stall_frac threshold (spec WP2 §2, proposed value): the avoidance kept the
# command this far (max |dq| over the joints it touched) from the IK target.
STALL_THRESHOLD_RAD = 0.5

MESH_NA_REASON = "WP3-M mesh distance not implemented"

# Table column order (spec WP2 §2 keys; multi-statistic keys split by suffix).
METRIC_KEYS: tuple[str, ...] = (
    "selfcol.min_clearance_m.p5",
    "selfcol.min_clearance_m.min",
    "selfcol.penetration_frac",
    "selfcol.mesh_min_distance_m",
    "selfcol.backstop_hold_frac",
    "safety.hold_events",
    "safety.hold_frac",
    "safety.hold_first_frame",
    "safety.estop_events",
    "safety.estop_first_frame",
    "avoid.stall_frac",
    "cost.step_ms.p50",
    "cost.step_ms.p95",
    "tracking.forearm_err_deg.p95",
    "tracking.forearm_err_deg.max",
)
# Wall-clock metrics: not reproducible run to run (excluded from A2-2 comparisons).
NONDETERMINISTIC_PREFIXES = ("cost.",)


def ok(value: float | int, unit: str) -> dict[str, Any]:
    v = float(value) if isinstance(value, (float, np.floating)) else int(value)
    if isinstance(v, float) and not math.isfinite(v):
        raise ValueError(f"non-finite metric value {value!r}: use na() with a reason")
    return {"value": v, "unit": unit, "status": OK, "reason": None}


def na(reason: str, unit: str) -> dict[str, Any]:
    if not reason or not str(reason).strip():
        raise ValueError("an N/A metric needs a reason")
    return {"value": None, "unit": unit, "status": NA, "reason": str(reason)}


def check_cell(key: str, cell: Mapping[str, Any]) -> None:
    """ValueError unless ``cell`` is a value or an N/A with a reason."""
    st = cell.get("status")
    if st == OK:
        v = cell.get("value")
        if v is None or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            raise ValueError(f"{key}: status OK without a finite value ({v!r})")
    elif st == NA:
        if cell.get("value") is not None:
            raise ValueError(f"{key}: N/A cell carries a value")
        if not cell.get("reason") or not str(cell["reason"]).strip():
            raise ValueError(f"{key}: N/A without a reason")
    else:
        raise ValueError(f"{key}: unknown status {st!r}")


# ------------------------------------------------------------------ primitives
def count_rising(flags: Sequence[bool]) -> int:
    """Number of False -> True transitions (a latch that starts set counts once)."""
    n, prev = 0, False
    for f in flags:
        if f and not prev:
            n += 1
        prev = bool(f)
    return n


def max_joint_gap(target: Mapping[str, float], cmd: Mapping[str, float]) -> float:
    """max |cmd[j] - target[j]| over the joints in both (0.0 if none)."""
    common = [j for j in target if j in cmd]
    return max((abs(float(cmd[j]) - float(target[j])) for j in common), default=0.0)


def stall_flags(pairs: Sequence[tuple[Mapping[str, float], Mapping[str, float]]],
                held: Sequence[bool], threshold: float = STALL_THRESHOLD_RAD) -> list[bool]:
    """Per cmd frame: the avoidance output is more than ``threshold`` from the IK
    target (max joint gap) while no HOLD / backstop hold / E-stop is active."""
    if len(pairs) != len(held):
        raise ValueError("pairs and held differ in length")
    return [max_joint_gap(t, c) > threshold and not h for (t, c), h in zip(pairs, held, strict=True)]


def percentile(values: Sequence[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def first_set(flags: Sequence[bool], frame_ids: Sequence[int]) -> int | None:
    """Frame id of the first set flag (None if never set)."""
    return next((int(k) for f, k in zip(flags, frame_ids, strict=True) if f), None)


# ------------------------------------------------------------------ section
def bench_section(
    *,
    clearances: Sequence[float | None] | None,
    collision_reason: str | None,
    backstop_held: Sequence[bool] | None,
    hold_flags: Sequence[bool],
    estop_flags: Sequence[bool],
    frame_ids: Sequence[int],
    frame_hold: Sequence[bool],
    frame_estop: Sequence[bool],
    avoid_pairs: Sequence[tuple[Mapping[str, float], Mapping[str, float]]] | None,
    avoid_held: Sequence[bool] | None,
    avoid_reason: str | None,
    step_ms: Sequence[float],
    forearm_err: Mapping[str, Any] | None,
    forearm_reason: str | None = None,
    nothing_sent_reason: str = "nothing sent",
) -> dict[str, dict[str, Any]]:
    """The ``bench`` section of metrics.json (flat keys of :data:`METRIC_KEYS`).

    ``clearances``: min capsule clearance (m) of the SENT pose on each cmd frame,
    None on a cmd frame before anything was sent (the whole list None with
    ``collision_reason`` when the robot has no collision model). A non-finite
    clearance is an error (ValueError), never dropped. No sent frame at all
    gives N/A(``nothing_sent_reason``).
    ``backstop_held``: per cmd frame, SafetyLayer.collision_held() non-empty.
    ``hold_flags`` / ``estop_flags``: operator HOLD latched / E-stopped at every
    sample (each frame and source-timeout tick), for latch counts.
    ``frame_ids`` / ``frame_hold`` / ``frame_estop``: per ``on_frame`` call the
    frame id and whether the HOLD / E-stop was latched after it (hold_frac and
    the first latched frame).
    ``avoid_pairs`` / ``avoid_held``: per cmd frame the avoidance input (IK
    target) and output, and whether any hold was active (None with
    ``avoid_reason`` when the avoidance is off). ``step_ms``: wall clock of
    every ``on_frame`` call (host). ``forearm_err``: metrics.stats() of the
    lag-tolerant A11 forearm error (deg) or None."""
    out: dict[str, dict[str, Any]] = {}
    no_cmd = "no cmd frames"

    # ---- self-collision (sent pose, capsules)
    if collision_reason is not None:
        for k, u in (("selfcol.min_clearance_m.p5", "m"), ("selfcol.min_clearance_m.min", "m"),
                     ("selfcol.penetration_frac", "ratio"), ("selfcol.backstop_hold_frac", "ratio")):
            out[k] = na(collision_reason, u)
    else:
        cl = list(clearances or [])
        bad = [i for i, x in enumerate(cl) if x is not None and not math.isfinite(float(x))]
        if bad:
            raise ValueError(f"non-finite clearance on cmd frame index(es) {bad[:10]}: "
                             "a sent pose without a finite clearance is a bug, not a value to drop")
        c = [float(x) for x in cl if x is not None]
        if not c:
            why = no_cmd if not cl else nothing_sent_reason
            out["selfcol.min_clearance_m.p5"] = na(why, "m")
            out["selfcol.min_clearance_m.min"] = na(why, "m")
            out["selfcol.penetration_frac"] = na(why, "ratio")
        else:
            out["selfcol.min_clearance_m.p5"] = ok(percentile(c, 5), "m")
            out["selfcol.min_clearance_m.min"] = ok(min(c), "m")
            out["selfcol.penetration_frac"] = ok(sum(1 for x in c if x < 0.0) / len(c), "ratio")
        bh = list(backstop_held or [])
        out["selfcol.backstop_hold_frac"] = (ok(sum(bh) / len(bh), "ratio") if bh
                                             else na(no_cmd, "ratio"))
    out["selfcol.mesh_min_distance_m"] = na(MESH_NA_REASON, "m")

    # ---- latches
    if not (len(frame_ids) == len(frame_hold) == len(frame_estop)):
        raise ValueError("frame_ids, frame_hold and frame_estop differ in length")
    out["safety.hold_events"] = ok(count_rising(hold_flags), "count")
    out["safety.estop_events"] = ok(count_rising(estop_flags), "count")
    out["safety.hold_frac"] = (ok(sum(map(bool, frame_hold)) / len(frame_hold), "ratio") if frame_hold
                               else na("no frames", "ratio"))
    for key, flags in (("safety.hold_first_frame", frame_hold), ("safety.estop_first_frame", frame_estop)):
        k0 = first_set(flags, frame_ids)
        out[key] = ok(k0, "frame") if k0 is not None else na("never latched on a frame", "frame")

    # ---- avoidance stall
    if avoid_reason is not None:
        out["avoid.stall_frac"] = na(avoid_reason, "ratio")
    elif not avoid_pairs:
        out["avoid.stall_frac"] = na(no_cmd, "ratio")
    else:
        fl = stall_flags(avoid_pairs, avoid_held or [False] * len(avoid_pairs))
        out["avoid.stall_frac"] = ok(sum(fl) / len(fl), "ratio")

    # ---- cost (host wall clock)
    if step_ms:
        out["cost.step_ms.p50"] = ok(percentile(step_ms, 50), "ms")
        out["cost.step_ms.p95"] = ok(percentile(step_ms, 95), "ms")
    else:
        out["cost.step_ms.p50"] = na("no frames", "ms")
        out["cost.step_ms.p95"] = na("no frames", "ms")

    # ---- tracking (A11 forearm error, existing metric exposed)
    fe = forearm_err or {}
    for stat in ("p95", "max"):
        k = f"tracking.forearm_err_deg.{stat}"
        v = fe.get(stat)
        if v is not None and math.isfinite(float(v)):
            out[k] = ok(float(v), "deg")
        else:
            out[k] = na(forearm_reason or "no A11 forearm samples", "deg")

    for k in METRIC_KEYS:
        check_cell(k, out[k])
    return {k: out[k] for k in METRIC_KEYS}


def deterministic_part(bench: Mapping[str, Any]) -> dict[str, Any]:
    """``bench`` without the wall-clock metrics (A2-2 comparison)."""
    return {k: v for k, v in bench.items() if not k.startswith(NONDETERMINISTIC_PREFIXES)}
