"""Cross-robot benchmark result table (docs/EXTENSION_SPEC.md WP2 §3).

    python tools/eval_video/bench_table.py --runs OUT/runs --out bench.md bench.csv [--json bench.json] \\
        [--robots upperbody_sim,g1,...]

Reads every ``bench.json`` under the ``--runs`` directories (bench_run.py
replay output). Rows: EVERY robot of ``--robots`` (default: all of
bench_run.BENCH_ROBOTS, in that order), a robot without a run shown with
``N/A(not run)`` cells rather than left out; columns: clip x
metric. A missing value is ``N/A(<reason>)`` in Markdown and an empty value with
``status`` NA plus the reason in CSV / JSON, never 0, blank or PASS; a metric
without a value AND without a reason is an error. All robots of one clip must
have replayed the same tracker output (same ``frames_sha256``), else error.

The output is a pure function of the inputs (no timestamps, sorted order):
the same runs give byte-identical files.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.eval_video import bench_metrics as BM  # noqa: E402

CLIPS_FILE = HERE / "clips.json"
# Same order as bench_run.BENCH_ROBOTS (kept here so the table needs no mujoco import).
ROBOT_ORDER = ("upperbody_sim", "g1", "booster_t1", "apollo", "talos")
EXCLUDED = {"ubp"}
NOT_RUN = "not run"
SIM_NOTE = "simulation / host only (mock publisher, no hardware; not verified on a real robot)"
SAMPLE_NOTE = ("public clips are a small sample: an existence check, not a statistical "
               "comparison (README.md)")
COST_NOTE = ("cost.step_ms.* is eval-harness wall clock of TeleopStep.on_frame on the host below, "
             "including run_eval's IK residual instrumentation and the bench recorder: "
             "not the production step cost")
LATCH_NOTE = ("offline replay has no deadman hotkey, so SafetyLayer ignores the operator HOLD "
              "(safety.hold_* are 0 / N/A by construction) and an E-stop never clears "
              "(safety.estop_events saturates at 1; see safety.estop_first_frame)")


def load_runs(dirs: list[Path]) -> list[dict[str, Any]]:
    recs = []
    for d in dirs:
        d = Path(d)
        files = [d / "bench.json"] if (d / "bench.json").is_file() else sorted(d.rglob("bench.json"))
        for f in files:
            data = json.loads(f.read_text(encoding="utf-8"))
            if "meta" in data and "bench" in data:  # skip a table's own bench.json
                recs.append(data)
    if not recs:
        raise ValueError(f"no bench.json under {', '.join(str(d) for d in dirs)}")
    return recs


def _fmt(v: Any) -> str:
    if isinstance(v, bool):
        raise ValueError("boolean metric value")
    if isinstance(v, int):
        return str(v)
    return format(float(v), ".4g")


def _cell_md(cell: dict[str, Any]) -> str:
    if cell["status"] == BM.NA:
        return f"N/A({cell['reason']})"
    return _fmt(cell["value"])


def build(records: list[dict[str, Any]], clips_file: Path = CLIPS_FILE,
          robots: tuple[str, ...] | list[str] = ROBOT_ORDER) -> tuple[str, str, str]:
    """(markdown, csv, json) of ``records`` (bench.json contents); one row per
    robot of ``robots`` (table order kept), with or without a run."""
    for rb in robots:
        if rb in EXCLUDED:
            raise ValueError(f"robot {rb!r} is excluded from the benchmark")
        if rb not in ROBOT_ORDER:
            raise ValueError(f"unknown robot {rb!r}")
    robots = [x for x in ROBOT_ORDER if x in robots]
    by: dict[tuple[str, str], dict[str, Any]] = {}
    for r in records:
        m = r["meta"]
        robot, clip = m["robot"], m["clip"]
        if robot in EXCLUDED:
            raise ValueError(f"robot {robot!r} is excluded from the benchmark")
        if robot not in robots:
            raise ValueError(f"robot {robot!r} has a run but is not in the table's robots {robots}")
        if (robot, clip) in by:
            raise ValueError(f"two runs of {robot} on {clip}")
        for k in BM.METRIC_KEYS:
            if k not in r["bench"]:
                raise ValueError(f"{robot}/{clip}: metric {k} missing (no value, no reason)")
            BM.check_cell(f"{robot}/{clip}/{k}", r["bench"][k])
        by[(robot, clip)] = r
    clips = sorted({c for _, c in by})
    frames_sha: dict[str, str] = {}
    for clip in clips:
        shas = {by[(rb, clip)]["meta"]["tracker_cache"]["frames_sha256"] for rb in robots if (rb, clip) in by}
        if len(shas) != 1:
            raise ValueError(f"{clip}: robots replayed different tracker outputs {sorted(shas)}")
        frames_sha[clip] = shas.pop()

    cells: list[dict[str, Any]] = []
    for rb in robots:
        for clip in clips:
            r = by.get((rb, clip))
            for k in BM.METRIC_KEYS:
                c = r["bench"][k] if r else {"value": None, "unit": "", "status": BM.NA, "reason": NOT_RUN}
                cells.append({"robot": rb, "clip": clip, "metric": k, "value": c["value"],
                              "unit": c["unit"], "status": c["status"], "reason": c["reason"]})

    metas = [by[k]["meta"] for k in sorted(by)]
    heads = sorted({(m["git"].get("head") or "?") for m in metas})
    diffs = sorted({(m["git"].get("pipeline_diff_sha256") or "?") for m in metas})
    hosts = sorted({json.dumps(m["host"], sort_keys=True) for m in metas})
    clip_meta = json.loads(Path(clips_file).read_text(encoding="utf-8"))

    # ---- markdown
    L = ["# Cross-robot retargeting benchmark", "",
         f"**{SIM_NOTE}.**", "", f"Caution: {SAMPLE_NOTE}.", "",
         f"- commit: {', '.join(h[:12] for h in heads)}; pipeline diff sha256 {', '.join(d[:16] for d in diffs)}",
         f"- {COST_NOTE}", f"- {LATCH_NOTE}"]
    for h in hosts:
        L.append(f"- host: `{h}`")
    L.append("- mode: Mode N (numik) for every robot; publisher: mock (no device opened)")
    for clip in clips:
        m0 = next(by[(rb, clip)]["meta"] for rb in robots if (rb, clip) in by)
        tc = m0["tracker_cache"]
        pinned = "" if m0.get("clip_sha256_pinned") else " (not pinned in clips.json)"
        capped = f" (capped at --max-frames {tc['max_frames']})" if tc["max_frames"] else ""
        L.append(f"- clip `{clip}`: sha256 {m0['clip_sha256']}{pinned}; "
                 f"{tc['n_frames']} frames @ {_fmt(tc['target_fps'])} fps{capped}; "
                 f"tracker {tc['fingerprint']['body_backend']}/{tc['fingerprint']['hand_backend']}, "
                 f"tracker output frames_sha256 {frames_sha[clip]} (all robots)")
    for rb in robots:
        m0 = next((by[(rb, c)]["meta"] for c in clips if (rb, c) in by), None)
        if m0 is None:
            L.append(f"- robot `{rb}`: {NOT_RUN}")
            continue
        counts = "; ".join(f"{c}: {by[(rb, c)]['meta']['cmd_frames']} cmd / "
                           f"{by[(rb, c)]['meta'].get('sent_frames', '?')} sent frames"
                           for c in clips if (rb, c) in by)
        L.append(f"- robot `{rb}`: config `{m0['config']}` sha256 {m0['config_sha256'][:16]}, "
                 f"IK model {m0['command_model']}; {counts}")
    L.append(f"- avoid.stall_frac: cmd frames where the avoidance output is > "
             f"{BM.STALL_THRESHOLD_RAD} rad (max joint gap) from the IK target with no HOLD / "
             f"backstop hold / E-stop active; all new metrics are INFO (A1-A11 gate unchanged)")
    L.append("- denominators: selfcol.min_clearance_m.* / penetration_frac over sent frames; "
             "backstop_hold_frac / avoid.stall_frac over cmd frames; safety.hold_frac over all frames")
    L += ["", "| robot | " + " | ".join(f"{c}<br>{k}" for c in clips for k in BM.METRIC_KEYS) + " |",
          "|---|" + "---|" * (len(clips) * len(BM.METRIC_KEYS))]
    idx = {(c["robot"], c["clip"], c["metric"]): c for c in cells}
    for rb in robots:
        L.append(f"| {rb} | " + " | ".join(_cell_md(idx[(rb, c, k)]) for c in clips for k in BM.METRIC_KEYS) + " |")
    L += ["", "## Clips", ""]
    for clip in clips:
        e = clip_meta.get(clip, {})
        L.append(f"- `{clip}`: {e.get('source_url', '?')} - license {e.get('license', '?')}, "
                 f"author {e.get('author', '?')}")
    md = "\n".join(L) + "\n"

    # ---- csv (value empty and status NA for N/A)
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["robot", "clip", "metric", "value", "unit", "status", "reason"])
    for c in cells:
        w.writerow([c["robot"], c["clip"], c["metric"], "" if c["value"] is None else _fmt(c["value"]),
                    c["unit"], c["status"], c["reason"] or ""])

    js = json.dumps({"note": SIM_NOTE, "sample_note": SAMPLE_NOTE, "cost_note": COST_NOTE,
                     "latch_note": LATCH_NOTE, "commits": heads,
                     "pipeline_diff_sha256": diffs, "hosts": [json.loads(h) for h in hosts],
                     "tracker_frames_sha256": frames_sha, "robots": robots, "clips": clips,
                     "metrics": list(BM.METRIC_KEYS), "cells": cells}, indent=2, sort_keys=True) + "\n"
    return md, buf.getvalue(), js


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Cross-robot benchmark table (Markdown + CSV [+ JSON])")
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, nargs=2, required=True, metavar=("BENCH_MD", "BENCH_CSV"))
    ap.add_argument("--json", type=Path)
    ap.add_argument("--robots", default=",".join(ROBOT_ORDER),
                    help="table rows (default: every benchmark robot; one without a run is N/A(not run))")
    args = ap.parse_args(argv)
    md, csv_text, js = build(load_runs(args.runs),
                             robots=[x.strip() for x in args.robots.split(",") if x.strip()])
    write_outputs(md, csv_text, js, args.out[0], args.out[1], args.json)
    print(f"{args.out[0]}, {args.out[1]}" + (f", {args.json}" if args.json else ""))
    return 0


def write_outputs(md: str, csv_text: str, js: str, md_path: Path, csv_path: Path,
                  json_path: Path | None = None) -> None:
    """LF line ends on every OS (byte-identical files for identical runs)."""
    md_path.write_text(md, encoding="utf-8", newline="")
    csv_path.write_text(csv_text, encoding="utf-8", newline="")
    if json_path is not None:
        json_path.write_text(js, encoding="utf-8", newline="")


if __name__ == "__main__":
    sys.exit(main())
