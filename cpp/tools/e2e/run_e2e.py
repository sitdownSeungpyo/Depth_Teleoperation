"""E2E equivalence runner: Python reference vs C++ itu_replay (APP_LOOP_AND_IPC.md §3).

For every case it runs, as separate processes,

    python cpp/tools/e2e/run_reference.py --config C --replay R --out <work>/X.ref.jsonl [flags]
    itu_replay --lockstep            --config C --replay R --out <work>/X.cpp.jsonl [flags]
    python cpp/tools/e2e/compare.py <work>/X.ref.jsonl <work>/X.cpp.jsonl

and requires compare.py to PASS (§3.5: raw wrapped / filtered + sent unwrapped at
1e-9, stage / estopped / ramping / source_lost exact). It also prints the max
differences actually seen and whether the two files are byte-identical.

    python cpp/tools/e2e/run_e2e.py --itu-replay cpp/build/ninja-release/itu_replay.exe
        [--fixture arm_circle ...] [--suite fixtures|variants|all] [--work-dir DIR]
        [--mode numik]

``--mode numik`` (Mode N, itu_replay built with ITU_BUILD_NUMIK) runs each
fixture on ubp.yaml (default.yaml has no ``robot:`` section) with
``--mode numik`` on both sides and compares joint values at 1e-6 (iterative
DLS, golden tolerance; §3.5) — stage / estopped / ramping / source_lost stay
exact. ``--suite`` does not apply to it.

Exit 0 when every case passes, 1 on any failure, 2 on usage errors. Used by
ctest (cpp/tests/CMakeLists.txt, tests e2e_*). Does not change run_reference.py
or compare.py semantics: it only drives them.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]

FIXTURES = {
    "arm_circle": REPO_ROOT / "tests" / "fixtures" / "arm_circle.jsonl",
    "tpose": REPO_ROOT / "tests" / "fixtures" / "tpose.jsonl",
    **{n: HERE / "fixtures" / f"{n}.jsonl"
       for n in ("hands_wave", "conf_dropout", "align_fail", "nan_frame", "gap", "operator")},
}
# default.yaml = the §3.2 reference config; ubp.yaml additionally exercises
# output_gain, keypoint_smoother params, a config gravity_up and 14-DOF safe_pose.
CONFIGS = ("default", "ubp")
# Mode N subset (ctest e2e.numik.<fixture>); needs config.robot -> ubp only.
NUMIK_FIXTURES = ("arm_circle", "tpose", "hands_wave", "conf_dropout", "gap", "operator",
                  "nan_frame", "align_fail")
NUMIK_TOL = 1e-6


@dataclass
class Case:
    name: str
    fixture: str
    config: str
    flags: list[str] = field(default_factory=list)
    tol: float = 1e-9  # compare.py --tol (joint values)


def fixture_cases(fixtures: list[str]) -> list[Case]:
    return [Case(f"{f}@{c}", f, c) for f in fixtures for c in CONFIGS]


def numik_cases(fixtures: list[str]) -> list[Case]:
    return [Case(f"{f}@ubp+numik", f, "ubp", ["--mode", "numik"], NUMIK_TOL) for f in fixtures]


VARIANT_CASES = [
    # require_reference=True (non-sim publisher) with zero pose feedback.
    Case("operator@default+udp+feedback0", "operator", "default",
         ["--publisher-kind", "udp", "--feedback", "zeros"]),
    Case("arm_circle@default+udp(no feedback)", "arm_circle", "default", ["--publisher-kind", "udp"]),
    # Scripted deadman without events: never held -> nothing sent.
    Case("tpose@default+deadman-script", "tpose", "default", ["--deadman-script"]),
    # proc_delay shifts `now` for filter / safety but not the record t.
    Case("hands_wave@ubp+proc-delay", "hands_wave", "ubp", ["--proc-delay", "0.004"]),
    Case("gap@ubp+proc-delay", "gap", "ubp", ["--proc-delay", "0.02"]),
]


def wrap_pi(x: float) -> float:
    return math.atan2(math.sin(x), math.cos(x))


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def max_diffs(ref: list[dict], other: list[dict]) -> dict[str, float]:
    out = {"raw": 0.0, "filtered": 0.0, "sent": 0.0, "mean_conf": 0.0}

    def joints(a: dict | None, b: dict | None, key: str, wrap: bool) -> None:
        if not a or not b:
            return
        for j in a.keys() & b.keys():
            x, y = a[j], b[j]
            if x is None or y is None:
                continue
            d = abs(wrap_pi(x - y) if wrap else x - y)
            out[key] = max(out[key], d)

    for a, b in zip(ref, other):
        out["mean_conf"] = max(out["mean_conf"], abs(a["mean_conf"] - b["mean_conf"]))
        joints(a["raw"], b["raw"], "raw", True)
        joints(a["filtered"], b["filtered"], "filtered", False)
        for x, y in zip(a["sent"], b["sent"]):
            joints(x, y, "sent", False)
    return out


def run(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, cwd=REPO_ROOT)


def run_case(case: Case, itu_replay: Path, work: Path) -> bool:
    cfg = REPO_ROOT / "config" / f"{case.config}.yaml"
    replay = FIXTURES[case.fixture]
    stem = case.name.replace("@", "_").replace("+", "_").replace("(", "_").replace(")", "")
    stem = stem.replace(" ", "_")
    ref, cpp = work / f"{stem}.ref.jsonl", work / f"{stem}.cpp.jsonl"
    common = ["--config", str(cfg), "--replay", str(replay)]
    steps = [
        ("run_reference", [sys.executable, str(HERE / "run_reference.py"), *common,
                           "--out", str(ref), *case.flags]),
        ("itu_replay", [str(itu_replay), "--lockstep", *common, "--out", str(cpp), *case.flags]),
    ]
    for what, cmd in steps:
        p = run(cmd)
        if p.returncode != 0:
            print(f"FAIL {case.name}: {what} exit {p.returncode}\n{p.stdout}{p.stderr}")
            return False
    p = run([sys.executable, str(HERE / "compare.py"), str(ref), str(cpp), "--tol", repr(case.tol)])
    report = (p.stdout + p.stderr).strip()
    a, b = load(ref), load(cpp)
    d = max_diffs(a, b)
    same = ref.read_bytes() == cpp.read_bytes()
    stages: dict[str, int] = {}
    for r in a:
        stages[r["stage"]] = stages.get(r["stage"], 0) + 1
    n_sent = sum(len(r["sent"]) for r in a)
    status = "PASS" if p.returncode == 0 else "FAIL"
    print(f"{status} {case.name}: records={len(a)} sent={n_sent} "
          f"estopped_end={a[-1]['estopped'] if a else None} "
          f"max|raw|={d['raw']:.3g} max|filtered|={d['filtered']:.3g} max|sent|={d['sent']:.3g} "
          f"max|mean_conf|={d['mean_conf']:.3g} byte_identical={same} stages={stages}")
    if p.returncode != 0:
        print(report)
    return p.returncode == 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="E2E: run_reference.py vs itu_replay + compare.py")
    ap.add_argument("--itu-replay", type=Path, required=True)
    ap.add_argument("--fixture", action="append", choices=sorted(FIXTURES))
    ap.add_argument("--suite", choices=("fixtures", "variants", "all"), default=None)
    ap.add_argument("--work-dir", type=Path, default=None)
    ap.add_argument("--mode", choices=("analytic", "numik"), default="analytic")
    args = ap.parse_args(argv)
    if not args.itu_replay.is_file():
        print(f"error: itu_replay not found: {args.itu_replay}", file=sys.stderr)
        return 2
    try:
        import numpy  # noqa: F401
        import yaml  # noqa: F401
    except ImportError as exc:
        print(f"error: {sys.executable} cannot run the Python reference: {exc}", file=sys.stderr)
        return 2

    cases: list[Case] = []
    suite = args.suite or ("fixtures" if args.fixture else "all")
    if args.mode == "numik":
        cases += numik_cases(args.fixture or list(NUMIK_FIXTURES))
    else:
        if suite in ("fixtures", "all"):
            cases += fixture_cases(args.fixture or list(FIXTURES))
        if suite in ("variants", "all"):
            cases += VARIANT_CASES

    with tempfile.TemporaryDirectory(prefix="itu_e2e_") as tmp:
        work = args.work_dir or Path(tmp)
        work.mkdir(parents=True, exist_ok=True)
        results = [run_case(c, args.itu_replay.resolve(), work) for c in cases]
    failed = results.count(False)
    print(f"{len(results) - failed}/{len(results)} E2E cases PASS")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
