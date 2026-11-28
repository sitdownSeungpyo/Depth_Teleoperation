"""Ctrl+C shutdown test for `itu_replay --realtime` (APP_LOOP_AND_IPC.md §7 P4.5).

Starts itu_replay --realtime --publisher mock --loop N times, interrupts it at a
random time with a real console signal (Windows: CTRL_BREAK_EVENT to a new
process group, which reaches the SetConsoleCtrlHandler handler; elsewhere:
SIGINT), and checks: exit code 0, stop=requested, no E-stop (watchdog / D8 /
other) logged, and the process exited <= 1 s after the signal.

    python app_signal_test.py --itu-replay build/ninja-release/itu_replay.exe \
        --repo . [--runs 20] [--seed S]

Stdlib only.
"""

from __future__ import annotations

import argparse
import os
import random
import signal
import subprocess
import sys
import time
from pathlib import Path


def one_run(exe: Path, repo: Path, delay: float) -> list[str]:
    cmd = [
        str(exe), "--realtime", "--publisher", "mock", "--loop", "--duration", "30",
        "--config", str(repo / "config" / "default.yaml"),
        "--replay", str(repo / "tests" / "fixtures" / "arm_circle.jsonl"),
        "--log-level", "WARNING",
    ]
    kwargs: dict = {"stdout": subprocess.PIPE, "stderr": subprocess.PIPE, "text": True}
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    proc = subprocess.Popen(cmd, **kwargs)
    time.sleep(delay)
    t_sig = time.perf_counter()
    if os.name == "nt":
        proc.send_signal(signal.CTRL_BREAK_EVENT)
    else:
        proc.send_signal(signal.SIGINT)
    try:
        out, err = proc.communicate(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        out, err = proc.communicate()
        return [f"did not exit within 10 s of the signal\n{err}"]
    exit_s = time.perf_counter() - t_sig
    problems = []
    if proc.returncode != 0:
        problems.append(f"exit code {proc.returncode}")
    if "stop=requested" not in out:
        problems.append(f"summary has no stop=requested: {out.strip()!r}")
    if "E-STOP" in err or "estopped=true" in out:
        problems.append("E-stop logged")
    if "tracking loss" in err:
        problems.append("tracking-loss ramp logged")
    if exit_s > 1.0:
        problems.append(f"exit took {exit_s:.3f} s after the signal (> 1 s)")
    if problems:
        problems.append(f"stdout: {out.strip()}\nstderr: {err.strip()}")
    print(f"  delay {delay:.3f} s -> exit {proc.returncode} after {exit_s * 1e3:.0f} ms "
          f"{'OK' if not problems else 'FAIL'}")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--itu-replay", type=Path, required=True)
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--min-delay", type=float, default=0.3)
    ap.add_argument("--max-delay", type=float, default=2.0)
    a = ap.parse_args()
    seed = a.seed if a.seed is not None else random.randrange(1 << 30)
    rng = random.Random(seed)
    print(f"seed {seed}, {a.runs} runs")
    failed = 0
    for k in range(a.runs):
        problems = one_run(a.itu_replay, a.repo, rng.uniform(a.min_delay, a.max_delay))
        if problems:
            failed += 1
            print(f"run {k} FAILED:\n  " + "\n  ".join(problems))
    print(f"{a.runs - failed}/{a.runs} clean")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
