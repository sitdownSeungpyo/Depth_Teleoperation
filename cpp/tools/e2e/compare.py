"""Compare two E2E record files (run_reference.py vs itu_replay --lockstep).

Rules (APP_LOOP_AND_IPC.md §3.5, Mode A):
  * record count, i, t, stage, estopped, ramping, source_lost: exact;
  * key sets of raw / filtered / each sent[k], len(sent): exact; null only == null;
  * raw: |wrap_pi(a - b)| <= tol (1e-9);
  * filtered, sent: |a - b| <= tol, NO wrap (a 2*pi difference is a real divergence);
  * mean_conf: |a - b| <= 1e-12.
Mode N (numik) runs with ``--tol 1e-6`` (iterative DLS, §3.5); everything else
above stays as is (run_e2e.py --mode numik passes it).
On failure prints the first divergence (i, stage, field, joint, both values) and
the previous 3 records.

    python cpp/tools/e2e/compare.py ref.jsonl cpp.jsonl     # exit 0 PASS, 1 FAIL, 2 usage
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

EXACT_FIELDS = ("i", "t", "stage", "estopped", "ramping", "source_lost")


def wrap_pi(x: float) -> float:
    return math.atan2(math.sin(x), math.cos(x))


def load(path: Path | str) -> list[dict[str, Any]]:
    out = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if line.strip():
            try:
                out.append(json.loads(line))
            except ValueError as exc:
                raise ValueError(f"{path}:{n}: {exc}") from exc
    return out


def _cmp_joints(a: Any, b: Any, tol: float, wrap: bool) -> str | None:
    if a is None or b is None:
        return None if a is None and b is None else f"null mismatch: {a!r} vs {b!r}"
    if set(a) != set(b):
        return f"key sets differ: only ref {sorted(set(a) - set(b))}, only other {sorted(set(b) - set(a))}"
    for j in sorted(a):
        x, y = a[j], b[j]
        if x is None or y is None:
            if not (x is None and y is None):
                return f"joint {j}: {x!r} vs {y!r}"
            continue
        d = wrap_pi(x - y) if wrap else x - y
        if not abs(d) <= tol:
            return f"joint {j}: {x!r} vs {y!r} (|d|={abs(d):.3e} > {tol:g})"
    return None


def compare_records(
    ref: list[dict[str, Any]], other: list[dict[str, Any]],
    tol: float = 1e-9, conf_tol: float = 1e-12,
) -> tuple[bool, str]:
    def fail(k: int, what: str) -> tuple[bool, str]:
        r = ref[k] if k < len(ref) else {}
        lines = [f"FAIL at record {k} (i={r.get('i')}, stage={r.get('stage')}): {what}"]
        for p in range(max(0, k - 3), k):
            lines.append(f"  prev ref  [{p}]: {json.dumps(ref[p])}")
            lines.append(f"  prev other[{p}]: {json.dumps(other[p])}")
        if k < len(ref):
            lines.append(f"  ref  : {json.dumps(ref[k])}")
        if k < len(other):
            lines.append(f"  other: {json.dumps(other[k])}")
        return False, "\n".join(lines)

    for k in range(min(len(ref), len(other))):
        a, b = ref[k], other[k]
        for f in EXACT_FIELDS:
            if a.get(f) != b.get(f) or (f in a) != (f in b):
                return fail(k, f"{f}: {a.get(f)!r} vs {b.get(f)!r}")
        ca, cb = a.get("mean_conf"), b.get("mean_conf")
        if (ca is None) != (cb is None) or (ca is not None and not abs(ca - cb) <= conf_tol):
            return fail(k, f"mean_conf: {ca!r} vs {cb!r}")
        msg = _cmp_joints(a.get("raw"), b.get("raw"), tol, wrap=True)
        if msg:
            return fail(k, f"raw {msg}")
        msg = _cmp_joints(a.get("filtered"), b.get("filtered"), tol, wrap=False)
        if msg:
            return fail(k, f"filtered {msg}")
        sa, sb = a.get("sent") or [], b.get("sent") or []
        if len(sa) != len(sb):
            return fail(k, f"len(sent): {len(sa)} vs {len(sb)}")
        for n, (x, y) in enumerate(zip(sa, sb)):
            msg = _cmp_joints(x, y, tol, wrap=False)
            if msg:
                return fail(k, f"sent[{n}] {msg}")
    if len(ref) != len(other):
        return fail(min(len(ref), len(other)), f"record count: {len(ref)} vs {len(other)}")
    return True, f"PASS: {len(ref)} records"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Compare E2E record files (§3.5)")
    ap.add_argument("ref", type=Path)
    ap.add_argument("other", type=Path)
    ap.add_argument("--tol", type=float, default=1e-9)
    ap.add_argument("--conf-tol", type=float, default=1e-12)
    args = ap.parse_args(argv)
    try:
        ok, report = compare_records(load(args.ref), load(args.other), args.tol, args.conf_tol)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(report)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
