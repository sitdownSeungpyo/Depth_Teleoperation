"""gen_golden.py must pin BLAS threads to 1 before numpy is imported.

Subprocess-based: the pin is import-time and the test process already has numpy.
Only imports the script (no golden generation).
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GOLDEN_DIR = ROOT / "cpp" / "tools" / "golden"
VARS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")


def _run(code: str, env_extra: dict[str, str]) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if k not in VARS}
    env.update(env_extra)
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True, text=True, env=env, cwd=ROOT, timeout=120, check=False,
    )


_IMPORT = (
    f"import sys, os; sys.path.insert(0, r'{GOLDEN_DIR}'); import gen_golden; "
    "print(','.join(os.environ[v] for v in " + repr(VARS) + "))"
)


def test_conflicting_values_are_overridden_with_warning() -> None:
    r = _run(_IMPORT, {"OPENBLAS_NUM_THREADS": "8", "OMP_NUM_THREADS": "4"})
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip().splitlines()[-1] == "1,1,1"
    assert "OPENBLAS_NUM_THREADS='8'" in r.stderr
    assert "OMP_NUM_THREADS='4'" in r.stderr
    assert "MKL_NUM_THREADS" not in r.stderr


def test_unset_or_already_one_is_silent() -> None:
    r = _run(_IMPORT, {"OPENBLAS_NUM_THREADS": "1"})
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip().splitlines()[-1] == "1,1,1"
    assert "overriding" not in r.stderr


def test_numpy_already_imported_fails_clearly() -> None:
    r = _run("import numpy; " + _IMPORT, {})
    assert r.returncode != 0
    assert "numpy was imported before BLAS threads could be pinned" in r.stderr
