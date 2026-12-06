"""P4.2: cpp/tools/e2e — replay reader vectors, lockstep schedule vectors,
make_fixtures determinism, run_reference determinism + the §5.5 fixture
expectations (align_fail / gap / conf_dropout / operator), compare.py rules."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
E2E = REPO_ROOT / "cpp" / "tools" / "e2e"
if str(E2E) not in sys.path:
    sys.path.insert(0, str(E2E))

import compare  # noqa: E402
import make_fixtures  # noqa: E402
import replay_io  # noqa: E402
import run_reference  # noqa: E402

CONFIG = REPO_ROOT / "config" / "default.yaml"
CYCLE = 1.0 / 30.0
TIMEOUT = 2.0 * CYCLE
ALL_FIXTURES = [REPO_ROOT / "tests" / "fixtures" / n for n in ("arm_circle.jsonl", "tpose.jsonl")] + [
    make_fixtures.FIXTURE_DIR / f"{n}.jsonl" for n in make_fixtures.FIXTURES
]


@pytest.fixture(autouse=True)
def _quiet_logs(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.ERROR)


# ------------------------------------------------------------------ reader
def _parse(lines: list[str]) -> replay_io.ReplayData:
    return replay_io.parse_replay(lines)


def test_replay_vectors_file_matches_reader() -> None:
    doc = json.loads(make_fixtures.REPLAY_VECTORS.read_text(encoding="utf-8"))
    assert doc["schema"] == "itu-replay-reader" and doc["version"] == 1
    for case in doc["cases"]:
        assert make_fixtures._expect(case["lines"]) == case["expected"], case["name"]


def test_reader_rules_hand_checked() -> None:
    F = make_fixtures
    d = _parse([F.F0, F.F1, F.F2])
    assert d.header.version == 0 and d.first_ts == 1.0
    assert [(i.frame_id, i.t) for i in d.items] == [(0, 0.0), (1, 0.5), (2, 1.0)]

    for lines, code in (
        (['{"itu_replay": 2}', F.F0], "unsupported_version"),
        (['{"itu_replay": 0}', F.F0], "bad_header"),
        (['{"itu_replay": 1.0}', F.F0], "bad_header"),
        (['{"itu_replay": true}', F.F0], "bad_header"),
        (['{"itu_replay": 1, "kind": "keypoint_raw"}', F.F0], "bad_header"),
        (['{"itu_replay": 1}'], "no_frames"),
        ([], "no_frames"),
    ):
        with pytest.raises(replay_io.ReplayError) as ei:
            _parse(lines)
        assert ei.value.code == code, lines

    d = _parse([F.F0, '{"itu_replay": 1}', F.F1])  # header not first -> malformed line
    assert d.stats.malformed == 1 and d.stats.frames == 2

    d = _parse(['{"timestamp": 0.0, "keypoints": {"a": [null, 2, null]}, "confidence": {"a": null},'
                ' "gravity_up": [0, null, 1]}',
                '{"timestamp": 1.0, "keypoints": {}, "confidence": {}, "gravity_up": null}'])
    kp = d.items[0].frame.keypoints["a"]
    assert math.isnan(kp[0]) and kp[1] == 2.0 and math.isnan(kp[2])
    assert d.items[0].frame.confidence["a"] == 0.0
    assert math.isnan(d.items[0].gravity_up[1]) and d.items[1].gravity_up is None

    d = _parse([F.F1, F.F1, F.F0, F.F2])  # equal + decreasing rejected
    assert d.stats.nonmonotonic == 2 and [i.frame_id for i in d.items] == [0, 3]

    d = _parse(['{"event": "gap", "t": 0.5, "duration_s": 0.1}', F.F0,
                '{"event": "deadman", "pressed": true, "t": 1.2}', F.F0, "not json", F.F1])
    frames = [i for i in d.items if i.kind == "frame"]
    assert [f.frame_id for f in frames] == [0, 2]  # rejected F0 consumed id 1
    assert d.stats.malformed == 1 and d.stats.nonmonotonic == 1
    assert d.items[0].kind == "gap" and d.items[0].t == -0.5  # rebased by first frame

    d = _parse([F.F0, F.F1, '{"event": "reset", "pressed": true, "t": 1.5}',
                '{"event": "gap", "t": 1.5, "duration_s": 0.2}',
                '{"event": "deadman", "pressed": false, "t": 1.5}'])
    assert [i.kind for i in d.items] == ["frame", "event", "gap", "event", "frame"]
    assert d.items[1].key == "reset" and d.items[3].key == "deadman"

    d = _parse(['{"timestamp": NaN, "keypoints": {}, "confidence": {}}',
                '{"timestamp": 1e999, "keypoints": {}, "confidence": {}}', F.F0])
    assert d.stats.malformed == 2 and d.stats.frames == 1


def test_reader_sorts_keypoints_like_std_map() -> None:
    d = _parse(['{"timestamp": 0.0, "keypoints": {"b": [0, 0, 0], "a": [1, 1, 1]},'
                ' "confidence": {"b": 0.1, "a": 0.2}}'])
    assert list(d.items[0].frame.keypoints) == ["a", "b"]
    assert list(d.items[0].frame.confidence) == ["a", "b"]


# ---------------------------------------------------------------- schedule
def _check_schedule_file(path: Path) -> int:
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["schema"] == "itu-lockstep-schedule" and doc["version"] == 1
    for case in doc["cases"]:
        assert make_fixtures.schedule_trace(case) == case["trace"], case["name"]
    return len(doc["cases"])


def test_python_twin_reproduces_hand_written_cpp_schedule_vectors() -> None:
    if not make_fixtures.HAND_VECTORS.exists():
        pytest.skip("cpp/tests/vectors/schedule_vectors.json not present")
    assert _check_schedule_file(make_fixtures.HAND_VECTORS) >= 5


def test_generated_schedule_vectors_match_twin() -> None:
    assert _check_schedule_file(make_fixtures.SCHEDULE_VECTORS) >= 6


def test_schedule_tie_order_tick_then_timeout_then_item() -> None:
    case = {"cycle_dt": 0.25, "proc_delay": 0.0,
            "lines": [make_fixtures._f(0.0), {"event": "deadman", "pressed": True, "t": 0.25},
                      make_fixtures._f(0.25)]}
    calls = [(c["call"], c["t"]) for c in make_fixtures.schedule_trace(case)]
    assert calls[3:8] == [("watchdog_tick", 0.25), ("on_source_timeout", 0.25),
                          ("event", 0.25), ("item_done", 0.25), ("on_frame", 0.25)]


def test_schedule_ticks_accumulate() -> None:
    case = make_fixtures.SCHEDULE_CASES[0]
    acc, expect = 0.0, []
    while len(expect) < 9:
        acc += case["cycle_dt"]  # running sum, NOT k * cycle_dt
        expect.append(acc)
    tick_only = [c["t"] for c in make_fixtures.schedule_trace(case) if c["call"] == "on_source_timeout"]
    assert tick_only == expect[: len(tick_only)]


# ------------------------------------------------------------ make_fixtures
def test_make_fixtures_deterministic_and_committed() -> None:
    a, b = make_fixtures.outputs(), make_fixtures.outputs()
    assert a == b
    for path, data in a.items():
        assert path.read_bytes() == data, f"{path} drifted: run make_fixtures.py"
    total = sum(len(d) for p, d in a.items() if p.suffix == ".jsonl")
    assert total < 2_000_000


def test_fixture_times_avoid_tick_ties() -> None:
    for i in range(1, 400):
        t = make_fixtures.frame_time(i)
        frac = (t / CYCLE) % 1.0
        assert 0.4 <= frac <= 0.6, (i, t)


# ------------------------------------------------------------ run_reference
@pytest.mark.parametrize("fixture", ALL_FIXTURES, ids=[p.stem for p in ALL_FIXTURES])
def test_run_reference_byte_identical_twice(fixture: Path) -> None:
    def rendered() -> bytes:
        return run_reference.render(run_reference.run_reference(CONFIG, fixture, "mock"))

    h = [hashlib.sha256(rendered()).hexdigest() for _ in range(2)]
    assert h[0] == h[1]
    records = [json.loads(x) for x in rendered().decode().splitlines()]
    assert list(records[0]) == ["i", "t", "stage", "mean_conf", "raw", "filtered", "sent",
                                "estopped", "ramping", "source_lost"]
    assert [r["i"] for r in records] == list(range(len(records)))


def _run_with_ticks(fixture: str) -> tuple[list[dict[str, Any]], list[tuple[float, Any, dict]]]:
    ticks: list[tuple[float, Any, dict]] = []
    recs = run_reference.run_reference(
        CONFIG, make_fixtures.FIXTURE_DIR / fixture, "mock",
        on_tick=lambda t, r, d: ticks.append((t, r, d)),
    )
    return recs, ticks


def _last_usable_before(recs: list[dict[str, Any]], t: float) -> float:
    return max(r["t"] for r in recs if r["stage"] in ("cmd", "calib", "retarget_err") and r["t"] < t)


def _loss_window(recs, ticks, start: float, end: float):
    """(last usable frame time L, lost ticks in [start, end)) for a loss run."""
    L = _last_usable_before(recs, start)
    lost = [(t, d) for t, r, d in ticks if r is not None and L < t < end]
    return L, lost


@pytest.mark.parametrize("fixture,runs", [
    ("align_fail.jsonl", ((3.0, 4.0), (5.5, 9.0))),
    ("gap.jsonl", ((2.0, 3.0), (5.0, 8.5))),
])
def test_fixture_source_loss_thresholds(fixture: str, runs) -> None:
    recs, ticks = _run_with_ticks(fixture)

    # 1.0 s run after commands: conf-0 from >= 66.7 ms, ramp from > 0.5 s after the
    # first conf-0 update, no E-stop.
    (a0, a1), (b0, b1) = runs
    L, lost = _loss_window(recs, ticks, a0, a1 + 0.1)
    assert lost, "no source_lost tick"
    assert TIMEOUT <= lost[0][0] - L < TIMEOUT + CYCLE
    first_ramp = next(t for t, d in lost if d["ramping"])
    assert 0.5 < first_ramp - lost[0][0] <= 0.5 + CYCLE + 1e-9
    assert not any(d["estopped"] for _, d in lost)
    resumed = next(r for r in recs if r["t"] > a1 and r["stage"] == "cmd")
    assert not resumed["ramping"] and not resumed["estopped"] and resumed["source_lost"] > 0

    # 3.5 s run: E-stop at the first tick >= 3.0 s after the last usable frame.
    L2, lost2 = _loss_window(recs, ticks, b0, b1 + 0.1)
    first_estop = next(t for t, d in lost2 if d["estopped"])
    assert 3.0 <= first_estop - L2 < 3.0 + CYCLE
    assert not any(d["estopped"] for t, d in lost2 if t < first_estop)
    assert all(r["estopped"] for r in recs if r["t"] > first_estop)


def test_align_fail_short_runs_no_ramp_and_calibration_never_ramps() -> None:
    recs, ticks = _run_with_ticks("align_fail.jsonl")
    single = [r for r in recs if 1.9 < r["t"] < 2.1 and r["stage"] == "align_err"]
    assert len(single) == 1 and single[0]["sent"] == [] and single[0]["source_lost"] == 0
    # degenerate frames while calibrating (0.3-0.6 s): source_lost ticks, note_alive only
    calib_lost = [(t, d) for t, r, d in ticks if r is not None and t < 1.0]
    assert calib_lost
    assert not any(d["ramping"] or d["estopped"] for _, d in calib_lost)
    assert all(r["sent"] == [] for r in recs if r["t"] < 1.0)


def test_gap_single_missing_frame_is_not_a_loss() -> None:
    recs, ticks = _run_with_ticks("gap.jsonl")
    assert not [t for t, r, _ in ticks if r is not None and 1.4 < t < 1.6]


def test_conf_dropout_grace_then_ramp_then_recover() -> None:
    recs = run_reference.run_reference(CONFIG, make_fixtures.FIXTURE_DIR / "conf_dropout.jsonl", "mock")
    assert not any(r["ramping"] for r in recs if r["t"] < 5.0)  # 0.3 s dip: grace only
    assert any(r["ramping"] for r in recs if 5.5 < r["t"] < 7.5)
    assert not any(r["ramping"] for r in recs if r["t"] > 7.6)
    assert not any(r["estopped"] for r in recs) and sum(r["source_lost"] for r in recs) == 0


def test_operator_estop_hold_reset_refused_then_reset_and_resume() -> None:
    recs = run_reference.run_reference(CONFIG, make_fixtures.FIXTURE_DIR / "operator.jsonl", "mock")
    by_t = lambda lo, hi: [r for r in recs if lo < r["t"] < hi]  # noqa: E731
    assert all(r["sent"] == [] for r in by_t(0.0, 0.5))  # before the deadman press
    assert any(r["sent"] for r in by_t(1.2, 3.0))
    assert not any(r["estopped"] for r in by_t(0.0, 5.0))
    # the scripted estop press latches at its own event (re-review #6 item 4)
    assert next(r for r in recs if abs(r["t"] - 5.01) < 1e-9 and r["stage"] == "event")["estopped"]
    assert all(r["estopped"] for r in by_t(5.05, 7.0))   # reset at 6.01 refused (held)
    assert not any(r["estopped"] for r in by_t(7.02, 9.0))  # reset at 7.01 accepted
    # while estopped / released, output holds the last sent pose
    held = [s for r in by_t(5.05, 7.5) for s in r["sent"]]
    assert held and all(s == held[0] for s in held)
    # resume after 7.51: slew-limited from the held pose (3 rad/s x cycle)
    after = [s for r in by_t(7.51, 8.5) for s in r["sent"]]
    assert after
    step = max(abs(after[0][j] - held[-1][j]) for j in held[-1])
    assert step <= 3.0 * CYCLE * 4 + 1e-9
    assert all(r["estopped"] for r in recs if r["t"] > 9.05)


def test_nan_frame_stages_recovery_and_persistent_loss() -> None:
    recs, ticks = _run_with_ticks("nan_frame.jsonl")
    stage_at = {round(r["t"], 2): r["stage"] for r in recs if r["stage"] not in ("event", "gap")}
    assert stage_at[2.02] == "nan_hold"     # right_wrist all null (conf null)
    assert stage_at[2.52] == "align_err"    # torso NaN: no crash, align failure
    assert stage_at[3.52] == "nan_hold"     # right_elbow NaN with conf 0.9 ...
    assert stage_at[3.55] == "cmd"          # ... recovers on the very next frame
    for r in recs:  # nothing non-finite is ever sent; nan_hold sends nothing itself
        for s in r["sent"]:
            assert all(v is not None and math.isfinite(v) for v in s.values())
        if r["stage"] == "nan_hold" and r["source_lost"] == 0:
            assert r["sent"] == []
    # persistent NaN (4.0-7.5 s) is a source loss: conf-0 ramp, then E-stop at 3 s
    L, lost = _loss_window(recs, ticks, 4.0, 7.6)
    assert TIMEOUT <= lost[0][0] - L < TIMEOUT + CYCLE
    first_ramp = next(t for t, d in lost if d["ramping"])
    assert 0.5 < first_ramp - lost[0][0] <= 0.5 + CYCLE + 1e-9
    first_estop = next(t for t, d in lost if d["estopped"])
    assert 3.0 <= first_estop - L < 3.0 + CYCLE


def test_hands_wave_drives_wrist_joints() -> None:
    recs = run_reference.run_reference(CONFIG, make_fixtures.FIXTURE_DIR / "hands_wave.jsonl", "mock")
    yaws = [r["raw"]["r_wrist_yaw"] for r in recs if r["stage"] == "cmd"]
    assert max(yaws) - min(yaws) > 0.2


# ------------------------------------------------------------------ compare
def test_compare_rules() -> None:
    base = {"i": 0, "t": 0.0, "stage": "cmd", "mean_conf": 0.9, "raw": {"a": math.pi - 1e-12},
            "filtered": {"a": 1.0}, "sent": [{"a": 1.0}], "estopped": False, "ramping": False,
            "source_lost": 0}
    ok, _ = compare.compare_records([base], [dict(base)])
    assert ok
    wrapped = dict(base, raw={"a": -math.pi + 1e-12})  # 2*pi apart on raw: wrapped -> equal
    assert compare.compare_records([base], [wrapped])[0]
    assert not compare.compare_records([base], [dict(base, filtered={"a": 1.0 + 2 * math.pi})])[0]
    assert not compare.compare_records([base], [dict(base, sent=[{"a": 1.0 + 2e-9}])])[0]
    assert compare.compare_records([base], [dict(base, sent=[{"a": 1.0 + 5e-10}])])[0]
    assert not compare.compare_records([base], [dict(base, ramping=True)])[0]
    assert not compare.compare_records([base], [dict(base, mean_conf=0.9 + 1e-11)])[0]
    assert not compare.compare_records([base], [dict(base, sent=[])])[0]
    assert not compare.compare_records([base], [base, base])[0]
    ok, report = compare.compare_records([base], [dict(base, stage="calib")])
    assert not ok and "stage" in report


def test_compare_reference_against_itself(tmp_path: Path) -> None:
    p = tmp_path / "r.jsonl"
    p.write_bytes(run_reference.render(
        run_reference.run_reference(CONFIG, make_fixtures.FIXTURE_DIR / "gap.jsonl", "mock")))
    assert compare.main([str(p), str(p)]) == 0
