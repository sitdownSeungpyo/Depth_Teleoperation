"""Argument-only start refusals happen before anything is built or opened.

The mock tracker's replay JSONL is checked in main() (parser error) and in
run() (exception) before any tracker, publisher, serial port, camera or
safety layer exists. Everything that could reach hardware is patched to
record and fail; no port is ever opened here."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

import app.main as app_main
from publisher.dynamixel_publisher import DynamixelPublisher
from tracker.mock_tracker import MockTracker

REPO_ROOT = Path(__file__).resolve().parent.parent
UBP_CFG = REPO_ROOT / "config" / "ubp.yaml"
FIXTURE = REPO_ROOT / "tests" / "fixtures" / "tpose.jsonl"


class Reached(Exception):
    """A builder was reached (only expected for valid invocations)."""


@pytest.fixture
def built(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Every builder / device entry point records its name and raises."""
    calls: list[str] = []

    def recorder(name: str) -> Any:
        def fn(*a: Any, **k: Any) -> Any:
            calls.append(name)
            raise Reached(name)
        return fn

    for name in ("_build_tracker", "_build_publisher", "_build_safety", "_run_jog_scripted"):
        monkeypatch.setattr(app_main, name, recorder(name))
    monkeypatch.setattr(DynamixelPublisher, "__init__", recorder("DynamixelPublisher.__init__"))
    monkeypatch.setattr(DynamixelPublisher, "_open", recorder("DynamixelPublisher._open"))
    monkeypatch.setattr(DynamixelPublisher, "start", recorder("DynamixelPublisher.start"))
    monkeypatch.setattr(MockTracker, "__init__", recorder("MockTracker.__init__"))
    monkeypatch.setattr(app_main.SafetyLayer, "__init__", recorder("SafetyLayer.__init__"))
    monkeypatch.setattr(app_main.PynputHotkey, "__init__", recorder("PynputHotkey.__init__"))
    try:
        import serial  # pyserial, if installed: no port may be opened
    except ImportError:
        pass
    else:
        monkeypatch.setattr(serial, "Serial", recorder("serial.Serial"))
    try:
        import dynamixel_sdk
    except ImportError:
        pass
    else:
        monkeypatch.setattr(dynamixel_sdk, "PortHandler", recorder("dynamixel_sdk.PortHandler"))
    # check_deadman_policy (unchanged, runs first in run()) must pass on this PC.
    monkeypatch.setattr(app_main, "key_state_supported", lambda: True)
    monkeypatch.setattr(app_main, "platform_remote_session", lambda: False)
    return calls


def _bad_replays(tmp_path: Path) -> dict[str, list[str]]:
    """argv fragments for every missing replay: none, empty, directory,
    nonexistent, 0-byte file."""
    empty = tmp_path / "empty.jsonl"
    empty.write_bytes(b"")
    return {
        "none": [],
        "empty-string": ["--replay", ""],
        "directory": ["--replay", str(tmp_path)],
        "cwd": ["--replay", "."],
        "nonexistent": ["--replay", str(tmp_path / "nope.jsonl")],
        "zero-byte": ["--replay", str(empty)],
        "blank-lines": ["--replay", str(_blank_file(tmp_path))],
    }


def _blank_file(tmp_path: Path) -> Path:
    blank = tmp_path / "blank.jsonl"
    blank.write_bytes(b"\n  \r\n\t\n\n")
    return blank


HW = ["--publisher", "dynamixel", "--deadman"]
SIM = ["--publisher", "mock", "--allow-no-deadman"]


@pytest.mark.parametrize("pub", [HW, SIM], ids=["dynamixel", "mock"])
@pytest.mark.parametrize("tracker", [[], ["--tracker", "mock"]], ids=["implicit", "explicit"])
def test_cli_refuses_missing_replay_before_anything_is_built(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path,
    built: list[str], pub: list[str], tracker: list[str],
) -> None:
    run_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(app_main, "run", lambda **k: run_calls.append(k))
    for case, replay in _bad_replays(tmp_path).items():
        monkeypatch.setattr(sys, "argv", ["main", "--config", str(UBP_CFG), *tracker, *pub,
                                          *replay])
        with pytest.raises(SystemExit) as ei:
            app_main.main()
        assert ei.value.code == 2, case
        assert "mock tracker requires --replay" in capsys.readouterr().err, case
        assert run_calls == [], case
        assert built == [], case


def test_cli_missing_replay_with_real_run_builds_nothing(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], built: list[str],
) -> None:
    """The reported invocation, with the real run() in place: parser error, no builder."""
    monkeypatch.setattr(sys, "argv", ["main", "--config", str(UBP_CFG), *HW])
    with pytest.raises(SystemExit) as ei:
        app_main.main()
    assert ei.value.code == 2
    assert "mock tracker requires --replay" in capsys.readouterr().err
    assert built == []


@pytest.mark.parametrize("publisher", ["dynamixel", "mock"])
@pytest.mark.parametrize("tracker_kind", [None, "mock"])
def test_run_refuses_missing_replay_before_anything_is_built(
    tmp_path: Path, built: list[str], publisher: str, tracker_kind: str | None,
) -> None:
    empty = tmp_path / "empty.jsonl"
    empty.write_bytes(b"")
    # Path() is what Path("") and Path(".") both construct (the original defect).
    for replay in (None, Path(), tmp_path, tmp_path / "nope.jsonl", empty,
                   _blank_file(tmp_path)):
        with pytest.raises(FileNotFoundError, match="mock tracker requires --replay"):
            app_main.run(UBP_CFG, tracker_kind, publisher, replay=replay,
                         require_deadman=True)
        assert built == [], replay


def test_valid_replay_still_reaches_the_builders(
    monkeypatch: pytest.MonkeyPatch, built: list[str],
) -> None:
    with pytest.raises(Reached):
        app_main.run(UBP_CFG, None, "dynamixel", replay=FIXTURE, require_deadman=True)
    assert built == ["_build_tracker"]
    got: dict[str, Any] = {}
    monkeypatch.setattr(app_main, "run", lambda **k: got.update(k))
    monkeypatch.setattr(sys, "argv", ["main", "--config", str(UBP_CFG), *HW, "--replay",
                                      str(FIXTURE)])
    app_main.main()
    assert got["tracker_kind"] == "mock" and got["replay"] == FIXTURE


def test_scripted_jog_needs_no_replay(
    monkeypatch: pytest.MonkeyPatch, built: list[str],
) -> None:
    """--dxl-jog-scripted builds no tracker, so no replay is required (unchanged)."""
    with pytest.raises(Reached):
        app_main.run(UBP_CFG, "mock", "dynamixel", require_deadman=True, dxl_jog="r_elbow",
                     dxl_jog_scripted=True)
    assert built == ["_build_publisher"]
    got: dict[str, Any] = {}
    monkeypatch.setattr(app_main, "run", lambda **k: got.update(k))
    monkeypatch.setattr(sys, "argv", ["main", "--config", str(UBP_CFG), *HW, "--dxl-jog",
                                      "r_elbow", "--dxl-jog-scripted"])
    app_main.main()
    assert got["dxl_jog_scripted"] is True and got["replay"] is None


def test_mock_replay_path_falls_back_to_config(tmp_path: Path) -> None:
    cfg: dict[str, Any] = {"tracker": {"mock": {"jsonl_path": str(FIXTURE)}}}
    assert app_main.mock_replay_path(cfg, None) == FIXTURE
    assert app_main.mock_replay_path(cfg, FIXTURE) == FIXTURE
    for bad in ("", None, str(tmp_path), str(tmp_path / "nope.jsonl")):
        with pytest.raises(FileNotFoundError, match="mock tracker requires --replay"):
            app_main.mock_replay_path({"tracker": {"mock": {"jsonl_path": bad}}}, None)
    for cfg_bad in ({}, {"tracker": None}, {"tracker": {"mock": None}}):
        with pytest.raises(FileNotFoundError, match="mock tracker requires --replay"):
            app_main.mock_replay_path(cfg_bad, None)


def test_has_nonblank_line_reads_a_bounded_prefix(tmp_path: Path) -> None:
    f = tmp_path / "late.jsonl"
    f.write_bytes(b"\n" * 100 + b"{}\n")
    assert app_main._has_nonblank_line(f)
    assert not app_main._has_nonblank_line(f, limit=100)  # content past the bound
    f.write_bytes(b" \n" * 10)
    assert not app_main._has_nonblank_line(f)


# Malformed tracker.mock config: a ValueError in run(), a parser error in main().
MALFORMED_MOCK_CFGS = {
    "jsonl_path-int": {"mock": {"jsonl_path": 5, "loop": True}},
    "jsonl_path-list": {"mock": {"jsonl_path": ["a.jsonl"], "loop": True}},
    "mock-scalar": {"mock": 3},
    "mock-list": {"mock": ["x"]},
}


def _malformed_cfg(monkeypatch: pytest.MonkeyPatch, mock_part: dict[str, Any]) -> None:
    real_cfg = app_main._load_config(UBP_CFG)
    tracker_cfg = {**real_cfg["tracker"], **mock_part}
    monkeypatch.setattr(app_main, "_load_config", lambda _p: {**real_cfg, "tracker": tracker_cfg})


@pytest.mark.parametrize("case", sorted(MALFORMED_MOCK_CFGS))
def test_malformed_mock_config_refused_before_anything_is_built(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], built: list[str],
    case: str,
) -> None:
    _malformed_cfg(monkeypatch, MALFORMED_MOCK_CFGS[case])
    with pytest.raises(ValueError, match="tracker.mock must be a mapping|must be a path string"):
        app_main.run(UBP_CFG, "mock", "dynamixel", require_deadman=True)
    assert built == []
    run_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(app_main, "run", lambda **k: run_calls.append(k))
    monkeypatch.setattr(sys, "argv", ["main", "--config", str(UBP_CFG), "--tracker", "mock",
                                      *HW])
    with pytest.raises(SystemExit) as ei:
        app_main.main()
    assert ei.value.code == 2
    err = capsys.readouterr().err
    assert "tracker.mock must be a mapping" in err or "must be a path string" in err
    assert run_calls == [] and built == []


def test_malformed_tracker_section_is_a_value_error() -> None:
    for cfg_bad in ({"tracker": 7}, {"tracker": ["mock"]}):
        with pytest.raises(ValueError, match="tracker.mock must be a mapping"):
            app_main.mock_replay_path(cfg_bad, None)
