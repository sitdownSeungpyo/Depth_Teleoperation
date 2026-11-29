"""tools/eval_video/capture_realsense.py against a mocked pyrealsense2 (no hardware)."""

from __future__ import annotations

import ast
import json
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tools.eval_video import capture_realsense as C
from tools.eval_video.rgbd_source import TumRgbdSource, intrinsics_from

W, H, FPS = 64, 48, 30
REPO = Path(__file__).resolve().parents[1]
READ_ONLY_DEVICE_CALLS = {"get_info", "supports", "first_depth_sensor", "get_depth_scale"}


class _Strict:
    """Records every method used; anything not defined (set_option,
    hardware_reset, update firmware, ...) raises."""

    def __init__(self, calls: list[str]) -> None:
        self._calls = calls


def fake_rs(n_frames: int = 10_000, fail_after: int | None = None, devices: int = 1,
            serial: str = "123456789", ts_skew_ms: float = 0.0) -> tuple[types.ModuleType, list[str]]:
    calls: list[str] = []
    rs = types.ModuleType("pyrealsense2")
    rs.stream = types.SimpleNamespace(color="color", depth="depth")
    rs.format = types.SimpleNamespace(bgr8="bgr8", z16="z16")
    rs.camera_info = types.SimpleNamespace(name="name", serial_number="serial_number",
                                           firmware_version="firmware_version",
                                           usb_type_descriptor="usb_type_descriptor",
                                           product_line="product_line")
    info = {"name": "Intel RealSense D435I", "serial_number": serial, "firmware_version": "5.16.0.1",
            "usb_type_descriptor": "3.2", "product_line": "D400"}

    class Sensor(_Strict):
        def get_depth_scale(self) -> float:
            self._calls.append("get_depth_scale")
            return 0.001

    class Device(_Strict):
        def supports(self, key: str) -> bool:
            self._calls.append("supports")
            return True

        def get_info(self, key: str) -> str:
            self._calls.append("get_info")
            return info[key]

        def first_depth_sensor(self) -> Sensor:
            self._calls.append("first_depth_sensor")
            return Sensor(self._calls)

    class Context:
        def query_devices(self) -> list:
            return [Device(calls) for _ in range(devices)]

    class Config:
        def __init__(self) -> None:
            self.streams: list = []

        def enable_device(self, s: str) -> None:
            calls.append("enable_device")

        def enable_stream(self, *a: Any) -> None:
            calls.append("enable_stream")

    class Frame:
        def __init__(self, data: np.ndarray, ts_ms: float, fn: int) -> None:
            self.data, self.ts, self.fn = data, ts_ms, fn

        def __bool__(self) -> bool:
            return True

        def get_data(self) -> np.ndarray:
            return self.data

        def get_timestamp(self) -> float:
            return self.ts

        def get_frame_number(self) -> int:
            return self.fn

        def get_frame_timestamp_domain(self) -> str:
            return "timestamp_domain.global_time"

    class Frameset:
        def __init__(self, k: int) -> None:
            t = 1.7e12 + k * 1000.0 / FPS
            col = np.zeros((H, W, 3), np.uint8)
            col[..., 0], col[..., 1], col[..., 2] = k % 256, 7, 200  # B, G, R
            dep = np.full((H, W), 1000 + k, np.uint16)
            dep[0, 0] = 65535
            self.c, self.d = Frame(col, t, k), Frame(dep, t + ts_skew_ms, k)

        def get_color_frame(self) -> Frame:
            return self.c

        def get_depth_frame(self) -> Frame:
            return self.d

    class Intr:
        fx, fy, ppx, ppy, width, height = 61.5, 61.7, 31.9, 24.2, W, H
        model = "distortion.inverse_brown_conrady"
        coeffs = [0.0, 0.0, 0.0, 0.0, 0.0]

    class Profile:
        def get_device(self) -> Device:
            return Device(calls)

        def get_stream(self, s: str) -> Any:
            return types.SimpleNamespace(as_video_stream_profile=lambda: types.SimpleNamespace(
                get_intrinsics=lambda: Intr()))

    class Pipeline:
        def __init__(self) -> None:
            self.k = 0
            self.stopped = False

        def start(self, cfg: Config) -> Profile:
            calls.append("start")
            return Profile()

        def wait_for_frames(self, timeout_ms: int) -> Frameset:
            if (fail_after is not None and self.k >= fail_after) or self.k >= n_frames:
                raise RuntimeError(f"Frame didn't arrive within {timeout_ms}")
            self.k += 1
            return Frameset(self.k - 1)

        def stop(self) -> None:
            calls.append("stop")

    class Align:
        def __init__(self, s: str) -> None:
            assert s == "color"

        def process(self, fs: Frameset) -> Frameset:
            return fs

    rs.context, rs.config, rs.pipeline, rs.align = Context, Config, Pipeline, Align
    return rs, calls


def _run(rs: Any, out: Path, **kw: Any) -> dict:
    kw.setdefault("seconds", 1.0)
    kw.setdefault("countdown", 0.5)
    return C.capture(rs, out, fps=FPS, width=W, height=H, log=lambda s: None, **kw)


def _no_partials(parent: Path) -> bool:
    return not any(p.name.startswith(".") and ".partial-" in p.name for p in parent.iterdir())


def test_capture_writes_a_tum_sequence_the_gate_reads(tmp_path: Path) -> None:
    rs, calls = fake_rs()
    out = tmp_path / "cap"
    cam = _run(rs, out)
    assert out.is_dir() and _no_partials(tmp_path)
    assert cam["frames"] == 30  # 1 s at 30 fps after a 0.5 s countdown (15 frames discarded)
    disk = json.loads((out / "camera.json").read_text())
    assert disk["device"]["serial"] == "123456789" and disk["device"]["firmware"] == "5.16.0.1"
    assert disk["depth_scale"] == 0.001 and disk["aligned_to"] == "color"
    assert disk["intrinsics"]["fx"] == 61.5 and disk["intrinsics"]["cy"] == 24.2
    assert disk["motions"][0]["prompt"] == C.MOTIONS[0][1]
    intr = intrinsics_from("camera.json", root=out)
    assert (intr.fx, intr.fy, intr.cx, intr.cy, intr.depth_scale) == (61.5, 61.7, 31.9, 24.2, 0.001)
    src = TumRgbdSource(out, 30.0)
    seq = list(src)
    assert len(seq) == 30
    i, t, rgb, depth = seq[3]
    k = 15 + 3  # first recorded frame is fake frame 15
    assert abs(t - 3 / FPS) < 1e-6
    assert rgb.dtype == np.uint8 and tuple(rgb[5, 5]) == (200, 7, k)  # BGR on disk -> RGB
    assert depth.dtype == np.uint16 and depth[5, 5] == 1000 + k and depth[0, 0] == 65535
    assert calls.count("start") == 1 and calls[-1] == "stop"
    assert set(calls) <= READ_ONLY_DEVICE_CALLS | {"enable_device", "enable_stream", "start", "stop"}


def test_run_eval_uses_camera_json_by_default(tmp_path: Path) -> None:
    rs, _ = fake_rs()
    _run(rs, tmp_path / "cap")
    src = (REPO / "tools/eval_video/run_eval.py").read_text(encoding="utf-8")
    assert '"camera.json"' in src and "root=video" in src


def test_no_device(tmp_path: Path) -> None:
    rs, _ = fake_rs(devices=0)
    with pytest.raises(C.CaptureError) as e:
        _run(rs, tmp_path / "cap")
    assert e.value.exit_code == 3 and "no RealSense device" in str(e.value)
    assert not (tmp_path / "cap").exists() and _no_partials(tmp_path)


def test_unknown_serial(tmp_path: Path) -> None:
    rs, _ = fake_rs()
    with pytest.raises(C.CaptureError) as e:
        _run(rs, tmp_path / "cap", serial="999")
    assert e.value.exit_code == 3 and "123456789" in str(e.value)


@pytest.mark.parametrize("keep", [False, True])
def test_disconnect_mid_capture_leaves_no_capture(tmp_path: Path, keep: bool) -> None:
    rs, calls = fake_rs(fail_after=25)
    with pytest.raises(C.CaptureError) as e:
        _run(rs, tmp_path / "cap", keep_partial=keep, timeout_ms=10)
    assert e.value.exit_code == 4 and "disconnected" in str(e.value)
    assert not (tmp_path / "cap").exists()
    assert calls[-1] == "stop"
    partial = [p for p in tmp_path.iterdir() if ".partial-" in p.name]
    if keep:  # kept for inspection, but never readable as a capture
        assert len(partial) == 1 and not (partial[0] / "rgb.txt").exists()
    else:
        assert partial == []


def test_existing_out_is_never_touched(tmp_path: Path) -> None:
    out = tmp_path / "cap"
    out.mkdir()
    (out / "keep.txt").write_text("x")
    rs, _ = fake_rs()
    with pytest.raises(C.CaptureError) as e:
        _run(rs, out)
    assert e.value.exit_code == 2 and (out / "keep.txt").read_text() == "x"


def test_write_failure(tmp_path: Path, monkeypatch: Any) -> None:
    import cv2

    monkeypatch.setattr(cv2, "imwrite", lambda *a, **k: False)
    rs, _ = fake_rs()
    with pytest.raises(C.CaptureError) as e:
        _run(rs, tmp_path / "cap")
    assert e.value.exit_code == 5 and not (tmp_path / "cap").exists() and _no_partials(tmp_path)


def test_main_exit_codes(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.setitem(sys.modules, "pyrealsense2", None)  # import fails
    assert C.main(["--out", str(tmp_path / "a"), "--no-preview"]) == 2
    rs, _ = fake_rs(devices=0)
    monkeypatch.setitem(sys.modules, "pyrealsense2", rs)
    assert C.main(["--out", str(tmp_path / "a"), "--no-preview"]) == 3
    rs, _ = fake_rs()
    monkeypatch.setitem(sys.modules, "pyrealsense2", rs)
    assert C.main(["--out", str(tmp_path / "b"), "--no-preview", "--seconds", "0.5", "--countdown", "0",
                   "--width", str(W), "--height", str(H)]) == 0
    assert (tmp_path / "b" / "camera.json").is_file()


def test_schedule_and_criteria_list_agree() -> None:
    full = C.schedule(C.DEFAULT_SECONDS)
    assert len(full) == len(C.MOTIONS) and full[-1][1] == C.DEFAULT_SECONDS
    short = C.schedule(8.0)
    assert [p for *_, p in short] == [p for _, p in C.MOTIONS[:3]] and short[-1][1] == 8.0
    crit = (REPO / "tools/eval_video/CRITERIA.md").read_text(encoding="utf-8")
    for _, prompt in C.MOTIONS:
        assert prompt in crit, prompt


def test_imports_nothing_that_can_move_the_robot() -> None:
    tree = ast.parse((REPO / "tools/eval_video/capture_realsense.py").read_text(encoding="utf-8"))
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            mods.add((node.module or "").split(".")[0] if not (node.module or "").startswith("tools.eval_video")
                     else node.module)
    allowed = {"__future__", "argparse", "json", "os", "queue", "shutil", "sys", "threading", "time",
               "datetime", "pathlib", "typing", "numpy", "cv2", "pyrealsense2", "tools.eval_video.rgbd_source"}
    assert mods <= allowed, mods - allowed
    src = (REPO / "tools/eval_video/capture_realsense.py").read_text(encoding="utf-8")
    for forbidden in ("set_option", "hardware_reset", "update_firmware", "enter_update_state"):
        assert forbidden not in src.replace("sets no device option", "")


def test_camera_json_errors(tmp_path: Path, caplog: Any) -> None:
    with pytest.raises(ValueError, match="camera.json"):
        intrinsics_from("camera.json", root=tmp_path)
    (tmp_path / "camera.json").write_text(json.dumps({"intrinsics": {"fx": 0, "fy": 1, "cx": 1, "cy": 1},
                                                      "depth_scale": 0.001}))
    with pytest.raises(ValueError, match="fx"):
        intrinsics_from("camera.json", root=tmp_path)
    (tmp_path / "camera.json").write_text(json.dumps({"intrinsics": {"fx": 600, "fy": 600, "cx": 320, "cy": 240,
                                                                     "model": "brown", "coeffs": [0.1, 0, 0, 0, 0]},
                                                      "depth_scale": 0.001}))
    with caplog.at_level("WARNING"):
        assert intrinsics_from("camera.json", root=tmp_path).fx == 600
    assert "distortion" in caplog.text
