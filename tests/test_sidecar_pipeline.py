"""itu_sidecar.adapters / itu_sidecar.pipeline without models (cpp/docs/APP_LOOP_AND_IPC.md
§4.5, §4.10, §7 P5.4). Backends are the real tracker classes with their model
callables faked (rtmlib Body, MediaPipe landmarker), or plain fake objects; every
RESULT is validated against the wire schema (itu_sidecar.protocol).
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from itu_sidecar import adapters
from itu_sidecar import protocol as P
from itu_sidecar.connection import InFrame
from itu_sidecar.pipeline import PipelineEngine, body_kind_of, build_engine, frame_to_rgb
from itu_sidecar.protocol import MsgType as T
from tests.test_detect_2d_split import (
    H,
    W,
    _FakeLandmarker,
    _FakeRtmBody,
    _rtm_kpts,
    fake_mediapipe_module,
    make_mp,
    make_rtm,
)
from tracker.body_backend import Raw2D
from tracker.hand_backend import HandDetection
from tracker.hmr2_body_backend import Hmr2BodyBackend

REPO_ROOT = Path(__file__).resolve().parent.parent
TOKEN = "0123456789abcdef0123456789abcdef"


def _frame(fid: int, capture_ns: int | None = None, w: int = W, h: int = H) -> InFrame:
    fh = P.FrameHeader(fid, fid * 33_000_000 if capture_ns is None else capture_ns, w, h, w * 3)
    return InFrame(fh, bytes(w * h * 3), fid)


class _FakeHand:
    def __init__(self, fail: bool = False) -> None:
        self.calls: list[tuple[int, dict]] = []
        self.fail = fail
        self.started = False

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        pass

    def detect(self, rgb: Any, ts: int, wrists: dict) -> list[HandDetection]:
        self.calls.append((ts, dict(wrists)))
        if self.fail:
            raise RuntimeError("hand boom")
        lm = {0: np.zeros(3), 5: np.array([0.01, 0.02, 0.0]), 9: np.array([0.0, 0.03, 0.0]),
              17: np.array([-0.01, 0.02, float("nan")])}
        return [HandDetection(side="left", landmarks=lm, confidence=0.88)]


class _FakeHmr2(Hmr2BodyBackend):
    def __init__(self, det: Any) -> None:  # no MediaPipe helper / torch
        self.det = det

    def start(self) -> None:
        pass

    def detect(self, rgb: Any, ts: int, depth: Any = None) -> Any:
        assert depth is None
        return self.det


# ------------------------------------------------------------------ adapters


def _raw() -> Raw2D:
    return Raw2D(
        keypoints_px={"head": (10.5, 20.25), "left_wrist": (float("nan"), 3.0), "neck": (1.0, 1.0)},
        score={"head": 0.9, "left_wrist": 0.1, "neck": 0.5},
        image_wh=(W, H),
        body_bbox_xyxy=(1, 2, 300, 400),
        wrist_image_xy={"left": (0.1, 0.2), "right": (0.3, 0.4)},
    )


def test_pixel2d_adapter_schema_and_no_synthetic() -> None:
    b = adapters.body_pixel2d(_raw())
    assert b["kind"] == "pixel2d"
    assert b["keypoints"]["head"] == [10.5, 20.25]
    assert "neck" not in b["keypoints"] and "neck" not in b["confidence"]
    assert b["confidence"]["left_wrist"] == 0.1  # raw score, not gated
    assert b["bbox_xyxy"] == [1, 2, 300, 400]
    assert b["wrist_image_xy"] == {"left": [0.1, 0.2], "right": [0.3, 0.4]}
    res = adapters.result(7, 123, 1.5, b, [])
    adapters.validate(res)  # NaN -> null on the wire
    wire = P.parse_json_object(P.canonical_json(res))
    assert wire["body"]["keypoints"]["left_wrist"] == [None, 3.0]


def test_3d_adapters_drop_synthetic_per_kind() -> None:
    det = types.SimpleNamespace(
        keypoints={n: np.array([0.1, 0.2, 0.3]) for n in ("head", "neck", "torso", "left_wrist")},
        confidence={"head": 1.0, "neck": 1.0, "torso": 1.0, "left_wrist": 0.0},
        body_bbox_xyxy=None,
        wrist_image_xy={},
    )
    w = adapters.body_3d(det, "world3d_hip")
    c = adapters.body_3d(det, "camera3d_model")
    assert set(w["keypoints"]) == {"head", "left_wrist"}
    assert set(c["keypoints"]) == {"head", "neck", "left_wrist"}  # HMR2 neck is a model joint
    for b in (w, c):
        adapters.validate(adapters.result(1, 0, 0.0, b))
    with pytest.raises(ValueError):
        adapters.body_3d(det, "pixel2d")


def test_hand_adapter_and_statuses() -> None:
    h = adapters.hand(_FakeHand().detect(None, 0, {})[0])
    assert h["kind"] == "wrist_rel_3d" and h["side"] == "left"
    assert set(h["landmarks"]) == {"0", "5", "9", "17"}
    ok = adapters.result(1, 2, 3.0, adapters.body_pixel2d(_raw()), [h])
    nb = adapters.result(1, 2, 3.0, None, [h])
    er = adapters.result(1, 2, 3.0, adapters.body_pixel2d(_raw()), [h], error="x")
    assert (ok["status"], nb["status"], er["status"]) == ("ok", "no_body", "error")
    assert nb["hands"] == [] and er["body"] is None and er["hands"] == []
    for r in (ok, nb, er):
        adapters.validate(r)


def test_validate_rejects_wrong_dimension() -> None:
    b = adapters.body_pixel2d(_raw())
    b["kind"] = "world3d_hip"  # 2-value keypoints under a 3D kind
    with pytest.raises(P.IpcError):
        adapters.validate(adapters.result(1, 0, 0.0, b))


# ------------------------------------------------------------------ pipeline


def test_frame_to_rgb_honours_stride() -> None:
    w, h, stride = 3, 2, 12
    px = bytearray(stride * h)
    for y in range(h):
        for x in range(w * 3):
            px[y * stride + x] = y * 100 + x
        px[y * stride + w * 3 : (y + 1) * stride] = b"\xff" * (stride - w * 3)
    rgb = frame_to_rgb(P.FrameHeader(1, 0, w, h, stride), bytes(px))
    assert rgb.shape == (h, w, 3) and rgb.flags.writeable and rgb.flags.c_contiguous
    assert rgb[1, 2, 2] == 100 + 8 and 255 not in rgb


def test_rtmpose_engine_pixel2d_and_hand_chaining() -> None:
    hand = _FakeHand()
    eng = PipelineEngine(make_rtm(None), hand)
    assert (eng.body_kind, eng.body_backend, eng.hand_backend) == ("pixel2d", "rtmpose", "_FakeHand")
    assert eng.caps == ["hands", "wrist_xy"]
    res = eng.infer(_frame(1))
    adapters.validate(res)
    assert res["status"] == "ok" and res["body"]["kind"] == "pixel2d"
    k, s = _rtm_kpts(0)  # type: ignore[misc]
    assert res["body"]["keypoints"]["left_wrist"] == [k[9, 0], k[9, 1]]
    assert res["body"]["confidence"]["left_wrist"] == s[9]
    assert "neck" not in res["body"]["keypoints"] and "torso" not in res["body"]["keypoints"]
    # hand backend got the BODY's wrist image coords (HaMeR/MP crop seed)
    assert hand.calls[0][1] == {"left": (k[9, 0] / W, k[9, 1] / H), "right": (k[10, 0] / W, k[10, 1] / H)}
    assert res["hands"][0]["side"] == "left"


def test_no_body_skips_hands_and_timestamps_are_strictly_increasing() -> None:
    hand = _FakeHand()
    be = make_rtm(None)
    be._body = _FakeRtmBody()
    be._body.i = 18  # _rtm_kpts(18) is an empty frame
    eng = PipelineEngine(be, hand)
    r = eng.infer(_frame(1, capture_ns=5_000_000))
    assert r["status"] == "no_body" and r["body"] is None and hand.calls == []
    adapters.validate(r)
    eng.infer(_frame(2, capture_ns=5_000_000))  # same ms
    eng.infer(_frame(3, capture_ns=1_000_000))  # going back
    assert [c[0] for c in hand.calls] == [6, 7]


def test_errors_body_is_error_status_hand_is_dropped() -> None:
    be = make_rtm(None)

    def boom(_bgr: Any) -> Any:
        raise RuntimeError("cuda oom")

    be._body = boom
    r = PipelineEngine(be, None).infer(_frame(1))
    assert r["status"] == "error" and "cuda oom" in r["error"]
    adapters.validate(r)
    hand = _FakeHand(fail=True)
    eng = PipelineEngine(make_rtm(None), hand)
    r = eng.infer(_frame(2))
    assert r["status"] == "ok" and r["hands"] == [] and eng.hand_failures == 1


def test_mediapipe_world_engine_matches_detect_minus_synthetic(monkeypatch: Any) -> None:
    monkeypatch.setitem(sys.modules, "mediapipe", fake_mediapipe_module())
    eng = PipelineEngine(make_mp(True), None)
    assert eng.body_kind == "world3d_hip"
    ref = make_mp(True)
    rgb = np.zeros((H, W, 3), np.uint8)
    for i in range(12):
        res = eng.infer(_frame(i + 1, capture_ns=(1000 + 33 * i) * 1_000_000))
        adapters.validate(res)
        det = ref.detect(rgb, 1000 + 33 * i, None)
        if det is None:
            assert res["status"] == "no_body"
            continue
        want = {n: [float(x) for x in v] for n, v in det.keypoints.items() if n not in ("neck", "torso")}
        assert res["body"]["keypoints"] == want
        assert res["body"]["confidence"] == {n: c for n, c in det.confidence.items() if n in want}
    assert eng.body._landmarker.timestamps == ref._landmarker.timestamps


def test_mediapipe_without_world_is_pixel2d() -> None:
    assert body_kind_of(make_mp(False)) == "pixel2d"


def test_hmr2_engine_camera3d_model() -> None:
    det = types.SimpleNamespace(
        keypoints={"neck": np.array([0.0, -0.3, 2.0]), "torso": np.array([0.0, 0.0, 2.0]),
                   "left_wrist": np.array([0.2, 0.1, 1.8])},
        confidence={"neck": 1.0, "torso": 1.0, "left_wrist": 1.0},
        body_bbox_xyxy=(10, 20, 300, 400),
        wrist_image_xy={"left": (0.4, 0.5)},
    )
    hand = _FakeHand()
    eng = PipelineEngine(_FakeHmr2(det), hand)
    assert (eng.body_kind, eng.body_backend) == ("camera3d_model", "hmr2")
    res = eng.infer(_frame(1))
    adapters.validate(res)
    assert set(res["body"]["keypoints"]) == {"neck", "left_wrist"}
    assert res["body"]["wrist_image_xy"] == {"left": [0.4, 0.5]}
    assert hand.calls[0][1] == {"left": (0.4, 0.5)}


def test_build_engine_from_config_keys() -> None:
    cfg = {"tracker": {"realsense": {"model_asset_path": "x.task", "use_world_landmarks": True,
                                     "body_backend": "rtmpose", "rtmpose_device": "cpu",
                                     "hand_backend": "none"},
                       "pose": {"min_visibility": 0.25}}}
    e = build_engine(cfg)
    assert (e.body_backend, e.body_kind, e.hand, e.device) == ("rtmpose", "pixel2d", None, "cpu")
    assert e.body._min_visibility == 0.25
    e = build_engine(cfg, "mediapipe", "mediapipe")
    assert (e.body_backend, e.body_kind) == ("mediapipe", "world3d_hip")
    assert e.hand is None  # mediapipe hand without hand_model_asset_path -> off (app.main rule)
    with pytest.raises(ValueError):
        build_engine(cfg, "openpose")
    with pytest.raises(ValueError):
        build_engine(cfg, None, "leap")


def test_package_imports_without_ml_deps() -> None:
    code = (
        "import sys, itu_sidecar, itu_sidecar.pipeline, itu_sidecar.adapters, itu_sidecar.fake\n"
        "bad = [m for m in ('numpy', 'mediapipe', 'cv2', 'torch', 'rtmlib', 'onnxruntime',"
        " 'tracker', 'app') if m in sys.modules]\n"
        "assert not bad, bad\n"
    )
    subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, check=True)


# ------------------------------------------------------------- CLI / session


def _main(*args: str) -> int:
    from itu_sidecar.__main__ import main

    return main(["--port", "1", "--token", TOKEN, *args])


def test_cli_usage_errors() -> None:
    assert _main("--engine", "fake") == 2  # fake without --fake-from
    assert _main() == 2  # neither --fake-from nor --config
    cfg = str(REPO_ROOT / "config" / "default.yaml")
    assert _main("--config", cfg, "--fault", "slow_ms=5") == 2  # fake-only fault
    assert _main("--config", cfg, "--fake-from", "x.jsonl") == 2


def test_real_engine_load_failure_sends_fatal_error_and_exits_5(tmp_path: Path) -> None:
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        "tracker:\n  realsense:\n    model_asset_path: " + str(tmp_path / "missing.task").replace("\\", "/")
        + "\n    use_world_landmarks: true\n    hand_backend: none\n  pose:\n    min_visibility: 0.5\n",
        encoding="utf-8",
    )
    ls = socket.socket()
    ls.bind(("127.0.0.1", 0))
    ls.listen(1)
    ls.settimeout(60)  # = the C++ READY deadline (§4.6); a load under CPU load is slow
    cmd = [sys.executable, "-m", "itu_sidecar", "--port", str(ls.getsockname()[1]),
           "--config", str(cfg), "--engine", "mediapipe"]
    proc = subprocess.Popen(cmd, cwd=REPO_ROOT, env=dict(os.environ, ITU_SIDECAR_TOKEN=TOKEN),
                            stderr=subprocess.PIPE)
    try:
        conn, _ = ls.accept()
        conn.settimeout(60)

        def exact(n: int) -> bytes:
            buf = b""
            while len(buf) < n:
                chunk = conn.recv(n - len(buf))
                if not chunk:
                    raise ConnectionError("sidecar closed the connection")
                buf += chunk
            return buf

        def recv() -> P.Message:
            h = P.unpack_header(exact(P.HEADER_SIZE))
            return P.decode_payload(h, exact(h.payload_len) if h.payload_len else b"")

        hello = recv()
        assert hello.msg_type == T.HELLO
        assert hello.body["body_backend"] == "mediapipe"
        assert hello.body["body_kind"] == "world3d_hip"
        assert hello.body["hand_backend"] == "none"
        assert hello.body["caps"] == ["hands", "wrist_xy"]
        conn.sendall(P.encode_json(T.HELLO_ACK, 0, {
            "accepted": True, "major": 1, "minor": 0, "session_id": "s", "heartbeat_ms": 100,
            "image": {"w": W, "h": H, "format": "rgb8"}, "max_in_flight": 2}))
        seen = []
        while True:
            m = recv()
            seen.append(m.msg_type)
            if m.msg_type == T.ERROR:
                assert m.body["fatal"] is True and m.body["code"] == "load_failed"
            if m.msg_type == T.BYE:
                break
        assert T.ERROR in seen and T.READY not in seen
        assert proc.wait(timeout=60) == 5
        conn.close()
    finally:
        ls.close()
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        assert proc.stderr is not None
        proc.stderr.close()
