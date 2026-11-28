"""detect() == detect_2d() + lift() with the REAL models (cpp/docs/APP_LOOP_AND_IPC.md §7 P5.4).

Skipped unless the model and its dependency are present (no downloads here):

  * frames: ``ITU_TEST_PERSON_IMAGE`` = an image with one fully visible person
    (any size; letterboxed to 640x480 and shifted a few px per frame) + cv2.
  * MediaPipe: ``mediapipe`` + a PoseLandmarker ``.task`` from
    ``ITU_TEST_POSE_MODEL`` or ``models/pose_landmarker_{lite,full,heavy}.task``.
  * RTMPose: ``rtmlib`` + ``onnxruntime`` + the ONNX models of
    ``ITU_TEST_RTMPOSE_MODE`` (default ``lightweight``) already in rtmlib's cache
    (``$TORCH_HOME/hub/checkpoints``, default ``~/.cache/rtmlib/hub/checkpoints``).
    Runs on CPU.

Method: backend A runs ``detect()`` on the live model while a wrapper records
every raw model output; backend B (same config) gets those outputs replayed and
runs ``detect_2d()`` + ``lift()``. The BodyDetections must be identical (float ==),
so the split is checked on real model outputs (real landmark objects, real
score / visibility distributions) without depending on model determinism. The
comparison against the PRE-refactor code is ``tests/test_detect_2d_split.py``
(model-free golden).
"""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests.test_detect_2d_split import H, W, _deproject, _depth, det_to_json

REPO_ROOT = Path(__file__).resolve().parent.parent
N_FRAMES = 15


def _frames() -> list[np.ndarray]:
    path = os.environ.get("ITU_TEST_PERSON_IMAGE")
    if not path or not Path(path).is_file():
        pytest.skip("no test image: set ITU_TEST_PERSON_IMAGE to an image with one person")
    cv2 = pytest.importorskip("cv2", reason="opencv-python not installed")
    bgr = cv2.imread(path)
    if bgr is None:
        pytest.skip(f"cv2 cannot read {path}")
    s = min(W / bgr.shape[1], H / bgr.shape[0]) * 0.9
    small = cv2.resize(bgr, (int(bgr.shape[1] * s), int(bgr.shape[0] * s)))
    out = []
    for i in range(N_FRAMES):
        canvas = np.full((H, W, 3), 90, np.uint8)
        x0 = (W - small.shape[1]) // 2 - 3 * N_FRAMES // 2 + 3 * i
        y0 = (H - small.shape[0]) // 2
        canvas[y0 : y0 + small.shape[0], x0 : x0 + small.shape[1]] = small
        out.append(np.ascontiguousarray(canvas[..., ::-1]))  # RGB, as the tracker hands it
    return out


class _Recorder:
    """Wraps a model object/callable; records each raw output (deep copy)."""

    def __init__(self, inner: Any, method: str | None) -> None:
        self.inner, self.method, self.log = inner, method, []

    def _rec(self, out: Any) -> Any:
        self.log.append(copy.deepcopy(out))
        return out

    def __call__(self, *a: Any) -> Any:
        return self._rec(self.inner(*a))

    def detect_for_video(self, *a: Any) -> Any:
        return self._rec(self.inner.detect_for_video(*a))

    def close(self) -> None:
        self.inner.close()


class _Replayer:
    def __init__(self, log: list[Any]) -> None:
        self.log, self.i = log, 0

    def _next(self) -> Any:
        out = self.log[self.i]
        self.i += 1
        return out

    def __call__(self, *_a: Any) -> Any:
        return self._next()

    def detect_for_video(self, *_a: Any) -> Any:
        return self._next()

    def close(self) -> None:
        pass


def _compare(a: Any, b: Any, frames: list[np.ndarray], use_depth: bool = True) -> int:
    got_a, got_b = [], []
    for i, rgb in enumerate(frames):
        depth = _depth(i) if use_depth else None
        got_a.append(det_to_json(a.detect(rgb, 1000 + 33 * i, depth)))
    for i, rgb in enumerate(frames):
        depth = _depth(i) if use_depth else None
        raw = b.detect_2d(rgb, 1000 + 33 * i)
        got_b.append(None if raw is None else det_to_json(b.lift(raw, depth)))
    assert got_a == got_b
    n = sum(d is not None for d in got_a)
    assert n >= len(frames) // 2, f"model found a body in only {n}/{len(frames)} frames"
    return n


def _pose_model() -> str:
    env = os.environ.get("ITU_TEST_POSE_MODEL")
    cands = [Path(env)] if env else [
        REPO_ROOT / "models" / f"pose_landmarker_{v}.task" for v in ("lite", "full", "heavy")
    ]
    for c in cands:
        if c.is_file():
            return str(c)
    pytest.skip("no PoseLandmarker model: set ITU_TEST_POSE_MODEL or add models/pose_landmarker_*.task")


@pytest.mark.parametrize("use_world", [True, False], ids=["world", "depth"])
def test_mediapipe_detect_equals_detect_2d_plus_lift(use_world: bool) -> None:
    pytest.importorskip("mediapipe", reason="mediapipe not installed")
    from tracker.body_backend import MediaPipeBodyBackend

    model = _pose_model()
    frames = _frames()

    def make() -> MediaPipeBodyBackend:
        be = MediaPipeBodyBackend(model, min_visibility=0.5, use_world_landmarks=use_world)
        be.set_deprojector(_deproject, depth_scale=0.001)
        return be

    a = make()
    a.start()
    rec = _Recorder(a._landmarker, "detect_for_video")
    a._landmarker = rec
    b = make()
    b._landmarker = _Replayer(rec.log)
    try:
        _compare(a, b, frames)
    finally:
        a.stop()


def _rtmpose_cached(mode: str) -> None:
    pytest.importorskip("onnxruntime", reason="onnxruntime not installed")
    pytest.importorskip("rtmlib", reason="rtmlib not installed")
    from rtmlib import Body
    from rtmlib.tools.file import _get_rtmhub_dir

    ckpt = Path(_get_rtmhub_dir()) / "checkpoints"
    for key in ("det", "pose"):
        name = Body.MODE[mode][key].rsplit("/", 1)[-1].split(".")[0] + ".onnx"
        if not (ckpt / name).is_file():
            pytest.skip(f"RTMPose {mode} model {name} not in {ckpt} (no download in tests)")


def test_rtmpose_detect_equals_detect_2d_plus_lift() -> None:
    mode = os.environ.get("ITU_TEST_RTMPOSE_MODE", "lightweight")
    _rtmpose_cached(mode)
    from tracker.rtmpose_body_backend import RTMPoseBodyBackend

    frames = _frames()

    def make() -> RTMPoseBodyBackend:
        be = RTMPoseBodyBackend(mode=mode, device="cpu", min_visibility=0.3)
        be.set_deprojector(_deproject, depth_scale=0.001)
        return be

    a = make()
    a.start()
    rec = _Recorder(a._body, None)
    a._body = rec
    b = make()
    b._body = _Replayer(rec.log)
    _compare(a, b, frames)
