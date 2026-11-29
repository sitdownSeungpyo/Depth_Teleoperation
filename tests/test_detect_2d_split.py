"""detect() == detect_2d() + lift() parity for the RTMPose / MediaPipe body backends.

P5.4 (cpp/docs/APP_LOOP_AND_IPC.md §4.10) splits ``detect()`` of
``RTMPoseBodyBackend`` and ``MediaPipeBodyBackend`` into the pure image -> 2D part
(``detect_2d``, used by the IPC sidecar) and the existing depth lift (``lift``).
Python live behaviour must not change.

These tests are model-free (CI-runnable): the rtmlib ``Body`` callable and the
MediaPipe PoseLandmarker are replaced by fakes fed a deterministic, exact-
arithmetic input sequence (moving keypoints, low scores, off-image points, empty
frames, depth holes and spikes so the lifter / temporal median / segment gate /
bone stabilizer all act). ``tests/golden/detect_split_prerefactor.json`` holds the
``detect()`` outputs of the PRE-refactor code (commit 3b73085) for that sequence,
written by ``python tests/test_detect_2d_split.py --write`` before the split. Both
the refactored ``detect()`` and ``detect_2d()`` + ``lift()`` must reproduce it
exactly (float ==, same key order).

Parity with the real models lives in ``tests/test_detect_2d_split_models.py``
(skipped when the model / dependency is missing).
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tracker.body_backend import BodyDetection, MediaPipeBodyBackend  # noqa: E402
from tracker.rtmpose_body_backend import RTMPoseBodyBackend  # noqa: E402

GOLDEN = REPO_ROOT / "tests" / "golden" / "detect_split_prerefactor.json"
W, H = 640, 480
N_FRAMES = 60


def _deproject(px: float, py: float, d: float) -> tuple[float, float, float]:
    return ((px - 320.0) * d / 600.0, (py - 240.0) * d / 600.0, d)


def _frac(i: int, k: int, m: int) -> float:
    """Deterministic pseudo-random value in [0, 1) from exact integer arithmetic."""
    return ((i * k + 7) % m) / m


def _depth(i: int) -> np.ndarray:
    d = np.full((H, W), 1500 + (i % 7) * 20, dtype=np.uint16)
    d[:, : W // 4] = 3000  # background band (bleed at the left limb)
    d[100 + (i * 13) % 200 : 110 + (i * 13) % 200, 200:260] = 0  # moving hole
    if i % 11 == 5:
        d[150:300, 300:420] = 400  # near spike (lifter jump gate)
    if i % 17 == 9:
        d[:, 400:] = 0  # big hole on the right
    return d


# ---------------------------------------------------------------- RTMPose fake


def _rtm_kpts(i: int) -> tuple[np.ndarray, np.ndarray] | None:
    if i % 19 == 18:
        return None  # no person
    k = np.zeros((17, 2), dtype=np.float64)
    s = np.zeros(17, dtype=np.float64)
    for j in range(17):
        k[j, 0] = 100.0 + j * 25.0 + 40.0 * _frac(i, 31 + j, 97) + 0.37 * j
        k[j, 1] = 60.0 + j * 18.0 + 30.0 * _frac(i, 17 + j, 89) + 0.5  # .5: rounding ties
        s[j] = 0.2 + 0.8 * _frac(i, 13 + 3 * j, 83)
    if i % 23 == 4:
        k[9] = [-5.0, 30.0]  # left wrist off-image
    if i % 29 == 7:
        k[10] = [W + 3.0, H + 1.0]  # right wrist off-image
    if i % 13 == 3:
        k[7] = [k[7, 0] + 150.0, k[7, 1] + 140.0]  # elbow length jump (segment gate)
    return k, s


class _FakeRtmBody:
    def __init__(self) -> None:
        self.i = 0

    def __call__(self, _bgr: np.ndarray) -> tuple[Any, Any]:
        r = _rtm_kpts(self.i)
        self.i += 1
        if r is None:
            return np.zeros((0, 17, 2)), np.zeros((0, 17))
        return r[0][None, ...], r[1][None, ...]


def make_rtm(depth_lift: dict[str, Any] | None) -> RTMPoseBodyBackend:
    # operator_lock=False: this golden pins the single-person detect/lift split;
    # operator selection is tested in tests/test_operator_lock.py
    be = RTMPoseBodyBackend(min_visibility=0.3, depth_max_m=4.0, depth_lift=depth_lift, operator_lock=False)
    be._body = _FakeRtmBody()
    be.set_deprojector(_deproject, depth_scale=0.001)
    return be


RTM_CONFIGS: dict[str, dict[str, Any] | None] = {
    "rtm_default": None,
    "rtm_legacy": {"enabled": False, "bone_stabilize": False,
                   "temporal_median": {"enabled": False}, "segment_gate": {"enabled": False}},
}

# -------------------------------------------------------------- MediaPipe fake


class _Lm:
    def __init__(self, x: float, y: float, z: float, visibility: float) -> None:
        self.x, self.y, self.z, self.visibility = x, y, z, visibility


class _MpResult:
    def __init__(self, pose: list[list[_Lm]], world: list[list[_Lm]]) -> None:
        self.pose_landmarks = pose
        self.pose_world_landmarks = world


def _mp_result(i: int) -> _MpResult:
    if i % 19 == 18:
        return _MpResult([], [])
    pose = []
    world = []
    for j in range(33):
        x = 0.15 + 0.02 * j + 0.05 * _frac(i, 29 + j, 97)
        y = 0.1 + 0.022 * j + 0.04 * _frac(i, 11 + j, 89)
        if j == 15 and i % 23 == 4:
            x = -0.01  # off-image left wrist
        vis = 0.2 + 0.8 * _frac(i, 7 + 5 * j, 83)
        pose.append(_Lm(x, y, -0.1 * _frac(i, 3 + j, 61), vis))
        world.append(_Lm(x - 0.5, y - 0.5, 0.3 * _frac(i, 5 + j, 71) - 0.15, vis))
    if i % 9 == 2:
        world = []  # world list missing -> depth path even with use_world_landmarks
    return _MpResult([pose], [world] if world else [])


class _FakeLandmarker:
    def __init__(self) -> None:
        self.i = 0
        self.timestamps: list[int] = []

    def detect_for_video(self, _image: Any, ts: int) -> _MpResult:
        self.timestamps.append(ts)
        r = _mp_result(self.i)
        self.i += 1
        return r

    def close(self) -> None:
        pass


def fake_mediapipe_module() -> types.ModuleType:
    mp = types.ModuleType("mediapipe")
    mp.ImageFormat = types.SimpleNamespace(SRGB="srgb")  # type: ignore[attr-defined]
    mp.Image = lambda image_format, data: (image_format, data)  # type: ignore[attr-defined]
    return mp


def make_mp(use_world: bool) -> MediaPipeBodyBackend:
    be = MediaPipeBodyBackend("unused.task", min_visibility=0.3, use_world_landmarks=use_world,
                              operator_lock=False)  # see make_rtm
    be._landmarker = _FakeLandmarker()
    be.set_deprojector(_deproject, depth_scale=0.001)
    return be


MP_CONFIGS = {"mp_world": True, "mp_depth": False}

# ------------------------------------------------------------------- runners


def det_to_json(det: BodyDetection | None) -> Any:
    if det is None:
        return None
    return {
        "keypoints": [[k, [float(x) for x in v]] for k, v in det.keypoints.items()],
        "confidence": [[k, float(c)] for k, c in det.confidence.items()],
        "bbox": None if det.body_bbox_xyxy is None else [int(x) for x in det.body_bbox_xyxy],
        "wrist_image_xy": [[k, [float(x) for x in v]] for k, v in det.wrist_image_xy.items()],
    }


def _rgb() -> np.ndarray:
    return np.zeros((H, W, 3), dtype=np.uint8)


def run_detect(be: Any) -> list[Any]:
    rgb = _rgb()
    return [det_to_json(be.detect(rgb, 1000 + 33 * i, _depth(i))) for i in range(N_FRAMES)]


def run_split(be: Any) -> list[Any]:
    rgb = _rgb()
    out = []
    for i in range(N_FRAMES):
        raw = be.detect_2d(rgb, 1000 + 33 * i)
        out.append(None if raw is None else det_to_json(be.lift(raw, _depth(i))))
    return out


def compute_all(runner: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, cfg in RTM_CONFIGS.items():
        out[name] = runner(make_rtm(cfg))
    saved = sys.modules.get("mediapipe")
    sys.modules["mediapipe"] = fake_mediapipe_module()
    try:
        for name, use_world in MP_CONFIGS.items():
            out[name] = runner(make_mp(use_world))
    finally:
        if saved is None:
            sys.modules.pop("mediapipe", None)
        else:
            sys.modules["mediapipe"] = saved
    return out


def _golden() -> dict[str, Any]:
    return json.loads(GOLDEN.read_text(encoding="utf-8"))


# --------------------------------------------------------------------- tests


def test_golden_exercises_every_path() -> None:
    g = _golden()
    assert set(g) == set(RTM_CONFIGS) | set(MP_CONFIGS)
    for name, frames in g.items():
        assert len(frames) == N_FRAMES
        assert any(f is None for f in frames), name  # empty frames
        assert sum(f is not None for f in frames) > N_FRAMES // 2, name
        zeros = sum(1 for f in frames if f for _, c in f["confidence"] if c == 0.0)
        assert zeros > 0, name  # gated joints


def test_detect_unchanged_vs_prerefactor_golden() -> None:
    assert compute_all(run_detect) == _golden()


def test_detect_2d_plus_lift_equals_prerefactor_golden() -> None:
    assert compute_all(run_split) == _golden()


def test_detect_2d_is_pure_2d() -> None:
    """detect_2d takes no depth and returns subpixel pixels + scores per canonical name."""
    be = make_rtm(None)
    raw = be.detect_2d(_rgb(), 0)
    assert raw is not None
    k, s = _rtm_kpts(0)  # type: ignore[misc]
    assert raw.image_wh == (W, H)
    assert list(raw.keypoints_px) == list(RTMPoseBodyBackend._COCO_TO_NAME.values())
    for idx, name in RTMPoseBodyBackend._COCO_TO_NAME.items():
        assert raw.keypoints_px[name] == (float(k[idx, 0]), float(k[idx, 1]))
        assert raw.score[name] == float(s[idx])
    assert raw.world_xyz is None
    assert "neck" not in raw.keypoints_px and "torso" not in raw.keypoints_px


def test_mediapipe_detect_2d_carries_world_only_when_enabled(monkeypatch: Any) -> None:
    monkeypatch.setitem(sys.modules, "mediapipe", fake_mediapipe_module())
    raw_w = make_mp(True).detect_2d(_rgb(), 0)
    raw_d = make_mp(False).detect_2d(_rgb(), 0)
    assert raw_w is not None and raw_d is not None
    assert raw_w.world_xyz is not None and set(raw_w.world_xyz) == set(raw_w.keypoints_px)
    assert raw_d.world_xyz is None
    assert raw_w.keypoints_px == raw_d.keypoints_px
    lm = _mp_result(0).pose_landmarks[0][15]
    assert raw_w.keypoints_px["left_wrist"] == (lm.x * W, lm.y * H)


if __name__ == "__main__":
    if "--write" in sys.argv:
        GOLDEN.write_text(json.dumps(compute_all(run_detect)) + "\n", encoding="utf-8")
        print(f"wrote {GOLDEN}")
