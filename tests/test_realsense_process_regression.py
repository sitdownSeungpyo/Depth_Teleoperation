"""WP6 A6-1: RealSenseTracker._process_one output is pinned (host replay, fake
pyrealsense2 frames, deterministic fake backends). Written and run against the
pre-refactor code, then kept unchanged across the source/inference split."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np

from tracker.body_backend import BodyDetection
from tracker.hand_backend import HandDetection

H, W = 4, 6


class _Frame:
    def __init__(self, data: np.ndarray, ts_ms: float) -> None:
        self.data, self.ts_ms = data, ts_ms

    def __bool__(self) -> bool:
        return True

    def get_data(self) -> np.ndarray:
        return self.data

    def get_timestamp(self) -> float:
        return self.ts_ms


class _FrameSet:
    def __init__(self, k: int) -> None:
        self.k = k

    def get_color_frame(self) -> _Frame:
        bgr = np.zeros((H, W, 3), np.uint8)
        bgr[..., 0] = 10 + self.k  # B
        bgr[..., 2] = 200 - self.k  # R
        return _Frame(bgr, 1000.0 + 33.0 * self.k)

    def get_depth_frame(self) -> Any:
        if self.k == 2:
            return None  # a frameset without depth is dropped
        return _Frame(np.full((H, W), 1000 + self.k, np.uint16), 0.0)


class _Pipe:
    def __init__(self) -> None:
        self.k = -1

    def wait_for_frames(self, timeout_ms: int) -> _FrameSet:
        self.k += 1
        return _FrameSet(self.k)


class _Body:
    """Keypoints are a pure function of the RGB and depth it was given."""

    def __init__(self) -> None:
        self.ts: list[int] = []

    def detect(self, rgb: np.ndarray, ts: int, depth: Any) -> BodyDetection | None:
        self.ts.append(ts)
        r, b = float(rgb[0, 0, 0]), float(rgb[0, 0, 2])  # RGB order expected
        d = float(depth[0, 0])
        if r == 197.0:  # k == 3: no body
            return None
        kp = {
            "left_wrist": np.array([r, b, d]),
            "right_wrist": np.array([0.0, 0.0, 0.0]),  # rejected wrist
            "left_shoulder": np.array([1.0, 2.0, 3.0]),
        }
        conf = {"left_wrist": 0.9, "right_wrist": 0.0, "left_shoulder": 0.8}
        return BodyDetection(kp, conf, wrist_image_xy={"left": (0.5, 0.5), "right": (0.1, 0.1)},
                             reacquired=(b == 10.0))


class _Hand:
    def __init__(self) -> None:
        self.resets = 0

    def reset(self) -> None:
        self.resets += 1

    def detect(self, rgb: np.ndarray, ts: int, wrists: dict[str, Any]) -> list[HandDetection]:
        rel = {0: np.array([0.0, 0.0, 0.0]), 5: np.array([0.01, 0.0, 0.0]),
               9: np.array([0.0, 0.02, 0.0]), 17: np.array([0.0, 0.0, 0.03]), 3: np.ones(3)}
        return [HandDetection("left", rel, 0.7), HandDetection("right", rel, 0.6)]


def _run_realsense(n: int) -> tuple[list[Any], _Body, _Hand, Any]:
    from tracker.realsense_tracker import RealSenseTracker

    body, hand = _Body(), _Hand()
    trk = RealSenseTracker(body_backend=body, hand_backend=hand)
    trk._rs_pipeline, trk._rs_align = _Pipe(), SimpleNamespace(process=lambda f: f)
    return [trk._process_one() for _ in range(n)], body, hand, trk


def _expected(k: int) -> dict[str, Any]:
    r, b, d = 200.0 - k, 10.0 + k, 1000.0 + k
    lw = np.array([r, b, d])
    return {
        "keypoints": {
            "left_wrist": lw, "right_wrist": np.zeros(3), "left_shoulder": np.array([1.0, 2.0, 3.0]),
            "left_hand_wrist": lw, "left_hand_index_mcp": lw + [0.01, 0.0, 0.0],
            "left_hand_middle_mcp": lw + [0.0, 0.02, 0.0], "left_hand_pinky_mcp": lw + [0.0, 0.0, 0.03],
        },
        "confidence": {
            "left_wrist": 0.9, "right_wrist": 0.0, "left_shoulder": 0.8, "left_hand_wrist": 0.7,
            "left_hand_index_mcp": 0.7, "left_hand_middle_mcp": 0.7, "left_hand_pinky_mcp": 0.7,
        },
        "reacquired": k == 0,
    }


def test_realsense_process_one_is_pinned() -> None:
    frames, body, hand, trk = _run_realsense(5)
    # k=2: no depth frame -> dropped; k=3: no body -> None
    assert frames[2] is None and frames[3] is None
    for k in (0, 1, 4):
        f, e = frames[k], _expected(k)
        assert set(f.keypoints) == set(e["keypoints"]), (k, sorted(f.keypoints))
        for name, v in e["keypoints"].items():
            np.testing.assert_array_equal(f.keypoints[name], v)
        assert f.confidence == e["confidence"]
        assert f.operator_reacquired is e["reacquired"]
    assert hand.resets == 1
    # Monotonic host timestamps and strictly increasing backend ms timestamps.
    ts = [frames[k].timestamp for k in (0, 1, 4)]
    assert ts == sorted(ts)
    assert all(b > a for a, b in zip(body.ts, body.ts[1:], strict=False))
    # The live BGR frame is exposed for monitors, also on a no-body frame.
    assert trk.latest_color() is not None and int(trk.latest_color()[0, 0, 0]) == 10 + 4
