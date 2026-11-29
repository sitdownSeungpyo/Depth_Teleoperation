"""tracker/hand_backend.py: wrist-centred crops, full-frame fallback, side
assignment (no model: fake MediaPipe landmarkers)."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from tests.test_detect_2d_split import fake_mediapipe_module
from tracker.hand_backend import (
    CROP_MIN_PX,
    CROP_SCALE,
    HAND_LANDMARK_TO_SUFFIX,
    MediaPipeHandBackend,
    assign_hands_to_sides,
)

W, H = 1280, 720


def _lm(x: float, y: float, z: float = 0.0) -> Any:
    return SimpleNamespace(x=x, y=y, z=z)


class _Hand:
    """A hand at full-image pixel (u, v) with handedness label ``label``."""

    def __init__(self, u: float, v: float, label_score: float = 0.9, tag: float = 0.0) -> None:
        self.u, self.v, self.score, self.tag = u, v, label_score, tag


class _FakeLandmarker:
    """Returns the scripted hands that fall inside the image it is given. The
    crop offset is recovered from the data array (we pass views of a big image
    whose pixels encode their own coordinates)."""

    def __init__(self, hands: list[_Hand]) -> None:
        self.hands = hands
        self.calls: list[tuple[int, int, int, int]] = []
        self.timestamps: list[int] = []

    def _run(self, image: Any) -> Any:
        _fmt, data = image
        h, w = data.shape[:2]
        x0, y0 = int(data[0, 0, 0]) * 10, int(data[0, 0, 1]) * 10  # encoded offset /10
        self.calls.append((x0, y0, w, h))
        lms, worlds, hd = [], [], []
        for hand in self.hands:
            if x0 <= hand.u < x0 + w and y0 <= hand.v < y0 + h:
                # image landmarks fan out 6 px per index from the wrist (hand size ~54 px)
                lms.append([_lm((hand.u + 6.0 * i - x0) / w, (hand.v - y0) / h) for i in range(21)])
                # world landmarks: index i at (i*0.01 + tag, 0, 0) -> wrist-relative = (i*0.01, 0, 0)
                worlds.append([_lm(i * 0.01 + hand.tag, 0.0, 0.0) for i in range(21)])
                hd.append([SimpleNamespace(score=hand.score)])
        return SimpleNamespace(hand_landmarks=lms, hand_world_landmarks=worlds, handedness=hd)

    def detect(self, image: Any) -> Any:
        return self._run(image)

    def detect_for_video(self, image: Any, ts: int) -> Any:
        self.timestamps.append(ts)
        return self._run(image)


def _image() -> np.ndarray:
    """Pixel (y, x) holds (x // 10, y // 10, 0) so a crop view knows its offset
    (offsets are multiples of 10 in these tests or within rounding)."""
    yy, xx = np.mgrid[0:H, 0:W]
    img = np.zeros((H, W, 3), dtype=np.uint8)
    img[..., 0] = (xx // 10) % 256
    img[..., 1] = (yy // 10) % 256
    return img


@pytest.fixture(autouse=True)
def _fake_mp(monkeypatch: Any) -> None:
    monkeypatch.setitem(sys.modules, "mediapipe", fake_mediapipe_module())


def _backend(crop_hands: list[_Hand], full_hands: list[_Hand], crop: bool = True) -> MediaPipeHandBackend:
    be = MediaPipeHandBackend("unused.task", crop=crop)
    be._landmarker = _FakeLandmarker(full_hands)
    if crop:
        fake = _FakeLandmarker(crop_hands)
        be._crop_landmarkers = {"left": fake, "right": fake}  # one fake records both sides' calls
    return be


def _crop_calls(be: MediaPipeHandBackend) -> list:
    return be._crop_landmarkers["left"].calls


def test_assignment_is_one_to_one_and_gated() -> None:
    wr = {"left": (800.0, 400.0), "right": (500.0, 400.0)}
    gate = {"left": 150.0, "right": 150.0}
    # both candidates nearer the left wrist: one each, not both to left
    a = assign_hands_to_sides([(780.0, 400.0), (700.0, 400.0)], wr, {"left": 400.0, "right": 400.0})
    assert a == {"left": 0, "right": 1}
    # out of gate -> unassigned
    assert assign_hands_to_sides([(100.0, 100.0)], wr, gate) == {}
    # one hand between: goes to the closer wrist only
    assert assign_hands_to_sides([(620.0, 400.0)], wr, gate) == {"right": 0}
    assert assign_hands_to_sides([], wr, gate) == {}


def test_crop_finds_hand_and_maps_back_all_21_landmarks() -> None:
    hand = _Hand(800.0, 410.0)
    be = _backend([hand], [])
    dets = be.detect(_image(), 1, {"left": (800 / W, 400 / H)}, hand_scale_px={"left": 100.0})
    assert [d.side for d in dets] == ["left"]
    lm = dets[0].landmarks
    assert sorted(lm) == list(range(21)) and set(HAND_LANDMARK_TO_SUFFIX) <= set(lm)
    assert np.allclose(lm[0], 0.0) and np.allclose(lm[9], [0.09, 0.0, 0.0])
    (x0, y0, cw, ch), = _crop_calls(be)
    assert cw == ch == int(CROP_SCALE * 100.0)
    assert abs(x0 + cw / 2 - 800) <= 10 and abs(y0 + ch / 2 - 400) <= 10
    assert be._landmarker.calls == []  # no fallback needed
    assert be.stats == {"crop_hits": 1, "full_hits": 0, "full_calls": 0, "ori_held": 0, "dropout_held": 0}


def test_crop_size_clamped_and_default() -> None:
    be = _backend([], [])
    be.detect(_image(), 1, {"left": (0.5, 0.5)}, hand_scale_px={"left": 1.0})
    be.detect(_image(), 2, {"left": (0.5, 0.5)}, hand_scale_px={"left": 1e6})
    be.detect(_image(), 3, {"left": (0.5, 0.5)})
    sizes = [c[2] for c in _crop_calls(be)]
    assert sizes == [CROP_MIN_PX, H, int(0.35 * H)]


def test_full_frame_fallback_and_out_of_image_wrist() -> None:
    far = _Hand(1200.0, 100.0)  # not inside the left crop, but within the gate? no -> unassigned
    near = _Hand(420.0, 400.0)
    be = _backend([], [far, near])
    dets = be.detect(_image(), 5, {"left": (1.2, 0.5), "right": (400 / W, 400 / H)},
                     hand_scale_px={"left": 100.0, "right": 100.0})
    assert [d.side for d in dets] == ["right"]
    assert len(_crop_calls(be)) == 1  # left wrist outside the image: no crop
    assert be.stats["full_calls"] == 1 and be.stats["full_hits"] == 1


def test_two_hands_in_one_crop_go_to_their_own_sides() -> None:
    # crossed-arms close-up: both hands inside both crops, wrists only 20 px
    # apart (less than the crop-scaled radius the first version used)
    lh, rh = _Hand(640.0, 400.0, 0.95, tag=1.0), _Hand(620.0, 400.0, 0.6, tag=2.0)
    be = _backend([lh, rh], [])
    dets = be.detect(_image(), 1, {"left": (645 / W, 400 / H), "right": (615 / W, 400 / H)},
                     hand_scale_px={"left": 120.0, "right": 120.0})
    by_side = {d.side: d.confidence for d in dets}
    assert by_side == {"left": 0.95, "right": 0.6}  # one hand per side, no overwrite


def test_same_hand_twice_is_not_given_to_both_sides() -> None:
    only = _Hand(640.0, 400.0)
    be = _backend([only], [only])
    dets = be.detect(_image(), 1, {"left": (650 / W, 400 / H), "right": (630 / W, 400 / H)},
                     hand_scale_px={"left": 120.0, "right": 120.0})
    assert len(dets) == 1


def test_no_crop_mode_uses_full_frame() -> None:
    be = _backend([], [_Hand(500.0, 300.0)], crop=False)
    dets = be.detect(_image(), 1, {"right": (500 / W, 300 / H)})
    assert [d.side for d in dets] == ["right"] and be.stats["full_calls"] == 1


# ------------------------------------------------------------ temporal gate / hold
from tracker import hand_backend as HB  # noqa: E402
from tracker.hand_backend import HandDetection, hand_rotation, rotation_angle  # noqa: E402

_PALM = {0: np.zeros(3), 5: np.array([0.03, -0.08, 0.0]), 9: np.array([0.0, -0.09, 0.0]),
         17: np.array([-0.03, -0.07, 0.0])}


def _rz(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def _det(side: str, rot: np.ndarray, tag: float = 0.0) -> HandDetection:
    return HandDetection(side=side, landmarks={i: rot @ v for i, v in _PALM.items()}, confidence=0.9 + tag)


def test_hand_rotation_helpers() -> None:
    r0 = hand_rotation(_det("left", np.eye(3)).landmarks)
    r1 = hand_rotation(_det("left", _rz(0.3)).landmarks)
    assert r0 is not None and np.allclose(r0.T @ r0, np.eye(3))
    assert rotation_angle(r0, r1) == pytest.approx(0.3, abs=1e-9)
    assert hand_rotation({0: np.zeros(3), 5: np.ones(3)}) is None  # missing 17
    assert hand_rotation({0: np.zeros(3), 5: np.ones(3), 17: np.ones(3)}) is None  # degenerate


def test_orientation_flip_is_held_then_confirmed() -> None:
    be = MediaPipeHandBackend("unused.task")
    seq = [0.0, 0.0, np.pi, 0.0, np.pi, np.pi, np.pi, np.pi]  # lone flip, then a sustained one
    outs = []
    for k, a in enumerate(seq):
        (d,) = be._temporal({"left": _det("left", _rz(a), tag=k * 1e-3)}, {"left"}, 1000 + 33 * k)
        outs.append(d)
    srcs = [d.source for d in outs]
    # frame 2 (lone flip) held; frames 4-6 held (ORI_CONFIRM = 3), frame 7 accepted
    assert srcs == ["", "", "held", "", "held", "held", "held", ""]
    assert outs[2].confidence == pytest.approx(0.901)  # the held hand is the last accepted one
    assert be.stats["ori_held"] == 4


def test_orientation_gate_allowance_is_per_frame_step_not_since_last_accepted() -> None:
    # 25 fps: a 2.5 rad flip exceeds 24 rad/s x 40 ms. With the allowance measured
    # since the last ACCEPTED hand it grew with every held frame (2.88 rad after
    # 120 ms) and let the flip through on its 3rd frame (wt_sofie palm flips).
    be = MediaPipeHandBackend("unused.task")
    srcs = [be._temporal({"left": _det("left", _rz(a))}, {"left"}, 40 * k)[0].source
            for k, a in enumerate([0.0, 2.5, 2.5, 2.5, 2.5])]
    assert srcs == ["", "held", "held", "held", ""]  # held ORI_CONFIRM frames, then accepted
    # same after a dropout bridged for 2 frames: the flip is still a one-frame jump
    be2 = MediaPipeHandBackend("unused.task")
    be2._temporal({"left": _det("left", np.eye(3))}, {"left"}, 0)
    assert [d.source for d in be2._temporal({}, {"left"}, 40)] == ["held"]
    assert [d.source for d in be2._temporal({}, {"left"}, 80)] == ["held"]
    (d,) = be2._temporal({"left": _det("left", _rz(2.5))}, {"left"}, 120)
    assert d.source == "held"


def test_orientation_gate_counts_dropout_time_at_the_real_wrist_rate() -> None:
    # hw-safety re-review #7 F2: real 7.5 rad/s rotation (0.25 rad/frame at 30 fps)
    # across a 3-frame dropout. With a one-frame allowance (0.79 rad) the 1.0 rad
    # change on return was gate-held ~100 ms and then emitted as a 1.75 rad step.
    be = MediaPipeHandBackend("unused.task")
    srcs, rots = [], []
    for k in range(10):
        dets = {} if 4 <= k < 7 else {"left": _det("left", _rz(0.25 * k))}
        (d,) = be._temporal(dets, {"left"}, 33 * k)
        srcs.append(d.source)
        rots.append(hand_rotation(d.landmarks))
    assert srcs == ["", "", "", "", "held", "held", "held", "", "", ""]
    steps = [rotation_angle(a, b) for a, b in zip(rots, rots[1:])]
    assert max(steps) == pytest.approx(1.0, abs=1e-6)  # the dropout's own change, once
    # gate-held frames still do not widen it: flip held, dropout, flip again
    be2 = MediaPipeHandBackend("unused.task")
    be2._temporal({"left": _det("left", np.eye(3))}, {"left"}, 0)
    assert be2._temporal({"left": _det("left", _rz(2.5))}, {"left"}, 40)[0].source == "held"
    assert [d.source for d in be2._temporal({}, {"left"}, 80)] == ["held"]
    assert be2._temporal({"left": _det("left", _rz(2.5))}, {"left"}, 120)[0].source == "held"


def test_real_rotation_is_never_held() -> None:
    be = MediaPipeHandBackend("unused.task")
    for k in range(30):  # 0.25 rad/frame at 30 fps = 7.5 rad/s, below the 24 rad/s gate
        (d,) = be._temporal({"right": _det("right", _rz(0.25 * k))}, {"right"}, 33 * k)
        assert d.source == ""


def test_dropout_bridge_and_reset() -> None:
    be = MediaPipeHandBackend("unused.task")
    be._temporal({"left": _det("left", np.eye(3))}, {"left"}, 0)
    assert [d.source for d in be._temporal({}, {"left"}, 33)] == ["held"]
    assert [d.source for d in be._temporal({}, {"left"}, 66)] == ["held"]
    assert be._temporal({}, {"left"}, 133) == []  # older than HOLD_MAX_MS
    assert be._temporal({}, {"right"}, 140) == []  # no hand history for that side
    # no body wrist on that side this frame -> nothing is invented
    be2 = MediaPipeHandBackend("unused.task")
    be2._temporal({"left": _det("left", np.eye(3))}, {"left"}, 0)
    assert be2._temporal({}, set(), 33) == []
    # after ORI_RESET_MS without a hand the reference is gone: a new orientation is accepted
    (d,) = be._temporal({"left": _det("left", _rz(np.pi))}, {"left"}, 0 + HB.ORI_RESET_MS + 50)
    assert d.source == ""


def test_crop_size_hysteresis_and_per_side_video_landmarkers() -> None:
    be = _backend([], [])
    img = _image()
    be.detect(img, 10, {"left": (0.5, 0.5)}, hand_scale_px={"left": 100.0})
    be.detect(img, 43, {"left": (0.5, 0.5)}, hand_scale_px={"left": 110.0})  # +10 %: keep
    be.detect(img, 76, {"left": (0.5, 0.5)}, hand_scale_px={"left": 130.0})  # +30 %: change
    assert [c[2] for c in _crop_calls(be)] == [240, 240, 312]
    assert be._crop_landmarkers["left"].timestamps == [10, 43, 76]


# ------------------------------------------------------------ palm-orientation smoothing
def _rot(axis: np.ndarray, a: float) -> np.ndarray:
    k = np.asarray(axis, float) / np.linalg.norm(axis)
    kk = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * kk + (1 - np.cos(a)) * (kk @ kk)


def _hand_at(rot: np.ndarray, side: str = "left", wrist_px: tuple[float, float] = (500.0, 400.0),
             img_rot: np.ndarray | None = None, source: str = "") -> HandDetection:
    lm = {i: rot @ v for i, v in _PALM.items()}
    ir = rot if img_rot is None else img_rot
    img = np.zeros((21, 2))
    for i, v in _PALM.items():
        img[i] = np.asarray(wrist_px) + 1000.0 * (ir @ v)[:2]  # orthographic projection
    return HandDetection(side=side, landmarks=lm, confidence=0.9, image_px=img, source=source)


def _palm(rot: np.ndarray) -> np.ndarray:
    """Palm frame of the test hand rotated by ``rot``."""
    return hand_rotation({i: rot @ v for i, v in _PALM.items()})


@pytest.mark.parametrize("axis", [(0.3, 0.8, 0.5), (0, 0, 1.0), (1.0, 0, 0), (0, 1.0, 0)])
def test_orientation_smoothing_lag_at_3_rad_s(axis: tuple[float, float, float]) -> None:
    be = MediaPipeHandBackend("unused.task")
    omega = 3.0
    for k in range(150):
        r = _rot(np.array(axis), omega * k / 30)
        meas = _hand_at(r)
        (d,) = be._smooth([meas], 33 * k)
    lag_ms = rotation_angle(hand_rotation(d.landmarks), hand_rotation(meas.landmarks)) / omega * 1000
    assert lag_ms <= 50.0, lag_ms


def test_orientation_smoothing_removes_3d_jitter_the_image_does_not_show() -> None:
    rng = np.random.default_rng(0)
    raw_be, be = MediaPipeHandBackend("unused.task"), MediaPipeHandBackend("unused.task")
    raw_be.smooth = False
    rates = {"raw": [], "smooth": []}
    prev: dict = {}
    for k in range(300):
        jitter = _rot(rng.normal(size=3), np.radians(rng.normal(0, 8.0)))  # 3D-only noise
        det = _hand_at(jitter, img_rot=np.eye(3))                            # stable 2D image
        for name, b in (("raw", raw_be), ("smooth", be)):
            (o,) = b._smooth([det], 33 * k)
            r = hand_rotation(o.landmarks)
            if name in prev:
                rates[name].append(rotation_angle(prev[name], r))
            prev[name] = r
    assert np.percentile(rates["smooth"], 95) < 0.3 * np.percentile(rates["raw"], 95)


def test_orientation_smoothing_keeps_hand_shape_and_resets() -> None:
    be = MediaPipeHandBackend("unused.task")
    (a,) = be._smooth([_hand_at(np.eye(3))], 0)
    (b,) = be._smooth([_hand_at(_rz(1.0))], 33)
    # the smoothed hand lags the measurement but keeps every landmark distance
    assert 0.0 < rotation_angle(hand_rotation(b.landmarks), _palm(_rz(1.0))) < 1.0
    for i in _PALM:
        assert np.linalg.norm(b.landmarks[i]) == pytest.approx(np.linalg.norm(_PALM[i]))
    # a held hand re-emits the last SMOOTHED hand
    (h,) = be._smooth([_hand_at(_rz(2.0), source="held")], 66)
    assert h.source == "held" and np.allclose(h.landmarks[5], b.landmarks[5])
    # another hand assigned to the side (wrist image jump > 1 hand size): reset, no smoothing
    (c,) = be._smooth([_hand_at(_rz(2.5), wrist_px=(900.0, 400.0))], 99)
    assert rotation_angle(hand_rotation(c.landmarks), _palm(_rz(2.5))) == pytest.approx(0.0, abs=1e-7)
    # a gap longer than ORI_RESET_MS: reset
    (e,) = be._smooth([_hand_at(_rz(0.5), wrist_px=(900.0, 400.0))], 99 + HB.ORI_RESET_MS + 1)
    assert rotation_angle(hand_rotation(e.landmarks), _palm(_rz(0.5))) == pytest.approx(0.0, abs=1e-7)
    # smoothing can be switched off
    off = MediaPipeHandBackend("unused.task")
    off.smooth = False
    det = _hand_at(_rz(1.0))
    assert off._smooth([det], 0) == [det]


def test_palm_quality_and_edge_on_smoothing() -> None:
    spread = {i: v for i, v in _PALM.items()}
    assert HB._palm_quality(spread) == pytest.approx(1.0)  # spread ratio 0.81 >= 0.6
    edge_on = {**spread, 5: np.array([0.004, -0.08, 0.0]), 17: np.array([-0.004, -0.078, 0.0])}
    assert HB._palm_quality(edge_on) == pytest.approx(HB.ORI_SMOOTH_DEGEN_MIN)
    # an edge-on palm is smoothed harder: after one 0.5 rad step it moves less
    def step(lm: dict) -> float:
        be = MediaPipeHandBackend("unused.task")
        d0 = HandDetection("left", lm, 0.9)
        be._smooth([d0], 0)
        d1 = HandDetection("left", {i: _rz(0.5) @ v for i, v in lm.items()}, 0.9)
        (o,) = be._smooth([d1], 33)
        return rotation_angle(hand_rotation(lm), hand_rotation(o.landmarks))
    assert step(edge_on) < step(spread)
