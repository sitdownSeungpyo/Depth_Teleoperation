"""tracker/lr_guard.py: temporal left/right label consistency (no model)."""

from __future__ import annotations

import math
from typing import Any

from itu_sidecar import adapters
from itu_sidecar import protocol as P
from itu_sidecar.connection import InFrame
from itu_sidecar.pipeline import PipelineEngine
from tracker.body_backend import Raw2D
from tracker.lr_guard import LRConsistencyGuard, swap_raw

W, H = 1280, 720
PARTS = ("shoulder", "elbow", "wrist", "hip")


def person(i: int, cx: float = 640.0, turn: float = 0.0, mirror: bool = False) -> Raw2D:
    """Person facing the camera (their right on the image left), arms waving.
    ``turn`` (rad) rotates the body about the vertical: half-width * cos(turn).
    ``mirror``: selfie-mirrored stream (labels anatomically consistent, so the
    right side appears on the image RIGHT in every frame)."""
    c = math.cos(turn)
    s = -1.0 if mirror else 1.0
    half = {"shoulder": 120.0, "hip": 70.0, "elbow": 150.0, "wrist": 150.0}
    y = {"shoulder": 220.0, "hip": 520.0, "elbow": 360.0, "wrist": 470.0}
    wave = 25.0 * math.sin(0.3 * i)
    kp: dict[str, tuple[float, float]] = {"head": (cx, 100.0)}
    for p in PARTS:
        dx = half[p] * c
        dy = wave if p in ("elbow", "wrist") else 0.0
        kp[f"right_{p}"] = (cx - s * dx, y[p] + dy)
        kp[f"left_{p}"] = (cx + s * dx, y[p] - dy)
    score = {n: 0.9 for n in kp}
    world = {n: ((u - cx) / 500.0, (v - 520.0) / 500.0, 0.0) for n, (u, v) in kp.items()}
    wxy = {side: (kp[f"{side}_wrist"][0] / W, kp[f"{side}_wrist"][1] / H) for side in ("left", "right")}
    return Raw2D(keypoints_px=kp, score=score, image_wh=(W, H), wrist_image_xy=wxy, world_xyz=world)


def run(guard: LRConsistencyGuard, seq: list[Raw2D | None]) -> tuple[list[Any], list[str]]:
    out, dec = [], []
    for r in seq:
        out.append(guard.apply(r))
        dec.append(guard.last_decision)
    return out, dec


def same_labels(a: Raw2D, b: Raw2D) -> bool:
    return a.keypoints_px == b.keypoints_px and a.score == b.score and a.world_xyz == b.world_xyz \
        and a.wrist_image_xy == b.wrist_image_xy


def test_clean_sequence_untouched() -> None:
    seq = [person(i) for i in range(40)]
    out, dec = run(LRConsistencyGuard(), seq)
    assert dec == ["keep"] * 40
    assert all(o is r for o, r in zip(out, seq))


def test_bicycle_flip_pattern_is_swapped_back() -> None:
    # gsl_bicycle 213-220: model labels flipped at 215, 216, 218, 219
    flipped = {15, 16, 18, 19}
    truth = [person(i) for i in range(30)]
    seq = [swap_raw(t) if i in flipped else t for i, t in enumerate(truth)]
    g = LRConsistencyGuard()
    out, dec = run(g, seq)
    assert [i for i, d in enumerate(dec) if d == "swap"] == sorted(flipped)
    assert all(same_labels(o, t) for o, t in zip(out, truth))
    assert g.counts == {"keep": 26, "swap": 4, "reject": 0}


def test_swap_carries_world_wrist_and_scores() -> None:
    r = person(0)
    r.score["left_wrist"] = 0.2
    s = swap_raw(r)
    assert s.keypoints_px["left_wrist"] == r.keypoints_px["right_wrist"]
    assert s.world_xyz["right_elbow"] == r.world_xyz["left_elbow"]
    assert s.wrist_image_xy["left"] == r.wrist_image_xy["right"]
    assert s.score["right_wrist"] == 0.2 and s.keypoints_px["head"] == r.keypoints_px["head"]
    assert same_labels(swap_raw(s), r)


def test_selfie_mirror_stream_untouched_and_its_flips_corrected() -> None:
    truth = [person(i, mirror=True) for i in range(30)]
    out, dec = run(LRConsistencyGuard(), truth)
    assert dec == ["keep"] * 30  # no absolute side prior
    seq = [swap_raw(t) if i in (10, 11) else t for i, t in enumerate(truth)]
    out, dec = run(LRConsistencyGuard(), seq)
    assert [i for i, d in enumerate(dec) if d == "swap"] == [10, 11]
    assert all(same_labels(o, t) for o, t in zip(out, truth))


def test_turn_around_is_not_a_flip() -> None:
    # continuous 180 deg turn over 60 frames (side view in the middle)
    seq = [person(i, turn=math.pi * i / 59) for i in range(60)]
    _, dec = run(LRConsistencyGuard(), seq)
    assert set(dec) == {"keep"}


def test_flip_from_first_frame_is_not_corrected() -> None:
    seq = [swap_raw(person(i)) for i in range(10)]
    out, dec = run(LRConsistencyGuard(), seq)
    assert dec == ["keep"] * 10 and all(o is r for o, r in zip(out, seq))


def test_gap_resets_reference() -> None:
    g = LRConsistencyGuard(max_gap=3)
    seq: list[Raw2D | None] = [person(i) for i in range(5)] + [None] * 4 + [swap_raw(person(i)) for i in range(9, 14)]
    _, dec = run(g, seq)
    assert "swap" not in dec  # after a 4-frame gap the flipped person is a new start
    g2 = LRConsistencyGuard(max_gap=5)
    _, dec2 = run(g2, seq)
    assert dec2[9:] == ["swap"] * 5


def test_torso_and_arms_disagree_rejects() -> None:
    a = person(0)
    b = person(1)
    for p in ("shoulder", "hip"):  # torso labels flipped, arms not
        b.keypoints_px[f"left_{p}"], b.keypoints_px[f"right_{p}"] = (
            b.keypoints_px[f"right_{p}"], b.keypoints_px[f"left_{p}"])
    g = LRConsistencyGuard()
    assert g.apply(a) is a
    assert g.apply(b) is None and g.last_decision == "reject"
    c = person(2)
    assert g.apply(c) is c  # reference was not updated by the rejected frame


def test_low_score_parts_are_ignored() -> None:
    truth = [person(i) for i in range(6)]
    bad = swap_raw(truth[3])
    for n in bad.score:
        if n.endswith(("shoulder", "hip")):
            bad.score[n] = 0.1  # torso below min_score -> no torso vote -> keep
    seq = truth[:3] + [bad] + truth[4:]
    _, dec = run(LRConsistencyGuard(min_score=0.5), seq)
    assert dec[3] == "keep"


class _SeqBody:
    """Body backend stand-in for PipelineEngine (pixel2d): returns scripted Raw2D."""

    _min_visibility = 0.5

    def __init__(self, seq: list[Raw2D]) -> None:
        self.seq = list(seq)

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def detect_2d(self, rgb: Any, ts: int) -> Raw2D | None:
        return self.seq.pop(0)


class _ScaleHand:
    accepts_hand_scale = True

    def __init__(self) -> None:
        self.calls: list[tuple[dict, dict]] = []

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def detect(self, rgb: Any, ts: int, wrists: dict, hand_scale_px: dict | None = None) -> list:
        self.calls.append((dict(wrists), dict(hand_scale_px or {})))
        return []


def _frame(i: int) -> InFrame:
    return InFrame(P.FrameHeader(i, i * 33_000_000, 8, 4, 24), bytes(8 * 4 * 3), i)


def test_pipeline_guards_pixel2d_and_passes_hand_scale() -> None:
    truth = [person(i) for i in range(8)]
    seq = [swap_raw(t) if i == 4 else t for i, t in enumerate(truth)]
    hand = _ScaleHand()
    eng = PipelineEngine(_SeqBody(seq), hand, body_kind="pixel2d", body_backend="fake")
    for i in range(8):
        res = eng.infer(_frame(i))
        adapters.validate(res)
        assert res["body"]["keypoints"]["right_wrist"] == list(truth[i].keypoints_px["right_wrist"])
    assert eng.lr_guard.counts["swap"] == 1
    wrists, scale = hand.calls[4]
    assert wrists["right"] == truth[4].wrist_image_xy["right"]
    fore = math.dist(truth[4].keypoints_px["right_elbow"], truth[4].keypoints_px["right_wrist"])
    assert scale["right"] == fore


def test_pipeline_guard_can_be_disabled() -> None:
    seq = [person(0), swap_raw(person(1))]
    eng = PipelineEngine(_SeqBody(seq), None, body_kind="pixel2d", body_backend="fake", lr_guard=False)
    eng.infer(_frame(0))
    res = eng.infer(_frame(1))
    assert res["body"]["keypoints"]["right_wrist"] == list(person(1).keypoints_px["left_wrist"])
    assert eng.lr_guard is None
