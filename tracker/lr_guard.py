"""Temporal left/right label-consistency guard for 2D body detections.

Single-frame pose models (MediaPipe BlazePose, RTMPose) occasionally swap the
left/right labels of a person facing the camera for a few frames (front/back
ambiguity). Downstream, a swapped frame drives each robot arm with the OTHER
operator arm. The guard compares each frame with the last accepted frame:

* ``cost_same``  = sum over parts of |L_t - L_prev| + |R_t - R_prev|
* ``cost_cross`` = sum over parts of |L_t - R_prev| + |R_t - L_prev|

over the parts both frames have (score >= ``min_score``) whose left and right
points are at least ``min_sep`` x the running shoulder width apart in both
frames, separately for the torso (shoulders + hips) and the arms (elbows +
wrists), in pixels.

Decision (deterministic, per frame):
  * ``keep``   -- no reference, gap > ``max_gap`` frames, no usable torso
                  part (all ambiguous: side view, hips/shoulders overlapping),
                  or ``cost_cross >= ratio * cost_same``;
  * ``swap``   -- torso AND arms (whichever are present, torso required) say
                  crossed: every ``left_*`` / ``right_*`` name is exchanged in
                  keypoints, scores, world landmarks and wrist image coords;
  * ``reject`` -- torso and arms disagree decisively (one says crossed, the
                  other says same): the labels of this frame cannot be trusted;
                  the caller treats the frame as having no body.

Only temporal continuity is used, never an absolute "the right shoulder must be
on the image left" prior: a selfie-mirrored stream (labels consistently
mirrored) is left untouched, and a real turn-around (continuous motion through a
side view) never looks like a jump. Consequence: a flip that is present from the
very first frame (or right after a gap) is not corrected.

The accepted (possibly swapped) frame becomes the next reference; ``reject`` and
``None`` frames do not update it (they count toward ``max_gap``).
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

TORSO_PARTS = ("shoulder", "hip")
ARM_PARTS = ("elbow", "wrist")


def _swap_name(n: str) -> str:
    if n.startswith("left_"):
        return "right_" + n[5:]
    if n.startswith("right_"):
        return "left_" + n[6:]
    return n


def _swap_dict(d: dict[str, Any] | None) -> dict[str, Any] | None:
    return None if d is None else {_swap_name(k): v for k, v in d.items()}


def swap_raw(raw: Any) -> Any:
    """``Raw2D`` with every left/right name exchanged (positions unchanged)."""
    sides = {"left": "right", "right": "left"}
    return replace(
        raw,
        keypoints_px=_swap_dict(raw.keypoints_px),
        score=_swap_dict(raw.score),
        world_xyz=_swap_dict(raw.world_xyz),
        wrist_image_xy={sides.get(k, k): v for k, v in raw.wrist_image_xy.items()},
    )


class LRConsistencyGuard:
    def __init__(
        self,
        min_score: float = 0.5,
        ratio: float = 0.5,
        min_sep: float = 0.25,
        max_gap: int = 5,
        min_parts: int = 1,
    ) -> None:
        self.min_score = min_score
        self.ratio = ratio
        self.min_sep = min_sep
        self.max_gap = max_gap
        self.min_parts = min_parts
        self._ref: dict[str, tuple[float, float]] | None = None
        self._gap = 0
        self._shoulder_w: float | None = None
        self.counts = {"keep": 0, "swap": 0, "reject": 0}
        self.last_decision = "keep"

    def reset(self) -> None:
        self._ref, self._gap, self._shoulder_w = None, 0, None

    def _points(self, raw: Any) -> dict[str, tuple[float, float]]:
        out = {}
        for n, (x, y) in raw.keypoints_px.items():
            if raw.score.get(n, 0.0) >= self.min_score and math.isfinite(x) and math.isfinite(y):
                out[n] = (float(x), float(y))
        return out

    def _costs(self, cur: dict[str, tuple[float, float]], parts: tuple[str, ...]) -> tuple[float, float, int]:
        """(same, cross, n_parts) over the parts present on both sides in both
        frames whose left and right points are >= min_sep x shoulder width apart
        in both frames (a part with L and R on top of each other carries no
        side information)."""
        ref = self._ref or {}
        min_d = self.min_sep * (self._shoulder_w or 0.0)
        same = cross = 0.0
        n = 0
        for p in parts:
            a, b = cur.get(f"left_{p}"), cur.get(f"right_{p}")
            pa, pb = ref.get(f"left_{p}"), ref.get(f"right_{p}")
            if a is None or b is None or pa is None or pb is None:
                continue
            if math.dist(a, b) < min_d or math.dist(pa, pb) < min_d:
                continue
            same += math.dist(a, pa) + math.dist(b, pb)
            cross += math.dist(a, pb) + math.dist(b, pa)
            n += 1
        return same, cross, n

    def _vote(self, cur: dict[str, tuple[float, float]], parts: tuple[str, ...], min_n: int) -> str | None:
        """'same' / 'cross' / None (no decisive evidence)."""
        if self._shoulder_w is None:
            return None
        same, cross, n = self._costs(cur, parts)
        if n < min_n:
            return None
        if cross < self.ratio * same:
            return "cross"
        if same < self.ratio * cross:
            return "same"
        return None

    def apply(self, raw: Any) -> Any:
        """Returns ``raw`` (keep), the swapped ``Raw2D`` (swap) or None (reject /
        no body). ``self.last_decision`` holds the decision."""
        if raw is None:
            self._gap += 1
            self.last_decision = "keep"
            return None
        if self._ref is not None and self._gap > self.max_gap:
            self.reset()
        cur = self._points(raw)
        decision = "keep"
        if self._ref is not None:
            torso = self._vote(cur, TORSO_PARTS, self.min_parts)
            arms = self._vote(cur, ARM_PARTS, 1)
            if torso == "cross" and arms != "same":
                decision = "swap"
            elif (torso == "cross" and arms == "same") or (torso == "same" and arms == "cross"):
                decision = "reject"
        self.counts[decision] += 1
        self.last_decision = decision
        if decision == "reject":
            self._gap += 1
            return None
        out = swap_raw(raw) if decision == "swap" else raw
        pts = self._points(out)
        self._ref = pts
        self._gap = 0
        ls, rs = pts.get("left_shoulder"), pts.get("right_shoulder")
        if ls is not None and rs is not None:
            w = math.dist(ls, rs)
            # slow running estimate; the first width seeds it
            self._shoulder_w = w if self._shoulder_w is None else 0.9 * self._shoulder_w + 0.1 * w
        return out
