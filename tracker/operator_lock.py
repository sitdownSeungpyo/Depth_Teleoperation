"""Operator lock: pick THE operator among several detected people, with continuity.

Multi-person pose models return several people per frame in an order that can
change frame to frame (RTMPose: detector order). Taking "person 0" switches
between people whenever a bystander is in view, and every downstream temporal
filter (depth lift, L/R guard, keypoint smoother, joint filter) then mixes two
bodies. This selector keeps one operator:

* **Acquisition** (no lock): among candidates with a full upper body (both
  shoulders, elbows and wrists at score >= ``min_score``), take the one with the
  largest ``shoulder width x centrality`` (centrality = 1 - 0.5 x |torso x -
  image centre| / half width). None qualifies -> no operator this frame.
* **Tracking** (locked): each candidate's cost is the mean image distance of its
  torso points (both shoulders; both hips when both frames have them) to the
  locked operator's, matched label-agnostically (min over the two left/right
  assignments -- a label flip is the L/R guard's job, not a person switch) and
  normalised by the locked person's torso scale = max(shoulder width, shoulder-
  midpoint to hip-midpoint distance) -- the latter keeps a side-on operator,
  whose image shoulder width collapses, comparable. Best cost > ``gate`` -> no operator
  this frame; second-best within the gate and less than ``ambiguity_margin``
  more expensive -> ambiguous, no operator this frame. Never switches person.
* **Re-acquisition**: after more than ``max_gap`` consecutive frames without the
  operator the lock is released and the next frame acquires again;
  ``reacquired`` is then True for that frame so the caller resets its temporal
  state (depth lift, L/R guard).

A frame without an operator is reported as no body: TeleopStep's source-loss rule
(D8) holds, ramps to the safe pose and E-stops at 3 s if it lasts. Deterministic.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

TORSO = ("left_shoulder", "right_shoulder", "left_hip", "right_hip")
UPPER_BODY = ("left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist")


def _swap(n: str) -> str:
    return "right" + n[4:] if n.startswith("left") else "left" + n[5:]


@dataclass
class Candidate:
    """One detected person: canonical-name pixel keypoints and scores."""

    keypoints_px: dict[str, tuple[float, float]]
    score: dict[str, float]


@dataclass
class OperatorLock:
    min_score: float = 0.5
    gate: float = 0.5               # x locked torso scale
    ambiguity_margin: float = 0.25  # x locked torso scale
    max_gap: int = 5                # frames without the operator before re-acquisition
    _ref: dict[str, tuple[float, float]] | None = field(default=None, repr=False)
    _ref_width: float = 0.0
    _gap: int = 0
    reacquired: bool = False
    last_decision: str = "none"
    counts: dict[str, int] = field(default_factory=lambda: {
        "acquire": 0, "track": 0, "outside_gate": 0, "ambiguous": 0, "no_candidate": 0})

    def reset(self) -> None:
        self._ref, self._ref_width, self._gap = None, 0.0, 0

    def _pts(self, c: Candidate, names: tuple[str, ...]) -> dict[str, tuple[float, float]]:
        out = {}
        for n in names:
            p = c.keypoints_px.get(n)
            if p is not None and c.score.get(n, 0.0) >= self.min_score and all(math.isfinite(v) for v in p):
                out[n] = (float(p[0]), float(p[1]))
        return out

    def _cost(self, c: Candidate) -> float:
        assert self._ref is not None
        cur = self._pts(c, TORSO)
        best = math.inf
        for flip in (False, True):
            ds = []
            for n, p in self._ref.items():
                q = cur.get(_swap(n) if flip else n)
                if q is not None:
                    ds.append(math.dist(p, q))
            # shoulders are required for a valid comparison
            if all((_swap(n) if flip else n) in cur for n in ("left_shoulder", "right_shoulder")) and ds:
                best = min(best, sum(ds) / len(ds) / max(self._ref_width, 1e-6))
        return best

    def _acquire(self, cands: list[Candidate], image_w: float) -> int | None:
        best, best_s = None, -math.inf
        for i, c in enumerate(cands):
            pts = self._pts(c, UPPER_BODY)
            if len(pts) < len(UPPER_BODY):
                continue
            w = math.dist(pts["left_shoulder"], pts["right_shoulder"])
            cx = 0.5 * (pts["left_shoulder"][0] + pts["right_shoulder"][0])
            central = 1.0 - 0.5 * min(1.0, abs(cx - image_w / 2.0) / max(image_w / 2.0, 1e-6))
            s = w * central
            if s > best_s:
                best, best_s = i, s
        return best

    def select(self, cands: list[Candidate], image_w: float) -> int | None:
        """Index of the operator among ``cands`` or None (no operator this frame)."""
        self.reacquired = False
        if self._ref is not None and self._gap > self.max_gap:
            self.reset()
        if self._ref is None:
            i = self._acquire(cands, image_w)
            if i is None:
                self.last_decision = "no_candidate"
                self.counts["no_candidate"] += 1
                return None
            self.reacquired = True
            self.last_decision = "acquire"
            self.counts["acquire"] += 1
            self._update(cands[i])
            return i
        costs = sorted((self._cost(c), i) for i, c in enumerate(cands))
        if not costs or costs[0][0] > self.gate:
            self.last_decision = "outside_gate" if costs else "no_candidate"
            self.counts[self.last_decision] += 1
            self._gap += 1
            return None
        if len(costs) > 1 and costs[1][0] <= self.gate and costs[1][0] - costs[0][0] < self.ambiguity_margin:
            self.last_decision = "ambiguous"
            self.counts["ambiguous"] += 1
            self._gap += 1
            return None
        i = costs[0][1]
        self.last_decision = "track"
        self.counts["track"] += 1
        self._update(cands[i])
        return i

    def miss(self) -> None:
        """A frame where the model found nobody at all."""
        self.reacquired = False
        if self._ref is not None:
            self._gap += 1
        self.last_decision = "no_candidate"
        self.counts["no_candidate"] += 1

    def _update(self, c: Candidate) -> None:
        pts = self._pts(c, TORSO)
        self._ref = pts
        self._gap = 0
        if "left_shoulder" in pts and "right_shoulder" in pts:
            ls, rs = pts["left_shoulder"], pts["right_shoulder"]
            scale = math.dist(ls, rs)
            if "left_hip" in pts and "right_hip" in pts:
                sm = ((ls[0] + rs[0]) / 2, (ls[1] + rs[1]) / 2)
                hm = ((pts["left_hip"][0] + pts["right_hip"][0]) / 2, (pts["left_hip"][1] + pts["right_hip"][1]) / 2)
                scale = max(scale, math.dist(sm, hm))
            self._ref_width = scale
