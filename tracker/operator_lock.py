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
  The FIRST acquisition of a session has no identity check by design (there is
  nothing to compare with yet: whoever is acquired is enrolled). Its barrier is
  the startup HOLD: the first acquisition is flagged ``reacquired`` like any
  other, and core does not command the robot until the deadman is released
  and pressed again -- the person at the deadman confirms who is tracked.
* **Tracking** (locked): each candidate's cost is the mean image distance of its
  torso points (both shoulders; both hips when both frames have them) to the
  locked operator's, matched label-agnostically (min over the two left/right
  assignments -- a label flip is the L/R guard's job, not a person switch) and
  normalised by the locked person's torso scale = max(shoulder width, shoulder-
  midpoint to hip-midpoint distance) -- the latter keeps a side-on operator,
  whose image shoulder width collapses, comparable. Best cost > ``gate`` -> no operator
  this frame; second-best within the gate and less than ``ambiguity_margin``
  more expensive -> ambiguous, no operator this frame. Never switches person.
* **Identity** (hw-safety re-review #3): the first acquisition enrolls the
  operator: torso clothing-colour signature (``torso_appearance``, mean over
  the first ``enroll_frames`` accepted frames) and torso scale / position.
  While tracking, a frame is rejected (no operator this frame; counts toward
  the gap) when
  - its signature steps more than ``step_tol`` (Hellinger) from the recent
    signature (EMA of accepted frames): someone stepped in front;
  - after enrollment, it is more than ``abs_tol`` from the enrolled one;
  - its torso scale differs by more than ``scale_jump`` x from the median of
    the last accepted frames (a closer person occluding the operator).
  A frame whose torso is mostly covered by the arms has no signature: only the
  scale check applies.
* **Re-acquisition**: after more than ``max_gap`` consecutive frames without
  the operator the lock is released. Once an operator is enrolled, only a
  candidate with a full upper body whose signature is within ``abs_tol`` of the
  enrolled one, whose torso centre is within ``reacq_radius`` torso scales of
  where the operator was last seen and whose scale is within ``scale_jump`` of
  the operator's -- for ``reacq_confirm`` consecutive frames -- is acquired.
  Anyone else is never acquired (no operator: D8 holds / E-stops). The
  identity is never re-enrolled: a different operator needs a new session
  (sidecar / tracker restart, ``forget()``). ``reacquired`` is True on every
  acquiring frame, the first one included, so callers reset their temporal
  state (depth lift, L/R guard, hands) and report ``operator_reacquired``
  (core latches a HOLD until the deadman is released and pressed again).

Clothing colour is a heuristic, not proof of identity (CRITERIA.md decision 13
has the measured margins); the deadman re-press latch is the barrier. A frame
without an operator is reported as no body: TeleopStep's source-loss rule (D8)
runs (grace, then ramp to the safe pose, E-stop at 3 s if it lasts). The HOLD
latched on ``operator_reacquired`` does NOT block that D8 ramp / E-stop during
a loss; it only blocks *resuming* teleoperation until a deadman release ->
press. The flag lives on one frame, so its carriers keep it sticky until a
frame with a body is delivered (``itu_sidecar.pipeline.PipelineEngine``,
``tracker.realsense_tracker.RealSenseTracker``). Deterministic.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np

TORSO = ("left_shoulder", "right_shoulder", "left_hip", "right_hip")
UPPER_BODY = ("left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist")


def _swap(n: str) -> str:
    return "right" + n[4:] if n.startswith("left") else "left" + n[5:]


HUE_BINS = 12        # chromatic torso pixels (S, V >= CHROMA_MIN) by hue
GREY_BINS = 4        # achromatic torso pixels by brightness (black / dark / light / white)
CHROMA_MIN = 50      # OpenCV HSV saturation / value (0..255) below which hue is noise
TORSO_SHRINK = 0.25  # fraction of the shoulder-hip box removed on each side (arms, background)
ARM_RADIUS = 0.2     # x shoulder width: pixels this close to an arm segment are not torso
HAND_EXTEND = 0.4    # forearm segment extended past the wrist by this x its length (the hand)
MIN_TORSO_VISIBLE = 0.3  # fraction of the box that must remain after removing the arms
MAX_SAMPLES = 20000      # torso pixels sampled (regular stride) per candidate


def _seg_dist(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    t = np.clip(((p - a) @ ab) / max(float(ab @ ab), 1e-9), 0.0, 1.0)
    return np.linalg.norm(p - (a + t[:, None] * ab), axis=1)


def torso_appearance(rgb: Any, keypoints_px: dict[str, tuple[float, float]],
                     score: dict[str, float], min_score: float = 0.5) -> np.ndarray | None:
    """Clothing colour signature of the torso: a normalised histogram of
    HUE_BINS hue bins (chromatic pixels) + GREY_BINS brightness bins
    (achromatic pixels, where hue is noise) over the shoulder-hip box shrunk by
    TORSO_SHRINK per side (shoulders only: a box of 0.8 x shoulder width below
    them). None when the shoulders are not visible or the box is under 64 px.
    Deterministic (OpenCV RGB->HSV, fixed bins)."""
    import cv2

    def pt(n: str) -> tuple[float, float] | None:
        p = keypoints_px.get(n)
        if p is None or score.get(n, 0.0) < min_score or not all(math.isfinite(v) for v in p):
            return None
        return float(p[0]), float(p[1])

    ls, rs = pt("left_shoulder"), pt("right_shoulder")
    if ls is None or rs is None:
        return None
    lh, rh = pt("left_hip"), pt("right_hip")
    xs, ys = [ls[0], rs[0]], [ls[1], rs[1]]
    if lh is not None and rh is not None:
        xs += [lh[0], rh[0]]
        ys += [lh[1], rh[1]]
    else:
        ys.append(max(ys) + 0.8 * math.dist(ls, rs))
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    dx, dy = TORSO_SHRINK * (x1 - x0), TORSO_SHRINK * (y1 - y0)
    h, w = rgb.shape[:2]
    xa, xb = int(max(0, math.floor(x0 + dx))), int(min(w, math.ceil(x1 - dx)))
    ya, yb = int(max(0, math.floor(y0 + dy))), int(min(h, math.ceil(y1 - dy)))
    if xb <= xa or yb <= ya or (xb - xa) * (yb - ya) < 64:
        return None
    # arms / hands in front of the torso are not clothing: drop pixels within
    # ARM_RADIUS x shoulder width of each visible arm (forearm extended past the
    # wrist by HAND_EXTEND x its length, covering the hand)
    step = max(1, int(math.sqrt((xb - xa) * (yb - ya) / MAX_SAMPLES)))  # bounded cost on big images
    yy, xx = np.mgrid[ya:yb:step, xa:xb:step]
    px = np.stack([xx.ravel() + 0.5, yy.ravel() + 0.5], axis=1)
    keep = np.ones(len(px), dtype=bool)
    r = ARM_RADIUS * math.dist(ls, rs)
    for side in ("left", "right"):
        sh, el, wr = pt(f"{side}_shoulder"), pt(f"{side}_elbow"), pt(f"{side}_wrist")
        segs = []
        if sh is not None and el is not None:
            segs.append((sh, el))
        if el is not None and wr is not None:
            segs.append((el, (wr[0] + HAND_EXTEND * (wr[0] - el[0]), wr[1] + HAND_EXTEND * (wr[1] - el[1]))))
        for a_, b_ in segs:
            keep &= _seg_dist(px, np.array(a_), np.array(b_)) > r
    if keep.sum() < MIN_TORSO_VISIBLE * len(px):
        return None  # torso mostly covered by the arms this frame: no measurement
    hsv = cv2.cvtColor(np.ascontiguousarray(rgb[ya:yb:step, xa:xb:step]), cv2.COLOR_RGB2HSV).reshape(-1, 3)[keep]
    hue, sat, val = hsv[:, 0].astype(np.int64), hsv[:, 1], hsv[:, 2]
    chroma = (sat >= CHROMA_MIN) & (val >= CHROMA_MIN)
    # soft (linear) binning: a colour on a bin edge must not flip bins with lighting
    hist = np.zeros(HUE_BINS + GREY_BINS)
    pos = hue[chroma] * (HUE_BINS / 180.0) - 0.5  # hue is circular
    lo = np.floor(pos).astype(np.int64)
    frac = pos - lo
    np.add.at(hist, lo % HUE_BINS, 1.0 - frac)
    np.add.at(hist, (lo + 1) % HUE_BINS, frac)
    pos = np.clip(val[~chroma] * (GREY_BINS / 256.0) - 0.5, 0.0, GREY_BINS - 1.0)  # brightness is not
    lo = np.minimum(np.floor(pos).astype(np.int64), GREY_BINS - 2)
    frac = pos - lo
    np.add.at(hist, HUE_BINS + lo, 1.0 - frac)
    np.add.at(hist, HUE_BINS + lo + 1, frac)
    return hist / hist.sum()


def appearance_distance(p: np.ndarray, q: np.ndarray) -> float:
    """Hellinger distance of two normalised histograms, in [0, 1]."""
    bc = float(np.sum(np.sqrt(np.clip(p, 0, None) * np.clip(q, 0, None))))
    return math.sqrt(max(0.0, 1.0 - bc))


@dataclass
class Candidate:
    """One detected person: canonical-name pixel keypoints and scores, and the
    torso appearance histogram (``torso_appearance``) when the caller has the image."""

    keypoints_px: dict[str, tuple[float, float]]
    score: dict[str, float]
    appearance: np.ndarray | None = None


@dataclass
class OperatorLock:
    min_score: float = 0.5
    gate: float = 0.5               # x locked torso scale
    ambiguity_margin: float = 0.25  # x locked torso scale
    max_gap: int = 5                # frames without the operator before the lock is released
    enroll_frames: int = 30         # accepted frames averaged into the enrolled signature
    step_tol: float = 0.45          # Hellinger, frame signature vs recent EMA
    abs_tol: float = 0.72           # Hellinger, frame signature vs enrolled
    scale_jump: float = 1.3         # torso scale vs median of the last accepted frames
    reacq_radius: float = 1.5       # x torso scale, around the last seen position
    reacq_confirm: int = 5          # consecutive matching frames to re-acquire
    ema_alpha: float = 0.3
    _ref: dict[str, tuple[float, float]] | None = field(default=None, repr=False)
    _ref_width: float = 0.0
    _gap: int = 0
    _enroll: list = field(default_factory=list, repr=False)
    _sig: np.ndarray | None = field(default=None, repr=False)  # enrolled signature
    _ema: np.ndarray | None = field(default=None, repr=False)  # recent signature
    _scales: deque = field(default_factory=lambda: deque(maxlen=5), repr=False)
    _last_seen: tuple[float, float] | None = None
    _confirm: int = 0
    _confirm_ref: dict[str, tuple[float, float]] | None = field(default=None, repr=False)
    _has_operator: bool = False  # an operator was acquired in this session
    reacquired: bool = False
    last_decision: str = "none"
    counts: dict[str, int] = field(default_factory=lambda: {
        "acquire": 0, "reacquire": 0, "track": 0, "outside_gate": 0, "ambiguous": 0, "no_candidate": 0,
        "identity_step": 0, "identity_mismatch": 0, "scale_jump": 0, "not_operator": 0, "confirming": 0})

    @property
    def enrolled(self) -> bool:
        """An operator was acquired in this session (its identity is kept)."""
        return self._has_operator

    def reset(self) -> None:
        """Release the lock (keeps the enrolled identity)."""
        self._ref, self._ref_width, self._gap = None, 0.0, 0
        self._confirm, self._confirm_ref = 0, None

    def forget(self) -> None:
        """Release the lock AND the enrolled identity (new session only)."""
        self.reset()
        self._enroll, self._sig, self._ema, self._last_seen = [], None, None, None
        self._scales.clear()
        self._has_operator = False

    def _pts(self, c: Candidate, names: tuple[str, ...]) -> dict[str, tuple[float, float]]:
        out = {}
        for n in names:
            p = c.keypoints_px.get(n)
            if p is not None and c.score.get(n, 0.0) >= self.min_score and all(math.isfinite(v) for v in p):
                out[n] = (float(p[0]), float(p[1]))
        return out

    def _cost(self, c: Candidate, ref: dict[str, tuple[float, float]] | None = None,
              width: float | None = None) -> float:
        ref = self._ref if ref is None else ref
        width = self._ref_width if width is None else width
        assert ref is not None
        cur = self._pts(c, TORSO)
        best = math.inf
        for flip in (False, True):
            ds = []
            for n, p in ref.items():
                q = cur.get(_swap(n) if flip else n)
                if q is not None:
                    ds.append(math.dist(p, q))
            # shoulders are required for a valid comparison
            if all((_swap(n) if flip else n) in cur for n in ("left_shoulder", "right_shoulder")) and ds:
                best = min(best, sum(ds) / len(ds) / max(width, 1e-6))
        return best

    def _scale_center(self, c: Candidate) -> tuple[float, tuple[float, float]] | None:
        """(torso scale, shoulder midpoint): scale = max(shoulder width, shoulder-
        midpoint to hip-midpoint distance)."""
        pts = self._pts(c, TORSO)
        if "left_shoulder" not in pts or "right_shoulder" not in pts:
            return None
        ls, rs = pts["left_shoulder"], pts["right_shoulder"]
        sm = ((ls[0] + rs[0]) / 2, (ls[1] + rs[1]) / 2)
        scale = math.dist(ls, rs)
        if "left_hip" in pts and "right_hip" in pts:
            hm = ((pts["left_hip"][0] + pts["right_hip"][0]) / 2, (pts["left_hip"][1] + pts["right_hip"][1]) / 2)
            scale = max(scale, math.dist(sm, hm))
        return scale, sm

    def _full_upper_body(self, c: Candidate) -> bool:
        return len(self._pts(c, UPPER_BODY)) == len(UPPER_BODY)

    def _acquire_first(self, cands: list[Candidate], image_w: float) -> int | None:
        best, best_s = None, -math.inf
        for i, c in enumerate(cands):
            if not self._full_upper_body(c):
                continue
            pts = self._pts(c, UPPER_BODY)
            w = math.dist(pts["left_shoulder"], pts["right_shoulder"])
            cx = 0.5 * (pts["left_shoulder"][0] + pts["right_shoulder"][0])
            central = 1.0 - 0.5 * min(1.0, abs(cx - image_w / 2.0) / max(image_w / 2.0, 1e-6))
            s = w * central
            if s > best_s:
                best, best_s = i, s
        return best

    def _sig_ref(self) -> np.ndarray | None:
        if self._sig is not None:
            return self._sig
        return np.mean(self._enroll, axis=0) if self._enroll else None

    def _matches_operator(self, c: Candidate) -> bool:
        """Re-acquisition test against the enrolled operator (module doc)."""
        ref = self._sig_ref()
        sc = self._scale_center(c)
        if ref is None or c.appearance is None or sc is None or not self._full_upper_body(c):
            return False  # identity cannot be verified -> not the operator
        if appearance_distance(ref, c.appearance) > self.abs_tol:
            return False
        if self._scales:
            med = float(np.median(self._scales))
            if not (1.0 / self.scale_jump <= sc[0] / med <= self.scale_jump):
                return False
            if self._last_seen is not None and math.dist(sc[1], self._last_seen) > self.reacq_radius * med:
                return False
        return True

    def _reacquire(self, cands: list[Candidate]) -> int | None:
        matches = [i for i, c in enumerate(cands) if self._matches_operator(c)]
        if len(matches) != 1:
            self._confirm, self._confirm_ref = 0, None
            self.last_decision = "not_operator" if not matches else "ambiguous"
            self.counts[self.last_decision] += 1
            return None
        i = matches[0]
        c = cands[i]
        sc = self._scale_center(c)
        assert sc is not None
        # the confirming frames must be one continuous person
        if self._confirm_ref is not None and self._cost(c, self._confirm_ref, sc[0]) > self.gate:
            self._confirm = 0
        self._confirm += 1
        self._confirm_ref = self._pts(c, TORSO)
        if self._confirm < self.reacq_confirm:
            self.last_decision = "confirming"
            self.counts["confirming"] += 1
            return None
        self._confirm, self._confirm_ref = 0, None
        return i

    def select(self, cands: list[Candidate], image_w: float) -> int | None:
        """Index of the operator among ``cands`` or None (no operator this frame)."""
        self.reacquired = False
        if self._ref is not None and self._gap > self.max_gap:
            self.reset()
        if self._ref is None:
            if self.enrolled:
                i = self._reacquire(cands)
                if i is None:
                    return None
                kind = "reacquire"
            else:
                i = self._acquire_first(cands, image_w)
                if i is None:
                    self.last_decision = "no_candidate"
                    self.counts["no_candidate"] += 1
                    return None
                kind = "acquire"
            self.reacquired = True
            self._has_operator = True
            self.last_decision = kind
            self.counts[kind] += 1
            self._ema = None
            self._scales.clear()
            self._accept(cands[i])
            return i
        costs = sorted((self._cost(c), i) for i, c in enumerate(cands))
        if not costs or costs[0][0] > self.gate:
            return self._reject("outside_gate" if costs else "no_candidate")
        if len(costs) > 1 and costs[1][0] <= self.gate and costs[1][0] - costs[0][0] < self.ambiguity_margin:
            return self._reject("ambiguous")
        i = costs[0][1]
        why = self._identity_change(cands[i])
        if why is not None:
            return self._reject(why)
        self.last_decision = "track"
        self.counts["track"] += 1
        self._accept(cands[i])
        return i

    def _identity_change(self, c: Candidate) -> str | None:
        sc = self._scale_center(c)
        if sc is not None and self._scales:
            r = sc[0] / float(np.median(self._scales))
            if not (1.0 / self.scale_jump <= r <= self.scale_jump):
                return "scale_jump"
        h = c.appearance
        if h is not None:
            if self._ema is not None and appearance_distance(self._ema, h) > self.step_tol:
                return "identity_step"
            if self._sig is not None and appearance_distance(self._sig, h) > self.abs_tol:
                return "identity_mismatch"
        return None

    def _reject(self, why: str) -> None:
        self.last_decision = why
        self.counts[why] += 1
        self._gap += 1
        return None

    def miss(self) -> None:
        """A frame where the model found nobody at all."""
        self.reacquired = False
        if self._ref is not None:
            self._gap += 1
        else:
            self._confirm, self._confirm_ref = 0, None
        self.last_decision = "no_candidate"
        self.counts["no_candidate"] += 1

    def _accept(self, c: Candidate) -> None:
        self._ref = self._pts(c, TORSO)
        self._gap = 0
        sc = self._scale_center(c)
        if sc is not None:
            self._ref_width = sc[0]
            self._scales.append(sc[0])
            self._last_seen = sc[1]
        h = c.appearance
        if h is not None:
            self._ema = h if self._ema is None else (1 - self.ema_alpha) * self._ema + self.ema_alpha * h
            if self._sig is None:
                self._enroll.append(h)
                if len(self._enroll) >= self.enroll_frames:
                    self._sig = np.mean(self._enroll, axis=0)
                    self._enroll = []
