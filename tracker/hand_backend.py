"""Pluggable hand-tracking backends.

A ``HandBackend`` consumes one RGB frame plus the body's 2D wrist coordinates
(from MediaPipe Pose) and returns per-side hand landmarks in image-aligned
metric axes, wrist-relative. RealSenseTracker translates them onto the body
wrist position so the aligner can rotate everything together into the torso
frame.

Backends:
    - :class:`MediaPipeHandBackend` — MediaPipe Tasks HandLandmarker (CPU, 7.5 MB):
      wrist-centred crops (scale from the optional ``hand_scale_px`` hint),
      full-frame fallback, 1:1 side assignment, all 21 landmarks forwarded.
    - :class:`HamerHandBackend` — Berkeley HaMeR (PyTorch + MANO, GPU, ~1.5 GB).
      See :mod:`tracker.hamer_hand_backend`.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

log = logging.getLogger(__name__)

# Canonical landmark indices we forward to the retargeter (subset of MediaPipe's
# 21 hand landmarks). Keep the names stable across backends.
HAND_WRIST_IDX = 0
HAND_INDEX_MCP_IDX = 5
HAND_MIDDLE_MCP_IDX = 9
HAND_PINKY_MCP_IDX = 17
HAND_LANDMARK_TO_SUFFIX: dict[int, str] = {
    HAND_WRIST_IDX: "hand_wrist",
    HAND_INDEX_MCP_IDX: "hand_index_mcp",
    HAND_MIDDLE_MCP_IDX: "hand_middle_mcp",
    HAND_PINKY_MCP_IDX: "hand_pinky_mcp",
}
# WP4(a) gripper (core/gripper.py): thumb / index fingertips. Forwarded only by a tracker
# with ``forward_gripper_landmarks`` set (gripper.enabled), as keypoints WITHOUT a confidence
# entry, so SkeletonFrame.mean_confidence and every gripper-off path stay unchanged. Kept
# out of HAND_LANDMARK_TO_SUFFIX for that reason (and the C++ skeleton assembler mirrors it).
HAND_THUMB_TIP_IDX = 4
HAND_INDEX_TIP_IDX = 8
HAND_GRIPPER_LANDMARK_TO_SUFFIX: dict[int, str] = {
    HAND_THUMB_TIP_IDX: "hand_thumb_tip",
    HAND_INDEX_TIP_IDX: "hand_index_tip",
}


def warn_if_no_gripper_landmarks(hand_backend: object, where: str) -> bool:
    """WP4(a): log one WARNING when the gripper is enabled but ``hand_backend`` (a
    HandBackend, None, or the replay / mock source named in ``where``) cannot provide the
    thumb / index tips — the gripper then never sees a hand and holds its initial state.
    Returns True when it warned."""
    if bool(getattr(hand_backend, "PROVIDES_GRIPPER_LANDMARKS", False)):
        return False
    what = "no hand backend" if hand_backend is None else type(hand_backend).__name__
    log.warning(
        "gripper.enabled but the hand source (%s, %s) does not provide thumb / index tip "
        "landmarks (4 / 8): the gripper will hold its initial state. Use the MediaPipe hand "
        "backend (or a replay that contains <side>_hand_thumb_tip / _index_tip).", what, where)
    return True


@dataclass
class HandDetection:
    """One detected hand. ``landmarks`` keyed by MediaPipe-style index, values
    are wrist-relative metric vectors in image-aligned axes (+x right, +y down,
    +z away from camera)."""

    side: str  # "left" | "right"
    landmarks: dict[int, NDArray[np.float64]]
    confidence: float
    # Diagnostics (not on the wire): full-image pixel landmarks (n, 2) and which
    # landmarker call produced the hand ("crop" / "full"); None / "" if unknown.
    image_px: NDArray[np.float64] | None = None
    source: str = ""


class HandBackend(ABC):
    """Abstract base for hand-tracking backends."""

    # Returns landmarks 4 / 8 (thumb / index tips) for the WP4(a) gripper. False unless a
    # backend states otherwise (HaMeR returns only 0 / 5 / 9 / 17).
    PROVIDES_GRIPPER_LANDMARKS = False

    @abstractmethod
    def start(self) -> None:
        """Allocate models/resources. Called once before the first detect()."""

    @abstractmethod
    def stop(self) -> None:
        """Release models/resources."""

    @abstractmethod
    def detect(
        self,
        rgb_image: NDArray[np.uint8],
        timestamp_ms: int,
        body_wrist_image_xy: dict[str, tuple[float, float]],
    ) -> list[HandDetection]:
        """Run hand detection on one RGB frame.

        Parameters
        ----------
        rgb_image:
            HxWx3 uint8 image (RGB).
        timestamp_ms:
            Monotonic millisecond timestamp (required by MediaPipe VIDEO mode).
        body_wrist_image_xy:
            Body left/right wrist positions in *normalized* image coords
            ([0, 1] range) — used to assign detected hands to a side.

        Returns
        -------
        Up to two :class:`HandDetection` (one per side).
        """


# Wrist-centred crop: side = CROP_SCALE x the arm's forearm length in pixels
# (``hand_scale_px``), clamped to [CROP_MIN_PX, min(h, w)]; without a hint,
# CROP_DEFAULT_FRAC x min(h, w). A hand fits in ~0.75 forearm from the wrist in
# any direction, so 2.4 x forearm leaves margin for the palm detector.
CROP_SCALE = 2.4
CROP_MIN_PX = 96
CROP_DEFAULT_FRAC = 0.35
# Crop-size hysteresis: keep the previous side length unless the wanted one
# differs by more than this fraction (a crop that rescales every frame shifts
# the hand in the landmarker's normalised coordinates and defeats its tracking).
CROP_SIZE_HYST = 0.15

# Orientation outlier gate (per side, wall clock from timestamp_ms): a hand whose
# palm frame (landmarks 0 / 5 / 17, wrist-relative, camera axes) differs from the
# last ACCEPTED hand by more than ORI_MAX_RATE_RAD_S x the frame step (time since
# the previous detect() call) is replaced by that last accepted hand ("held") --
# at most ORI_CONFIRM frames in a row, then the new orientation is accepted as
# real. Reference dropped after ORI_RESET_MS. The allowance is per frame step,
# not per time since the last accepted hand: a held hand is re-emitted as the
# current orientation, so widening the gate with every held frame opened it
# (>= pi after 4 frames at 25 fps) exactly during MediaPipe's palm-flip
# sequences (wt_sofie: alternating ~2.5 rad flips accepted on the 2nd-3rd frame).
# Time the side had NO hand (dropout bridge) is still real time the wrist could
# turn in: the reference time is the later of the last accepted and the last
# gate-held frame of the side, and the gap beyond one frame step counts at
# ORI_BRIDGE_RATE_RAD_S, the real-wrist bound (hw-safety re-review #7 F2: a real
# 7.5 rad/s turn across a 3-frame dropout was held ~100 ms, then emitted as one
# 1.75 rad step). Not at ORI_MAX_RATE_RAD_S: that let a 2.5 rad flip through
# after a 2-frame dropout at 25 fps (2.88 rad allowance).
ORI_MAX_RATE_RAD_S = 24.0  # ~0.8 rad/frame at 30 fps; real wrist rotation stays < 10 rad/s
ORI_BRIDGE_RATE_RAD_S = 10.0  # per s of dropout gap beyond one frame step
ORI_CONFIRM = 3
ORI_RESET_MS = 200
# Dropout bridge: a side with a body wrist but no hand this frame re-emits its
# last accepted hand ("held") while that is at most HOLD_MAX_MS old. Downstream
# (core/retarget.py) a missing hand sets the wrist joints to 0, so a one-frame
# dropout would otherwise slew the wrist toward 0 and back.
HOLD_MAX_MS = 100


def hand_rotation(landmarks: dict[int, NDArray[np.float64]]) -> NDArray[np.float64] | None:
    """Palm frame from wrist-relative landmarks 0 (wrist), 5 (index MCP), 17
    (pinky MCP): x = index - pinky, y = wrist -> MCP midpoint orthogonalised,
    z = x cross y. None if a landmark is missing / non-finite / degenerate."""
    pts = [landmarks.get(i) for i in (HAND_WRIST_IDX, HAND_INDEX_MCP_IDX, HAND_PINKY_MCP_IDX)]
    if any(p is None or not np.all(np.isfinite(p)) for p in pts):
        return None
    w, i, k = (np.asarray(p, dtype=np.float64) for p in pts)
    x = i - k
    nx = float(np.linalg.norm(x))
    if nx < 1e-9:
        return None
    x = x / nx
    d = 0.5 * (i + k) - w
    y = d - float(np.dot(d, x)) * x
    ny = float(np.linalg.norm(y))
    if ny < 1e-9:
        return None
    y = y / ny
    return np.column_stack((x, y, np.cross(x, y)))


def rotation_angle(r0: NDArray[np.float64], r1: NDArray[np.float64]) -> float:
    c = (float(np.trace(r0.T @ r1)) - 1.0) / 2.0
    return float(np.arccos(min(1.0, max(-1.0, c))))


def _log_so3(r: NDArray[np.float64]) -> NDArray[np.float64]:
    """Rotation vector (axis x angle) of a rotation matrix."""
    th = rotation_angle(np.eye(3), r)
    if th < 1e-9:
        return np.zeros(3)
    if th > np.pi - 1e-6:
        a = (r + np.eye(3)) / 2.0
        ax = a[:, int(np.argmax(np.diag(a)))]
        return ax / np.linalg.norm(ax) * th
    w = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    return w / (2.0 * np.sin(th)) * th


def _exp_so3(w: NDArray[np.float64]) -> NDArray[np.float64]:
    th = float(np.linalg.norm(w))
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    kk = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + np.sin(th) * kk + (1.0 - np.cos(th)) * (kk @ kk)


# Palm-orientation smoothing (One-Euro on SO(3)): per side, the filtered palm
# frame Rf moves toward the measured frame R by alpha(cutoff) along the geodesic,
# cutoff = ORI_SMOOTH_FC + ORI_SMOOTH_BETA x speed. The speed estimate is the 3D
# palm angular speed but capped by the 2D image-shape change speed (angle and
# log-length of index-MCP->pinky-MCP and wrist->middle-MCP): MediaPipe's 3D hand
# orientation jitters while its 2D landmarks are stable, so a 3D jump the image
# does not support does not open the filter. All 21 wrist-relative landmarks are
# rotated by Rf R^T (hand shape kept, orientation smoothed). Measured lag at a
# steady 3 rad/s hand rotation: <= 50 ms on every axis for a well-spread palm
# (tests/test_hand_backend_crop.py); edge-on palms (see ORI_SMOOTH_DEGEN_*) are
# smoothed harder, up to 1 / ORI_SMOOTH_DEGEN_MIN (3.3x) that lag.
ORI_SMOOTH_FC = 2.2     # Hz, cutoff at rest
ORI_SMOOTH_BETA = 0.2   # Hz per rad/s
ORI_SMOOTH_DC = 1.0     # Hz, speed-estimate low-pass
ORI_REASSIGN_HAND_SIZES = 1.0  # wrist image jump (x hand size) that resets the filter
# Edge-on palms (index-pinky MCP spread small vs the wrist->MCP length) carry an
# unreliable 3D across-direction: the cutoff is scaled by
# clip(spread_ratio / ORI_SMOOTH_DEGEN_RATIO, ORI_SMOOTH_DEGEN_MIN, 1).
ORI_SMOOTH_DEGEN_RATIO = 0.6   # 0 disables
ORI_SMOOTH_DEGEN_MIN = 0.3


def _shape2d(img: NDArray[np.float64] | None) -> NDArray[np.float64] | None:
    if img is None or len(img) <= HAND_PINKY_MCP_IDX:
        return None
    a = img[HAND_INDEX_MCP_IDX] - img[HAND_PINKY_MCP_IDX]
    b = img[HAND_MIDDLE_MCP_IDX] - img[HAND_WRIST_IDX]
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-9 or nb < 1e-9:
        return None
    return np.array([np.arctan2(a[1], a[0]), np.log(na), np.arctan2(b[1], b[0]), np.log(nb)])


def _palm_quality(lm: dict[int, NDArray[np.float64]]) -> float:
    """1 for a well-spread palm, down to ORI_SMOOTH_DEGEN_MIN for an edge-on one."""
    if ORI_SMOOTH_DEGEN_RATIO <= 0:
        return 1.0
    w, i, k = lm[HAND_WRIST_IDX], lm[HAND_INDEX_MCP_IDX], lm[HAND_PINKY_MCP_IDX]
    ratio = float(np.linalg.norm(i - k)) / max(float(np.linalg.norm(0.5 * (i + k) - w)), 1e-9)
    return float(min(1.0, max(ORI_SMOOTH_DEGEN_MIN, ratio / ORI_SMOOTH_DEGEN_RATIO)))


def _alpha(cutoff: float, dt: float) -> float:
    return 1.0 / (1.0 + 1.0 / (2.0 * np.pi * cutoff * dt))


class _OrientationFilter:
    """One side's palm-orientation One-Euro state (see ORI_SMOOTH_*)."""

    def __init__(self) -> None:
        self.r: NDArray[np.float64] | None = None
        self.shape: NDArray[np.float64] | None = None
        self.speed = 0.0

    def __call__(self, r: NDArray[np.float64], img: NDArray[np.float64] | None, dt: float,
                 quality: float = 1.0) -> NDArray[np.float64]:
        shape = _shape2d(img)
        if self.r is None:
            self.r, self.shape, self.speed = r, shape, 0.0
            return r
        w = _log_so3(self.r.T @ r)
        sp = float(np.linalg.norm(w)) / dt
        if shape is not None and self.shape is not None:
            d = shape - self.shape
            d[0] = np.arctan2(np.sin(d[0]), np.cos(d[0]))
            d[2] = np.arctan2(np.sin(d[2]), np.cos(d[2]))
            sp = min(sp, float(np.sum(np.abs(d))) / dt)
        self.shape = shape
        a_d = _alpha(ORI_SMOOTH_DC, dt)
        self.speed = a_d * sp + (1.0 - a_d) * self.speed
        cutoff = (ORI_SMOOTH_FC + ORI_SMOOTH_BETA * self.speed) * quality
        self.r = self.r @ _exp_so3(_alpha(cutoff, dt) * w)
        return self.r


@dataclass
class _Candidate:
    wrist_px: tuple[float, float]  # hand landmark 0, full-image pixels
    landmarks: dict[int, NDArray[np.float64]]  # wrist-relative metric
    confidence: float
    image_px: NDArray[np.float64]  # (n, 2) all image landmarks, full-image pixels
    source: str = ""


def _same_hand(a: _Candidate, b: _Candidate) -> bool:
    """Same physical hand: the image landmarks coincide (mean distance < 1/4 of
    the larger hand's wrist -> middle-MCP length). Two hands next to each other
    (crossed wrists) differ in their finger landmarks even when the wrists are
    close, so this is safer than a wrist-distance radius."""
    n = min(len(a.image_px), len(b.image_px))
    if n == 0:
        return False
    size = max(
        float(np.linalg.norm(a.image_px[min(HAND_MIDDLE_MCP_IDX, n - 1)] - a.image_px[0])),
        float(np.linalg.norm(b.image_px[min(HAND_MIDDLE_MCP_IDX, n - 1)] - b.image_px[0])),
        1.0,
    )
    return float(np.mean(np.linalg.norm(a.image_px[:n] - b.image_px[:n], axis=1))) < 0.25 * size


def assign_hands_to_sides(
    cands: list[tuple[float, float]],
    wrists_px: dict[str, tuple[float, float]],
    gate_px: dict[str, float],
) -> dict[str, int]:
    """Optimal side -> candidate index assignment (each used at most once).

    Maximises the number of assigned sides, then minimises the summed image
    distance hand-wrist <-> body-wrist; a pair farther apart than the side's
    ``gate_px`` is not allowed. Exhaustive over the (tiny) 2 x N problem, so it
    is exact (= Hungarian) and deterministic (ties: sides in sorted order,
    lower candidate index first).
    """
    sides = sorted(wrists_px)
    best: tuple[int, float, dict[str, int]] = (0, 0.0, {})

    def rec(i: int, used: frozenset[int], cost: float, cur: dict[str, int]) -> None:
        nonlocal best
        if i == len(sides):
            if len(cur) > best[0] or (len(cur) == best[0] and cost < best[1]):
                best = (len(cur), cost, dict(cur))
            return
        s = sides[i]
        for j, c in enumerate(cands):
            if j in used:
                continue
            d = float(np.hypot(c[0] - wrists_px[s][0], c[1] - wrists_px[s][1]))
            if d <= gate_px[s]:
                cur[s] = j
                rec(i + 1, used | {j}, cost + d, cur)
                del cur[s]
        rec(i + 1, used, cost, cur)

    rec(0, frozenset(), 0.0, {})
    return best[2]


def _dedupe(cands: list[_Candidate]) -> list[_Candidate]:
    """Drop a candidate that is the same hand as a more confident one (found in
    two overlapping crops). Stable for equal confidences."""
    keep: list[_Candidate] = []
    for c in sorted(cands, key=lambda c: -c.confidence):
        if not any(_same_hand(c, k) for k in keep):
            keep.append(c)
    return keep


class MediaPipeHandBackend(HandBackend):
    """MediaPipe Tasks HandLandmarker (default CPU backend).

    Per frame: one landmarker call on a wrist-centred crop per body wrist inside
    the image (VIDEO mode, one landmarker per side so each keeps MediaPipe's
    temporal tracking across frames -- IMAGE mode roughly doubled the
    frame-to-frame palm-orientation noise), then -- only if a side is still
    without a hand -- one full-frame call (VIDEO mode) as fallback. Candidates are mapped back to
    full-image pixels, de-duplicated (the same hand seen in both crops) and
    assigned to the sides by :func:`assign_hands_to_sides` against the BODY's
    wrists (gate = half the crop side), never by the model's handedness label
    (camera-perspective and unreliable after flips). All 21 landmarks are
    forwarded, wrist-relative; consumers pick the indices they use
    (``HAND_LANDMARK_TO_SUFFIX``).

    Temporal post-processing per side (deterministic, from ``timestamp_ms``):
    the orientation outlier gate (``ORI_*``) and the dropout bridge
    (``HOLD_MAX_MS``) replace outliers / gaps by the last accepted hand
    (``source="held"``, no delay); then the palm-orientation One-Euro
    (``ORI_SMOOTH_*``, <= 50 ms lag at 3 rad/s) smooths the orientation.
    """

    accepts_hand_scale = True  # detect() takes ``hand_scale_px`` (itu_sidecar.pipeline)
    PROVIDES_GRIPPER_LANDMARKS = True  # all 21 landmarks, incl. 4 / 8

    def __init__(self, model_asset_path: str, min_confidence: float = 0.5, crop: bool = True) -> None:
        self._model_asset_path = model_asset_path
        self._min_confidence = min_confidence
        self._crop = crop
        self._landmarker: Any = None
        self._crop_landmarkers: dict[str, Any] = {}
        self._crop_size: dict[str, int] = {}
        # side -> (last accepted HandDetection, its rotation or None, timestamp_ms)
        self._last: dict[str, tuple[HandDetection, NDArray[np.float64] | None, int]] = {}
        self._pending: dict[str, int] = {}
        self._gate_held_ts: dict[str, int] = {}  # side -> timestamp_ms of its last gate-held frame
        self._prev_call_ts: int | None = None  # timestamp_ms of the previous _temporal call
        # palm-orientation smoothing per side: (filter, last output, its timestamp)
        self._ori_filters: dict[str, tuple[_OrientationFilter, HandDetection, int]] = {}
        self.smooth = True
        self.stats = {"crop_hits": 0, "full_hits": 0, "full_calls": 0,
                      "ori_held": 0, "dropout_held": 0}

    def reset(self) -> None:
        """Forget all per-side temporal state (outlier gate, dropout bridge,
        orientation filters, crop sizes): a new operator was acquired."""
        self._last.clear()
        self._pending.clear()
        self._gate_held_ts.clear()
        self._prev_call_ts = None
        self._ori_filters.clear()
        self._crop_size.clear()

    def start(self) -> None:
        import mediapipe as mp  # type: ignore[import-not-found]

        BaseOptions = mp.tasks.BaseOptions
        HandLandmarker = mp.tasks.vision.HandLandmarker
        HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
        VisionRunningMode = mp.tasks.vision.RunningMode

        def make(mode: Any) -> Any:
            return HandLandmarker.create_from_options(HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=self._model_asset_path),
                running_mode=mode,
                num_hands=2,
                min_hand_detection_confidence=self._min_confidence,
                min_tracking_confidence=self._min_confidence,
            ))

        self._landmarker = make(VisionRunningMode.VIDEO)
        if self._crop:
            self._crop_landmarkers = {s: make(VisionRunningMode.VIDEO) for s in ("left", "right")}

    def stop(self) -> None:
        for lm in [self._landmarker, *self._crop_landmarkers.values()]:
            if lm is not None:
                try:
                    lm.close()
                except Exception:  # noqa: BLE001
                    pass
        self._landmarker = None
        self._crop_landmarkers = {}

    @staticmethod
    def _candidates(result: Any, x0: int, y0: int, cw: int, ch: int) -> list[_Candidate]:
        """Landmarker result on an image region at (x0, y0) of size cw x ch ->
        candidates in full-image pixels."""
        out: list[_Candidate] = []
        if not result.hand_landmarks:
            return out
        for i, lm_set in enumerate(result.hand_landmarks):
            if not lm_set:
                continue
            world = (
                result.hand_world_landmarks[i]
                if result.hand_world_landmarks and i < len(result.hand_world_landmarks)
                else None
            )
            if world is None:
                continue
            w0 = lm_set[HAND_WRIST_IDX]
            origin = np.array([float(world[HAND_WRIST_IDX].x), float(world[HAND_WRIST_IDX].y),
                               float(world[HAND_WRIST_IDX].z)], dtype=np.float64)
            landmarks = {
                idx: np.array([float(p.x), float(p.y), float(p.z)], dtype=np.float64) - origin
                for idx, p in enumerate(world)
            }
            confidence = (
                float(result.handedness[i][0].score)
                if result.handedness and i < len(result.handedness)
                else 1.0
            )
            img = np.array([[x0 + float(p.x) * cw, y0 + float(p.y) * ch] for p in lm_set], dtype=np.float64)
            out.append(_Candidate((x0 + float(w0.x) * cw, y0 + float(w0.y) * ch), landmarks, confidence, img))
        return out

    def detect(
        self,
        rgb_image: NDArray[np.uint8],
        timestamp_ms: int,
        body_wrist_image_xy: dict[str, tuple[float, float]],
        hand_scale_px: dict[str, float] | None = None,
    ) -> list[HandDetection]:
        if self._landmarker is None:
            return []
        import mediapipe as mp  # type: ignore[import-not-found]

        h, w = rgb_image.shape[:2]
        wrists_px: dict[str, tuple[float, float]] = {}
        sizes: dict[str, int] = {}
        for side, (nx, ny) in sorted(body_wrist_image_xy.items()):
            if not (np.isfinite(nx) and np.isfinite(ny)):
                continue
            wrists_px[side] = (float(nx) * w, float(ny) * h)
            scale = (hand_scale_px or {}).get(side)
            want = (CROP_SCALE * scale if scale is not None and np.isfinite(scale) and scale > 0
                    else CROP_DEFAULT_FRAC * min(h, w))
            size = int(min(max(want, CROP_MIN_PX), min(h, w)))
            prev = self._crop_size.get(side)
            if prev is not None and prev <= min(h, w) and abs(size - prev) <= CROP_SIZE_HYST * prev:
                size = prev
            sizes[side] = self._crop_size[side] = size
        if not wrists_px:
            return []
        gate = {s: 0.5 * sizes[s] for s in wrists_px}

        cands: list[_Candidate] = []
        if self._crop_landmarkers:
            for side, (px, py) in wrists_px.items():
                if not (0.0 <= px < w and 0.0 <= py < h):
                    continue  # wrist outside the image: full-frame fallback only
                s = sizes[side]
                x0 = int(min(max(round(px - s / 2), 0), w - s))
                y0 = int(min(max(round(py - s / 2), 0), h - s))
                crop = np.ascontiguousarray(rgb_image[y0:y0 + s, x0:x0 + s])
                try:
                    res = self._crop_landmarkers[side].detect_for_video(
                        mp.Image(image_format=mp.ImageFormat.SRGB, data=crop), timestamp_ms)
                except Exception as exc:  # noqa: BLE001
                    log.debug("MediaPipe hand crop detect failed: %s", exc)
                    continue
                cands += [replace(c, source="crop") for c in self._candidates(res, x0, y0, s, s)]
        cands = _dedupe(cands)
        assigned = assign_hands_to_sides([c.wrist_px for c in cands], wrists_px, gate)
        self.stats["crop_hits"] += len(assigned)
        out = {s: cands[j] for s, j in assigned.items()}

        missing = {s: p for s, p in wrists_px.items() if s not in out}
        if missing:
            self.stats["full_calls"] += 1
            try:
                res = self._landmarker.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image), timestamp_ms)
                full = [replace(c, source="full") for c in self._candidates(res, 0, 0, w, h)]
            except Exception as exc:  # noqa: BLE001
                log.debug("MediaPipe hand detect failed: %s", exc)
                full = []
            # never re-use a hand already assigned from a crop
            full = [c for c in _dedupe(full) if not any(_same_hand(c, t) for t in out.values())]
            extra = assign_hands_to_sides([c.wrist_px for c in full], missing,
                                          {s: gate[s] for s in missing})
            self.stats["full_hits"] += len(extra)
            out.update({s: full[j] for s, j in extra.items()})
        dets = {s: HandDetection(side=s, landmarks=c.landmarks, confidence=c.confidence,
                                 image_px=c.image_px, source=c.source)
                for s, c in out.items()}
        return self._smooth(self._temporal(dets, set(wrists_px), timestamp_ms), timestamp_ms)

    def _smooth(self, dets: list[HandDetection], ts: int) -> list[HandDetection]:
        """Palm-orientation One-Euro per side (ORI_SMOOTH_*). A held hand re-emits
        the last SMOOTHED hand; the filter resets after ORI_RESET_MS without a
        hand or when the hand's image wrist jumps by more than
        ORI_REASSIGN_HAND_SIZES hand sizes (another hand assigned to the side)."""
        if not self.smooth:
            return dets
        out: list[HandDetection] = []
        for det in dets:
            side = det.side
            state = self._ori_filters.get(side)
            if state is not None and ts - state[2] > ORI_RESET_MS:
                state = None
            if det.source == "held":
                if state is not None:
                    out.append(replace(state[1], source="held"))
                    self._ori_filters[side] = (state[0], state[1], ts)
                else:
                    out.append(det)
                continue
            r = hand_rotation(det.landmarks)
            if r is None:
                out.append(det)
                continue
            if state is not None and det.image_px is not None and state[1].image_px is not None:
                img, prev = det.image_px, state[1].image_px
                size = float(np.linalg.norm(img[HAND_MIDDLE_MCP_IDX] - img[HAND_WRIST_IDX])) \
                    if len(img) > HAND_MIDDLE_MCP_IDX else 0.0
                if size > 0 and float(np.linalg.norm(img[HAND_WRIST_IDX] - prev[HAND_WRIST_IDX])) \
                        > ORI_REASSIGN_HAND_SIZES * size:
                    state = None
            filt = _OrientationFilter() if state is None else state[0]
            dt = 1.0 / 30.0 if state is None else max(ts - state[2], 1) / 1000.0
            rf = filt(r, det.image_px, dt, _palm_quality(det.landmarks))
            corr = rf @ r.T
            sm = replace(det, landmarks={i: corr @ v for i, v in det.landmarks.items()})
            self._ori_filters[side] = (filt, sm, ts)
            out.append(sm)
        return out

    def _temporal(
        self, dets: dict[str, HandDetection], sides: set[str], ts: int
    ) -> list[HandDetection]:
        """Orientation outlier gate + dropout bridge (class docstring)."""
        out: list[HandDetection] = []
        prev_ts, self._prev_call_ts = self._prev_call_ts, ts
        for side in sorted(sides | set(dets)):
            last = self._last.get(side)
            if last is not None and ts - last[2] > ORI_RESET_MS:
                last = None
                self._last.pop(side, None)
                self._pending[side] = 0
                self._gate_held_ts.pop(side, None)
            det = dets.get(side)
            if det is None:
                if last is not None and side in sides and ts - last[2] <= HOLD_MAX_MS:
                    out.append(replace(last[0], source="held"))
                    self.stats["dropout_held"] += 1
                continue
            rot = hand_rotation(det.landmarks)
            if last is not None and rot is not None and last[1] is not None:
                # one frame step at the gate rate, the rest of the gap since the
                # side's reference frame at the real-wrist rate (ORI_* comment)
                ref_ts = max(last[2], self._gate_held_ts.get(side, last[2]))
                gap = max(ts - ref_ts, 1) / 1000.0
                step = min(max(ts - (ref_ts if prev_ts is None else prev_ts), 1) / 1000.0, gap)
                allowance = ORI_MAX_RATE_RAD_S * step + ORI_BRIDGE_RATE_RAD_S * (gap - step)
                if (rotation_angle(last[1], rot) > allowance
                        and self._pending.get(side, 0) < ORI_CONFIRM):
                    self._pending[side] = self._pending.get(side, 0) + 1
                    self._gate_held_ts[side] = ts
                    out.append(replace(last[0], source="held"))
                    self.stats["ori_held"] += 1
                    continue
            self._pending[side] = 0
            self._last[side] = (det, rot, ts)
            out.append(det)
        return out
