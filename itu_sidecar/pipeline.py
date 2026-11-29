"""Real inference engine for the sidecar (cpp/docs/APP_LOOP_AND_IPC.md §4.10, P5.4).

`PipelineEngine` runs the tracker's body backend, then (when the body gave
wrist image coords) the hand backend on the same RGB frame — the chaining of
``RealSenseTracker._process_one`` (HaMeR / MediaPipe hands crop / assign sides
from the body's ``wrist_image_xy``), all inside the sidecar. RGB in, no depth:

  body backend                         sidecar call                 body kind
  RTMPoseBodyBackend                   detect_2d()                  pixel2d
  MediaPipeBodyBackend (world off)     detect_2d()                  pixel2d
  MediaPipeBodyBackend (world on)      lift(detect_2d(), None)      world3d_hip
  Hmr2BodyBackend                      detect(rgb, ts, None)        camera3d_model

Backends are built by ``app.main._build_body_backend`` / ``_build_hand_backend``
from the same config keys as Python live (``tracker.realsense.*``), so the
optional fallbacks are the same too (e.g. HMR2 module not importable -> MediaPipe);
HELLO reports the backend actually built. Every 2D detection passes a temporal
left/right label guard (``tracker.lr_guard``) before lift / adapters / hands; the
hand backend gets a per-side forearm length (px) as crop-size hint when it
supports one (``accepts_hand_scale``). Everything heavy (app.main, tracker,
numpy, mediapipe, rtmlib, torch) is imported lazily: ``import itu_sidecar`` and
the fake engine work without ML deps.
"""

from __future__ import annotations

import logging
import math
import time
from typing import Any

from . import adapters
from .connection import InFrame

log = logging.getLogger("itu_sidecar")

ENGINES = ("rtmpose", "mediapipe", "hmr2")
HAND_ENGINES = ("mediapipe", "hamer", "none")


def frame_to_rgb(header: Any, pixels: bytes | memoryview) -> Any:
    """FRAME pixels (rgb8, row stride >= w*3) -> contiguous, writable HxWx3 uint8."""
    import numpy as np

    w, h, stride = header.w, header.h, header.stride
    buf = np.frombuffer(pixels, dtype=np.uint8, count=stride * h).reshape(h, stride)
    return buf[:, : w * 3].reshape(h, w, 3).copy()


def body_kind_of(backend: Any) -> str:
    from tracker.body_backend import MediaPipeBodyBackend
    from tracker.hmr2_body_backend import Hmr2BodyBackend
    from tracker.rtmpose_body_backend import RTMPoseBodyBackend

    if isinstance(backend, Hmr2BodyBackend):
        return "camera3d_model"
    if isinstance(backend, RTMPoseBodyBackend):
        return "pixel2d"
    if isinstance(backend, MediaPipeBodyBackend):
        return "world3d_hip" if backend._use_world_landmarks else "pixel2d"
    raise TypeError(f"no RESULT body kind for {type(backend).__name__}")


_BACKEND_NAMES = {
    "Hmr2BodyBackend": "hmr2",
    "RTMPoseBodyBackend": "rtmpose",
    "MediaPipeBodyBackend": "mediapipe",
    "MediaPipeHandBackend": "mediapipe",
    "HamerHandBackend": "hamer",
}


def _backend_name(backend: Any) -> str:
    for cls in type(backend).__mro__:
        if cls.__name__ in _BACKEND_NAMES:
            return _BACKEND_NAMES[cls.__name__]
    return type(backend).__name__


# 3D self-consistency gate for world3d_hip arms (MediaPipe world landmarks): an
# arm segment whose 3D length is shorter than WORLD3D_MIN_LEN_RATIO x the length
# its own 2D projection implies (weak perspective, scale from the shoulders), or
# whose in-plane 3D direction differs from the 2D one by more than
# WORLD3D_MAX_DIR_DEG (only judged when the 2D segment is at least
# WORLD3D_MIN_SEG_FRAC x the 2D shoulder width long), makes that arm's elbow and
# wrist confidence 0 for the frame -- TeleopStep then omits the arm (Mode A drops
# confidence-0 arm points, Mode N skips the arm). No corrected 3D is invented.
# OFF by default (``PipelineEngine(world3d_consistency=...)``): measured
# 2026-11-29 on nsl_anthem it rejected 785 arm-frames (A2 numik 0.81, A11 frames
# > 30 deg 0 -> 227) -- the shoulder-based weak-perspective scale is biased
# against MediaPipe's limb lengths -- and even a 0.5 / 45 deg variant made A11
# worse (holding an arm while the operator moves). Kept for future tuning.
WORLD3D_MIN_LEN_RATIO = 0.8
WORLD3D_MAX_DIR_DEG = 25.0
WORLD3D_MIN_SEG_FRAC = 0.25
WORLD3D_MIN_SHOULDER_M = 0.10   # 3D in-plane shoulder width needed to estimate the scale
WORLD3D_MIN_SHOULDER_PX = 20.0


def world3d_arm_inconsistency(raw: Any, det: Any) -> dict[str, str]:
    """{side: reason} for each arm whose world-landmark segments contradict
    their own 2D projection (see WORLD3D_*). Pure; reads ``raw.keypoints_px``
    and ``det.keypoints`` / ``det.confidence``."""
    kp2, kp3, conf = raw.keypoints_px, det.keypoints, det.confidence

    def ok(n: str) -> bool:
        return (n in kp2 and n in kp3 and conf.get(n, 0.0) > 0.0
                and all(math.isfinite(float(v)) for v in kp2[n])
                and all(math.isfinite(float(v)) for v in kp3[n]))

    if not (ok("left_shoulder") and ok("right_shoulder")):
        return {}
    sh2 = (kp2["right_shoulder"][0] - kp2["left_shoulder"][0], kp2["right_shoulder"][1] - kp2["left_shoulder"][1])
    sh3 = (float(kp3["right_shoulder"][0] - kp3["left_shoulder"][0]),
           float(kp3["right_shoulder"][1] - kp3["left_shoulder"][1]))
    w2, w3 = math.hypot(*sh2), math.hypot(*sh3)
    if w3 < WORLD3D_MIN_SHOULDER_M or w2 < WORLD3D_MIN_SHOULDER_PX:
        return {}  # scale not observable (e.g. side view): no judgement
    px_per_m = w2 / w3
    out: dict[str, str] = {}
    for side in ("left", "right"):
        for a, b in (("shoulder", "elbow"), ("elbow", "wrist")):
            na, nb = f"{side}_{a}", f"{side}_{b}"
            if not (ok(na) and ok(nb)):
                continue
            d2 = (kp2[nb][0] - kp2[na][0], kp2[nb][1] - kp2[na][1])
            d3 = [float(kp3[nb][i] - kp3[na][i]) for i in range(3)]
            l2, l3 = math.hypot(*d2), math.sqrt(sum(v * v for v in d3))
            if l3 < WORLD3D_MIN_LEN_RATIO * l2 / px_per_m:
                out[side] = f"{a}-{b} 3D {l3:.3f} m < {WORLD3D_MIN_LEN_RATIO} x 2D-implied {l2 / px_per_m:.3f} m"
                break
            p3 = math.hypot(d3[0], d3[1])
            if l2 >= WORLD3D_MIN_SEG_FRAC * w2 and p3 > 1e-6:
                cosang = (d2[0] * d3[0] + d2[1] * d3[1]) / (l2 * p3)
                ang = math.degrees(math.acos(max(-1.0, min(1.0, cosang))))
                if ang > WORLD3D_MAX_DIR_DEG:
                    out[side] = f"{a}-{b} in-plane direction {ang:.0f} deg off its 2D"
                    break
    return out


class PipelineEngine:
    """`connection.Engine` over a tracker body backend (+ optional hand backend)."""

    caps = ["hands", "wrist_xy"]

    def __init__(
        self,
        body: Any,
        hand: Any | None = None,
        *,
        body_kind: str | None = None,
        device: str = "cpu",
        body_backend: str | None = None,
        hand_backend: str | None = None,
        lr_guard: bool = True,
        world3d_consistency: bool = False,
    ) -> None:
        self.body = body
        self.hand = hand
        self.body_kind = body_kind or body_kind_of(body)
        self.body_backend = body_backend or _backend_name(body)
        self.hand_backend = hand_backend or ("none" if hand is None else _backend_name(hand))
        self.device = device
        self._last_ts_ms = -1
        self.hand_failures = 0
        self.reacquisitions = 0
        # operator_reacquired is a one-frame event: if the acquiring frame yields
        # no body payload (L/R guard reject, exception after detect_2d, ...), the
        # flag rides on the next RESULT that has a body (sticky until emitted)
        self._reacquired_pending = False
        self.world3d_consistency = world3d_consistency
        self.world3d_rejects: dict[str, int] = {"left": 0, "right": 0}
        self.last_world3d_rejects: dict[str, str] = {}
        # Temporal L/R label guard on the 2D detection (tracker/lr_guard.py),
        # before any lift: a swapped frame is relabelled, an untrustworthy one
        # becomes no_body. HMR2 (camera3d_model) has no Raw2D -> not guarded.
        from tracker.lr_guard import LRConsistencyGuard

        self.lr_guard = (
            LRConsistencyGuard(min_score=float(getattr(body, "_min_visibility", 0.5)))
            if lr_guard else None
        )

    def load(self) -> dict[str, Any]:
        t0 = time.perf_counter()
        lock = getattr(self.body, "operator_lock", None)
        if lock is not None:
            lock.forget()  # a session enrolls its own operator
        self.body.start()
        if self.hand is not None:
            self.hand.start()
        return {
            "load_ms": (time.perf_counter() - t0) * 1000.0,
            "device": self.device,
            "warmup_frames": 0,
        }

    def stop(self) -> None:
        for b in (self.hand, self.body):
            if b is not None:
                try:
                    b.stop()
                except Exception:  # noqa: BLE001
                    log.debug("backend stop failed", exc_info=True)

    def _timestamp_ms(self, capture_ns: int) -> int:
        # MediaPipe VIDEO mode needs strictly increasing ms timestamps (same rule
        # as RealSenseTracker._process_one).
        ts = max(capture_ns // 1_000_000, self._last_ts_ms + 1)
        self._last_ts_ms = ts
        return ts

    def _detect_2d(self, rgb: Any, ts: int) -> Any:
        raw = self.body.detect_2d(rgb, ts)
        if raw is not None and getattr(raw, "reacquired", False):
            # the operator lock (tracker/operator_lock.py) acquired a (new)
            # operator: per-person temporal state must not carry over
            self.reacquisitions += 1
            self._reacquired_pending = True
            if self.lr_guard is not None:
                self.lr_guard.reset()
            reset = getattr(self.hand, "reset", None)
            if callable(reset):
                reset()
        return raw if self.lr_guard is None else self.lr_guard.apply(raw)

    def _infer_body(self, rgb: Any, ts: int) -> tuple[dict[str, Any] | None, dict[str, Any], Any]:
        """(body payload, wrist_image_xy, Raw2D or None)."""
        if self.body_kind == "pixel2d":
            raw = self._detect_2d(rgb, ts)
            return (None, {}, None) if raw is None else (adapters.body_pixel2d(raw), raw.wrist_image_xy, raw)
        if self.body_kind == "world3d_hip":
            raw = self._detect_2d(rgb, ts)
            if raw is None:
                return None, {}, None
            det = self.body.lift(raw, None)
            self.last_world3d_rejects = {}
            if self.world3d_consistency:
                self.last_world3d_rejects = world3d_arm_inconsistency(raw, det)
                for side in self.last_world3d_rejects:
                    self.world3d_rejects[side] += 1
                    det.confidence[f"{side}_elbow"] = 0.0
                    det.confidence[f"{side}_wrist"] = 0.0
        else:
            raw = None
            det = self.body.detect(rgb, ts, None)
            if det is None:
                return None, {}, None
        return adapters.body_3d(det, self.body_kind), det.wrist_image_xy, raw

    def _hand_scale_px(self, raw: Any) -> dict[str, float]:
        """Per side forearm length (px) from the 2D detection; 0.6 x shoulder
        width when the elbow or wrist is below min_visibility."""
        if raw is None:
            return {}
        min_s = float(getattr(self.body, "_min_visibility", 0.5))
        kp, sc = raw.keypoints_px, raw.score

        def ok(n: str) -> bool:
            return n in kp and sc.get(n, 0.0) >= min_s and all(math.isfinite(x) for x in kp[n])

        out: dict[str, float] = {}
        sw = (math.dist(kp["left_shoulder"], kp["right_shoulder"])
              if ok("left_shoulder") and ok("right_shoulder") else None)
        for s in ("left", "right"):
            if ok(f"{s}_elbow") and ok(f"{s}_wrist"):
                out[s] = math.dist(kp[f"{s}_elbow"], kp[f"{s}_wrist"])
            elif sw:
                out[s] = 0.6 * sw
        return out

    def _infer_hands(
        self, rgb: Any, ts: int, wrist_image_xy: dict[str, Any], raw: Any = None
    ) -> list[dict[str, Any]]:
        if self.hand is None or not wrist_image_xy:
            return []
        try:
            if getattr(self.hand, "accepts_hand_scale", False):
                dets = self.hand.detect(rgb, ts, wrist_image_xy, hand_scale_px=self._hand_scale_px(raw))
            else:
                dets = self.hand.detect(rgb, ts, wrist_image_xy)
        except Exception as e:  # noqa: BLE001 - Python live also drops the hands only
            self.hand_failures += 1
            log.debug("hand backend detect failed: %s", e)
            return []
        return [adapters.hand(d) for d in dets]

    def infer(self, frame: InFrame) -> dict[str, Any]:
        fh = frame.header
        t0 = time.perf_counter()
        try:
            rgb = frame_to_rgb(fh, frame.pixels)
            ts = self._timestamp_ms(fh.capture_ns)
            body, wrists, raw = self._infer_body(rgb, ts)
            hands = [] if body is None else self._infer_hands(rgb, ts, wrists, raw)
            if body is not None and (self._reacquired_pending or body.get("operator_reacquired")):
                body["operator_reacquired"] = True
                self._reacquired_pending = False
        except Exception as e:  # noqa: BLE001 - one bad frame is status "error" (§4.8)
            log.warning("inference failed on frame %d: %s", fh.frame_id, e)
            return adapters.result(
                fh.frame_id, fh.capture_ns, (time.perf_counter() - t0) * 1000.0, None,
                error=f"{type(e).__name__}: {e}",
            )
        return adapters.result(
            fh.frame_id, fh.capture_ns, (time.perf_counter() - t0) * 1000.0, body, hands
        )


def build_engine(
    cfg: dict[str, Any], engine: str | None = None, hand: str | None = None
) -> PipelineEngine:
    """Engine from an app config (``tracker.realsense`` / ``tracker.pose``).
    `engine` / `hand` override ``body_backend`` / ``hand_backend``."""
    from app.main import _build_body_backend, _build_hand_backend

    if engine is not None and engine not in ENGINES:
        raise ValueError(f"unknown engine {engine!r} (one of {ENGINES} or fake)")
    if hand is not None and hand not in HAND_ENGINES:
        raise ValueError(f"unknown hand engine {hand!r} (one of {HAND_ENGINES})")
    tracker_cfg = cfg.get("tracker") or {}
    rs_cfg = dict(tracker_cfg.get("realsense") or {})
    if engine is not None:
        rs_cfg["body_backend"] = engine
    if hand is not None:
        rs_cfg["hand_backend"] = hand
    body = _build_body_backend(rs_cfg, tracker_cfg.get("pose") or {})
    hand_be = _build_hand_backend(rs_cfg)
    name = _backend_name(body)
    if engine is not None and name != engine:
        log.warning("engine %s unavailable; app.main fell back to %s", engine, name)
    device = {
        "rtmpose": str(rs_cfg.get("rtmpose_device", "cuda")),
        "hmr2": str(rs_cfg.get("hmr2_device", "cuda")),
    }.get(name, "cpu")
    return PipelineEngine(body, hand_be, device=device)
