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
    ) -> None:
        self.body = body
        self.hand = hand
        self.body_kind = body_kind or body_kind_of(body)
        self.body_backend = body_backend or _backend_name(body)
        self.hand_backend = hand_backend or ("none" if hand is None else _backend_name(hand))
        self.device = device
        self._last_ts_ms = -1
        self.hand_failures = 0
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
