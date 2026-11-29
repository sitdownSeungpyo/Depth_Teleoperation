"""Backend outputs -> RESULT payloads (cpp/docs/APP_LOOP_AND_IPC.md §4.5, §4.10).

Pure functions over the tracker's output types (`Raw2D`, `BodyDetection`,
`HandDetection`); they only read attributes, so this module imports neither
numpy nor any tracker / ML package (tests pass plain fake objects).

Body kinds:
  * ``pixel2d``        RTMPose / MediaPipe without world landmarks: `Raw2D` as
                       is — subpixel pixels of the sent frame and the raw model
                       score (no min_visibility gating; the C++ lift (P5.5) gates,
                       rounds, depth-lifts and filters exactly like
                       ``RTMPoseBodyBackend.lift`` / ``MediaPipeBodyBackend.lift``).
  * ``world3d_hip``    MediaPipe with ``use_world_landmarks``: the backend's own
                       ``lift(raw, depth=None)`` result, i.e. hip-centred metres
                       with Python's visibility gating already applied
                       (gated joints are [0,0,0] with confidence 0).
  * ``camera3d_model`` HMR2: ``detect()`` output (camera-frame metres).

Every body carries ``operator_reacquired`` (protocol minor 1): True on the frame
the backend's operator lock (tracker/operator_lock.py) acquired the operator --
the first acquisition of the session and every re-acquisition after a loss.

Synthetic keypoints are never sent (§4.5): ``torso`` always, ``neck`` unless it
is a model joint (HMR2's SMPL joint 12 is; MediaPipe's mid-shoulder neck is not).
Hands: ``HandDetection`` -> ``kind: wrist_rel_3d`` with landmark indices as string
keys. Non-finite floats are written as null by ``protocol.canonical_json``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from . import protocol as P

SYNTHETIC_KEYPOINTS = ("neck", "torso")
# Keypoints to drop per body kind (the C++ SkeletonAssembler re-adds them, §5.3).
DROP_BY_KIND: dict[str, tuple[str, ...]] = {
    "pixel2d": SYNTHETIC_KEYPOINTS,
    "world3d_hip": SYNTHETIC_KEYPOINTS,
    "camera3d_model": ("torso",),  # HMR2: neck = SMPL joint 12 (a model output)
}


def _floats(v: Iterable[Any]) -> list[float]:
    return [float(x) for x in v]


def _bbox(b: Any) -> list[int] | None:
    return None if b is None else [int(x) for x in b]


def _wrists(w: Mapping[str, Any]) -> dict[str, list[float]]:
    return {side: _floats(xy) for side, xy in w.items() if side in P.HAND_SIDES}


def body_pixel2d(raw: Any) -> dict[str, Any]:
    """`Raw2D` -> body ``kind: pixel2d``."""
    drop = DROP_BY_KIND["pixel2d"]
    return {
        "kind": "pixel2d",
        "keypoints": {n: _floats(xy) for n, xy in raw.keypoints_px.items() if n not in drop},
        "confidence": {n: float(c) for n, c in raw.score.items() if n not in drop},
        "bbox_xyxy": _bbox(raw.body_bbox_xyxy),
        "wrist_image_xy": _wrists(raw.wrist_image_xy),
        "operator_reacquired": bool(getattr(raw, "reacquired", False)),
    }


def body_3d(det: Any, kind: str) -> dict[str, Any]:
    """`BodyDetection` -> body ``kind: world3d_hip | camera3d_model``."""
    if kind not in ("world3d_hip", "camera3d_model"):
        raise ValueError(f"body_3d: kind {kind!r} is not a 3D kind")
    drop = DROP_BY_KIND[kind]
    return {
        "kind": kind,
        "keypoints": {n: _floats(v) for n, v in det.keypoints.items() if n not in drop},
        "confidence": {n: float(c) for n, c in det.confidence.items() if n not in drop},
        "bbox_xyxy": _bbox(det.body_bbox_xyxy),
        "wrist_image_xy": _wrists(det.wrist_image_xy),
        "operator_reacquired": bool(getattr(det, "reacquired", False)),
    }


def hand(det: Any) -> dict[str, Any]:
    """`HandDetection` -> ``hands[]`` entry (``kind: wrist_rel_3d``)."""
    return {
        "side": str(det.side),
        "kind": "wrist_rel_3d",
        "landmarks": {str(int(i)): _floats(v) for i, v in det.landmarks.items()},
        "confidence": float(det.confidence),
    }


def result(
    frame_id: int,
    capture_ns: int,
    infer_ms: float,
    body: dict[str, Any] | None,
    hands: list[dict[str, Any]] | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    """RESULT payload: status ``error`` if `error`, else ``ok`` / ``no_body``."""
    if error is not None:
        status, body, hands = "error", None, []
    elif body is None:
        status, hands = "no_body", []
    else:
        status = "ok"
    return {
        "frame_id": frame_id,
        "capture_ns": capture_ns,
        "infer_ms": float(infer_ms),
        "status": status,
        "body": body,
        "hands": hands or [],
        "error": error,
    }


def validate(res: dict[str, Any]) -> None:
    """Checks `res` exactly as it goes on the wire (canonical JSON, NaN -> null)
    against the RESULT schema. Raises protocol.IpcError."""
    P.validate_payload(P.MsgType.RESULT, P.parse_json_object(P.canonical_json(res)))
