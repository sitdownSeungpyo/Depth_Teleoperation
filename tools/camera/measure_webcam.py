"""Measure the webcam input path (WP6) with the same WebcamSource and pose /
hand backends app/main.py builds -- no publisher, no TeleopStep, nothing moves.

Prints and writes JSON: requested and device-reported resolution / fps,
delivered frame interval p50/p95/p99/max, pose and hand inference time
(separately) p50/p95, body and hand detection rate, mean keypoint confidence,
frozen-frame detections and reopen count, plus ``--note`` and the system load
(CPU percent and 1-minute load average at start and end, when psutil is
installed). Use it to re-derive ``tracker.webcam.source_timeout_s`` and
``cycle_fps`` (config/webcam.yaml) from a measured interval.

    python -m tools.camera.measure_webcam --config .\\config\\webcam.yaml --pose-model heavy --seconds 30
    python -m tools.camera.measure_webcam --config .\\config\\webcam.yaml --pose-model lite --out .\\recordings\\webcam_lite.json

Model paths come from the config: ``tracker.webcam.pose_model_paths.<lite|heavy>``
(default without --pose-model: ``tracker.webcam.model_asset_path``) and
``hand_model_asset_path``. Inference runs inline on the frames as they are
delivered, like the tracker thread, so a slow model lowers the delivered rate
exactly as in the app. The tool does not know whether a person was in view:
record that (and the lighting) with the result.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import logging
import platform
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger("measure_webcam")


@dataclass
class Samples:
    intervals_s: list[float] = field(default_factory=list)  # between delivered frames
    pose_s: list[float] = field(default_factory=list)
    hand_s: list[float] = field(default_factory=list)
    keypoint_conf: list[float] = field(default_factory=list)  # mean per detected frame
    frames: int = 0
    body_frames: int = 0
    hand_frames: int = 0  # frames on which the hand backend ran
    hands_offered: int = 0  # wrists handed to the hand backend
    hands_found: int = 0
    read_timeouts: int = 0
    reopens: int = 0
    reopen_failures: int = 0


def _pct(values: list[float], p: float) -> float | None:
    return float(np.percentile(np.asarray(values, dtype=np.float64), p)) if values else None


def _ms(v: float | None) -> float | None:
    return None if v is None else round(v * 1000.0, 2)


def summarize(s: Samples, frozen_events: int = 0) -> dict[str, Any]:
    """Statistics of one run (times in ms; rates as fractions, None when undefined)."""
    return {
        "frames_delivered": s.frames,
        "read_timeouts": s.read_timeouts,
        "frame_interval_ms": {
            "p50": _ms(_pct(s.intervals_s, 50)), "p95": _ms(_pct(s.intervals_s, 95)),
            "p99": _ms(_pct(s.intervals_s, 99)),
            "max": _ms(max(s.intervals_s) if s.intervals_s else None),
        },
        "pose_inference_ms": {"p50": _ms(_pct(s.pose_s, 50)), "p95": _ms(_pct(s.pose_s, 95))},
        "hand_inference_ms": {"p50": _ms(_pct(s.hand_s, 50)), "p95": _ms(_pct(s.hand_s, 95)),
                              "frames": s.hand_frames},
        "body_detection_rate": s.body_frames / s.frames if s.frames else None,
        "hand_detection_rate": s.hands_found / s.hands_offered if s.hands_offered else None,
        "mean_keypoint_confidence": (float(np.mean(s.keypoint_conf)) if s.keypoint_conf
                                     else None),
        "frozen_frame_detections": int(frozen_events),
        "reopens": s.reopens,
        "reopen_failures": s.reopen_failures,
    }


def measure(
    source: Any,
    body: Any,
    hand: Any | None,
    seconds: float,
    read_timeout_s: float = 0.5,
    open_timeout_s: float = 5.0,
    clock: Callable[[], float] = time.perf_counter,
) -> Samples:
    """Read ``source`` for ``seconds`` (already started) and run the backends on
    every delivered frame. A CameraSourceError reopens the source with the
    tracker's backoff (0.1 s doubling to 2 s), counted in ``reopens``."""
    from tracker.camera_source import CameraSourceError

    s = Samples()
    last_ts: float | None = None
    last_ms = 0
    backoff = 0.1
    t_end = clock() + float(seconds)
    while clock() < t_end:
        try:
            bundle = source.read(read_timeout_s)
        except CameraSourceError as exc:
            log.warning("%s; reopening in %.1f s", exc, backoff)
            source.stop()
            time.sleep(backoff)
            backoff = min(backoff * 2.0, 2.0)
            try:
                source.start(open_timeout_s)
                s.reopens += 1
            except CameraSourceError as again:
                s.reopen_failures += 1
                log.warning("reopen failed: %s", again)
            last_ts = None  # no interval across a reopen
            continue
        if bundle is None:
            s.read_timeouts += 1
            continue
        backoff = 0.1
        s.frames += 1
        if last_ts is not None:
            s.intervals_s.append(bundle.ts - last_ts)
        last_ts = bundle.ts
        ts_ms = max(int(bundle.ts * 1000), last_ms + 1)  # VIDEO mode: strictly increasing
        last_ms = ts_ms
        rgb = bundle.color_bgr[..., ::-1].copy()
        t0 = clock()
        det = body.detect(rgb, ts_ms, None)
        s.pose_s.append(clock() - t0)
        if det is None:
            continue
        s.body_frames += 1
        if det.confidence:
            s.keypoint_conf.append(float(np.mean(list(det.confidence.values()))))
        if hand is not None and det.wrist_image_xy:
            t1 = clock()
            hands = hand.detect(rgb, ts_ms, det.wrist_image_xy)
            s.hand_s.append(clock() - t1)
            s.hand_frames += 1
            s.hands_offered += len(det.wrist_image_xy)
            s.hands_found += len(hands)
    return s


def system_load() -> dict[str, Any] | None:
    """CPU percent (over 1 s) and the 1-minute load average when psutil is
    installed (not a dependency: None without it). ``getloadavg`` on Windows is
    psutil's emulation and reads 0 until it has sampled for a while."""
    try:
        import psutil
    except ImportError:
        return None
    out: dict[str, Any] = {"cpu_percent_1s": float(psutil.cpu_percent(interval=1.0))}
    try:
        out["load_avg_1min"] = float(psutil.getloadavg()[0])
    except (AttributeError, OSError):
        out["load_avg_1min"] = None
    return out


def _resolve_model(pose_cfg: dict[str, Any], name: str | None) -> str:
    if name is None:
        path = pose_cfg.get("model_asset_path")
    else:
        path = (pose_cfg.get("pose_model_paths") or {}).get(name)
        if path is None:
            raise SystemExit(f"tracker.webcam.pose_model_paths.{name} is not set in the config")
    if not path:
        raise SystemExit("tracker.webcam.model_asset_path is not set in the config")
    return str(path)


def main(argv: list[str] | None = None) -> int:
    from app.main import (
        _build_body_backend,
        _build_hand_backend,
        _build_webcam_source,
        _load_config,
        _source_cfg,
        _src_float,
        _tracker_pose_cfg,
    )
    from tracker.camera_tracker import check_depthless_pose_config

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, default=Path("config/webcam.yaml"))
    ap.add_argument("--pose-model", choices=("lite", "heavy"), default=None,
                    help="tracker.webcam.pose_model_paths.<name> (default: model_asset_path)")
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--no-hands", action="store_true", help="skip the hand backend")
    ap.add_argument("--note", default=None,
                    help='free text saved in the JSON, e.g. "person in view, machine loaded"')
    ap.add_argument("--out", type=Path, default=None,
                    help="JSON output (default: recordings/measure_webcam_<date>.json, gitignored)")
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args(argv)
    logging.basicConfig(level=args.log_level,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if not args.seconds > 0:
        ap.error("--seconds must be > 0")

    cfg = _load_config(args.config)
    pose_cfg = _tracker_pose_cfg(cfg, "webcam")
    check_depthless_pose_config(pose_cfg, "webcam")
    pose_cfg["model_asset_path"] = _resolve_model(pose_cfg, args.pose_model)
    if args.no_hands:
        pose_cfg["hand_backend"] = "none"
    for key in ("model_asset_path", "hand_model_asset_path"):
        p = pose_cfg.get(key)
        if p and not (key == "hand_model_asset_path" and args.no_hands) and not Path(p).is_file():
            ap.error(f"{key} {p}: no such file (scripts/download_mediapipe_model.ps1)")
    src_cfg = _source_cfg(cfg, "webcam")
    read_timeout_s = _src_float(src_cfg, "read_timeout_s", 0.5, "webcam")
    open_timeout_s = _src_float(src_cfg, "open_timeout_s", 5.0, "webcam")
    source = _build_webcam_source(src_cfg)
    body = _build_body_backend(pose_cfg, cfg["tracker"]["pose"])
    hand = _build_hand_backend(pose_cfg)

    load_start = system_load()
    source.start(open_timeout_s)
    try:
        body.start()
        if hand is not None:
            hand.start()
        lock = getattr(body, "operator_lock", None)
        if lock is not None:
            lock.forget()
        device = dict(source.actual)
        samples = measure(source, body, hand, args.seconds, read_timeout_s, open_timeout_s)
    finally:
        source.stop()
        for b in (body, hand):
            if b is not None:
                try:
                    b.stop()
                except Exception:  # noqa: BLE001
                    pass
    load_end = system_load()

    result = {
        "date": _dt.datetime.now().isoformat(timespec="seconds"),
        "command": " ".join([Path(sys.executable).name, "-m", "tools.camera.measure_webcam",
                             *(argv if argv is not None else sys.argv[1:])]),
        "host": {"platform": platform.platform(), "processor": platform.processor()},
        "config": str(args.config),
        "pose_model": pose_cfg["model_asset_path"],
        "hand_model": None if hand is None else pose_cfg.get("hand_model_asset_path"),
        "seconds": args.seconds,
        "requested": {"width": src_cfg.get("width"), "height": src_cfg.get("height"),
                      "fps": src_cfg.get("fps")},
        "device_reported": device,
        "person_in_view": "not recorded by the tool",
        "note": args.note,
        "system_load": {"start": load_start, "end": load_end} if load_start or load_end
        else "psutil not installed",
        **summarize(samples, frozen_events=getattr(source, "frozen_events", 0)),
    }
    out = args.out or Path("recordings") / f"measure_webcam_{_dt.datetime.now():%Y%m%d_%H%M%S}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"written: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
