"""Record an aligned RealSense RGB-D sequence for the in-domain production-path
gate (CRITERIA.md, "A on RGB-D"): colour + depth aligned to colour + colour
intrinsics + depth scale, in the TUM RGB-D layout ``rgbd_source.TumRgbdSource``
reads:

    OUT/rgb/000000.png ...     colour, 8-bit BGR PNG (as captured, bgr8)
    OUT/depth/000000.png ...   depth aligned to colour, 16-bit PNG (raw z16 units)
    OUT/rgb.txt, OUT/depth.txt "timestamp filename" lines (device timestamps, s)
    OUT/camera.json            intrinsics, depth_scale, serial, firmware, stream
                               settings, frame/timeout counts, motion prompts

Read-only camera use: the script only starts / reads / stops the colour and
depth streams. It sets no device option, never resets or updates the device,
and imports nothing that talks to the robot (no publisher / core / sidecar).

Nothing half-written is left as OUT: frames go to a hidden temporary sibling
directory, and only a complete, re-read and validated capture is renamed to OUT.
On any failure (no device, frame timeout / disconnect, disk write error, Ctrl-C,
ESC in the preview) the temporary directory is removed (``--keep-partial``
keeps it, without rgb.txt / depth.txt, so it can never be mistaken for a
capture) and the exit code says why:

    0 ok, 2 bad arguments / pyrealsense2 missing / OUT exists, 3 no device /
    stream start failed, 4 frame timeout / disconnect, 5 write failure,
    130 aborted by the user

    python tools/eval_video/capture_realsense.py --out captures/rig_01 --seconds 35
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import shutil
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

# The recording script (CRITERIA.md "Recording procedure" lists the same
# prompts): (duration s, prompt). Covers calibration (config/retarget.yaml:
# calibration_frames with the arms hanging), the A11 / A8b arm motions, the A10
# / A3 hand motions and a source loss + operator re-acquisition (D8, decision 10).
MOTIONS: tuple[tuple[float, str], ...] = (
    (3.0, "Calibration: face the camera 1-2 m away, upper body and both hands in view, "
          "arms relaxed hanging at your sides, hold still"),
    (4.0, "Both arms: slow forward reach to shoulder height and back, twice"),
    (4.0, "Both arms: slow sideways raise to shoulder height and back down, twice"),
    (4.0, "Elbows: bring both hands up to your shoulders and back down, twice"),
    (4.0, "Wrists: forearms pointing forward, turn the palms up and down slowly, three times"),
    (4.0, "Cross-body: right hand to the left shoulder and back, then left hand to the right shoulder"),
    (3.0, "Fast: one quick forward reach and back with the right arm, then the left arm"),
    (2.0, "Arms relaxed at your sides, hold still"),
    (3.0, "Step fully out of the camera view, wait 2 s, return to the same spot"),
    (4.0, "Back in position: arms relaxed at your sides, hold still (end)"),
)
DEFAULT_SECONDS = sum(d for d, _ in MOTIONS)
CAMERA_JSON_FORMAT = "itu-rgbd-capture/1"


class CaptureError(RuntimeError):
    def __init__(self, message: str, exit_code: int) -> None:
        super().__init__(message)
        self.exit_code = exit_code


def schedule(seconds: float) -> list[tuple[float, float, str]]:
    """(start, end, prompt) of every MOTIONS prompt that starts before ``seconds``."""
    out, t = [], 0.0
    for dur, text in MOTIONS:
        if t >= seconds:
            break
        out.append((t, min(t + dur, seconds), text))
        t += dur
    return out


def _info(rs: Any, dev: Any, key: str) -> str | None:
    info = getattr(rs.camera_info, key, None)
    if info is None:
        return None
    try:
        return str(dev.get_info(info)) if dev.supports(info) else None
    except RuntimeError:
        return None


class _Writer(threading.Thread):
    """PNG writes off the capture loop (a slow disk must not stall frame reads)."""

    def __init__(self, root: Path, imwrite: Callable[..., bool]) -> None:
        super().__init__(daemon=True)
        self.root, self.imwrite = root, imwrite
        self.q: queue.Queue[Any] = queue.Queue(maxsize=256)
        self.error: str | None = None

    def run(self) -> None:
        while True:
            item = self.q.get()
            if item is None:
                return
            if self.error is not None:
                continue  # drain after a failure
            name, img = item
            path = self.root / name
            try:
                ok = bool(self.imwrite(str(path), img))
            except Exception as exc:  # cv2.error, OSError
                ok, msg = False, str(exc)
            else:
                msg = "cv2.imwrite returned False (disk full / not writable?)"
            if not ok:
                self.error = f"writing {path}: {msg}"


def capture(rs: Any, out: Path, *, seconds: float = DEFAULT_SECONDS, fps: int = 30,
            width: int = 640, height: int = 480, countdown: float = 5.0,
            timeout_ms: int = 1000, max_timeouts: int = 3, serial: str | None = None,
            preview: bool = False, keep_partial: bool = False,
            log: Callable[[str], None] = print) -> dict[str, Any]:
    """Record into ``out`` (must not exist). Returns the camera.json content.
    Raises CaptureError (with the exit code) on failure, leaving no ``out``."""
    import cv2

    out = Path(out)
    if out.exists():
        raise CaptureError(f"{out} already exists; refusing to overwrite a capture", 2)
    if seconds <= 0 or fps <= 0 or countdown < 0 or timeout_ms <= 0 or max_timeouts < 1:
        raise CaptureError("--seconds/--fps/--timeout-ms/--max-timeouts must be > 0, --countdown >= 0", 2)

    devices = list(rs.context().query_devices())
    if not devices:
        raise CaptureError("no RealSense device found (connected? USB 3 port/cable? "
                           "another program holding the camera?)", 3)
    serials = [_info(rs, d, "serial_number") for d in devices]
    if serial is None:
        dev = devices[0]
    elif serial in serials:
        dev = devices[serials.index(serial)]
    else:
        raise CaptureError(f"no RealSense device with serial {serial}; found {serials}", 3)
    device = {k: _info(rs, dev, k) for k in ("name", "serial_number", "firmware_version",
                                              "usb_type_descriptor", "product_line")}

    plan = schedule(seconds)
    log(f"device: {device['name']} serial {device['serial_number']} firmware {device['firmware_version']} "
        f"usb {device['usb_type_descriptor']}")
    log(f"recording {seconds:g} s at {width}x{height}@{fps} after a {countdown:g} s countdown -> {out}")
    log("perform these motions when prompted:")
    for t0, t1, text in plan:
        log(f"  {t0:5.1f}-{t1:5.1f} s  {text}")
    if seconds < DEFAULT_SECONDS:
        log(f"  (--seconds {seconds:g} < {DEFAULT_SECONDS:g}: the later prompts are skipped)")

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.parent / f".{out.name}.partial-{os.getpid()}"
    if tmp.exists():
        raise CaptureError(f"stale temporary directory {tmp}; remove it first", 2)
    (tmp / "rgb").mkdir(parents=True)
    (tmp / "depth").mkdir()

    writer = _Writer(tmp, cv2.imwrite)
    writer.start()
    pipeline = rs.pipeline()
    started = False
    window = "capture_realsense (ESC = abort)"
    try:
        cfg = rs.config()
        if device["serial_number"]:
            cfg.enable_device(device["serial_number"])
        cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        cfg.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        try:
            profile = pipeline.start(cfg)
        except RuntimeError as exc:
            raise CaptureError(f"could not start the colour+depth streams ({width}x{height}@{fps}): {exc}", 3) from exc
        started = True
        depth_scale = float(profile.get_device().first_depth_sensor().get_depth_scale())
        intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        align = rs.align(rs.stream.color)

        rgb_lines: list[str] = []
        depth_lines: list[str] = []
        timeouts = incomplete = dropped = 0
        max_pair_dt = 0.0
        t_first = rec_t0 = None
        last_fn = None
        seg = -1
        shown_cd = None
        domain = None
        wall0 = time.monotonic()
        wall_cap = countdown + seconds + 30.0
        while True:
            if time.monotonic() - wall0 > wall_cap:
                raise CaptureError(f"capture did not finish within {wall_cap:g} s wall time "
                                   "(device timestamps not advancing?)", 4)
            if writer.error:
                raise CaptureError(writer.error, 5)
            try:
                frames = pipeline.wait_for_frames(timeout_ms)
            except RuntimeError as exc:
                timeouts += 1
                log(f"WARNING: no frame within {timeout_ms} ms ({timeouts}/{max_timeouts}): {exc}")
                if timeouts >= max_timeouts:
                    raise CaptureError(f"no frames for {max_timeouts} x {timeout_ms} ms: camera disconnected "
                                       f"or stalled ({exc})", 4) from exc
                continue
            timeouts = 0
            aligned = align.process(frames)
            c, d = aligned.get_color_frame(), aligned.get_depth_frame()
            if not c or not d:
                incomplete += 1
                continue
            ts_c, ts_d = c.get_timestamp() / 1000.0, d.get_timestamp() / 1000.0
            if t_first is None:
                t_first = ts_c
                domain = str(c.get_frame_timestamp_domain())
            color = np.asanyarray(c.get_data())
            if rec_t0 is None:
                remaining = countdown - (ts_c - t_first)
                if remaining > 0:
                    sec = int(np.ceil(remaining))
                    if sec != shown_cd:
                        shown_cd = sec
                        log(f"starting in {sec} ...  get ready: {plan[0][2]}")
                    if preview and _show(cv2, window, color, f"starting in {sec}", plan[0][2]) in (27, ord("q")):
                        raise CaptureError("aborted by the user (ESC/q)", 130)
                    continue
                rec_t0 = ts_c
                log("RECORDING")
            rel = ts_c - rec_t0
            if rel >= seconds:
                break
            while seg + 1 < len(plan) and rel >= plan[seg + 1][0]:
                seg += 1
                log(f"[{rel:5.1f} s] {plan[seg][2]}")
            fn = c.get_frame_number()
            if last_fn is not None and fn > last_fn + 1:
                dropped += fn - last_fn - 1
            last_fn = fn
            k = len(rgb_lines)
            name = f"{k:06d}.png"
            try:
                writer.q.put((f"rgb/{name}", color.copy()), timeout=2.0)
                writer.q.put((f"depth/{name}", np.asanyarray(d.get_data()).copy()), timeout=2.0)
            except queue.Full as exc:
                raise CaptureError("disk writer cannot keep up (queue full for 2 s)", 5) from exc
            rgb_lines.append(f"{ts_c:.6f} rgb/{name}")
            depth_lines.append(f"{ts_d:.6f} depth/{name}")
            max_pair_dt = max(max_pair_dt, abs(ts_c - ts_d))
            if preview and _show(cv2, window, color, f"REC {seconds - rel:4.1f} s left",
                                 plan[seg][2] if seg >= 0 else "") in (27, ord("q")):
                raise CaptureError("aborted by the user (ESC/q)", 130)

        writer.q.put(None)
        writer.join()
        if writer.error:
            raise CaptureError(writer.error, 5)
        if not rgb_lines:
            raise CaptureError("no frames recorded", 4)
        head = "# timestamp filename (device timestamps, s; capture_realsense.py)\n"
        (tmp / "rgb.txt").write_text(head + "\n".join(rgb_lines) + "\n", encoding="utf-8")
        (tmp / "depth.txt").write_text(head + "\n".join(depth_lines) + "\n", encoding="utf-8")
        cam = {
            "format": CAMERA_JSON_FORMAT,
            "intrinsics": {"fx": float(intr.fx), "fy": float(intr.fy), "cx": float(intr.ppx),
                           "cy": float(intr.ppy), "width": int(intr.width), "height": int(intr.height),
                           "model": str(intr.model), "coeffs": [float(v) for v in intr.coeffs]},
            "depth_scale": depth_scale,
            "aligned_to": "color",
            "device": {"name": device["name"], "serial": device["serial_number"],
                       "firmware": device["firmware_version"], "usb": device["usb_type_descriptor"],
                       "product_line": device["product_line"]},
            "streams": {"color": f"bgr8 {width}x{height}@{fps}", "depth": f"z16 {width}x{height}@{fps}"},
            "timestamp_domain": domain,
            "seconds": seconds,
            "frames": len(rgb_lines),
            "dropped_frames": dropped,
            "frame_timeouts": timeouts,
            "incomplete_framesets": incomplete,
            "max_pair_dt_s": max_pair_dt,
            "recorded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "motions": [{"start_s": a, "end_s": b, "prompt": t} for a, b, t in plan],
        }
        (tmp / "camera.json").write_text(json.dumps(cam, indent=2) + "\n", encoding="utf-8")

        # re-read what was written with the reader the gate uses
        from tools.eval_video.rgbd_source import TumRgbdSource, intrinsics_from

        intrinsics_from("camera.json", root=tmp)
        pairs = len(TumRgbdSource(tmp, float(fps)).pairs)
        if pairs < len(rgb_lines):
            log(f"WARNING: only {pairs}/{len(rgb_lines)} colour frames have a depth frame within 20 ms "
                f"(max colour-depth timestamp gap {max_pair_dt * 1000:.1f} ms)")
        if dropped:
            log(f"WARNING: {dropped} frames dropped by the camera/USB (frame-number gaps)")
        os.replace(tmp, out)
        log(f"saved {len(rgb_lines)} frames -> {out}")
        return cam
    except BaseException:
        writer.error = writer.error or "aborted"
        try:
            writer.q.put_nowait(None)
        except queue.Full:
            pass
        writer.join(timeout=5.0)
        if keep_partial:
            log(f"partial (invalid) capture kept in {tmp}")
        else:
            shutil.rmtree(tmp, ignore_errors=True)
        raise
    finally:
        if started:
            try:
                pipeline.stop()
            except RuntimeError:
                pass
        if preview:
            try:
                cv2.destroyAllWindows()
            except Exception:  # headless OpenCV build
                pass


def _show(cv2: Any, window: str, bgr: np.ndarray, status: str, prompt: str) -> int:
    """Preview with the status + current prompt; returns the key pressed (or 255)."""
    img = bgr.copy()
    cv2.rectangle(img, (0, 0), (img.shape[1], 54), (0, 0, 0), -1)
    cv2.putText(img, status, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    cv2.putText(img, prompt[:90], (8, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    cv2.imshow(window, img)
    return int(cv2.waitKey(1)) & 0xFF


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True, help="capture directory to create (must not exist)")
    ap.add_argument("--seconds", type=float, default=DEFAULT_SECONDS,
                    help=f"recording length after the countdown (default {DEFAULT_SECONDS:g} = the full motion list)")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--countdown", type=float, default=5.0, help="seconds before recording starts")
    ap.add_argument("--serial", help="device serial (default: the first RealSense found)")
    ap.add_argument("--timeout-ms", type=int, default=1000, help="per-frame wait")
    ap.add_argument("--max-timeouts", type=int, default=3, help="consecutive frame timeouts = disconnected")
    ap.add_argument("--no-preview", action="store_true", help="console prompts only (no preview window)")
    ap.add_argument("--keep-partial", action="store_true", help="keep the temporary directory on failure")
    args = ap.parse_args(argv)
    try:
        import pyrealsense2 as rs  # type: ignore[import-not-found]
    except ImportError:
        print("ERROR: pyrealsense2 not installed (pip install pyrealsense2)", file=sys.stderr)
        return 2
    try:
        capture(rs, args.out, seconds=args.seconds, fps=args.fps, width=args.width, height=args.height,
                countdown=args.countdown, timeout_ms=args.timeout_ms, max_timeouts=args.max_timeouts,
                serial=args.serial, preview=not args.no_preview, keep_partial=args.keep_partial,
                log=lambda s: print(s, flush=True))
    except CaptureError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return exc.exit_code
    except KeyboardInterrupt:
        print("ERROR: aborted (Ctrl-C); nothing saved", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    sys.exit(main())
