"""Raw episode store writer (EXTENSION_SPEC WP1 §4, §7).

Control-path side (``on_command``, ``on_bundle``, ``put_step``): one length
check and one ``collections.deque.append`` -- no lock, no wait, no I/O, never
raises. When ``queue_frames`` items are waiting, data items are dropped
(drop-newest) and counted in ``dropped``. Episode control items (start / end
/ label, a few per episode) are never dropped, so the queue may exceed
``queue_frames`` by those. Under the GIL ``deque.append`` / ``popleft`` are
atomic; the bound is approximate by at most one item per producer thread.

Writer thread: JSON lines, JPEG color, 16-bit PNG depth, ``meta.json``
written atomically (temp file + rename). Every ``meta.json`` is first written
with ``status: "incomplete"`` and rewritten ``complete`` only when the episode
is finalised, so an episode the writer could not finish stays marked
incomplete on disk (R1-8). A writer exception stops recording only (R1-7):
``failed`` is set, a warning is logged, later items are discarded, and the
open episode's meta records the error. Nothing here touches the control state.

Layout: ``<session_dir>/session.json`` and
``<session_dir>/episode_<NNNNNN>/{meta.json, steps.jsonl, action.jsonl,
state.jsonl, frames.jsonl, color/<frame_id>.jpg, depth/<frame_id>.png}``;
``depth/`` exists only when a bundle carried depth.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

SCHEMA_VERSION = 2  # 2: per-step safety flags, action "resent", state "absent"
DATA_KINDS = ("action", "bundle", "step")


def write_json_atomic(path: Path, obj: Any) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, default=_json_default),
                   encoding="utf-8")
    tmp.replace(path)


def _json_default(v: Any) -> Any:
    try:
        return float(v)
    except (TypeError, ValueError):
        return str(v)


def _line(obj: Any) -> str:
    return json.dumps(obj, separators=(",", ":"), default=_json_default) + "\n"


class _Episode:
    def __init__(self, index: int, path: Path, meta: dict[str, Any]) -> None:
        self.index = index
        self.dir = path
        self.meta = meta
        self.files: dict[str, Any] = {}
        self.counts = {"steps": 0, "actions": 0, "states": 0, "color_frames": 0,
                       "depth_frames": 0, "steps_without_frame": 0}
        self.image_names: set[str] = set()
        self.joint_order_violations = 0

    def write(self, name: str, obj: Any) -> None:
        f = self.files.get(name)
        if f is None:
            f = self.files[name] = (self.dir / name).open("a", encoding="utf-8")
        f.write(_line(obj))

    def close_files(self) -> None:
        for f in self.files.values():
            try:
                f.close()
            except OSError:
                pass
        self.files.clear()


class Recorder:
    """Bounded hand-off + writer thread. ``session_meta`` must hold
    ``joint_order``; it is written to ``session.json`` and copied into every
    episode's ``meta.json``. ``item_hook`` is a fault-injection point for tests
    (called on the writer thread before each item; may sleep or raise)."""

    def __init__(
        self,
        session_dir: Path,
        session_meta: dict[str, Any],
        *,
        queue_frames: int = 256,
        queue_bytes: int = 256 * 1024 * 1024,
        jpeg_quality: int = 95,
        min_episode_s: float = 2.0,
        bundle_ring: int = 16,
        poll_s: float = 0.005,
        clock: Callable[[], float] = time.perf_counter,
        item_hook: Callable[[tuple[Any, ...]], None] | None = None,
    ) -> None:
        if int(queue_frames) < 1:
            raise ValueError(f"recorder.queue_frames must be >= 1, got {queue_frames!r}")
        if int(queue_bytes) < 1:
            raise ValueError(f"recorder.queue_bytes must be >= 1, got {queue_bytes!r}")
        # Image bundles waiting in the queue are also bounded by bytes (F7):
        # _bytes_in is written only by the bundle producer (capture thread),
        # _bytes_out only by the writer, so neither counter races.
        self._max_bytes = int(queue_bytes)
        self._bytes_in = 0
        self._bytes_out = 0
        self.dropped_by_bytes = 0
        # Re-sent commands (SafetyLayer hold: set_target(self._last_sent), the
        # very same object again) are flagged; count read by the main thread.
        self._last_cmd: Any = None
        self.resent_actions = 0
        if not 0 <= int(jpeg_quality) <= 100:
            raise ValueError(f"recorder.jpeg_quality must be in [0, 100], got {jpeg_quality!r}")
        self.session_dir = Path(session_dir)
        self._session_meta = dict(session_meta)
        self._joint_order = frozenset(session_meta["joint_order"])
        self._cap = int(queue_frames)
        self._jpeg_quality = int(jpeg_quality)
        self._min_episode_s = float(min_episode_s)
        self._bundle_ring = int(bundle_ring)
        self._poll_s = float(poll_s)
        self._clock = clock
        self._item_hook = item_hook
        self._q: deque[tuple[Any, ...]] = deque()
        self.dropped = dict.fromkeys(DATA_KINDS, 0)
        self.observer_errors = 0
        self.last_action: tuple[float, Any] | None = None  # (arrival, command): commanded state
        self.failed: BaseException | None = None
        self.high_water = 0
        self.items_written = 0
        self.episodes: list[dict[str, Any]] = []  # final metas, appended by the writer
        self._stop = threading.Event()
        self._abort = threading.Event()
        self._thread: threading.Thread | None = None
        # Writer-thread state.
        self._ep: _Episode | None = None
        self._recent_actions: deque[tuple[float, Any, bool]] = deque(maxlen=8)
        self._bundles: OrderedDict[float, Any] = OrderedDict()
        self._labels: dict[int, str] = {}

    # ----------------------------------------------------------- producers
    def on_command(self, command: Any) -> None:
        """Publisher set_target observer (R1-1). Under the SafetyLayer lock."""
        try:
            t = self._clock()
            resent = command is self._last_cmd
            if resent:
                self.resent_actions += 1
            self._last_cmd = command
            self.last_action = (t, command)
            if len(self._q) >= self._cap:
                self.dropped["action"] += 1
                return
            self._q.append(("action", t, command, resent))
        except Exception:  # noqa: BLE001 - never into the control path
            self.observer_errors += 1

    def on_bundle(self, bundle: Any) -> None:
        """Tracker bundle sink (capture thread, inside the tracker lock)."""
        try:
            depth = bundle.depth_u16
            nbytes = int(bundle.color_bgr.nbytes) + (0 if depth is None else int(depth.nbytes))
            if len(self._q) >= self._cap:
                self.dropped["bundle"] += 1
                return
            if self._bytes_in - self._bytes_out + nbytes > self._max_bytes:
                self.dropped["bundle"] += 1
                self.dropped_by_bytes += 1
                return
            self._bytes_in += nbytes
            self._q.append(("bundle", bundle, nbytes))
        except Exception:  # noqa: BLE001
            self.observer_errors += 1

    def queued_bytes(self) -> int:
        return self._bytes_in - self._bytes_out

    def put_step(self, record: dict[str, Any]) -> None:
        if len(self._q) >= self._cap:
            self.dropped["step"] += 1
            return
        self._q.append(("step", record))

    def start_episode(self, index: int, info: dict[str, Any]) -> None:
        self._q.append(("start", index, info))

    def end_episode(self, index: int, info: dict[str, Any]) -> None:
        self._q.append(("end", index, info))

    def label_episode(self, index: int, label: str) -> None:
        self._q.append(("label", index, label))

    def dropped_total(self) -> int:
        return sum(self.dropped.values())

    # ----------------------------------------------------------- lifecycle
    def start(self) -> None:
        self.session_dir.mkdir(parents=True, exist_ok=False)
        write_json_atomic(self.session_dir / "session.json",
                          {**self._session_meta, "schema_version": SCHEMA_VERSION})
        self._thread = threading.Thread(target=self._run, name="recorder-writer", daemon=True)
        self._thread.start()

    def close(self, timeout_s: float = 5.0) -> bool:
        """Flush and stop the writer, waiting at most ``timeout_s``. False: the
        writer did not finish in time; it is told to abort, and every episode
        it had not finalised stays ``incomplete`` on disk."""
        self._stop.set()
        t = self._thread
        if t is None:
            return True
        t.join(timeout=max(0.0, float(timeout_s)))
        if t.is_alive():
            self._abort.set()
            log.error("recorder writer did not finish within %.1f s (%d items left): the "
                      "open episode stays marked incomplete", timeout_s, len(self._q))
            return False
        return True

    # -------------------------------------------------------------- writer
    def _run(self) -> None:
        while True:
            try:
                item = self._q.popleft()
            except IndexError:
                if self._stop.is_set():
                    break
                time.sleep(self._poll_s)
                continue
            if item[0] == "bundle":
                self._bytes_out += item[2]  # leaves the byte budget whatever happens next
            depth = len(self._q) + 1
            if depth > self.high_water:
                self.high_water = depth
            if self._abort.is_set():
                return
            if self.failed is not None:
                continue
            try:
                if self._item_hook is not None:
                    self._item_hook(item)
                self._handle(item)
                self.items_written += 1
            except Exception as exc:  # noqa: BLE001 - recording stops, control continues
                self.failed = exc
                log.warning("recorder writer failed (%s: %s): recording stopped, the control "
                            "loop is not affected", type(exc).__name__, exc)
                self._mark_failed(exc)
        if self.failed is None and self._ep is not None:
            self._finalize({"outcome": "ended", "end_reason": "shutdown (no end event)"})
        if self.failed is None and not self._abort.is_set():
            try:
                write_json_atomic(self.session_dir / "session.json", {
                    **self._session_meta, "schema_version": SCHEMA_VERSION,
                    "closed": True, "dropped": dict(self.dropped),
                    "queue_high_water": self.high_water,
                    "episodes": [e["episode_index"] for e in self.episodes],
                })
            except OSError as exc:
                log.warning("recorder: session.json not updated: %s", exc)

    def _handle(self, item: tuple[Any, ...]) -> None:
        kind = item[0]
        if kind == "action":
            _, t, cmd, resent = item
            if self._ep is None:
                self._recent_actions.append((t, cmd, resent))
            else:
                self._write_action(t, cmd, resent)
        elif kind == "bundle":
            b = item[1]
            self._bundles[float(b.ts)] = b
            while len(self._bundles) > self._bundle_ring:
                self._bundles.popitem(last=False)
        elif kind == "step":
            if self._ep is not None:
                self._write_step(item[1])
        elif kind == "start":
            self._open(item[1], item[2])
        elif kind == "end":
            if self._ep is not None and self._ep.index == item[1]:
                self._finalize(item[2])
        elif kind == "label":
            self._apply_label(item[1], item[2])
        else:
            raise ValueError(f"unknown recorder item {kind!r}")

    def _open(self, index: int, info: dict[str, Any]) -> None:
        if self._ep is not None:  # an end event never arrived (cannot happen: never dropped)
            self._finalize({"outcome": "ended", "end_reason": "superseded"})
        path = self.session_dir / f"episode_{index:06d}"
        path.mkdir(parents=True, exist_ok=False)
        meta = {**self._session_meta, **info, "schema_version": SCHEMA_VERSION,
                "episode_index": index, "status": "incomplete", "label": "unlabelled"}
        self._ep = _Episode(index, path, meta)
        write_json_atomic(path / "meta.json", meta)
        t0 = float(info["t_start"])
        for t, cmd, resent in self._recent_actions:
            if t >= t0:  # the start frame's own command (sent before the start tick)
                self._write_action(t, cmd, resent)
        self._recent_actions.clear()

    def _write_action(self, t: float, cmd: Any, resent: bool = False) -> None:
        ep = self._ep
        assert ep is not None
        positions = dict(cmd.positions)
        if not self._joint_order.issuperset(positions):
            ep.joint_order_violations += 1
        ep.write("action.jsonl", {"t_arrival": t, "timestamp": cmd.timestamp,
                                  "source_frame_ts": cmd.source_frame_ts,
                                  "positions": positions, "resent": bool(resent)})
        ep.counts["actions"] += 1

    def _write_step(self, rec: dict[str, Any]) -> None:
        ep = self._ep
        assert ep is not None
        rec = dict(rec)
        state = rec.pop("state", None)
        frame_ts = rec.get("frame_ts")
        bundle = None if frame_ts is None else self._bundles.pop(float(frame_ts), None)
        rec["frame_id"] = None
        if bundle is not None:
            rec["frame_id"] = self._write_frame(ep, bundle, rec["t"])
        elif frame_ts is not None:
            ep.counts["steps_without_frame"] += 1
        ep.write("steps.jsonl", rec)
        ep.counts["steps"] += 1
        if state is not None:
            ep.write("state.jsonl", state)
            ep.counts["states"] += 1

    def _write_frame(self, ep: _Episode, bundle: Any, step_t: float) -> int:
        import cv2

        name = f"{int(bundle.frame_id):08d}"
        k = 1
        while name in ep.image_names:  # a source restart may reuse a frame id
            name = f"{int(bundle.frame_id):08d}_{k}"
            k += 1
        ep.image_names.add(name)
        color_dir = ep.dir / "color"
        color_dir.mkdir(exist_ok=True)
        ok, buf = cv2.imencode(".jpg", bundle.color_bgr,
                               [int(cv2.IMWRITE_JPEG_QUALITY), self._jpeg_quality])
        if not ok:
            raise RuntimeError(f"JPEG encoding failed for frame {bundle.frame_id}")
        color_name = f"color/{name}.jpg"
        (ep.dir / color_name).write_bytes(buf.tobytes())
        ep.counts["color_frames"] += 1
        depth_name = None
        if bundle.depth_u16 is not None:
            depth = bundle.depth_u16
            if str(depth.dtype) != "uint16":
                raise ValueError(f"depth frame {bundle.frame_id} is {depth.dtype}, expected uint16")
            (ep.dir / "depth").mkdir(exist_ok=True)
            ok, buf = cv2.imencode(".png", depth)
            if not ok:
                raise RuntimeError(f"PNG encoding failed for depth frame {bundle.frame_id}")
            depth_name = f"depth/{name}.png"
            (ep.dir / depth_name).write_bytes(buf.tobytes())
            ep.counts["depth_frames"] += 1
        h, w = bundle.color_bgr.shape[:2]
        intr = bundle.intrinsics
        ep.write("frames.jsonl", {
            "frame_id": int(bundle.frame_id), "t": float(bundle.ts), "step_t": step_t,
            "color": color_name, "depth": depth_name, "width": int(w), "height": int(h),
            "intrinsics": None if intr is None else {
                "fx": float(intr[0]), "fy": float(intr[1]), "ppx": float(intr[2]),
                "ppy": float(intr[3])},
            "depth_scale": None if bundle.depth_scale is None else float(bundle.depth_scale),
            "clock": getattr(bundle, "clock", "host"),
        })
        return int(bundle.frame_id)

    def _finalize(self, info: dict[str, Any]) -> None:
        ep = self._ep
        assert ep is not None
        self._ep = None
        ep.close_files()
        meta = {**ep.meta, **info}
        t0 = meta.get("t_start")
        t1 = meta.get("t_end")
        duration = None if t0 is None or t1 is None else float(t1) - float(t0)
        meta["duration_s"] = duration
        meta["too_short"] = duration is None or duration < self._min_episode_s
        meta["counts"] = dict(ep.counts)
        meta["joint_order_violations"] = ep.joint_order_violations
        meta["status"] = "complete"
        if ep.index in self._labels:
            meta["label"] = self._labels.pop(ep.index)
        write_json_atomic(ep.dir / "meta.json", meta)
        self.episodes.append(meta)

    def _apply_label(self, index: int, label: str) -> None:
        if self._ep is not None and self._ep.index == index:
            self._labels[index] = label
            return
        path = self.session_dir / f"episode_{index:06d}" / "meta.json"
        meta = json.loads(path.read_text(encoding="utf-8"))
        meta["label"] = label
        write_json_atomic(path, meta)
        for m in self.episodes:
            if m["episode_index"] == index:
                m["label"] = label

    def _mark_failed(self, exc: BaseException) -> None:
        ep = self._ep
        if ep is None:
            return
        self._ep = None
        ep.close_files()
        try:
            write_json_atomic(ep.dir / "meta.json", {
                **ep.meta, "status": "incomplete",
                "writer_error": f"{type(exc).__name__}: {exc}", "counts": dict(ep.counts)})
        except OSError:
            pass
