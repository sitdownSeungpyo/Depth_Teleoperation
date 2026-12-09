# Demonstration dataset export (WP1)

Two layers (docs/EXTENSION_SPEC.md WP1):

1. **Live raw store** — `python -m app.main ... --record` writes raw episodes while teleoperating
   (simulator publishers only). See the main README, "Demonstration recording".
2. **Offline export** — `tools/dataset/export_lerobot.py` turns selected raw episodes into a
   LeRobot dataset (format v3.0). It runs in a **separate environment** and reads only the raw
   files; it imports nothing from this repository.

## Privacy

Raw episodes contain the operator's camera image (JPEG color frames). They are written on this
machine only (default `recordings/`, which is gitignored). Nothing in the recorder or the
exporter uploads anything; `--repo-id` is only a local dataset name. Pushing a dataset to the
Hugging Face Hub is a separate owner decision (EXTENSION_SPEC §7 Q5) and is not implemented.

## Raw episode layout

```
recordings/<YYYYmmdd_HHMMSS>_<pid>/
  session.json                      session metadata (robot, profile/config hashes, git, camera, clock)
  episode_000000/
    meta.json                       episode metadata; status "incomplete" until the writer finalises it
    steps.jsonl                     per processed frame: t, frame_ts, frame_id, stage, confidence,
                                    raw_targets, filtered, safety{deadman, estopped, hold_latched, ...}
    action.jsonl                    every command AFTER the SafetyLayer (publisher set_target observer)
    state.jsonl                     observation state + its source: measured_sim (MuJoCo qpos) or
                                    commanded (mock / pybullet: the command, never shown as measured)
    frames.jsonl                    frame_id, t, color/depth file names, intrinsics, depth_scale
    color/<frame_id>.jpg            BGR -> JPEG (recorder.jpeg_quality)
    depth/<frame_id>.png            16-bit PNG, units of depth_scale (only for a source with depth)
```

All times are host `time.perf_counter()` seconds (`session.json` `clock.anchor` maps them to Unix
time). A source without depth (webcam, video file) has `camera.has_depth: false`, no `depth/`
folder and `null` depth fields; nothing is zero-filled.

## Dry run (works in this repository's environment)

```powershell
python tools/dataset/export_lerobot.py recordings --dry-run
python tools/dataset/export_lerobot.py recordings --dry-run --labels success,fail --drop-joints torso_yaw
```

It prints the plan as JSON: selected episodes (frames, trimmed leading ticks, stale fraction),
rejected episodes with every reason, the feature schema. Default selection: `status` complete,
label `success`, not aborted, not too short, no drops, no joint outside `joint_order`, measured
state, stale fraction <= the episode's `max_stale_frac`. Options widen it explicitly
(`--labels`, `--include-aborted`, `--include-too-short`, `--allow-dropped`,
`--allow-commanded-state`, `--max-stale-frac`). `--drop-joints` leaves a joint out of both
`action` and `observation.state` (e.g. `torso_yaw`, which Mode A sends but
`models/upperbody_sim.xml` has no joint for, so its measured state has no value); a missing
value is never filled in.

Resampling: tick `t_k = t_start + k / fps`, each stream takes its newest sample with
`ts <= t_k` (zero-order hold), its age is `t_k - ts`; a tick is stale when any age exceeds
`2 / fps`. Leading ticks before every stream has a sample are dropped and counted.

## Export environment (writer)

The writer needs lerobot, which needs Python >= 3.12; this repository is pinned to 3.11, so
use a separate venv. Not created or tested by the WP1 work (nothing was downloaded):

```powershell
py -3.12 -m venv .venv-export
.\.venv-export\Scripts\python -m pip install -r tools\dataset\requirements-export.txt
.\.venv-export\Scripts\python tools\dataset\export_lerobot.py recordings --out D:\datasets\teleop_v1 --repo-id local/teleop_v1
```

`--out` must not exist. Diagnostics (per-episode ages, stale fraction, labels, source paths)
go to `<out>.teleop_meta/episodes.jsonl` beside the dataset root, plus `export.json` (encoder
check, image mode). Depth is never exported (raw store only; EXTENSION_SPEC Q3).

## Unverified

**The LeRobot writer (`write_lerobot`) is unverified against lerobot**: lerobot was not
installed when it was written and it has never run. Its calls follow EXTENSION_SPEC WP1 §8,
which was read from lerobot main-branch sources, not an installed release. Before trusting an
export, check against the pinned release:

1. Import path `lerobot.datasets.lerobot_dataset.LeRobotDataset`.
2. `LeRobotDataset.create(repo_id, fps, features, root, robot_type, use_videos)` keyword names
   and whether `fps` must be an int.
3. The `features` format: dtype strings (`float32`, `video`, `image`), `shape` as a tuple,
   `names`; the image axis order (this writes `(H, W, 3)` with names
   `height, width, channels`).
4. `add_frame`: the `task` key, no `timestamp` / index keys, float32 numpy arrays for vectors,
   an `(H, W, 3)` uint8 RGB array for images, `observation.tracking_confidence` as shape `(1,)`.
5. `save_episode()` without arguments, and `finalize()` being required.
6. R1-12: the default video codec (`libsvtav1` per §8) and whether PyAV's wheel encodes it on
   Windows without a system ffmpeg; `check_video_encoder` probes `av.codec.Codec(name, "w")`.
   `--image-mode auto` falls back to `image` (logged in `export.json`) when the probe fails.
7. That `pillow` is installed with lerobot.
8. Round trip (A1-4): reload with `LeRobotDataset(repo_id, root=...)`; frame count equals the
   plan's `frames_total`; `action` equals the plan's float32 arrays exactly.

Then pin the versions that passed in `requirements-export.txt`.
