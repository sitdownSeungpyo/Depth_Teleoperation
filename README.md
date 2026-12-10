<div align="center">

# DrLabs Teleop

**Camera-based upper-body teleoperation for humanoid arms, with arm self-collision handling built into the control path.**

RealSense D435i &rarr; pose estimation &rarr; analytic / numerical IK &rarr; self-collision avoidance &rarr; safety layer &rarr; robot (sim or Dynamixel)

![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Platform](https://img.shields.io/badge/platform-Windows%2011-0078D4?logo=windows&logoColor=white)
![C++20](docs/assets/badge_cpp20.svg)
![MuJoCo 3.9](https://img.shields.io/badge/MuJoCo-3.9.0-orange)
![License](https://img.shields.io/badge/license-TBD-lightgrey)

<br>

<img src="docs/assets/teaser_g1_selfcol.gif" alt="Operator video, Unitree G1 simulation without and with self-collision avoidance" width="720">

<sub>
Left: the operator. Middle: simulated Unitree G1 upper body driven by numerical IK only (the hands pass through each other).
Right: same input with self-collision avoidance (this repo). Offline replay, simulation only.<br>
Clip: "WIKITONGUES: Sofie signing Dutch Sign Language" by Wikitongues / Guillem Belmar,
<a href="https://commons.wikimedia.org/wiki/File:WIKITONGUES-_Sofie_signing_Dutch_Sign_Language.webm">Wikimedia Commons</a>,
licensed <a href="https://creativecommons.org/licenses/by-sa/4.0/">CC BY-SA 4.0</a>.
This GIF is a derivative (cropped, resized, with overlays added) and is shared under the same license.
</sub>

</div>

---

## Overview

This project maps an operator's upper-body motion, captured by a single Intel RealSense D435i, to joint angles of a
14-DOF upper-body humanoid ("ubp", Dynamixel servos) in real time. The same pipeline also drives simulated robots in
MuJoCo, including a Unitree G1 upper body and three simulation-only upper bodies (Apptronik Apollo, Booster T1,
PAL TALOS; see [Apollo, Booster T1 and TALOS](#apollo-booster-t1-and-talos-simulation-only)).

It started from the analytic IK of Yi et al. (Humanoids 2012) and has grown into a pipeline where the safety
properties are first-class: joint limits, slew and acceleration limits, deadman / E-stop / HOLD logic, source-loss
handling, and (most recently) arm self-collision avoidance with a per-pair backstop in the safety layer.

**There is no reinforcement learning here.** Joint angles come from analytic or numerical IK. The only learned models
are the pose estimators (RTMPose, MediaPipe, and the optional HMR2 / HaMeR backends).

A C++ port of the control path lives in [`cpp/`](cpp/) and is checked against the Python reference with golden
tests and end-to-end parity runs.

> **Status in one sentence:** everything below is verified on the host PC (unit tests, golden parity, offline replay of
> public videos). **Nothing in this repository has been verified on the real robot yet**, and the ubp
> shoulder-housing and elbow-stop geometry in the collision model are placeholders. See [Status](#status).

## Highlights

- **Two IK modes.** Mode A: closed-form analytic IK for the ubp (Yi 2012 law-of-cosines elbow, decoupled atan2
  shoulder pitch, gravity-aligned torso frame, hand-based shoulder-yaw / wrist angles, automatic rest-pose
  calibration). Mode N: damped-least-squares numerical IK on any MuJoCo model (`core/numik.py`), used for the
  simulated robots.
- **Arm self-collision handling (Python and C++).** Capsule collision models exported from the robot model (every
  mesh vertex covered), avoidance after IK (right arm, then left arm, with a path check), a per-pair backstop in the
  `SafetyLayer`, refusal to start from a colliding pose, HOLD / E-stop escalation, and hardware publishers that
  refuse to start without a verified collision model.
- **Safety-first command path.** Deadman and E-stop, operator HOLD after tracking loss, source-loss ramp to a safe
  pose, output slew and acceleration limits, mechanical joint-limit clamping, fail-closed defaults for any
  non-simulator publisher.
- **Pluggable perception.** RTMPose 2D + RealSense depth lift (default), MediaPipe Pose, or HMR2 (4D-Humans) for the
  body; MediaPipe Hand or HaMeR for the hands. Operator lock (a bystander cannot take over), left/right swap guard,
  IMU gravity alignment.
- **Publishers.** Mock JSONL logger, UDP, PyBullet, MuJoCo, Dynamixel (UART / RS485).
- **Offline evaluation harness.** Run the whole pipeline on public videos or RGB-D sequences with fixed, documented
  PASS / FAIL criteria ([`tools/eval_video/`](tools/eval_video/)).
- **C++ port with parity checks.** Golden data generated from the Python code; C++ must match to 1e-12 (closed form)
  and 1e-6 (iterative) tolerances.

## Pipeline

```mermaid
flowchart LR
    CAM["RealSense D435i<br/>color + depth (+ IMU)"] --> POSE["Pose estimation<br/>RTMPose / MediaPipe / HMR2<br/>hands: MediaPipe / HaMeR"]
    POSE --> LIFT["Depth lift (RTMPose path)<br/>+ aligner (gravity-aligned torso frame)"]
    LIFT --> RT{"Retarget"}
    RT -->|"Mode A"| IKA["Analytic IK<br/>core/retarget.py"]
    RT -->|"Mode N"| IKN["Numerical IK (MuJoCo DLS)<br/>core/numik.py"]
    IKA --> SC["Self-collision avoidance<br/>core/self_collision.py"]
    IKN --> SC
    SC --> FLT["Filter<br/>One Euro + joint limits + velocity clamp"]
    FLT --> SAFE["SafetyLayer core/safety.py<br/>limits, slew, self-collision backstop,<br/>deadman / E-stop / HOLD"]
    SAFE --> PUB["Publisher<br/>mock / MuJoCo / PyBullet / UDP / Dynamixel"]
```

Stage order follows `core/teleop_step.py` (`TeleopStep`): align &rarr; retarget (Mode A also applies
`retarget.output_gain`) or numerical IK &rarr; non-finite check &rarr; self-collision avoidance &rarr; filter &rarr;
`SafetyLayer.update`. Depth lift and pose estimation live in `tracker/`. `app/main.py` runs Mode A;
`app/sim_teleop.py` runs Mode N (default) or Mode A in MuJoCo with a camera skeleton window.

## Results

All numbers below are **offline replay on host, simulation only**. Two public sign-language clips are replayed
through `TeleopStep` + `SafetyLayer` (`wt_sofie`: Dutch Sign Language, Wikitongues / Guillem Belmar, CC BY-SA 4.0;
`nsl_anthem`: Nigerian national anthem in Nigerian Sign Language, Sayvhior, CC BY-SA 4.0; sources in
[`tools/eval_video/clips.json`](tools/eval_video/clips.json)). Command-frame counts per clip and the evidence
behind each configured value are in the header of [`config/self_collision.yaml`](config/self_collision.yaml).

### Self-collision avoidance

| Robot / mode | Metric | Without avoidance (wt_sofie / nsl_anthem) | With avoidance |
|---|---|---|---|
| ubp, Mode A | sent poses penetrating (capsule level) | 6.0 % / 8.8 % | 0 % / 0 % |
| Unitree G1 sim, Mode N | sent poses penetrating (mesh level) | 72.3 % / 41.1 % | 0 % / 0 % |
| Unitree G1 sim, Mode N | SafetyLayer backstop holds (frames) | n/a | 0 % / 0.1 % |

Honest notes:

- **Tracking fidelity is traded for non-penetration on G1.** Forearm-direction error versus the operator reaches a
  maximum of 37 deg (wt_sofie) and 67 deg (nsl_anthem), up from 22 deg / 34 deg without avoidance; the acceptance
  threshold is 30 deg, so both clips currently fail that criterion with avoidance on. The nsl_anthem peak is
  a pose where the operator's own pose would put the G1's hand inside its torso, so the robot cannot follow it.
- The ubp result protects only what the collision model contains. The ubp shoulder housing is a 35 mm
  **placeholder** sphere, so hand-on-shoulder contact with the real housing is **not** protected until it is
  measured and the model is re-exported (see [`config/self_collision.yaml`](config/self_collision.yaml)).
- Not checked by the model: forearm folding onto its own upper arm, hand against its own forearm (adjacent bodies),
  and on G1 the hand / wrist links against each other and shoulder links on the torso.
- Two clips is a small sample; this is an existence check, not a benchmark.

### Compute cost (host PC only, per-frame avoidance + gate, mean)

| Robot | C++ | Python |
|---|---|---|
| ubp | 0.19 ms | 6.8 ms |
| Unitree G1 (mesh-derived capsules) | 6.2 ms | 36 ms |

Measured on a development PC, not on the target machine.

## Status

| Area | Status | Evidence / caveat |
|---|---|---|
| Python unit + e2e tests | ✅ host-verified | `pytest`: 793 passed |
| C++ unit + golden + e2e tests | ✅ host-verified | `ctest`: 407 passed |
| Python &harr; C++ parity | ✅ host-verified | golden checks at 1e-12 (avoidance outputs 1e-6) |
| Self-collision avoidance + backstop | ✅ host-verified (offline replay, sim) | two public clips, see [Results](#results) |
| Apollo / Booster T1 / TALOS sim profiles | ⚠️ simulation only | TALOS has no collision model; see [Apollo, Booster T1 and TALOS](#apollo-booster-t1-and-talos-simulation-only) |
| Public-video evaluation harness | ✅ host-verified | [`tools/eval_video/CRITERIA.md`](tools/eval_video/CRITERIA.md) |
| Real robot (ubp + Dynamixel) | ⚠️ **not verified** | shoulder-housing and elbow-stop geometry are placeholders |
| Live RealSense input | ⚠️ not verified in this work session | RGB-D recording tool exists, see `tools/eval_video/capture_realsense.py` |
| Webcam / video-file input (RGB only) | ⚠️ simulation only | hardware publishers are refused; see [Webcam / video input](#webcam--video-input-simulation-only) |
| HMR2 / HaMeR GPU backends | ⚠️ not verified in this work session | install scripts exist; speed numbers below are from earlier notes |
| Win32 deadman / hotkey tests that need a real console | ⚠️ not verified in this work session | |
| C++ live device layer (RealSense / Dynamixel SDK driver) | ⚠️ see [`cpp/HANDOFF.md`](cpp/HANDOFF.md) | the C++ port is verified by replay and golden parity, not on hardware |

A software E-stop is **not** a safety function. A hardware E-stop / STO is required for any real-robot run.

## Installation

Platform: **Windows 11, Python 3.11 (64-bit)**. Core dependencies: `mediapipe`, `opencv-python`,
`numpy`, `scipy`, `pyyaml`, `pynput` (deadman hotkey), `pybullet`, `dynamixel-sdk`; `mujoco` for the MuJoCo publisher
and numerical IK; dev tools `pytest`, `ruff`, `mypy` (see [`pyproject.toml`](pyproject.toml)). `pyrealsense2` is the
optional extra `realsense`: a webcam / video-file install (`pip install -e .[dev]`) runs without the RealSense SDK.

```powershell
# 1. Install RealSense SDK 2.0 + Python 3.11 (64-bit) first (skip the SDK for webcam-only use)
.\scripts\setup_env.ps1                          # create .venv + pip install -e .[dev,realsense]
.\.venv\Scripts\Activate.ps1

# 2. Download the MediaPipe models (~14 MB pose + 7.5 MB hand)
.\scripts\download_mediapipe_model.ps1 heavy     # pose_landmarker_heavy.task
# Download the hand model separately:
#   https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
#   -> models/hand_landmarker.task
```

The default body backend in `config/tracker.yaml` is `rtmpose` (RTMPose 2D keypoints lifted with RealSense depth;
`scripts/install_rtmpose.ps1`, extra `rtmpose`: `rtmlib`, `onnxruntime-gpu`). Switch backends by editing
`tracker.realsense.body_backend` (`rtmpose` | `mediapipe` | `hmr2`) and `hand_backend` (`mediapipe` | `hamer`).

<details>
<summary><b>Optional: HMR2 (4D-Humans) body backend</b> (robust to upper-body occlusion, GPU)</summary>

The MediaPipe Pose backend jitters its keypoints when an arm crosses in front of the torso. Swapping in
**HMR2.0** (4D-Humans, ViT-Huge + SMPL prior) lets the SMPL kinematic prior fill in occluded joints. A GPU is
required (the earlier notes recommend an RTX 4070 8 GB and quote about 50 ms/frame, about 5x slower than MediaPipe;
these figures were not re-measured here).

```powershell
.\scripts\install_hmr2.ps1
# step 1: verify shared deps (shared with install_hamer.ps1 - torch, chumpy, smplx ...)
# step 2: clone 4D-Humans + patch (renderer optional) + pip install --no-deps -e .
#         (skip detectron2 - use the MediaPipe Pose bbox to bypass ViTDet)
# step 3: auto-download the HMR2 checkpoint ~670 MB (~/.cache/4DHumans)
# step 4: import sanity check
# step 5: SMPL_NEUTRAL.pkl notice (MANUAL - license)
```

SMPL download (manual, license):
1. Register at https://smpl.is.tue.mpg.de/ (free, non-commercial only)
2. Download "SMPL for Python users" or SMPL v1.0/v1.1
3. Copy `basicmodel_neutral_lbs_10_207_0_v1.0.0.pkl` from the zip to
   `~/.cache/4DHumans/data/smpl/SMPL_NEUTRAL.pkl` (rename required)

Enable:
```yaml
# config/ubp.yaml
tracker:
  realsense:
    body_backend: hmr2        # rtmpose -> hmr2
    hmr2_device: cuda
```

`install_hamer.ps1` and `install_hmr2.ps1` share the same PyTorch / chumpy / smplx install, so the dependency setup is
identical even if you only use one of them.

</details>

<details>
<summary><b>Optional: HaMeR hand backend</b> (higher hand accuracy, GPU)</summary>

Setting `tracker.realsense.hand_backend` to `hamer` uses HaMeR (ViT-Huge + MANO) instead of MediaPipe Hand.
The earlier notes report a detection rate near 100 % and a large reduction in w_yaw / w_pitch jitter, at about 2x
MediaPipe's latency (RTX 4070 8 GB, ~30 ms/hand); not re-measured here. Disk: ~13 GB (weights 5.7 GB tarball +
extraction + torch). Time: ~15 min.

```powershell
.\scripts\install_hamer.ps1
# step 1: PyTorch + CUDA 12.1 (skip if already present)
# step 2: deps (gdown, pyrender, pytorch-lightning, scikit-image, yacs, timm, einops,
#               chumpy --no-build-isolation, smplx==0.1.28)
# step 3: clone HaMeR + patch (renderer optional) + pip install --no-deps -e .
#         (skip detectron2 - make the bbox from the MediaPipe Pose wrist coords)
# step 4: HaMeR pretrained weights (~5.7 GB via UT Austin direct link)
# step 5: import sanity check
# step 6: MANO download notice (MANUAL)
```

The script is idempotent: already-installed steps are skipped.

MANO download (manual, license):
1. Register at https://mano.is.tue.mpg.de/ (free, non-commercial only)
2. "Models & Code" -> download `MANO_v1_2.zip`
3. Place only `MANO_RIGHT.pkl` under `third_party/hamer/_DATA/data/mano/`
   (HaMeR mirrors the left hand from the right, so only RIGHT is needed)

Enable:
```yaml
# config/ubp.yaml
tracker:
  realsense:
    hand_backend: hamer       # mediapipe -> hamer
    hamer_device: cuda
```

> Some HaMeR imports break on Windows (pyrender's OpenGL.EGL is Linux-only; detectron2 needs a C++ build).
> `install_hamer.ps1` works around this: it wraps the renderer imports in `hamer/utils/__init__.py` in try/except
> (in-place patch) and installs HaMeR with `--no-deps` plus only the needed deps. The patch is applied only inside
> `third_party/hamer/` (gitignored).

</details>

## Quick start

`app/main.py` enforces a deadman rule: hardware publishers (`dynamixel`, `udp`) must pass `--deadman` with no
override, while simulator publishers (`mock`, `mujoco`, `pybullet`) need either `--deadman` or the explicit
`--allow-no-deadman`.

**1. Mock replay, no camera and no robot (start here):**

```powershell
python -m tests.generate_fixtures                # once
python -m app.main --config .\config\default.yaml --tracker mock --publisher mock --allow-no-deadman `
                  --replay .\tests\fixtures\arm_circle.jsonl --duration 5
```

**2. Simulation with a camera (MuJoCo):**

```powershell
.\scripts\run.ps1 --config .\config\ubp.yaml --tracker realsense --publisher mujoco --allow-no-deadman
```

Calibration instructions are printed to the console (drop both arms naturally, relax the shoulders, hold about
0.5 s). Afterwards the operator's motion is mapped onto the sim robot.

**3. Numerical IK in simulation, robot window plus camera skeleton window:**

```powershell
python -m app.sim_teleop --config .\config\ubp.yaml            # --ik numeric (default) | analytic
python -m app.sim_teleop --config .\config\g1.yaml             # Unitree G1 upper body (sim only)
```

**4. Raw-angle debug (bypasses filter / safety / publisher):**

```powershell
python -m app.debug_retarget --config .\config\ubp.yaml --duration 30
```

Console columns: `r_elb` `l_elb` | `r_sp` `r_sr` | `r_shy` `r_wy` `r_wp` | confidence and whether the hand was
detected.

### Webcam / video input (simulation only)

`--tracker webcam` (any `cv2.VideoCapture` camera) and `--tracker video --video <file>` (a recording played back in
real time) run the same live path as RealSense: tracker thread -> `TeleopStep` -> filter -> `SafetyLayer` ->
publisher. Use the `config/webcam.yaml` profile (MediaPipe world landmarks; keys under `tracker.webcam` /
`tracker.video` override `tracker.realsense`). Without `--tracker` the tracker is `mock` (as before), unless the
config's `tracker.type` is `webcam` or `video` (`webcam` in this profile): only those two are ever selected from a
config. `tracker.type: realsense` (in `config/tracker.yaml`, `default.yaml`, `loose_visibility.yaml`) never opens the
live RealSense without `--tracker realsense`. `--tracker` wins when given, the resolved kind and where it came from
(cli / config / default) are logged at start, and every check below runs on the resolved kind before anything opens.

```powershell
python -m app.main --config .\config\webcam.yaml --publisher mujoco --deadman          # tracker.type: webcam
python -m app.main --config .\config\webcam.yaml --tracker video --video .\clip.mp4 --publisher mock --allow-no-deadman
```

- **Simulation only.** With a webcam / video tracker, `app/main.py` refuses `dynamixel` and `udp` (and any other
  non-simulator publisher) before it opens a camera or a port; `_build_tracker` refuses it again on its own (a
  script that calls it directly cannot skip the check). Only `mock`, `mujoco` and `pybullet` run. `--video` must
  name an existing file and needs `--tracker video`; `--replay` is refused (a parser error, never ignored) with
  any tracker other than `mock`, including `--tracker realsense`.
- **Refused at start, never switched silently:** `body_backend: rtmpose` (needs depth), `body_backend: hmr2` (scale on
  RGB-only input not validated), `use_world_landmarks: false` (depth deprojection), `enable_imu: true` (no IMU),
  an enabled `depth_lift`. `config/ubp.yaml` therefore does not start with `--tracker webcam`. Every
  `tracker.webcam` / `tracker.video` number must be finite and > 0 (`index` >= 0, integers where a count is meant).
- **Frame rate and control cycle:** the control cycle (and with it the watchdog, 4 x cycle, and the slew time-step
  cap) is not `tracker.realsense.fps`. The source rate is the file's container fps, or for a webcam the rate the
  driver reports after opening (the requested `tracker.webcam.fps` when it reports none; both are logged). A rate
  outside `tracker.<kind>.min_fps` / `max_fps` (default 15 / 60) is refused; the config can only narrow the hard
  limits [10, 60] fps in `app/main.py` (floor 10 fps: at a 100 ms cycle the largest admissible timeout, < 300 ms,
  stays below `hold_after_loss_s` 0.5 s, and the HOLD-branch ramp ends at ~2.6 s < `source_estop_s` 3.0 s).
  `tracker.<kind>.cycle_fps` (same bounds, never above the source rate) sets a slower control cycle when inference
  cannot keep up with the camera: the shipped profile requests 30 fps from the camera and runs the control cycle
  at 15. The camera keeps grabbing at its own rate; the grabber keeps only the newest frame (newest frame wins), so
  inference always gets the latest capture and nothing is processed late. A driver that reports 30 fps but delivers
  fewer frames (auto-exposure in low light) is not detected by this; the run logs a rate-limited warning when the
  rolling p95 of the delivered frame interval exceeds the source timeout.
- **Source timeout:** `tracker.webcam.source_timeout_s: 0.18` (inherited by `tracker.video`) replaces the default
  2 x cycle for webcam / video only; `config/webcam.yaml` changes no `safety.*` key, so the same file with
  `--tracker realsense` / `mock` keeps the RealSense / mock timing. Chain at `cycle_fps` 15 (arithmetic in the
  yaml): cycle 66.7 ms, watchdog 4 x 66.7 = 266.7 ms, timeout + cycle = 180 + 66.7 = 246.7 ms < 266.7 ms
  (20.0 ms margin; `app/main.py` refuses timeout + cycle >= watchdog), timeout 180 ms > measured interval p99
  159.1 ms, ramp end ~2.25 s (HOLD branch ~2.57 s) < `source_estop_s` 3.0 s. **Provisional:** derived from the one
  measurement below (under load, one camera, one PC, heavy model). Every gap longer than the timeout is a D8
  source loss (conf-0 updates, grace, ramp).
- **Measured (once, provisional):** 2026-12-10 01:41, `python -m tools.camera.measure_webcam --config <copy of
  config/webcam.yaml with local model paths> --pose-model heavy --seconds 30` (JSON
  `recordings/measure_webcam_20261210_014148.json`, gitignored). Laptop webcam index 0, 640x480 requested at 30 fps,
  driver reports 30; heavy pose + hand models; MediaPipe runs on the CPU here; 30 s; a person in view;
  **the machine was under load from other jobs.** Frames delivered 356; delivered interval p50 94.5 ms, p95 128.8,
  p99 159.1, max 160.5; pose inference p50 50.2 / p95 58.7 ms; hand inference p50 43.7 / p95 71.5 ms over 242
  frames; body detection rate 0.68; hand detection rate 0.92; mean keypoint confidence 0.909; frozen 0; reopens 0.
  So the pipeline delivers about 10-12 Hz while the camera runs at 30 fps (hence `cycle_fps` 15 and the 0.18 s
  timeout; the earlier 0.09 s was below the p50 interval). **Must be repeated on an idle machine and with the lite
  pose model (`--pose-model lite`; not done on this PC yet)**; record the conditions with `--note` (the tool also
  saves CPU percent / 1-minute load at start and end when psutil is installed).
- **Source loss:** a camera read waits at most `read_timeout_s`; a frame is never handed out twice. A stalled or
  unplugged camera publishes nothing, so the existing D8 rule acts (conf-0 ramp after `safety.source_timeout_s`,
  E-stop "source lost" after `safety.source_estop_s`, 3.0 s; with a fake unplugged camera
  `pytest tests/test_camera_source.py -k webcam_unplug` asserts 2.9-3.5 s from the last usable frame, host CI only).
  `fail_limit` failed reads count as unplugged; the tracker then reopens with backoff (0.1 s doubling to 2 s). A
  reopen that fails or times out (`open_timeout_s`) keeps the source in its error state and is retried with the
  growing backoff; the backoff returns to 0.1 s only after a frame was published again. Each open is a new grabber
  generation: a grabber that was given up (its open timed out, or `stop` could not join it) releases its capture
  when the driver returns and never writes frames for the new one; while it is still alive, reopening is refused.
  A reconnect does not clear an E-stop.
- **Driver hang:** a driver that hangs inside `cap.read()` (no error, no frame) is **not** reconnected; no frame
  arrives, and the run ends in the "source lost" E-stop.
- **Frozen frames:** a driver that hands out the same buffer again (or cycles through a few old buffers) would
  look like a live, perfectly still operator. Each frame is compared with the last `frozen_history` (8) distinct
  frames; from the `frozen_frames`-th (3) consecutive frame whose sampled pixels differ by at most
  `frozen_tolerance` (0) grey levels from one of them, frames are dropped as "no new frame", so the D8 rule acts.
  This assumes a live sensor never delivers bit-identical frames (sensor noise changes at least one sampled pixel
  even in a static scene). A noise-free identical image (lens cap on a sensor that outputs flat black, a virtual
  camera's placeholder) is therefore treated as frozen and ends in the D8 ramp / "source lost" E-stop: fail-safe.
  The fakes in the tests confirm only the logic, it is **not validated on real drivers**. No driver frame
  position / timestamp is used (OpenCV's webcam backends do not provide a reliable per-frame one; not checked).
- **Pose backend error:** `CameraTracker` ends the stream on an exception from the pose backend (the app latches an
  E-stop); `RealSenseTracker` instead reopens its pipeline and continues.
- **Video file end:** a non-looping file ends the run normally at its end. A read that fails earlier than the
  container frame count (minus max(5 frames, 1 %): the count is an estimate for some formats) is an error (E-stop
  "source lost (tracker error)"), not a normal end, also when looping.

What is worse without depth (none of it is measured yet unless a number is given):

| Item | Without depth |
|---|---|
| 3D keypoints | MediaPipe's model estimate (`pose_world_landmarks`, hip-centred metres), not a depth measurement. Forward/back (z) accuracy versus RealSense is not measured |
| Absolute position | none: hip-centred coordinates give no camera distance |
| Depth stabilisation | no `rtmpose`, no `depth_lift` (foreground selection, spike rejection, segment-length gate) |
| Gravity | no IMU: the fixed `gravity_up` (a tilted camera biases the shoulder angles; the RealSense mount measured ~9 deg) |
| Hands | same RGB-only hand backend; detection rate on webcam images not measured |
| Speed, webcam | measured once, under load (see "Measured" above): delivered interval p50 94.5 / p95 128.8 / p99 159.1 ms (~10-12 Hz with heavy pose + hand on CPU, camera at 30 fps). Not yet repeated on an idle machine or with the lite model. An earlier probe without a person in view is withdrawn |
| Speed, 1080p video | 2026-12-10, host PC CPU, `python -m app.main --config <webcam.yaml + local model paths> --tracker video --video wt_sofie/video.webm --publisher mock --allow-no-deadman` (clip from `tools/eval_video/clips.json`, 1920x1080, 25 fps; heavy pose + MediaPipe hand; run of ~20 s, exact `--duration` not recorded; before `source_timeout_s` was set, i.e. the 2-cycle 80 ms default): 107 commands, 7.4 Hz, latency p50 124 ms / p95 174 ms, above the 100 ms budget and longer than the D8 timeout, so conf-0 updates occurred between frames |

**Before this source could ever drive hardware** (hardware-safety review conditions; **none is met: simulator
only**):

1. Source timeouts based on a measured delivered frame rate (interval p95 / p99 on the real camera, model and
   lighting), not on a requested or container rate. One measurement exists (2026-12-10, under load, heavy model):
   the shipped 0.18 s / `cycle_fps` 15 are provisional until it is repeated on an idle machine and with the lite
   model.
2. Frozen-frame detection validated on the real camera drivers (a still operator must not trip it; a stuck buffer
   must).
3. An input plausibility gate for the depthless world landmarks (no depth to reject an implausible 3D estimate).
4. Latency measured from capture time to command on the real camera. (The app's latency figure already counts
   from each frame's capture time; the webcam is opened early to read its rate, and frames grabbed before
   `tracker.start()` are discarded, so the first processed frame is captured after start, not while the publisher
   was being built.)
5. Gravity calibration for the camera mount (no IMU).
6. A recorded risk decision by the owner.

### Demonstration recording (simulation only, WP1)

`--record` writes raw teleoperation episodes for later conversion to a LeRobot dataset
(docs/EXTENSION_SPEC.md WP1, tools/dataset/README.md). Simulator publishers only (`mock`, `mujoco`,
`pybullet`); every hardware publisher is refused before anything opens.

```powershell
# video file, no keys: episodes start on their own (recorder.arm auto) and stay unlabelled
python -m app.main --config .\config\record_upperbody_sim.yaml --tracker video --video clip.mp4 `
    --publisher mock --allow-no-deadman --record
# webcam + MuJoCo, operator keys (start/stop n, label y / f / x discard; needs --deadman)
python -m app.main --config .\config\record_upperbody_sim.yaml --publisher mujoco --deadman --record
python tools\dataset\export_lerobot.py recordings --dry-run
```

- **Privacy**: episodes contain the operator's camera image. They are written under `recorder.root`
  on this machine only; nothing uploads them. A relative `recorder.root` (default `./recordings`) is
  resolved against the repository root, not the current directory, so it is always the gitignored
  `recordings/`; an absolute root outside the repository is logged as not ignored.
- **Safety-generated motion is not data**: each step records `ramping` / `held` (+ reason) /
  `low_confidence` flags from the SafetyLayer's read-only accessors; a ramp to `safe_pose` aborts the
  episode, and the exporter rejects ramping episodes and trims (start / end) or rejects (middle) held
  steps (tools/dataset/README.md).
- **What is recorded**: every command after the SafetyLayer (an observer on the publisher's `set_target`),
  per-frame diagnostics (stage, raw / filtered targets, safety status), the observation state with an
  explicit `state_source` (`measured_sim` = MuJoCo qpos; `commanded` = mock / pybullet, the command, never
  presented as measured), color frames (JPEG), depth (16-bit PNG) only from a source with depth (RealSense;
  webcam / video: `has_depth: false`, no zero images), and metadata (robot, profile / config sha256, git
  commit, camera source, clock anchor).
- **Episodes** follow the safety state: start on the first command frame with the deadman held, no E-stop,
  no HOLD and calibration done (after the start key, or at once with `recorder.arm: auto`); end on the stop
  key or a deadman release; abort on E-stop, HOLD, source loss, operator re-acquisition or a self-collision
  hold longer than 1 s. Episodes shorter than 2 s are marked `too_short`.
- **Never in the way of control**: the observer and the tracker's bundle sink only append to a bounded
  queue (drop newest and count when full); encoding and disk I/O run on a writer thread; a writer error stops
  recording only; shutdown waits at most `recorder.writer_join_timeout_s` (5 s) and leaves an unfinished
  episode marked `incomplete`. Tests drive the same replay with recording off and on (normal, slow writer,
  full queue, failing writer) and require bit-identical commands (host test, mock publisher).
- **Limits**: `app/main.py` runs Mode A only, so the recorded robot is `upperbody_sim`
  (`config/record_upperbody_sim.yaml`); Unitree G1 needs Mode N and is not recordable through the app yet
  (`config/record_g1.yaml` is for Mode N pipelines). RealSense bundles (color + depth + intrinsics) are tested
  with fake frames only. Throughput, disk use and queue high water over a long session are not measured
  (A1-5). The LeRobot writer is unverified against lerobot (tools/dataset/README.md).
- **Hardware recording: conditions (hardware-safety review, 2026-12-10) — none met, simulator only.**
  Hardware publisher classes refuse an observer (`ALLOWS_OBSERVER`), and `--record` refuses every
  non-sim publisher. Before any hardware recording: (1) a read-only SafetyLayer accessor for the pose
  feedback it already read (the recorder must never read the bus); (2) the F1 / F3 / F5 fixes kept;
  (3) non-interference shown on the real publisher class with a fake bus WITH the observer set;
  (4) measured interpolation jitter and GIL contention with the writer under load (possibly a
  separate writer process); (5) RealSense copy latency measured against the source timeout;
  (6) a separate hardware-safety review.

### Apollo, Booster T1 and TALOS (simulation only)

Three more upper-body models run through the numerical-IK path (Mode N) of the G1 profile. They are **simulation
only**.

| Profile | Config | Model | Self-collision | Eval config |
|---|---|---|---|---|
| Apptronik Apollo | `config/apollo.yaml` | `models/apollo/` | capsule model `models/collision/apollo_upperbody.json` | `tools/eval_video/eval_apollo.yaml` |
| Booster Robotics T1 | `config/booster_t1.yaml` | `models/booster_t1/` | capsule model `models/collision/booster_t1_upperbody.json` | `tools/eval_video/eval_booster_t1.yaml` |
| PAL Robotics TALOS | `config/talos.yaml` | `models/talos/` | **none**: avoidance and the SafetyLayer backstop are off | `tools/eval_video/eval_talos.yaml` |

- **Hardware is refused.** `dynamixel` and `udp` refuse these models at startup, and `pybullet` is refused too. Hardware
  is pinned to the ubp model. The usable publishers are `mock` and `mujoco`.
- **Run** (Mode N, `--ik numeric` is the default):

```powershell
python -m app.sim_teleop --config .\config\apollo.yaml
python -m app.sim_teleop --config .\config\booster_t1.yaml
python -m app.sim_teleop --config .\config\talos.yaml
```

- **Models** are derived from [mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie) (Apache-2.0)
  by `tools/models/make_<robot>_upperbody.py`. Each model folder has its own `README.md` and `LICENSE`.
- **Known limits** (details in each model README):
  - **Apollo:** too slow for real time in Python. `avoid_arms` averages 407 ms on colliding targets against a 33 ms
    control cycle (host PC, simulation). Python/C++ golden parity covers only the numerically stable cases.
  - **Booster T1:** IK-only shoulder-roll cap of 1.2 rad. A hanging arm stays 21.25 deg tilted out from the trunk.
  - **TALOS:** no collision model. Capsule fits were tried, but none met the acceptance targets used for G1 and
    Apollo, so arm self-collision is not protected.

## Safety notes (read before touching hardware)

> The Dynamixel / UDP paths drive a physical robot. Nothing here has been run on one yet. Support the arms, keep a
> hardware E-stop / power switch within reach, and treat the software E-stop as a convenience, not a safety function.

```powershell
.\scripts\run.ps1 --config .\config\ubp.yaml --tracker realsense --publisher dynamixel --deadman
```

`--deadman`: commands flow only while `space` is held; `esc` triggers E-stop.

- **Hardware publishers are pinned to the ubp.** `dynamixel` / `udp` refuse any other robot model (for example the
  G1, Apollo, Booster T1 or TALOS profile) and refuse to start without a collision model and with avoidance disabled.
- **Placeholder geometry.** The ubp shoulder housing (a 35 mm sphere) and elbow stop in `models/ubp.xml` are
  placeholders. Until they are measured and the collision model is re-exported
  (`tools/models/export_collision_model.py --robot ubp`), self-collision protection of the real housing is absent.
- **Bench validation first.** The Dynamixel publisher refuses teleop until `joint_directions.validated` is `true` in
  `config/publisher.yaml`. Until then, check each joint's direction in jog mode: `--dxl-jog JOINT` moves only
  `JOINT` (within +/-0.2 rad, at most 0.3 rad/s), and `--dxl-jog-scripted` (with `--dxl-jog`) drives `JOINT` with a
  fixed sine instead of the tracked pose.
- **Bench checklist:** follow the jog-phase checklist in `cpp/HANDOFF.md` ("Bench checklist additions") before any
  teleop run.
- **First teleop on the bench: low-speed profile.** Use `--config .\config\bench_first_teleop.yaml` instead of
  `ubp.yaml`. It includes `ubp.yaml` and overrides only `safety.max_output_velocity_rad_s` (3.0 to 1.0 rad/s),
  `safety.ramp_to_safe_s` (1.5 to 2.0 s; grace + ramp stays below `safety.source_estop_s`) and the servo backstop
  `publisher.dynamixel.profile_velocity` (150 to 50, about 1.2 rad/s). Move to `ubp.yaml` only after the bench run
  went well.
- **Dynamixel Wizard pre-check (every servo, torque off):** Operating Mode = Position Control (3); Drive Mode bit 0
  (Reverse) matches `joint_directions.joints.<joint>.servo_reverse` (default `false`) and bit 2 = 0 (velocity-based
  profile, not time-based); U2D2 / USB-serial latency timer = 1 ms. The publisher reads Operating Mode, Drive Mode
  and Hardware Error Status at start and refuses to enable torque on a mismatch. In teleop mode it also refuses if a
  joint's present position is outside its `joint_directions` range; move the joint into range by hand first.
- **Operator HOLD:** the robot does not follow the operator until the deadman has been released and pressed again
  after (a) the first operator acquisition at startup, (b) an operator re-acquisition, or (c) a tracking / source
  loss of at least `safety.hold_after_loss_s` (0.5 s). The HOLD latches and is cleared only by that deadman
  release then press. The HOLD does not block the D8 source-loss rule: during a loss the robot still ramps toward
  `safety.safe_pose`, and E-stops after `safety.source_estop_s`.
- **E-stop behaviour:** an E-stop holds the last sent pose with torque on; it does not ramp.
- **Torque on exit:** `on_exit: hold` is the default, so torque stays on after the program exits and the robot holds
  its last pose. Power the robot down with the hardware E-stop / power switch, with the arms supported.

## Method in more detail

<details>
<summary><b>Stages, step by step</b></summary>

1. **Tracker** (`tracker/`). RealSense color + depth. Body: RTMPose 2D keypoints lifted with depth
   (`tracker/depth_lift.py`: foreground depth, spike rejection, temporal median, segment-length gate), MediaPipe Pose
   (33 landmarks, `pose_world_landmarks` hip-centered, meters), or HMR2. Hands: MediaPipe Hand (2 x 21 landmarks)
   or HaMeR. Output is the keypoints dict of a `SkeletonFrame`.

2. **Aligner** (`core/aligner.py`). Builds a torso basis from shoulders / head / hips. With `gravity_up` set it
   ignores operator tilt (gravity-aligned), otherwise it is body-relative. Result: every keypoint rotated into the
   torso frame plus the torso RPY.

3. **Retargeter.**
   - Mode A (`core/retarget.py`): sh_pitch, sh_roll, elbow from Yi 2012 Eq. 1-3 (law-of-cosines elbow, decoupled
     atan2-based sh_pitch). sh_yaw is the rotation angle of the elbow-flex plane with `cross(upper, world_down)` as
     the reference; underdetermined, so 0 when the arm is parallel to gravity. w_yaw / w_pitch come from the palm
     direction (middle / index / pinky MCP), gravity-referenced; 0 when no hand is detected. All outputs subtract
     `Calibration.rest_offsets` and wrap to (-pi, pi].
   - Mode N (`core/robot_model.py`, `core/numik.py`): task-space damped-least-squares IK on the MuJoCo model,
     warm-started, no calibration, with joint limits from `config/joint_limit.yaml`.

4. **Self-collision avoidance** (`core/self_collision.py`). After the IK, each arm's position joints keep a margin
   of capsule clearance to the body and the other arm, and the straight joint path from the last command stays out
   of contact. Arms are solved right then left.

5. **Filter / limiter** (`core/filter.py`). One Euro smoother, mechanical joint limits, velocity clamp.

6. **SafetyLayer** (`core/safety.py`). Deadman hotkey state, confidence threshold, frame-loss grace period,
   watchdog, output slew / acceleration limits, per-pair self-collision backstop. On source loss (D8) it ramps to
   `safe_pose`, then E-stops after `source_estop_s`.

7. **Publisher** (`publisher/`). mock / udp / pybullet / mujoco / dynamixel, with a 100 Hz interpolating loop
   (operator 30 Hz, robot command 100 Hz).

</details>

<details>
<summary><b>Key config keys</b> (<code>config/ubp.yaml</code> and the files it includes)</summary>

`config/ubp.yaml` is an entry point that deep-merges `tracker.yaml`, `retarget.yaml`, `robot.yaml`, `filter.yaml`,
`joint_limit.yaml`, `publisher.yaml`, `safety.yaml`, `runtime.yaml` and `self_collision.yaml`
(`core/config.py: load_config`). Joint limits for any new robot belong in `config/joint_limit.yaml`.

| key | meaning |
|-----|---------|
| `tracker.realsense.body_backend` | `rtmpose` (default) / `mediapipe` / `hmr2` |
| `tracker.realsense.hand_backend` | `mediapipe` (default) / `hamer` / null (hand disabled) |
| `tracker.realsense.use_world_landmarks` | MediaPipe backend: true = `pose_world_landmarks`; false = RealSense depth deprojection. RTMPose always uses depth |
| `tracker.realsense.gravity_up` | up direction for the gravity-aligned aligner. For MediaPipe pose_world it is `[0,-1,0]` |
| `tracker.realsense.hand_model_asset_path` | path to hand_landmarker.task. null disables the hand |
| `retarget.decouple_pitch_elbow` | true = atan2(z,x) only, isolating MediaPipe elbow noise |
| `retarget.rest_offsets` | null = auto calibration. A dict = manual override |
| `retarget.output_gain` | per-joint 1.0 (as-is) / 1.2 (amplify 20 %) / 0.5 (half), etc. |
| `filter.one_euro.min_cutoff, beta` | smaller = stronger smoothing (less responsive), larger = faster motion response |
| `safety.deadman.key` | default `space` |
| `self_collision.avoidance.margin_m` | target capsule clearance (default 0.015 m) |
| `self_collision.models.<robot>` | collision model JSON per robot (`models/collision/`) |

</details>

## Repository structure

```
drlabs-teleop/
├── app/                   # entry points: main.py (Mode A), sim_teleop.py (Mode N + camera window),
│                          #   debug_retarget.py, tune_filter.py, record.py / replay.py, viz_*.py ...
├── core/                  # aligner, retarget (analytic IK), numik (numerical IK), robot_model,
│                          #   filter, safety (SafetyLayer), self_collision, teleop_step (TeleopStep)
├── tracker/               # RealSense tracker, camera_source / camera_tracker (webcam, video file), frame_tracker
│                          #   (shared pose half), RTMPose / MediaPipe / HMR2 body backends, hand backends,
│                          #   depth_lift, gravity (IMU), operator_lock, lr_guard, mock tracker
├── publisher/             # mock, udp, pybullet, mujoco, dynamixel
├── itu_sidecar/           # Python sidecar: pose inference behind an IPC protocol (used by the C++ port and
│                          #   the evaluation harness)
├── config/                # ubp.yaml / g1.yaml / apollo.yaml / booster_t1.yaml / talos.yaml (entry points) + tracker,
│                          #   retarget, robot, filter, joint_limit, publisher, safety, runtime, self_collision,
│                          #   bench_first_teleop, webcam (RGB-only profile), robots.yaml (robot registry), ...
├── models/
│   ├── ubp.urdf / .xml / .xacro, upperbody_sim.xml   # robot models
│   ├── g1/                # Unitree G1 upper body (sim), derived from mujoco_menagerie (BSD-3)
│   ├── apollo/            # Apptronik Apollo upper body (sim only), derived from mujoco_menagerie (Apache-2.0)
│   ├── booster_t1/        # Booster Robotics T1 upper body (sim only), derived from mujoco_menagerie (Apache-2.0)
│   ├── talos/             # PAL Robotics TALOS upper body (sim only), derived from mujoco_menagerie (Apache-2.0)
│   └── collision/         # capsule collision models (ubp, upperbody_sim, g1_upperbody, apollo_upperbody, booster_t1_upperbody)
├── tools/
│   ├── camera/            # measure_webcam.py (webcam frame interval, inference time, detection rates)
│   ├── eval_video/        # public-video / RGB-D evaluation harness (run_eval.py, render_follow.py, CRITERIA.md)
│   ├── models/            # export_collision_model.py, make_g1_upperbody.py, make_apollo_upperbody.py,
│   │                      #   make_booster_t1_upperbody.py, make_talos_upperbody.py
│   └── robots/            # check_registry.py (config/robots.yaml consistency checks)
├── scripts/               # setup_env, run, download_mediapipe_model, install_hmr2 / hamer / rtmpose (.ps1)
├── cpp/                   # C++ port (CMake / Ninja / vcpkg), golden data, e2e tools
├── tests/                 # Python unit, e2e and hardware-safety regression tests
└── docs/                  # ROBOTS.md (robot registry), BENCHMARK.md (cross-robot benchmark), EXTENSION_SPEC.md,
                           #   assets/ (README media)
```

## C++ port

[`cpp/`](cpp/) ports the control path to C++20 (MSVC, CMake + Ninja + vcpkg; the numerical IK needs a MuJoCo 3.9.0
SDK via `-DITU_BUILD_NUMIK=ON -DMUJOCO_DIR=<sdk>`). The boundary: everything portable is C++; only the neural-net
forward pass (RTMPose / MediaPipe / HMR2 / HaMeR) stays in the Python sidecar.

Equivalence with the Python reference is enforced, not assumed:

- **Golden tests.** `cpp/tools/golden/gen_golden.py` dumps Python reference inputs and outputs to JSON (committed under
  `cpp/tests/golden/data/`, with a version and hash manifest). GoogleTest asserts C++ equals Python (1e-12 for closed
  forms, 1e-6 for iterative solvers such as the numerical IK and the self-collision avoidance outputs).
  `python cpp/tools/golden/gen_golden.py --check` verifies the committed data still matches the Python code.
- **End-to-end parity.** `cpp/tools/e2e/` replays the same inputs through the Python `TeleopStep` and the C++
  `ControlPipeline` / `itu_replay` and compares the commands.

```powershell
cmake --preset ninja-release
cmake --build --preset ninja-release
ctest --preset ninja-release --output-on-failure
```

Build prerequisites, the app-loop / IPC design, and the full status log are in [`cpp/README.md`](cpp/README.md),
[`cpp/HANDOFF.md`](cpp/HANDOFF.md) and [`cpp/docs/APP_LOOP_AND_IPC.md`](cpp/docs/APP_LOOP_AND_IPC.md). The
progress checklist in `cpp/README.md` is older than `cpp/HANDOFF.md`; prefer the latter.

## Evaluation

[`tools/eval_video/`](tools/eval_video/) runs the full pipeline offline on a public RGB video (or an aligned RGB-D
sequence) and scores it against fixed, documented criteria. Thresholds are not loosened to make a clip pass; a
criterion that fails because of a model limitation (not this repo's code) is reported as `BLOCKED` with evidence,
never hidden. See [`tools/eval_video/CRITERIA.md`](tools/eval_video/CRITERIA.md) for every criterion and decision.

```powershell
python tools/eval_video/run_eval.py --clip wt_sofie --videos-root VIDEOS --backend mediapipe --mode both --out OUT\wt_sofie
python tools/eval_video/run_eval.py --config tools/eval_video/eval_g1.yaml --mode numik --clip wt_sofie --videos-root VIDEOS --out OUT\wt_sofie_g1
python tools/eval_video/run_eval.py --config tools/eval_video/eval_apollo.yaml --mode numik --clip wt_sofie --videos-root VIDEOS --out OUT\wt_sofie_apollo
python tools/eval_video/run_eval.py --config tools/eval_video/eval_booster_t1.yaml --mode numik --clip wt_sofie --videos-root VIDEOS --out OUT\wt_sofie_booster_t1
python tools/eval_video/run_eval.py --config tools/eval_video/eval_talos.yaml --mode numik --clip wt_sofie --videos-root VIDEOS --out OUT\wt_sofie_talos
python tools/eval_video/render_follow.py --eval-dir OUT\wt_sofie_g1 --video VIDEOS\wt_sofie\video.webm --out OUT\follow.mp4
```

The clips (names, source URLs, licenses, authors) are listed in
[`tools/eval_video/clips.json`](tools/eval_video/clips.json); videos are downloaded by the user, not stored in this
repository. `render_follow.py` produced the side-by-side video the teaser GIF was cut from.

## Testing

```powershell
pytest -q                          # 793 passed in the last full run
ruff check . ; mypy --strict core  # recommended
```

C++: `ctest --preset ninja-release` (407 passed in the last full run). These runs were on a Windows 11 host PC at
commit `93695bb`; they do not cover the real robot, live RealSense input, the HMR2 / HaMeR GPU backends, or
Win32 deadman tests that need a real console.

Per-profile tests: `tests/test_g1_profile.py`, `tests/test_apollo_profile.py`, `tests/test_booster_t1_profile.py`,
`tests/test_talos_profile.py`. The TALOS tests that need a collision model are marked `xfail` until one is registered.

## Known limitations

- Single camera; assumes the operator faces it (accuracy drops from the side because of self-occlusion).
- MediaPipe Hand is detected in only about 70 % of frames in earlier notes (dropout under occlusion / fast motion);
  the evaluation harness measures this per clip.
- sh_yaw is underdetermined and returns 0 when the elbow is nearly straight or the upper arm is parallel to gravity.
- If the operator's calibration pose (arms hanging naturally) differs greatly from the robot zero, `rest_offsets`
  absorbs it, but moving during calibration makes the baseline unstable.
- Arm self-collision only; no collision checking against the environment or the lower body, and no lower-body
  controller (out of scope).

## Acknowledgements

- [**mujoco_menagerie**](https://github.com/google-deepmind/mujoco_menagerie) (Google DeepMind): `models/g1/` is
  derived from `unitree_g1` (commit `79a68d43c43bf2a2b281495be4c0fe7759506db2`), itself derived from Unitree's
  `unitree_ros` description. **BSD-3-Clause**, Copyright (c) 2016-2023 HangZhou YuShu TECHNOLOGY CO.,LTD.
  ("Unitree Robotics"); license copied unchanged to [`models/g1/LICENSE`](models/g1/LICENSE).
  `models/apollo/`, `models/booster_t1/` and `models/talos/` are derived from the same repository (commit
  `526cc497b73413ecd990200b926be9357c6e6b26`, folders `apptronik_apollo`, `booster_t1`, `pal_talos`) under Apache-2.0;
  each model folder has a copy of its `LICENSE`.
- [**MediaPipe**](https://github.com/google-ai-edge/mediapipe) (pose and hand landmarkers) and
  [**RTMPose / rtmlib**](https://github.com/Tau-J/rtmlib) for perception.
- [**4D-Humans / HMR2.0**](https://github.com/shubham-goel/4D-Humans) and
  [**HaMeR**](https://github.com/geopavlakos/hamer) for the optional GPU body and hand backends (SMPL and MANO
  models are downloaded by the user under their own licenses).
- [**MuJoCo**](https://github.com/google-deepmind/mujoco) for simulation and the numerical IK.
- Yi et al., Humanoids 2012, for the analytic arm retargeting that the project started from.
- Evaluation clips from Wikimedia Commons, all downloaded by the user at evaluation time:
  Wikitongues / Guillem Belmar (`wt_sofie`, CC BY-SA 4.0), Sayvhior (`nsl_anthem`, CC BY-SA 4.0),
  Uprising Man (`gsl_bicycle`, CC0); the TUM RGB-D benchmark (CC BY 4.0, Sturm et al., IROS 2012).
- README layout inspired by the repositories of HaMeR, 4D-Humans, Diffusion Policy, Open-TeleVision and mujoco_menagerie.

## License

**TBD.** There is no `LICENSE` file at the repository root yet, so no license is granted for the original code.
Third-party components keep their own licenses: `models/g1/` is BSD-3-Clause (see above); `models/apollo/`,
`models/booster_t1/` and `models/talos/` are Apache-2.0 (see above); SMPL and MANO (optional
backends) are free for non-commercial use only and must be obtained separately; the teaser GIF is a derivative of a
CC BY-SA 4.0 video and is shared under CC BY-SA 4.0.

## Citation

No paper accompanies this code. If you use the software, you can cite it as:

```bibtex
% TODO(owner): fill in author(s) before publishing
@misc{drlabs_teleop,
  title        = {DrLabs Teleop: camera-based upper-body humanoid teleoperation with arm self-collision handling},
  howpublished = {\url{https://github.com/sitdownSeungpyo/drlabs-teleop}},
  year         = {2026}
}
```
