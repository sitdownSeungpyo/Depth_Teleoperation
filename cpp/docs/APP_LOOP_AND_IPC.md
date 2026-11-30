# C++ App Main Loop, Replay E2E, and Python Sidecar IPC v1 — Design

Status: design, not implemented. Branch `feature/c++`. Scope: phases **P4** (C++ app
loop driven by a replay source + E2E equivalence vs Python) and **P5** (sidecar IPC
protocol v1 + crash-injection tests).

Labels used throughout:

- **[V file:line]** — I read this in the repo while writing this doc.
- **[V-read]** — follows from reading the code, but I did not run it.
- **[E]** — estimate (reasoned number or recalled figure, not measured here). Every
  [E] that drives a decision has a measurement task in §8.
- **[D]** — design decision made by this doc.

---

## 0. Summary of decisions

| # | Decision | Why (short) |
|---|---|---|
| D1 | **Supersede HANDOFF §1's "2D keypoints only" seam.** The seam is the **backend-native observation**: a tagged `KeypointFrame` (body kind = `pixel2d` / `world3d_hip` / `camera3d_model`, plus wrist-relative 3D hand landmarks). | HMR2, MediaPipe world landmarks, MediaPipe Hand and HaMeR all output 3D (see §1.3); hand 3D feeds wrist yaw/pitch. A 2D-only seam would throw that away. |
| D2 | **Body→hand chaining stays in the sidecar.** C++ does only what needs depth or no Python: depth lift for `pixel2d`, then building the SkeletonFrame (synthetic neck/torso, merging hands onto the body wrist). The `KeypointFrame` / `SkeletonAssembler` interfaces are **deferred to P5.5**. P4 handles `SkeletonFrame` (Skeleton3D) only. | HaMeR/MediaPipe-hand crops are seeded by the body's 2D wrist (`wrist_image_xy`). Sending it to C++ and back would add a round trip per frame. |
| D3 | **P4 replays the existing `app/record.py` JSONL format (v0: one SkeletonFrame per line), unchanged.** A v1 superset adds an optional header line plus optional per-frame `frame_id`, `gravity_up` and operator `events`. The C++ reader accepts both. | The format already exists, two hardware-free fixtures already use it (`tests/fixtures/*.jsonl`), and `MockTracker` reads it. |
| D4 | **Split the C++ app into a deterministic `ControlPipeline` (single thread, injected clock, no I/O) and an `AppRunner` (threads, queues, sources).** E2E drives `ControlPipeline` in lockstep. | Equivalence has to be bit-reproducible. Threads and wall-clock time are what make `app/main.py` non-deterministic on replay. |
| D5 | **Python reference = new `cpp/tools/e2e/run_reference.py`**, which calls a `core/teleop_step.py` extracted from `app/main.py::run` (main.py then calls the same code). It does not call `app/main.py` directly. Two tests prove the extraction preserves behaviour: (a) `TeleopStep` matches a **per-stage golden dumped from the pre-refactor code**, and (b) `tests/test_e2e_mock.py` stays green for `main.run`. | `MockTracker` re-stamps frames with `perf_counter`, and `main.run` builds SafetyLayer with the real clock and a watchdog thread. Neither can be made deterministic. |
| D6 | **One composition mode per app.** `itu_replay` and `itu_teleop` implement **Mode A = analytic** (mirrors `app/main.py`: smoother → align → calib → analytic retarget → gain → filter → safety → publisher). **Mode N = numik** (mirrors `sim_teleop.py --ik numeric` **plus safety**) is a later, separate phase. | `sim_teleop.py` has no SafetyLayer, so it cannot be the reference for a safety-gated C++ output. |
| D7 | **IPC v1 transport = localhost TCP (127.0.0.1), one connection, length-prefixed frames, images inline (raw RGB8).** C++ is the server and spawns and supervises the sidecar. Shared-memory image ring is v1.1, used only if measured copy cost > 2 ms p95. | Copying a 0.92 MB frame takes ≤ ~1 ms [E], against a 33 ms frame period. TCP detects a crashed peer for free (EOF/RST), needs only the Python stdlib, and has the least Win32 code. |
| D8 | **Source loss is handled by the control loop, not only by the watchdog. One rule (§5.5):** if no *usable* frame (frame missing, `no_body`, `align_err`, `nan_hold`, or Mode N `no_arms`) arrives for ≥ `source_timeout_s`, call `safety.update(last_filtered, conf=0)`, which runs the existing grace+ramp. If that lasts ≥ `source_estop_s`, call `trigger_estop("source lost")`. **A sidecar session loss (crash, hang, protocol error) latches E-stop immediately.** There is no auto-respawn in v1: the sidecar respawns on operator reset. The independent watchdog thread still catches a control-thread stall. **Back-ported to Python `app/main.py`** (P4.2) so that reference == production. | Today, if frames stop, `app/main.py` blocks inside `tracker.stream()` and the watchdog E-stops after about 133 ms. That works, but the slow, staged shutdown (ramp to safe pose) never runs, and a source dropout cannot be told apart from a control-loop stall. Latching on session loss means a new sidecar session cannot resume motion without the deadman being released and pressed again (reset is refused while held). |
| D9 | **RTMPose ONNX in-process (`ITU_BUILD_RTMPOSE`) is deferred.** It is an optimisation that comes after IPC v1 is measured. Its exit criteria are in §4.12. | A GPU or driver fault inside the control process takes down the watchdog thread along with it. The sidecar is still needed for hands and HMR2 either way. |
| D10 | **Operator-approved 2026-11-29:** (a) the D8 behaviour stands as designed — on source loss the robot moves autonomously toward `safe_pose` (0 rad) for up to `source_estop_s` = 3 s, then latches E-stop("source lost"); if usable frames return within 3 s, teleop resumes automatically with no reset. (b) The software E-stop holds the last sent pose with torque on (`on_estop` = torque-hold); it is **not** a safety function and does **not** replace a hardware E-stop / STO, which the cell must provide separately. | Accepted by the project owner after review; deployment checklists (P6 bench / canary) must keep a hardware E-stop in the loop and clear the 0 rad ramp path of obstacles. |

Path: **P4.1 → P4.5** (all hardware-free, GPU-free), with **P4.6** (record.py fix,
needs a camera) off the critical path → **P5.1 → P5.7** (all hardware-free except P5.6
recording and P5.7 on-target latency) → P6 (Mode N, device capture).

---

## 1. Verified facts this design rests on

### 1.1 Python composition today

| Fact | Evidence |
|---|---|
| `app/main.py::run` order per frame: `kp_smoother.smooth(frame)` → `resolve_gravity_up` + `align_to_torso` (skip → `note_alive`) → `CalibrationCollector` until ready (each frame → `note_alive`) → `retarget_full_upper_body` (singular → `note_alive`) → `output_gain` → `filt(joint_targets, timestamp=now, source_frame_ts=frame.timestamp)` → `safety.update(cmd, mean_confidence=frame.mean_confidence())` → `safety.watchdog_tick()` | [V app/main.py:403-465] |
| `now` used by the filter is `time.perf_counter()` taken right after the frame is yielded | [V app/main.py:404, 463] |
| `mean_confidence` is taken from the **smoothed** frame (the smoother passes confidence through unchanged) | [V app/main.py:409, 464; core/filter.py:126-130] |
| `KeypointSmoother` filters on `frame.timestamp` and resets keypoints with conf < 1e-6 | [V core/filter.py:113-123] |
| Safety config is built from `safety.*` plus `cycle_dt = max(loop_dt, 1/cam_fps)`; `allow_without_deadman = not --deadman`; `require_reference = publisher_kind not in {mock, mujoco, pybullet}` | [V app/main.py:245, 260-279] |
| `SafetyConfig` (Py and C++) has `watchdog_thread` and the constructor takes `clock` → can be made deterministic | [V core/safety.py:103-106, 157-162; cpp/include/itu/safety.hpp:43, 89-90] |
| Safety update order is identical in Py and C++: estop key → non-finite hold (no liveness refresh) → estop/deadman hold → ramp → slew → `set_target` | [V core/safety.py:429-462; cpp/src/safety.cpp:292-314]. Note: the comment at safety.hpp:67 lists non-finite *after* the deadman hold. The code checks it first. Fix the comment in P4.1. |
| The tracking-loss ramp recovers on its own when confidence comes back (`_loss` reset) | [V core/safety.py:307-318] |
| `sim_teleop.py` numeric mode: smoother → align → `rm.solve_arm` (warm-started, mutates `data`) → filter → **writes filtered values back to `qpos`** → no SafetyLayer | [V app/sim_teleop.py:218-246] |
| `MockTracker.stream()` re-stamps every frame with `perf_counter()` and paces with `sleep` | [V tracker/mock_tracker.py:88-106] |

### 1.2 What `app/record.py` records today

| Fact | Evidence |
|---|---|
| One JSON object per line: `{"timestamp": float, "keypoints": {name: [x,y,z]}, "confidence": {name: float}}`. No header, no frame id, no gravity, no 2D, no depth, no image | [V app/record.py:28-33, 93-96] |
| What it records is the **post-tracker SkeletonFrame**: camera-frame 3D (already depth-lifted / world / HMR2), with hand landmarks already merged as `{side}_hand_{wrist,index_mcp,middle_mcp,pinky_mcp}` = body wrist + wrist-relative vector | [V tracker/realsense_tracker.py:342-351, 377-391; tracker/hand_backend.py:33-38] |
| `timestamp` = host `perf_counter()` at capture | [V tracker/realsense_tracker.py:327] |
| IMU gravity-up (`latest_gravity_up`) is **not** recorded, so a replay always falls back to config `gravity_up` | [V app/record.py:28-33; core/aligner.py:70-84] |
| **record.py looks broken today.** It passes `min_visibility=` and `model_asset_path=` to `RealSenseTracker`, but `__init__` accepts neither (TypeError), and it passes no `body_backend` (that alone would raise at `start()`) | [V-read app/record.py:58-65 vs tracker/realsense_tracker.py:72-86, 179-182]. Not run. |
| Hardware-free fixtures in the same format: `tests/fixtures/arm_circle.jsonl`, `tpose.jsonl` (200 lines each, synthetic, 11 body keypoints, **no hand keys**) | [V tests/fixtures/, wc -l] |

### 1.3 Backend outputs (why the 2D-only seam is wrong)

| Backend | Native output | C++ needs depth? | Evidence |
|---|---|---|---|
| RTMPose (rtmlib) | COCO-17 **pixel 2D** + score; Python then depth-lifts (RobustDepthLifter → temporal median → segment gate → bone stabilizer) | yes | [V tracker/rtmpose_body_backend.py:219-272] |
| MediaPipe Pose, `use_world_landmarks: true` | **3D world landmarks** (hip-centred metres) + visibility | no | [V tracker/body_backend.py:172-199] |
| MediaPipe Pose, world off | pixel 2D → 3×3 median depth → deproject | yes | [V tracker/body_backend.py:201-216] |
| HMR2 | `pred_keypoints_3d + pred_cam_t` → **camera-frame 3D**. Uses an inner MediaPipe pass to get the bbox and wrist pixels | no | [V tracker/hmr2_body_backend.py:170-224] |
| MediaPipe Hand | `hand_world_landmarks` → **wrist-relative 3D**. Side assigned by distance to the body's `wrist_image_xy` | no | [V tracker/hand_backend.py:140-195] |
| HaMeR | crops centred on the body's `wrist_image_xy`, MANO `pred_keypoints_3d` → **wrist-relative 3D** | no | [V tracker/hamer_hand_backend.py:164-178, 221-233] |
| Hand chaining | `RealSenseTracker` calls the hand backend with the **body detection's** `wrist_image_xy` | — | [V tracker/realsense_tracker.py:345-348] |
| Wrist yaw/pitch need `{side}_hand_{middle,index,pinky}_mcp` | — | — | [V core/retarget.py:302-318] |

Config in the repo selects `body_backend: rtmpose`, `use_world_landmarks: true`,
`hand_backend: mediapipe` [V config/tracker.yaml:31, 43, 85]. So the default live
path is **2D body + 3D hands**, a mixed observation.

### 1.4 C++ building blocks already present

`SkeletonFrame`, `JointCommand` [V cpp/include/itu/types.hpp:28-47];
`align_to_torso` [V aligner.hpp:154]; `retarget_full_upper_body`, `CalibrationCollector`
[V retarget.hpp:204-223]; `KeypointSmoother`, `FilterAndLimiter` [V filter.hpp:264-310];
`RobustDepthLifter`, `TemporalMedianFilter`, `SegmentConsistencyGate`,
`BoneLengthStabilizer`, `DepthImageView` [V depth_lift.hpp:20-96]; `SafetyLayer`
with clock injection [V safety.hpp:85-154]; `Publisher` interface with `on_estop`,
`faulted`, `joint_state_feedback` [V publisher.hpp]; `InterpolatingPublisherBase`
(own worker thread at `rate_hz`) [V interpolating_publisher.hpp:20-64]; `load_config`
[V config.hpp:333]; `log_message` sink [V log.hpp]. nlohmann-json is a vcpkg base dependency
[V cpp/vcpkg.json]. CMake options: `ITU_BUILD_NUMIK/DEVICE/RTMPOSE/DYNAMIXEL`
[V cpp/CMakeLists.txt:22-25]. **Missing:** a C++ port of `_median_depth_3x3`
(MediaPipe non-world path) and of the RTMPose post-lift composition. Both are listed in §8.

---

## 2. Replay file format

### 2.1 v0 (as recorded today) — consumed unchanged

```jsonc
{"timestamp": 12.345, "keypoints": {"left_wrist": [x, y, z], ...}, "confidence": {"left_wrist": 0.93, ...}}
```

- Units: metres, camera optical frame (+x right, +y down, +z forward). `timestamp`
  in seconds on any monotonic base. Only differences are used.
- A keypoint with conf 0 is present as `[0,0,0]` (backends write zeros on rejection
  [V tracker/body_backend.py:188, rtmpose_body_backend.py:239]).

### 2.2 v1 (superset, backward compatible) [D]

Line 1 **may** be a header, recognised by the key `"itu_replay"`:

```jsonc
{"itu_replay": 1, "kind": "skeleton3d", "source": "record.py", "created": "2026-11-29T10:00:00Z",
 "body_backend": "rtmpose", "hand_backend": "mediapipe", "fps": 30, "notes": "free"}
```

Each following line is either a **frame** or an **event**:

```jsonc
// frame (v0 fields + optional)
{"timestamp": 12.345, "frame_id": 371, "keypoints": {...}, "confidence": {...},
 "gravity_up": [0.0, -1.0, 0.0]}          // optional; IMU estimate when it was used live
// event (scripted operator input, used by E2E; recorded later by record.py --hotkeys)
{"event": "deadman", "pressed": true,  "t": 12.300}
{"event": "estop",   "pressed": true,  "t": 15.000}
{"event": "reset",   "pressed": true,  "t": 16.000}
{"event": "gap",     "t": 20.0, "duration_s": 0.5}   // E2E only: source silent for 0.5 s
```

Reader rules (C++ `ReplaySource` and Python `cpp/tools/e2e/replay_io.py`; both must
pass the same parser test vectors):

| Rule | Behaviour |
|---|---|
| No header | v0. `kind = skeleton3d`, `frame_id` = 0-based line index |
| `itu_replay` > 1 | reject (error, exit 2) |
| Unknown keys | ignored (forward compatibility) |
| Non-finite numbers | JSON has no NaN. Python `json.dumps` writes `NaN`, which is invalid JSON. Writers must encode non-finite values as `null`, and readers map `null` to NaN for coordinates and 0.0 for confidence. Test fixtures use `null` to exercise the safety non-finite path. |
| `timestamp` not increasing | reject the frame and count it (`replay.nonmonotonic`). Do not reorder. "Increasing" is strict: a timestamp equal to the previous accepted frame's is rejected too. |
| Events and frames | merged in `t` / `timestamp` order. If the times are equal, the event goes first (a `gap` counts as an event; events with equal `t` keep their file order). |
| Time base (clarified in P4.3) | event/gap `t` uses the **same raw base** as frame `timestamp`. Every item (frame, event, gap) is rebased by `first_ts` = the timestamp of the **first accepted frame**, so §3.3's `t_item` is `raw − first_ts` for all kinds. With no accepted frame, the file is rejected ("no frames"). |
| Default `frame_id` (clarified in P4.3) | when a frame has no `frame_id`, it gets its 0-based index among the file's **frame lines only**. Header and event/gap lines do not use up ids, so inserting events into a recording does not renumber its frames. Every line that is a JSON object and not a header or an event counts as a frame line, including frames rejected later (nonmonotonic, bad fields). A rejection therefore does not shift the ids of the frames after it. Blank lines and lines that are not valid JSON do not count. |
| Header line | recognised only on the first non-blank line. `itu_replay` must be an integer ≥ 1. A non-integer or a value < 1 is rejected as a bad header, a value > 1 as unsupported. `kind`, if present, must be `"skeleton3d"`. An `itu_replay` key on any later line makes that line malformed. |
| Non-finite in `gravity_up` | `null` components map to NaN (same rule as coordinates). A whole `"gravity_up": null` means absent. |
| Event / gap time window (added with the code-review fixes; **C++ implements it, the Python reader must follow**) | after merging, an event or gap whose raw `t` is more than **60 s before the first** accepted frame, or whose `t` (gap: `t + duration_s`) is more than **60 s after the last** accepted frame, is malformed: counted in `malformed` (so it counts toward the 1 % rule) and dropped. This rejects e.g. epoch-based `t` (1.7e9) in a 0-based file or `1e300`, which would overflow the realtime pacing and stall the lockstep tick loop. |

`kind` is reserved for later: `"keypoint_raw"` = recorded sidecar RESULT messages plus
depth blobs, for the 2D-lift E2E (§4.11, P5.6). P4 implements `skeleton3d` only.

### 2.3 Conversion / recording scripts [D]

- **No conversion needed for P4.** v0 files are valid input.
- `cpp/tools/e2e/make_fixtures.py` (new, deterministic, no RNG; or seeded RNG with the seed in
  the header) generates v1 fixtures that cover the paths the existing fixtures miss:
  `hands_wave.jsonl` (hand keys → wrist yaw/pitch), `conf_dropout.jsonl` (conf drops below
  0.5 for 0.3 s and for 2.5 s → grace, then ramp, then recover), `align_fail.jsonl`
  (degenerate torso frames), `nan_frame.jsonl` (`null` coordinates), `gap.jsonl` (a
  `gap` event longer than `source_estop_s`), `operator.jsonl` (deadman, estop, reset,
  reset-while-held events).
- Fixing `app/record.py` is its own task (**P4.6**). It is not on the critical path, and it is
  only done once it has been run against a real camera. The fix: build the tracker through
  `app.main._build_tracker(cfg, "realsense", None)`. Write a v1 header. Add `frame_id`.
  Write `gravity_up` when `tracker.latest_gravity_up()` is not None. Encode non-finite
  values as `null`.

---

## 3. E2E equivalence harness (P4)

### 3.1 Shape

```
replay.jsonl ──► cpp/tools/e2e/run_reference.py ──► ref.jsonl ─┐
             └─► itu_replay --lockstep            ──► cpp.jsonl ─┴─► cpp/tools/e2e/compare.py → PASS/FAIL + first-divergence report
```

GoogleTest also runs the C++ side in-process against a checked-in or generated
`ref.jsonl` (same as the golden-data pattern, gitignored, regenerated by
`gen_golden.py --e2e`).

### 3.2 Python reference entry point

**Refactor first (P4.1):** extract the per-frame body of `app/main.py::run`
(lines 403-465) into `core/teleop_step.py`:

```python
@dataclass
class StepResult:
    stage: Literal["align_err", "no_body", "calib", "retarget_err", "cmd", "source_lost", "nan_hold"]
    raw_targets: dict[str, float] | None      # after output_gain, before filter
    filtered: JointCommand | None             # filter output
    mean_confidence: float

class TeleopStep:
    """Mode A (analytic). Deterministic: no clock reads, no I/O.
    Owns the safety calls: on_frame / on_source_timeout call safety.update or
    safety.note_alive themselves (identical call sequence to C++ ControlPipeline)."""
    def __init__(self, cfg: dict, safety: SafetyLayer): ...
    def on_frame(self, frame: SkeletonFrame | None, now: float,       # None == no_body
                 gravity_up: np.ndarray | None) -> StepResult: ...
    def on_source_timeout(self, now: float) -> StepResult | None: ...  # D8 rule (§5.5)
```

plus `build_safety_config(cfg, loop_dt, with_hotkey, publisher_kind) -> SafetyConfig`
taken from `_build_safety` [app/main.py:248-279]. `app/main.py::run` keeps its loop,
threading and logging but calls `TeleopStep.on_frame`.

How the refactor is proven equivalent (two separate obligations):

1. **Before** touching main.py, commit `tests/tools/dump_prerefactor_stages.py`. It copies the
   pre-refactor loop body from app/main.py:403-465 **verbatim**, drives it with a fake clock
   (`now = frame.timestamp`) and a capturing publisher, and dumps every stage (smoothed
   keypoints, aligned rotation, calibration, raw targets, filtered, sent) for every fixture to
   `tests/golden/teleop_step_prerefactor.json`.
2. After the refactor, `tests/test_teleop_step.py` asserts that `TeleopStep` reproduces that
   golden **exactly** (same floats, same stage sequence).
3. `main.run` only has to keep `tests/test_e2e_mock.py` green. Its wall-clock pacing makes it
   non-deterministic, so it is not compared numerically.

**`cpp/tools/e2e/run_reference.py`**:

```
python cpp/tools/e2e/run_reference.py --config config/default.yaml \
    --replay tests/fixtures/arm_circle.jsonl --out build/e2e/arm_circle.ref.jsonl \
    --mode analytic --publisher-kind mock [--deadman-script]
```

- Virtual clock `vclock` (a mutable float). `SafetyLayer(publisher=CapturePublisher(),
  config=replace(build_safety_config(...), watchdog_thread=False), hotkey=ScriptedHotkey|None,
  clock=lambda: vclock.t)`.
- `CapturePublisher`: `set_target` appends a deep copy to the current frame's record.
  No interpolation thread. `joint_state_feedback` is configurable (None by default;
  `--feedback zeros` to test `require_reference=True`).
- `ScriptedHotkey`: `is_pressed(key)` returns the state given by the replay `events` up to
  `vclock.t`. Without events and without `--deadman-script` → hotkey None and
  `allow_without_deadman=True` (same as `main.py` with no `--deadman`).
- Imports only `core/*`, `app.main` builders and `cpp/tools/e2e/*`. It does **not** need
  pyrealsense2, mediapipe or torch (same constraint as gen_golden.py [V HANDOFF §4]).

### 3.3 Deterministic clock and tick schedule (both sides implement exactly this)

This pseudocode is normative. `cpp/tools/e2e/replay_io.py::lockstep_schedule` and C++
`LockstepDriver` implement it line for line, and a shared test vector
(`schedule_vectors.json`: a list of items → expected call trace) pins both.

```
cycle_dt   = max(1/main.loop_rate_hz, 1/tracker.realsense.fps)     # = 1/30 s with repo config
proc_delay = 0.0                                                    # --proc-delay, default 0
next_tick  = cycle_dt
for each item in merged(frames, events) in time order (event before frame on equal t):
    t_item = item.t (event/gap) | frame.timestamp - first_ts (frame)
    # (A) every tick instant strictly before or equal to t_item, in this fixed order:
    while next_tick <= t_item:
        vclock.t = next_tick
        safety.watchdog_tick()                 # 1. watchdog first (as its thread would)
        step.on_source_timeout(vclock.t)       # 2. then the D8 rule (§5.5); a no-op if not timed out
        next_tick += cycle_dt
    # (B) then the item itself, at its own time:
    vclock.t = t_item
    if event:  ScriptedHotkey.apply(event); if reset press edge: safety.reset_estop()
               if estop press: safety.trigger_estop("estop hotkey")   # as AppRunner (re-review #6)
    if gap:    # no item; ticks inside [t, t+duration] are handled by (A) of the next item
               pass
    if frame:  vclock.t = t_item + proc_delay
               res = step.on_frame(frame_with_ts(t_item), now=vclock.t,
                                   gravity_up=frame.gravity_up or cfg)   # calls update / note_alive (§5.5)
               safety.watchdog_tick()          # mirrors main.py:465
    emit record (one per item; tick-driven set_target calls go into the NEXT item's "sent")
```

On ties the order is always **watchdog_tick → on_source_timeout → item**. Frames are
re-based to `timestamp - first_ts` on both sides, so the smoother, the filter and safety all
see the same doubles.

### 3.4 Output record (identical schema on both sides)

```jsonc
{"i": 37, "t": 1.2333333333333334, "stage": "cmd", "mean_conf": 0.95,
 "raw": {"r_elbow": 0.41, ...},             // null unless stage == cmd
 "filtered": {"r_elbow": 0.40, ...},        // null unless stage == cmd
 "sent": [{"r_elbow": 0.39, ...}],          // every set_target since the previous record (0..n)
 "estopped": false, "ramping": false,
 "source_lost": 0}                          // ticks since the previous record where the D8 rule fired
```

Conventions (fixed in P4.2; `cpp/tools/e2e/run_reference.py` is the reference):

- **One record per replay item** (frame, event, gap), in merged order; `i` = item index.
  `t` = `t_item` (rebased, **without** `proc_delay`).
- `stage`: the `on_frame` stage for frames (`align_err`, `no_body`, `calib`, `retarget_err`,
  `cmd`, `nan_hold`); `"event"` / `"gap"` for the other items (`mean_conf` 0.0, `raw` and
  `filtered` null). `source_lost` is never a record stage (ticks emit no records).
- `sent`: every `set_target` since the previous record. Tick-driven calls (D8 conf-0 updates,
  holds) therefore land in the **next** item's record.
- `source_lost`: count of ticks since the previous record at which `on_source_timeout`
  returned SourceLost. Without it a loss is invisible per item (a gap's ramp is reset by the
  first good frame before that frame's record is written).
- `estopped` / `ramping`: `safety.debug_state()` after the item.
- Joint dicts are key-sorted; non-finite numbers are written as `null`; one compact JSON
  object per line.

`ramping` requires a read-only accessor `SafetyLayer::debug_state()` on both sides
(`{estopped, ramping, loss_started_at, armed}`), added in P4.1/P4.2. Everything is
serialised with shortest round-trip float formatting: Python `repr`, C++ `std::to_chars`.

### 3.5 Comparison and tolerances

| Item | Rule |
|---|---|
| Record count, `i`, `stage`, `estopped`, `ramping` | exact |
| Key sets of `raw`, `filtered`, each `sent[k]`; `len(sent)` | exact |
| `raw` joint values, Mode A | `|wrap_pi(a − b)| ≤ 1e-9` rad. Wrapped, because retarget's `_wrap_pi` near ±π can legally differ by 2π on ties. |
| `filtered` and `sent` joint values, Mode A | `|a − b| ≤ 1e-9` rad, **no wrap**. The filter unwraps against its previous output, so these values are continuous. A 2π difference here is a real divergence (it would command a full turn). |
| Tolerance rationale | 1e-9 matches the existing closed-form golden tolerance [V HANDOFF §2]. One Euro and the slew limiter are contractive, so error does not grow over 200–2000 frames [E]. If it does, that is a bug, not a reason to loosen the tolerance. |
| Joint values, Mode N (later) | `≤ 1e-6` (numik golden tolerance [V HANDOFF §2]) |
| `mean_conf` | `≤ 1e-12` |
| On failure | `compare.py` prints the first divergent `i`, the stage, the joint, both values and the previous 3 records. Run `itu_replay --dump-stages` to also emit smoothed keypoints, the aligned rotation and the calibration so the divergence can be traced to a module. |

Threshold ties (e.g. confidence exactly at 0.5, `‖hm − wrist‖` at 1e-4
[V core/retarget.py:309]) can legally take different branches if the two sides round
differently. `make_fixtures.py` keeps values ≥ 1e-6 away from every threshold.

---

## 4. IPC v1 (P5)

### 4.1 Process topology

```
itu_teleop.exe (C++, owns robot)                       python -m itu_sidecar (GPU/ML)
┌──────────────────────────────────────┐   TCP 127.0.0.1:<eph>  ┌────────────────────────────┐
│ CaptureThread: RealSense color+depth │──FRAME(rgb8)──────────►│ RxThread → inbox(1, latest)│
│   depth ring[8] keyed by frame_id    │                        │ InferThread: body → hands  │
│ IpcRxThread ◄──RESULT/HEARTBEAT──────│◄───────────────────────│ TxThread (results, hb)     │
│ ControlThread (ControlPipeline)      │                        └────────────────────────────┘
│ Safety watchdog thread (independent) │   spawned + supervised by C++ (Job object kill-on-close)
│ Publisher worker thread              │
└──────────────────────────────────────┘
```

### 4.2 Transport choice

Payload: 640×480 RGB8 = **921,600 B/frame** [V config/default.yaml color 640×480]. At 30 fps
that is **27.6 MB/s** [V fps: 30]. Frame period 33.3 ms.

| Option | Copy/transfer cost per frame | Crash detection | Python side | C++ side | Verdict |
|---|---|---|---|---|---|
| localhost TCP | ~0.3–1 ms. Windows loopback large-send throughput ~1–4 GB/s [E]. Plus one memcpy each side, ~0.1 ms at ~10 GB/s [E] | free: EOF / WSAECONNRESET on process death | stdlib `socket`, `recv_into` preallocated buffer → `np.frombuffer` (zero-copy) | Winsock, already linked (`ws2_32` [V cpp/CMakeLists.txt:60]) | **v1** |
| Named pipe | similar, ~1–2 GB/s [E] | `ERROR_BROKEN_PIPE` | `multiprocessing.connection` (AF_PIPE) or pywin32 | overlapped I/O, more Win32 code | no gain over TCP |
| Shared memory ring + event | ~0.1 ms (one memcpy) [E] | none. Needs a heartbeat plus a process handle wait | `mmap` with tagname | `CreateFileMapping` + events | **v1.1 option**, only for the image payload, control stays on TCP |

Budget: transport ≤ 1 ms [E] against inference that is **모름** (not measured here; RTMPose,
MediaPipe and HMR2 latencies are to be measured in P5.7). Transport is not the bottleneck
unless measurement says so. Switch criterion: `ipc.frame_tx_ms` p95 > 2 ms on the target PC.
Options not taken: JPEG encoding (adds ~3–8 ms [E] and is lossy, so inference inputs would
differ), gRPC/ZeroMQ (new dependencies, no benefit for a single 1:1 local link).

**Security.** Bind to `127.0.0.1` only. C++ generates a 128-bit random token for each spawn
and passes it in the env var `ITU_SIDECAR_TOKEN`, not argv (argv is visible to other users
in Task Manager). The sidecar must echo it in HELLO. Reason: any local process that could
inject keypoints could move the robot.

- C++ compares the token in **constant time** (XOR-accumulate over all 16 bytes, no early exit).
- A connection with a wrong or missing token is closed, and C++ **keeps accepting** until a
  valid-token connection arrives or the READY deadline (§4.6) expires. A stray local connect
  must not be able to block the real sidecar.
- Socket options on both ends: `TCP_NODELAY`, `SO_SNDBUF` = `SO_RCVBUF` = 4 MiB.

**Loopback caveat.** Antivirus or WFP filter drivers can inspect loopback traffic and add
latency (모름 on the target PC). P5.7 measures it explicitly: `ipc.frame_tx_ms` with
real-time protection on and off.

### 4.3 Framing

Every message is a 16-byte little-endian header followed by the payload:

```
offset size field
0      4    magic        = 0x31555449 ("ITU1" LE bytes 'I','T','U','1')
4      2    msg_type     (u16, table 4.4)
6      2    reserved     (u16; must be 0 in v1; nonzero → protocol error. Payload encoding is fixed by msg_type)
8      4    seq          (u32, per-direction, +1 per message, wraps)
12     4    payload_len  (u32; ≤ MAX_PAYLOAD = 8 MiB, else protocol error)
```

The receiver must read exactly `payload_len` bytes. A bad magic, an oversize payload or a
seq gap is a protocol error: log it, close the connection and treat it as a disconnect
(§4.8). The protocol has no CRC: TCP provides integrity, and memory corruption is out of
scope. Socket options are listed in §4.2.

**Codec byte-level rules [D] (P5.1, pinned by `cpp/tools/ipc/ipc_vectors.json`).**

- All integers are packed byte-by-byte little-endian, independent of host order.
- `payload_len == MAX_PAYLOAD` (8,388,608) is legal; `MAX_PAYLOAD + 1` is not. For FRAME the
  cap covers sub-header + pixels.
- `seq`: each direction's first message after connect carries 0, then +1 mod 2³². A gap, a
  repeat or a step backwards is `seq_gap`.
- Header checks run in this order, and the first failing one is reported: `truncated`
  (< 16 B) → `bad_magic` → `reserved_nonzero` → `unknown_type` (valid: 1..8) →
  `payload_too_large`; then the body length (`truncated`; for a single-message decode,
  extra bytes are `trailing_data`); then the payload (`malformed_payload`, `major_mismatch`).
  Error codes are the same strings on both sides: `bad_magic, reserved_nonzero,
  unknown_type, payload_too_large, truncated, trailing_data, major_mismatch,
  malformed_payload, seq_gap`.
- JSON payloads (every type but FRAME) are one UTF-8 JSON **object**. Writers emit canonical
  JSON: sorted keys (bytewise = code-point order), no whitespace (`,` `:`), raw UTF-8
  (no `\u` escaping of non-ASCII), control characters escaped as `\b \f \n \r \t` or
  lowercase `\u00xx`, non-finite floats → `null`, floats in round-trip form (Python
  `repr` / nlohmann `dump`, identical for every value in the vectors). Readers accept any
  valid JSON object and reject:
  a UTF-8 BOM, `NaN`/`Infinity` tokens, numbers that overflow a double, invalid UTF-8,
  lone surrogate escapes, trailing data, and container nesting > 32 (root object = 1).
  Caveat: re-encoding is byte-identical only for canonical input. The two float printers
  differ in [1e15, 1e16) (Python fixed, nlohmann exponent; nlohmann `kMaxExp = 15`), and
  nlohmann's Grisu2 does not guarantee the shortest digits for every double. Either way the
  values still parse equal, so the wire meaning is unaffected; only byte identity is.
- JSON integer fields reject bools and floats (`1.0`); `frame_id` is u64, `capture_ns` /
  `sent_ns` are i64, other counts are 0..2⁶³−1.
- FRAME: `w, h ≥ 1`; `stride ≥ 3·w`; `format == 1`; the 7 pad bytes must be 0; the pixel
  part is exactly `stride × h` bytes (row padding bytes are opaque).
- Token: 32 lowercase hex characters (128 bit). `token_equal` (both sides) compares every
  byte without an early exit; only a length difference (public) shortcuts.

### 4.4 Messages (schema version `major=1, minor=1`)

| type | name | dir | payload |
|---|---|---|---|
| 1 | HELLO | S→C | JSON `{proto:"itu-ipc", major:1, minor:0, token, sidecar_version, pid, python, body_backend, hand_backend, body_kind, caps:["hands","wrist_xy"]}` |
| 2 | HELLO_ACK | C→S | JSON `{accepted:true, major:1, minor:0, session_id, heartbeat_ms:200, image:{w,h,format:"rgb8"}, max_in_flight:2}` or `{accepted:false, reason}` then close |
| 3 | READY | S→C | JSON `{load_ms, device:"cuda:0", warmup_frames}`. Sent after models load |
| 4 | FRAME | C→S | binary: sub-header `{u64 frame_id, i64 capture_ns, u16 w, u16 h, u32 stride, u8 format(1=rgb8), u8[7] pad}` (32 B) + pixels |
| 5 | RESULT | S→C | JSON (§4.5) |
| 6 | HEARTBEAT | both | JSON `{state:"loading"|"ready"|"busy"|"draining", sent_ns, frames_in, frames_out, dropped, last_infer_ms}` |
| 7 | ERROR | both | JSON `{code, message, fatal:bool}` |
| 8 | BYE | both | JSON `{reason}`. Graceful close |

Version rules: the major version must match exactly, otherwise HELLO_ACK rejects. Within a
major version, minor additions are optional JSON keys that readers must ignore if unknown.
The constants live in one Python module (`itu_sidecar/protocol.py`) and one C++ header
(`itu/ipc_protocol.hpp`). Both are pinned by `cpp/tools/ipc/ipc_vectors.json` (committed;
generated by `cpp/tools/ipc/gen_ipc_vectors.py`, drift check `--check`; it is not under
`cpp/tests/golden/data/` because `gen_golden.py --check` rejects files outside its
manifest). It holds encoded byte strings generated by Python, decoded and re-encoded
byte-identically by both C++ and Python, invalid byte strings with their error code, and
multi-message streams for seq continuity.

Field rules the codec enforces [D] (unknown keys are always ignored):

- HELLO: every key listed above is required; `proto` is checked first, then `major`
  (`major_mismatch` wins over other missing/invalid keys so a v2 peer gets a clear
  reason); `body_kind` ∈ {pixel2d, world3d_hip, camera3d_model}; `caps` is a string array.
- HELLO_ACK: `accepted:true` requires every listed key, `major` checked first, `image.w/h`
  1..65535, `format:"rgb8"`, `heartbeat_ms ≥ 1`, `max_in_flight ≥ 1`; `accepted:false`
  requires only `reason`. `session_id` is a string.
- READY: `load_ms` number, `device` string, `warmup_frames` integer ≥ 0.
- HEARTBEAT: `last_infer_ms` may be `null` (no inference yet).
- ERROR: `code` and `message` are strings, `fatal` a bool. BYE: `reason` string.
- RESULT: `frame_id`, `capture_ns`, `status` always; `dropped` needs nothing else. Other
  statuses need `infer_ms` (number), `body` (object, or `null` unless `ok`), `hands`
  (array) and `error` (`null`/string; a string when `status:"error"`). `bbox_xyxy` and
  `wrist_image_xy` are optional. Coordinates and confidences may be `null` (non-finite).
- RESULT, minor 1: `body.operator_reacquired` (optional JSON bool, absent = `false`; a
  non-bool is `malformed_payload`). `true` on the frame where the sidecar's operator lock
  acquires an operator: the first acquisition after start and every re-acquisition after
  a loss (possibly a different person). C++ copies it to `SkeletonFrame::operator_reacquired`;
  `ControlPipeline` then latches the SafetyLayer operator HOLD (below).

**Operator HOLD (hw-safety re-reviews #3 / #4).** `SafetyLayer.latch_hold(reason)` stops
teleop tracking until the deadman is released and pressed again (an edge; not cleared by
the filter or by time). It is latched on `operator_reacquired` (which also restarts the
calibration window: no commands until recalibrated) and when the source / operator lock
has been lost for `safety.hold_after_loss_s` (default 0.5 s = the D8 grace; shorter stalls
resume by themselves). The HOLD does **not** block the D8 sequence: while tracking stays
lost the robot still does grace → ramp to `safe_pose` (from the sent pose, speed-up
limited) → E-stop at `source_estop_s`; otherwise it holds the sent pose. It is enforced
only with a deadman hotkey backend (sim / CI without one: logged once, ignored). The first
commanding frame after the press resyncs — the press frame itself (`hold_pending()` is
false there while the latch clears later inside `update()`; re-review #5 item 2). In the
HOLD branch nothing is sent while nothing was ever sent (item 3). Resync: filter reseeded from the sent pose, and the
shoulder decomposition continues from the sent pose (its branch), canonical only when
nothing was ever sent. The flag is sticky: a replaced, untaken frame (LatestSlot) or a
RESULT that is not delivered as a body frame (stale / late / no depth / unsupported)
carries it to the next delivered item, and a `no_body` item that carries it still
latches the HOLD (AppRunner → `ControlPipeline::on_operator_reacquired`).
**Older sidecar (HELLO `minor` < 1)**, which never sends the field: refused at the
handshake (HELLO_ACK `accepted:false`, config error, no respawn) when the publisher is not
a sim (`IpcSourceConfig::require_operator_reacquired`, set by itu_replay). With a sim
publisher it is accepted and the first `ok` RESULT of each session counts as
`operator_reacquired = true` (warning logged); later losses latch through
`hold_after_loss_s`; a re-acquisition with no gap is not detectable from such a sidecar.

### 4.5 RESULT schema (`KeypointFrame` on the wire)

```jsonc
{"frame_id": 371, "capture_ns": 123456789000, "infer_ms": 18.2, "status": "ok",   // ok | no_body | error | dropped
 "body": {"kind": "pixel2d",            // pixel2d | world3d_hip | camera3d_model
          "keypoints": {"left_wrist": [312.4, 201.7], ...},          // 2 values for pixel2d, else 3
          "confidence": {"left_wrist": 0.91, ...},
          "bbox_xyxy": [100, 40, 520, 470],
          "wrist_image_xy": {"left": [0.49, 0.42], "right": [0.61, 0.44]}},
 "hands": [{"side": "left", "kind": "wrist_rel_3d",
            "landmarks": {"0": [0,0,0], "5": [dx,dy,dz], "9": [...], "17": [...]},
            "confidence": 0.88}],
 "error": null}
```

- `pixel2d` coordinates are pixels of the frame that was sent (subpixel floats). C++ rounds
  them with Python semantics (`pyround.hpp` exists [V cpp/include/itu/pyround.hpp]), the same
  way `rtmpose_body_backend.py:244` does.
- `body.keypoints` uses canonical names (the backend maps COCO/MediaPipe indices to names in
  the sidecar). It must not include synthetic `neck`/`torso`; C++ adds them (§5.3).
- `status:"dropped"` carries only `frame_id` and `capture_ns`. The sidecar sends it for every
  frame it discarded without inference (inbox overwrite, §4.7), so every FRAME gets exactly
  one RESULT.
- Sidecar writers send `null` for non-finite values. The C++ validator sets the keypoint's
  confidence to 0 and logs once per second.

### 4.6 Handshake and lifecycle

```
C++ listen(127.0.0.1:0) → spawn sidecar (port in argv, token in env, Job object KILL_ON_JOB_CLOSE)
   ── READY deadline (60 s) starts here ──
loop: accept → read HELLO → token/major valid? yes: HELLO_ACK, stop accepting; no: close, keep accepting
S loads models (heartbeat state=loading every 200 ms, informational only) → S READY
   ── READY deadline cleared; heartbeat watchdog (1 s) armed from here on ──
C starts sending FRAME (credit: in_flight < max_in_flight)
… steady state: FRAME/RESULT + HEARTBEAT both ways …
shutdown: C BYE → S drains (≤ 500 ms) → S BYE → close → C waits process exit ≤ 2 s → TerminateProcess
```

| Timer | Value [D] | Applies | Rationale |
|---|---|---|---|
| READY deadline | 60 s from spawn | spawn → READY **only**; it covers interpreter start, accept, HELLO and model load | model load is "~10s" for MediaPipe [V app/record.py:87]. Torch import and HMR2/HaMeR load are 모름, measure in P5.7. Before READY no heartbeat timeout applies, because a GPU model load can block the GIL for seconds |
| heartbeat interval | 200 ms | both directions, from HELLO_ACK | 5 heartbeats per second, cheap (~150 B) |
| heartbeat timeout | 1000 ms (5 missed) | **after READY only** | detects a hung interpreter or GIL lock; sits above GC/compile hiccups [E] |
| C→S heartbeat loss (sidecar side) | 2 s → sidecar exits | after HELLO_ACK, **except during model load** (the window restarts when load returns) | orphan protection. Not during load for the same reason C++ applies no heartbeat timeout before READY: a GIL-holding load leaves C++ heartbeats unread, so silence cannot be judged (a load under CPU load took > 2 s and the sidecar exited 4 before sending ERROR `load_failed`). C++ dying during load still shows up as EOF, and the Job object / READY deadline bound it |
| result staleness | config `ipc.max_result_age_s`, **provisional default 0.100 s** (3 × frame_dt). Older results are discarded and counted (`ipc.stale`) | after READY | keeps old observations out of control. **Finalised after P5.7** from the measured capture→RESULT p95 |

### 4.7 Backpressure (drop-oldest everywhere)

| Point | Policy |
|---|---|
| C++ capture → IPC tx | `LatestSlot<Frame>` (capacity 1). A new frame replaces an unsent one (`ipc.drop_tx++`) |
| IPC tx credit | send only while `in_flight < max_in_flight (2)`. On every RESULT (any status, including `dropped`), C++ releases the credit of **every in-flight frame_id ≤ that RESULT's frame_id**. Frames are sent in increasing frame_id order and the sidecar processes them in order, so a lost or skipped RESULT cannot leak a credit. Session end clears all credits |
| Sidecar rx → infer | the RxThread always drains the socket into `inbox` (capacity 1, latest wins). An overwritten frame gets an immediate `RESULT status:"dropped"` (`dropped++`), so the TCP buffer never backs up while the GIL is busy |
| IPC rx → control | `LatestSlot<KeypointFrame>`. RESULTs with `frame_id ≤ last_delivered` are dropped (no reordering) |
| Depth ring | 8 slots keyed by frame_id (≈ 267 ms at 30 fps). A RESULT whose depth was evicted → `ipc.depth_miss++`, the frame is treated as `no_body` |

### 4.8 Behaviour table — sidecar faults

Safety terms:

- *D8 rule* — the single unusable-frame rule of §5.5: unusable for ≥ 66.7 ms →
  `update(last_filtered, conf=0)`, then the existing grace (0.5 s) and cosine ramp to
  `safe_pose` (1.5 s) [V config/safety.yaml]; unusable for ≥ 3 s → E-stop("source lost").
- *E-stop* — latch. Output holds the last pose, and only an operator reset with the deadman
  released clears it [V core/safety.py:275-292].
- *Session loss* — the sidecar process or connection is gone or untrustworthy. It **always
  latches E-stop("sidecar session lost") immediately**. v1 has no automatic respawn.

| Condition | Detection | Sidecar action | Control/safety effect | Recovery |
|---|---|---|---|---|
| Sidecar crash (exception, segfault, CUDA abort) | socket EOF/RST; `WaitForSingleObject(proc)` signalled | — | **session loss → E-stop** at once | operator reset (§4.9) |
| Hang (deadlock, GIL, driver stall) after READY | no HEARTBEAT for 1 s | — | C++ kills the process (TerminateProcess) → session loss → E-stop | operator reset |
| No READY within 60 s | READY deadline | — | nothing was ever commanded from this session. Source stays `Loading`, then `Lost`. If a previous session had commanded, the E-stop is already latched | operator reset (retries the spawn) |
| Slow (infer > budget, results arrive stale) | `ipc.stale` rate > 50 % over 1 s | heartbeat reports `last_infer_ms` | stale results are discarded, so frames are unusable → D8 rule (ramp, E-stop at 3 s) | ramp recovers automatically if fresh results return before 3 s. Log warn "sidecar too slow: p95 infer X ms" |
| `status:"no_body"` | RESULT | — | unusable frame: `note_alive` (Python parity [V app/main.py:413-416]) **and** it feeds the D8 timer. The ramp starts once no usable frame has arrived for ≥ 66.7 ms | automatic |
| `status:"error"`, fatal=false (e.g. CUDA OOM on one frame) | RESULT | logs | same as no_body | automatic |
| `status:"dropped"` | RESULT | — | releases credit only; not a frame; does not touch the D8 timer | — |
| ERROR fatal=true | message | BYE + exit | session loss → E-stop | operator reset |
| Token mismatch / major mismatch | HELLO validation | — | connection closed, accept continues until the READY deadline; nothing commanded (fail-closed) | the deadline expires → exit code 3 (config bug, no respawn) |
| Protocol error (magic, reserved ≠ 0, oversize, seq gap, bad JSON) | rx parser | — | session loss → E-stop | operator reset |
| NaN in keypoints | C++ validator | — | keypoint conf → 0 (degrades to the align/conf path). Any NaN that reaches the joints is held by safety's non-finite hold [V safety.cpp:296-301] | automatic |
| Control thread stall (C++ bug) | safety watchdog thread: no update/note_alive for `4 × cycle_dt` (133 ms) [V config/safety.yaml watchdog_factor 4] | — | E-stop("watchdog") | operator reset |
| Publisher fault | watchdog polls `faulted()` [V publisher.hpp:79] | — | E-stop("publisher fault") | restart |

### 4.9 Respawn policy v1 (operator-driven, no automatic backoff)

- A new sidecar session is started **only** by the operator E-stop reset: the reset edge
  calls `safety.reset_estop()`, and if the source is `Lost` it also calls
  `IpcFrameSource::respawn()`.
- `reset_estop()` is refused while the deadman is held [V core/safety.py:285-287]. So after
  any session change, motion cannot resume until the operator releases the deadman, waits
  for READY, and presses it again. **No auto-resume across sessions.**
- The new session's first usable frame goes through the slew limiter from the held pose.
- Automatic respawn with backoff (0.5 s doubling to 10 s, ±20 % jitter) and restart-storm
  limits are **deferred to v1.1**. If they are added, a session change must still require a
  deadman re-press (re-latch E-stop on Lost→Ready).

### 4.10 Python sidecar layout (reuses tracker backends)

```
itu_sidecar/                      (repo root, next to tracker/)
  __main__.py      argparse: --port --config [--fake-from results.jsonl --fault ...]; token from env
  protocol.py      constants, header pack/unpack, JSON encode with null-for-nonfinite; NO numpy dep in encode path
  connection.py    socket, RxThread (drain → inbox), TxThread (queue → socket), heartbeat timer
  pipeline.py      builds backends via app.main._build_body_backend / _build_hand_backend (same config keys)
  adapters.py      per-backend → RESULT body:
                     RTMPose      → kind=pixel2d     (needs new RTMPoseBodyBackend.detect_2d())
                     MediaPipe    → world3d_hip if use_world_landmarks else pixel2d (needs detect_2d())
                     HMR2         → camera3d_model   (existing detect(); no depth required)
                   hands: existing HandBackend.detect(rgb, ts_ms, wrist_image_xy) unchanged → wrist_rel_3d
  fake.py          --fake-from: replays RESULT lines keyed by frame_id (GPU-free), with fault injection
```

Tracker changes needed (small, P5.4): split `RTMPoseBodyBackend.detect` and
`MediaPipeBodyBackend.detect` into `detect_2d(rgb, ts_ms) -> Raw2D(px, py, score per name,
wrist_image_xy, bbox)` and the existing lift step, and make `detect()` call `detect_2d()`.
Python live behaviour is unchanged, and the existing pytest suite must stay green. The
sidecar runs inference only: RGB in, no depth, no deprojector.

Fault flags for `fake.py` (and, where it makes sense, the real sidecar):
`--fault crash_after=N | hang_after=N | slow_ms=M | stale_after=N | bad_magic_after=N |
bad_version | bad_token | nan_after=N | no_body_after=N | exit_during_load`.

### 4.11 2D-lift E2E (later, P5.6)

`record.py --raw` writes `kind: keypoint_raw`: RESULT JSON lines plus `<name>.depth.u16`
(raw frames, 614,400 B each, about 18 MB/s [V 640×480×2]; zlib is optional). A Python
reference `run_reference.py --raw` runs the RTMPose post-lift path (lifter → tmedian →
seg_gate → stabilizer → neck/torso → hand merge) through a pure function extracted from
`rtmpose_body_backend.detect` and `realsense_tracker._inject_hand_keypoints`. C++
`SkeletonAssembler` must match it at 1e-9.

### 4.12 Alternative: RTMPose ONNX in-process (`ITU_BUILD_RTMPOSE`)

| | Sidecar v1 | In-process RTMPose (body) + sidecar (hands/HMR2) |
|---|---|---|
| Body latency | +transport ≤ 1 ms [E] + Python overhead (모름) | no IPC for body |
| Fault isolation | a GPU/driver fault kills only the sidecar. Session loss latches E-stop, and the watchdog and publisher stay alive | a fault can kill the control process. The watchdog thread dies with it, and the robot behaviour falls to the publisher/servo (holds last goal, per the on_estop note [V publisher.hpp:69-74]) |
| Hands | sidecar | still the sidecar, and the hand crop needs the body wrist 2D, so the C++ body result has to be **sent** to the sidecar (FRAME gains a `wrist_image_xy` field) |
| Python parity | same code as Python live | rtmlib pre/post-processing has to be re-implemented and golden-tested |

**Do it only if** P5.7 measures sidecar body-path overhead (RESULT recv − FRAME send −
`infer_ms`) p95 > 5 ms, **and** inference runs out-of-process-safe (ORT CUDA EP
crash-isolated?, 모름). Otherwise keep it deferred.

### 4.13 P5.2 implementation clarifications [D]

Pinned down while implementing P5.2 (code: `cpp/src/ipc_frame_source.cpp`,
`itu_sidecar/connection.py`; summary in `cpp/HANDOFF.md` §8.6):

- **Credit release vs reordering.** A `dropped` RESULT is sent by the sidecar's rx thread
  and can overtake the `ok` RESULT of the frame still in inference. Releasing every
  in-flight frame_id ≤ the RESULT's frame_id then also frees that frame's credit (so
  in_flight rarely reaches `max_in_flight`). The overtaken RESULT is still delivered if
  its frame_id is newer than the last delivered one and fresh (C++ keeps the capture time
  of the last 64 sent frame_ids); otherwise it counts as `late`. A RESULT for a frame_id
  never sent in this session is a protocol error (session loss).
- **Staleness** uses C++'s own capture time of the frame_id, never the echoed
  `capture_ns`.
- **No valid HELLO by the READY deadline**: with at least one rejected HELLO (bad token /
  major) the source goes `Stopped` (config bug, no respawn; `itu_replay` exits **4** —
  exit code 3 was already taken by control-thread errors); with none it goes `Lost`
  without E-stop. If the spawned process exits before a valid HELLO, the same rule applies
  at once (no other process knows the token, so waiting is pointless).
- **Crash before READY** (process exit / EOF while Loading) is a session loss and latches
  E-stop, like after READY (fail-closed; table row 1 has no READY condition).
- **Handler before cleanup**: the E-stop is latched first; `state()` turns `Lost` only once
  every process of the session is gone. Windows: a venv `python.exe` is a launcher that
  runs the real interpreter as a child, so the pid reported in HELLO is opened at once,
  put into the job if it is not there, and terminated/waited with the launcher.
- **Respawn on a refused reset**: the reset edge requests the respawn even when
  `reset_estop()` refuses (deadman held); the new session comes up with the E-stop still
  latched.
- **Sidecar threads**: sends from rx / heartbeat / inference are serialised by one lock
  (no separate TxThread); the C→S heartbeat-loss exit (2 s) counts any message from C++ and is suspended while `engine.load()` runs (incl. the ERROR `load_failed` + BYE that follow a failed load).
- **C++ sends** have `SO_SNDTIMEO` = 0.5 s: a peer that stops reading turns into a session
  loss instead of blocking the tx thread (and the heartbeat sends behind it).

---

## 5. C++ app structure

### 5.1 New files

| Path | Content | Library |
|---|---|---|
| `cpp/include/itu/frame_source.hpp` | `FrameSource` interface, `FrameItem`, `OperatorEvent`, `SourceState` (P4: carries `SkeletonFrame` only) | itu_app |
| `cpp/include/itu/keypoint_frame.hpp` — **P5.5** | `KeypointFrame`, `BodyKind`, `HandObservation` | itu_core |
| `cpp/include/itu/skeleton_assembler.hpp`, `src/skeleton_assembler.cpp` — **P5.5** | KeypointFrame (+depth) → SkeletonFrame: lift, synthetic neck/torso, hand merge | itu_core |
| `cpp/include/itu/control_pipeline.hpp`, `src/control_pipeline.cpp` | deterministic Mode A step (mirror of `core/teleop_step.py`) | itu_app |
| `cpp/include/itu/app.hpp`, `src/app.cpp` | `AppConfig`, `AppRunner` (threads, queues, shutdown) | itu_app |
| `cpp/include/itu/latest_slot.hpp` | `LatestSlot<T>` (mutex+cv, capacity 1, drop-oldest, counters) | itu_core |
| `cpp/src/replay_source.cpp` | `ReplaySource` (v0/v1 JSONL; lockstep or realtime pacing) | itu_app |
| `cpp/include/itu/capture_publisher.hpp`, `src/capture_publisher.cpp` | synchronous recorder for E2E | itu_publisher |
| `cpp/include/itu/scripted_hotkey.hpp` | `HotkeyBackend` driven by replay events and a virtual clock | itu_app |
| `cpp/include/itu/lockstep_driver.hpp`, `src/lockstep_driver.cpp` | §3.3 schedule (VirtualClock, tick ordering) | itu_app |
| `cpp/include/itu/event_fifo.hpp` | lossless bounded FIFO for operator events (§5.4) | itu_core |
| `cpp/apps/itu_replay.cpp` | CLI: `--config --replay --out [--lockstep|--realtime] --publisher mock|udp|mujoco --dump-stages` | exe |
| `cpp/include/itu/ipc_protocol.hpp`, `src/ipc_protocol.cpp` | header/messages encode/decode (no sockets) | itu_ipc |
| `cpp/src/ipc_source.cpp` | `IpcFrameSource` (listen, spawn, supervise, rx/tx threads) | itu_ipc |
| `cpp/apps/itu_teleop.cpp` | live app (IPC + device), P6 | exe |
| `cpp/tests/test_replay.cpp`, `test_control_pipeline.cpp`, `test_e2e.cpp`, `test_ipc_protocol.cpp`, `test_ipc_faults.cpp`, `test_latest_slot.cpp`, `test_assembler.cpp` | | itu_tests |
| `cpp/tools/e2e/{run_reference.py, compare.py, replay_io.py, make_fixtures.py}` | | Python |
| `core/teleop_step.py` | extracted composition (§3.2) | Python |

CMake: new option `ITU_BUILD_APPS` (default ON; needs only base vcpkg deps). `itu_app` links
itu_core + itu_publisher + nlohmann_json. `itu_ipc` (option `ITU_BUILD_IPC`, default ON on
WIN32) links ws2_32. `itu_teleop` requires `ITU_BUILD_DEVICE`.

### 5.2 Interfaces

**P4 interfaces** (Skeleton3D only):

```cpp
// frame_source.hpp
namespace itu {
enum class SourceState { Connecting, Loading, Ready, Lost, Stopped };
struct FrameItem {
  std::uint64_t frame_id = 0;
  SkeletonFrame frame;                         // P4: already camera-frame 3D (replay v0/v1)
  std::optional<Eigen::Vector3d> gravity_up;   // IMU estimate if recorded
  bool no_body = false;                        // P5: RESULT status no_body/error → unusable
};
struct OperatorEvent { std::string key; bool pressed; double t; };   // "deadman"|"estop"|"reset"
class FrameSource {
 public:
  virtual ~FrameSource() = default;
  virtual void start() = 0;                       // may spawn threads (IPC, device)
  virtual void stop() = 0;                        // idempotent; unblocks next_frame()
  // Latest frame (drop-oldest slot). Blocks up to timeout_s; nullopt on timeout or after stop().
  virtual std::optional<FrameItem> next_frame(double timeout_s) = 0;
  // Operator events: separate LOSSLESS FIFO (never dropped, order kept). Non-blocking drain.
  virtual std::vector<OperatorEvent> drain_events() = 0;
  virtual SourceState state() const = 0;
  virtual std::uint64_t session_id() const { return 0; }   // changes on every new sidecar session
  virtual bool lockstep() const { return false; }          // true: ReplaySource, deterministic mode
};
// Implementations: ReplaySource (P4), IpcFrameSource (P5), FakeIpc via sidecar --fake-from (P5 tests).
// In lockstep mode the LockstepDriver iterates the merged item list directly (§3.3); `gap`
// items exist only there.

// control_pipeline.hpp — deterministic; no threads, no clock reads, no I/O
struct StepResult {
  enum class Stage { AlignErr, NoBody, Calib, RetargetErr, Cmd, SourceLost, NanHold } stage;
  std::optional<JointMap> raw;
  std::optional<JointCommand> filtered;
  double mean_confidence = 0.0;
};
class ControlPipeline {
 public:
  ControlPipeline(const YAML::Node& cfg, SafetyLayer& safety);   // Mode A only (D6)
  // Calls safety.update / safety.note_alive itself (§5.5). no_body → pass nullopt.
  StepResult on_frame(const std::optional<SkeletonFrame>& f, double now,
                      std::optional<Eigen::Vector3d> gravity_up);
  std::optional<StepResult> on_source_timeout(double now);      // D8 rule, §5.5
  const std::optional<Calibration>& calibration() const;
};
}
```

Python `TeleopStep` and C++ `ControlPipeline` both call safety internally and must produce
the same call sequence (`update` vs `note_alive` vs `trigger_estop`). `test_control_pipeline`
asserts it with a SafetyLayer spy, and `test_teleop_step.py` does the same in Python.

**Deferred to P5.5** (sketch only; not implemented in P4):

```cpp
enum class BodyKind : std::uint8_t { Pixel2D = 1, World3DHip = 2, Camera3DModel = 3 };
struct HandObservation { Side side; std::map<int, Eigen::Vector3d> landmarks; double confidence; };
struct KeypointFrame {                 // = RESULT (§4.5) after validation
  std::uint64_t frame_id; double capture_ts; BodyKind body_kind;
  KeypointMap body; ConfidenceMap body_conf;        // Pixel2D: (u, v, 0) px; others: metres
  std::optional<std::array<double, 2>> wrist_xy[2]; std::vector<HandObservation> hands;
};
class SkeletonAssembler {              // mirrors the Python post-backend chain (D2, §5.3)
 public:
  explicit SkeletonAssembler(const YAML::Node& tracker_cfg);
  void set_intrinsics(const PinholeIntrinsics& k, double depth_scale);
  SkeletonFrame assemble(const KeypointFrame& kf, const std::optional<DepthImageView>& depth);
};
// IpcFrameSource produces KeypointFrame internally and runs the assembler on its rx thread
// (depth ring lookup by frame_id), so FrameItem/ControlPipeline stay unchanged.
```

### 5.3 SkeletonFrame assembly parity checklist

| Step | Python source | C++ |
|---|---|---|
| per-keypoint reject → `[0,0,0]`, conf 0 | rtmpose_body_backend.py:236-260; body_backend.py:186-212 | assembler |
| temporal median → segment gate → bone stabilizer (RTMPose only) | rtmpose_body_backend.py:265-272 | existing classes [V depth_lift.hpp] |
| neck = mid-shoulders, conf = min; torso = mid(neck, mid-hip), conf = min | body_backend.py:219-230; rtmpose_body_backend.py:276-288 | assembler |
| hand merge: skip if body wrist absent or ‖wrist‖ < 1e-6; key `{side}_{suffix}` = wrist + rel; conf = hand conf | realsense_tracker.py:377-391 | assembler |
| 3×3 median depth (MediaPipe non-world) | realsense_tracker.py:53-66 / body_backend `_median_depth_3x3` | **new port** + golden |

### 5.4 Threading model (AppRunner, non-lockstep)

| Thread | Owner | Does | Blocking waits (all with timeouts) |
|---|---|---|---|
| main | `itu_*.cpp` | parse args, build, `runner.run()`, Ctrl+C handler sets `stop_flag` | `run()` joins |
| Source threads | the FrameSource impl | Replay realtime: pacing. IPC: Accept/Rx/Tx/Supervisor. Device: Capture | socket ops ≤ 100 ms poll; `wait_for_frames(1000 ms)` |
| **Control** | AppRunner | drain `drain_events()` (lossless; reset/estop edges) → `f = source.next_frame(cycle_dt)` → `on_source_timeout(now)` on every wake-up → `ControlPipeline.on_frame` if a frame arrived. This is the same order as lockstep (§3.3), with the watchdog on its own thread | `next_frame(timeout = cycle_dt)` |
| Safety watchdog | SafetyLayer (existing, `watchdog_thread=true`) | `watchdog_tick()` every `cycle_dt` | its own cv wait [V safety.hpp:150-153] |
| Publisher worker | InterpolatingPublisherBase (existing) | interpolate + `emit` at `rate_hz` | — |
| Hotkey | `Win32HotkeyBackend` (`itu_app`, `--hotkey win32`; HANDOFF §8.10) | `GetAsyncKeyState` polling at 200 Hz through an injected key-state function; estop edge → `trigger_estop` from this thread; reset edge (stamped pressed_at / released_at = previous poll) → taken by the control thread, discarded if pressed_at is older than 2 cycles or released_at older than the latch, else `reset_estop()` + respawn if Lost; no poll for > 0.1 s or a throwing read → deadman released + E-stop. Non-sim publishers: top-level classic conhost console only, exact foreground match (no ConPTY / Windows Terminal), no RDP (re-checked every poll → E-stop), no any-window, stale_s ≤ min(0.25 s, cycle_dt × watchdog_factor). Estop is not seen on the secure desktop / an elevated foreground (deadman reads released there too) | cv wait (poll period) |

Rules:

- **Frames** cross threads only through `LatestSlot<FrameItem>` (drop-oldest) or the depth
  ring. **Operator events** (deadman/estop/reset edges, from the hotkey thread or replay)
  go through a separate **lossless** `EventFifo<OperatorEvent>` (bounded at 256; overflow
  latches E-stop("event overflow") instead of dropping). A reset or estop edge must never be
  lost by a drop-oldest slot. The control thread drains the FIFO completely on every wake-up,
  before it handles the frame.
- Nothing shares mutable pipeline state. `ControlPipeline`, filters and calibration belong to
  the control thread alone. From P5.5 on, `SkeletonAssembler` belongs to the IPC rx thread
  alone.
- The human hotkey (HANDOFF §8.10) does not use the EventFifo: the deadman is a level read
  by `safety.update()`, the estop edge latches directly from the poll thread (SafetyLayer is
  thread-safe), and the reset edge is an atomic flag the control thread takes on every
  wake-up. Only scripted (replay) events go through the FIFO.
- The live E-stop hotkey is also read inside `safety.update()`, `note_alive()` and
  `watchdog_tick()` (`check_estop_key`; hw-safety re-review #5 item 1), so the FIFO is not
  the only E-stop path and a tap during update()-free stretches (calibration, retarget
  errors) is not lost. The backends keep an estop press edge until it is read once
  (Win32HotkeyBackend / ScriptedHotkey: `is_pressed`; Python PynputHotkey / replay
  ScriptedHotkey: `consume_press`); a scripted reset edge discards an unread one.
- SafetyLayer is the only object touched by two threads (control + watchdog), and it is
  already mutex-guarded [V safety.hpp:70-80].
- No allocation-free guarantee is attempted (std::map in types). The control thread is not
  hard real-time. The target is p95 control step < 2 ms [E], measured in P4.4.
- The watchdog runs on its **own thread** in all live modes. In lockstep (E2E) mode
  `watchdog_thread=false` and the tick schedule of §3.3 applies.

### 5.5 Source-loss policy (D8) — exact rules (both Python reference and C++)

**One rule** for missing frames, `no_body`, `align_err` and `nan_hold`:

```
source_timeout_s = 2 × cycle_dt   (66.7 ms)     # config safety.source_timeout_s (null/absent -> 2 × cycle_dt)
source_estop_s   = 3.0 s                          # config safety.source_estop_s (null/absent -> 3.0); > grace+ramp (2.0 s)
                   # validation: both finite and > 0, source_estop_s >= source_timeout_s, else config error
usable frame     = a frame whose on_frame stage ∈ {Calib, Cmd, RetargetErr}
                   (RetargetErr = one singular frame; same as Python today, not a tracking loss)
unusable         = no frame at all, NoBody, AlignErr, NanHold, NoArms (Mode N only: torso
                   aligned but zero solvable arms — keypoints absent/all-zero or degenerate;
                   NOT usable, so a sustained arm occlusion ramps and E-stops instead of
                   holding the pose forever and auto-resuming)
state: last_usable_t (init = time of start),
       last_filtered = per-joint UNION of every Cmd output so far (latest value per joint;
                       a joint is never dropped, so an arm missing from the last Cmd still
                       ramps to safe_pose); None until the first Cmd. Both modes.

on_frame(f, now):
    if f is None (no_body):  safety.note_alive(); return NoBody            # main.py:413-416 parity
    smooth: a keypoint with conf < 1e-6 OR any non-finite coordinate passes through raw and
            resets its One-Euro filters (a NaN never enters filter state)
    align:  a non-finite required keypoint (shoulders, head), non-finite hips (when used) or
            gravity_up, or a non-finite basis -> AlignmentError (never an SVD on NaN)
    AlignErr:  safety.note_alive(); return AlignErr                       # last_usable_t NOT updated
    Calib/RetargetErr: safety.note_alive(); last_usable_t = now
    NanHold:   any retarget target (after output_gain) non-finite -> the filter is NOT called;
               safety.note_alive(); return NanHold                         # last_usable_t, last_filtered NOT updated
               (forwarding the filter's held command with this frame's confidence would refresh
               liveness and reset the tracking-loss state, so a persistent NaN source would
               never ramp or E-stop)
    NoArms:    (Mode N) safety.note_alive(); return NoArms                 # last_usable_t NOT updated
    Cmd:       safety.update(cmd, mean_conf); last_filtered = union(last_filtered, cmd);
               last_usable_t = now

on_source_timeout(now):                 # called on every tick (lockstep) / every control wake-up (live)
    if now − last_usable_t < source_timeout_s: return None                # not timed out
    if last_filtered is None: safety.note_alive(); return SourceLost      # nothing commanded yet
    safety.update(last_filtered with timestamp=now, mean_confidence=0.0)  # grace 0.5 s, then ramp
    if now − last_usable_t ≥ source_estop_s: safety.trigger_estop("source lost")
    return SourceLost
```

Filter note (F3, documentation only): the joint filter drops a joint's update when
`|target − prev| > max_velocity_rad_s · dt · velocity_violation_factor`. `config/filter.yaml`
(hence `ubp.yaml`) and `loose_visibility.yaml` set `velocity_violation_factor: 50`, which
with `max_velocity_rad_s: 8` allows 400 rad/s (13 rad per 33 ms frame) — larger than any
joint range, so that check is effectively **disabled** there; only `default.yaml` (5.0)
keeps it. The per-step velocity clamp and the safety slew limiter still bound the output.
Defaults are unchanged. With `default.yaml` a held joint's reference stays at the held
value with dt = one frame, so the hold lasts while the target stays > 5 · 6 / 30 = 1.0 rad
away (e.g. after a reseed); it is logged once at its start and once, with its duration,
at its end (re-review #8 F3, Python and C++). A joint with no `filter.mechanical_limits`
entry is never output by the filter (re-review #8 F1), and the safety layer clamps every
sent target to the mechanical limits before its slew stage (F6).

Consequences that the fixtures assert, identically in `run_reference.py` and C++:

- `align_fail.jsonl`: a run of degenerate-torso frames shorter than 66.7 ms → `align_err`
  records with no `sent`, and no ramp. A run of 1.0 s after commands have flowed → `source_lost`
  records begin 66.7 ms after the last usable frame, `ramping=true` from 0.5 s after the
  first conf-0 update, `estopped=false`. A run of 3.5 s → `estopped=true` at 3.0 s.
- `gap.jsonl`: the same thresholds, with no frames at all.
- `nan_frame.jsonl`: a torso NaN → `align_err` (no exception); a NaN with conf 0.9 on one
  frame → `nan_hold`, the next frame is `cmd` again (smoother not poisoned); a NaN wrist for
  3.5 s → `nan_hold` records, conf-0 updates from 66.7 ms, ramp, `estopped=true` at 3.0 s.
- C++ status (P4.2 follow-up): the smoother and aligner rules above are in
  `cpp/src/filter.cpp` / `cpp/src/aligner.cpp` (tests `KeypointSmootherNonFiniteDoesNotPoisonState`,
  `NonFiniteTorsoKeypointThrowsAlignmentError`). The `NanHold` stage rule belongs to
  `ControlPipeline` (**P4.4**): check `joint_targets` for non-finite values **before** calling
  `FilterAndLimiter`, then `note_alive` only.
- Before calibration completes: never ramps or E-stops; `note_alive` only.

**Back-port to Python production (Q2 answered: yes).** Task P4.2 changes `app/main.py::run` to
wait for frames with a timeout (poll `tracker.latest()` every `cycle_dt` instead of blocking
in `tracker.stream()`) and to call `TeleopStep.on_source_timeout(now)` on every wake-up. After
that, reference == production. The watchdog's 133 ms stall E-stop remains the backstop for a
stalled loop.

### 5.6 Ownership and shutdown order

Members are declared in this order inside `AppRunner`, so destruction runs in reverse:
`config → log sink state → publisher → hotkey → safety → source → pipeline → control
std::thread`.

Shutdown (Ctrl+C, end of replay, fatal error). The order is normative:

1. `stop_flag = true` (atomic).
2. **Join the control thread.** It sees `stop_flag` no later than the next `next_frame()`
   timeout, which is ≤ `cycle_dt`. The source is still running at this point, so the control
   thread never sees a spurious `Lost` and never fires the D8 E-stop during shutdown. After
   the join, no further `update()` happens. **Output holds the last sent pose**; there is no
   ramp on shutdown (same as Python, where `run` just calls `safety.stop()`).
3. **`safety.stop()`** joins the watchdog first, then calls `publisher.stop()`
   [V core/safety.py:222-228; same in C++], so stopping does not cause a spurious watchdog
   E-stop. It also stops the hotkey (done by `safety.stop()` in Python; C++ matches: the
   Win32 poll thread is joined there, and again by a failed `start()` / `~AppRunner`
   before `safety` is destroyed).
4. **`source.stop()` / IPC close.** Send BYE, join the IPC rx/tx/accept threads, wait for the
   sidecar to exit ≤ 2 s, then `TerminateProcess`. Close the Job object. Replay realtime:
   join the pacing thread.
5. Flush the log sink last. The sink must outlive every thread [V log.hpp:355-360].

**Explicit joins.** Every `std::thread` member (AppRunner's control thread, the source's
threads) is joined in the owner's `stop()` and **again guarded in the destructor**
(`if (t.joinable()) { request_stop(); t.join(); }`) **before** any member it uses is destroyed.
Destroying a joinable `std::thread` calls `std::terminate`. Destructors never rely on member
declaration order alone to stop threads. `test_app_shutdown` covers this: an exception thrown
mid-`run()` must still exit cleanly.

Fatal-in-thread rule: an exception escaping a source thread sets `SourceState::Lost`. It
does not terminate the process. For IPC this is a session loss, so it latches E-stop (§4.8).
For replay or device sources, the D8 rule takes over. An exception in the control
thread → `safety.trigger_estop("control exception")` → shutdown.

### 5.7 Lockstep mode (`itu_replay --lockstep`)

Single thread. `ReplaySource::lockstep() == true`. AppRunner skips the threads and runs the
§3.3 schedule with a `VirtualClock`. Publisher = `CapturePublisher`. Output = §3.4 JSONL.
This is the only mode used for equivalence. `--realtime` runs threaded with the real clock
(soak and visual checks with `--publisher mujoco`), and its output is not compared.

---

## 6. Behaviour on the C++ side when the replay itself is bad

| Case | Behaviour |
|---|---|
| file missing/empty | exit 2 before starting the publisher |
| v1 header major > 1 | exit 2 |
| malformed line | skip, count, `log Warn` once per 100. More than 1 % of lines bad → exit 2 at the end with a nonzero code |
| non-monotonic ts | skip frame (§2.2) |
| `--realtime` with a gap > `source_estop_s` | E-stop at about 3 s (intended; this is a test of D8) |

---

## 7. Test plan

| Step | Tests | Done criteria |
|---|---|---|
| P4.1 Python refactor | (1) `dump_prerefactor_stages.py` committed **before** the refactor and its golden generated from the unmodified main.py loop body; (2) new `tests/test_teleop_step.py`: `TeleopStep` == pre-refactor per-stage golden **exactly**, for every fixture; (3) existing `pytest` incl. `tests/test_e2e_mock.py` | full pytest green; per-stage golden equal; diff of `app/main.py` limited to calling `TeleopStep`/`build_safety_config` |
| P4.2 Reference + fixtures + Python D8 back-port | `run_reference.py` on all fixtures twice → byte-identical output; `replay_io` parser vectors + `schedule_vectors.json` (tie ordering); `make_fixtures.py` deterministic; `TeleopStep.on_source_timeout` unit tests (align_fail / gap expectations of §5.5); `main.run` with a stalling MockTracker → ramp then E-stop at 3 s (wall clock, tolerance ±1 cycle) | determinism proven (sha256 equal) on two runs; test_e2e_mock still green |
| P4.3 C++ replay + infra | `test_replay` (v0/v1, events, null→NaN, nonmonotonic, header reject); `test_latest_slot` (drop-oldest, counters, stop unblocks); `test_event_fifo` (lossless order, overflow → E-stop); `test_lockstep_driver` against `schedule_vectors.json` | ctest green; no change in the existing 26 tests |
| P4.4 E2E equivalence + perf baseline | `test_control_pipeline` (stage sequence and update/note_alive/trigger_estop order with a spy); `test_e2e` + `compare.py` for each fixture: arm_circle, tpose, hands_wave, conf_dropout, align_fail, nan_frame, gap, operator; control-step p50/p95 over 10k frames (lockstep, no I/O) | all PASS (raw wrapped, filtered/sent unwrapped, 1e-9); the operator fixture shows estop → hold → reset refused while held → reset → slew from the held pose, identical on both sides; perf numbers recorded in HANDOFF (p95 < 2 ms target [E]; if missed, profile before optimising) |
| P4.5 Threaded runner | `itu_replay --realtime --publisher mock` 60 s soak; shutdown test: Ctrl+C at a random time ×20 → exit code 0, no watchdog or D8 E-stop logged during shutdown; `test_app_shutdown` (exception mid-run → clean exit, no `std::terminate`); a control thread artificially stalled 200 ms → E-stop("watchdog") within ≤ 133 ms + 1 tick; events injected at 1 kHz during a frame flood → none lost | all pass; no thread leak (process exits ≤ 1 s after stop) |
| P4.6 record.py fix | run `app/record.py` 30 s with a RealSense attached; replay the output through `run_reference.py` and `itu_replay --lockstep` | file has a v1 header, frame_id, gravity_up when IMU on; E2E PASS on it. **Camera required** |
| P5.1 Protocol codec | `test_ipc_protocol`: encode/decode round trip; Python-generated `ipc_vectors.json` decoded and re-encoded byte-equal; rejects bad magic, reserved ≠ 0, oversize, seq gap, truncated; constant-time token compare unit test (equal/unequal at each byte position) | ctest + pytest green |
| P5.2 IpcFrameSource vs fake sidecar | `test_ipc_faults` launches `python -m itu_sidecar --fake-from <results.jsonl> --fault ...` for every row of §4.8; a stray bad-token client connecting first; inbox overwrite → `dropped` RESULTs → credits never leak (in_flight returns to 0 after a 10 s flood) | per fault: detection within §4.6 bounds (heartbeat timeout not applied before READY); state transitions as tabled; session loss → E-stop and **no automatic respawn**; operator reset → respawn → READY; bad_token client ignored and the real sidecar still connects |
| P5.3 Safety under faults (lockstep with a simulated IPC timeline) | (a) slow/stale results at t → conf0 from t + 66.7 ms, ramp from t + 0.5 s after the first conf0, E-stop at t + 3.0 s; recovery before 3 s → auto resume, slew-limited (no step > `max_output_velocity × dt`). (b) crash at t → E-stop at t (+ ≤ 1 tick); reset with deadman held → refused; release, reset → respawn; after READY nothing moves until the deadman is pressed again | assertions on CapturePublisher history |
| P5.4 Sidecar real backends | pytest: `detect()` unchanged after the `detect_2d` split (compare outputs on saved frames, needs models → GPU/CPU box); adapter output validates against the RESULT schema | pytest green on the dev PC with models; schema check is also CI-runnable with fake backends |
| P5.5 Assembler parity | `test_assembler` golden: Python RTMPose post-lift + hand merge vs C++ (synthetic depth + 2D, generated by `gen_golden.py`) | 1e-9 |
| P5.6 Raw-record E2E | `kind: keypoint_raw` replay through `SkeletonAssembler` + pipeline vs Python | 1e-9 on recorded session (needs one camera recording) |
| P5.7 On-target latency | RealSense + GPU: `ipc.frame_tx_ms`, `infer_ms`, RESULT-recv − capture (end-to-end) p50/p95, `drop_tx`, `stale` over 5 min; repeated with AV real-time protection / WFP loopback inspection on vs off | numbers recorded; sets the final `ipc.max_result_age_s`; decides v1.1 shm (§4.2) and RTMPose in-process (§4.12). Marked **host + camera verified, robot not involved** |

Crash-injection tests in P5.2/P5.3 run in CI without GPU or camera (the fake sidecar only
needs the Python stdlib plus `itu_sidecar`).

---

## 8. Phased task breakdown (one implementer session each, in order)

HW-free = runs with no camera, GPU or robot. Every item ends with its §7 done criteria.

| # | Task | Touches | HW-free | Depends |
|---|---|---|---|---|
| **P4.1** | Commit `tests/tools/dump_prerefactor_stages.py` + golden first; then extract `core/teleop_step.py` (`TeleopStep`, `build_safety_config`) from `app/main.py`; add `SafetyLayer.debug_state()` (Py); fix the safety.hpp:67 comment order | core/, app/main.py, tests/ | yes | — |
| **P4.2** | `cpp/tools/e2e/{replay_io.py, make_fixtures.py, run_reference.py, compare.py}` + `schedule_vectors.json` + the 6 new fixtures (generated, gitignored like golden data; Q3); `TeleopStep.on_source_timeout` (§5.5 rule); **back-port the D8 rule into `app/main.py::run`** (timeout-based frame wait) | cpp/tools/e2e, core/, app/main.py | yes | P4.1 |
| **P4.3** | C++: `latest_slot.hpp`, `event_fifo.hpp`, `frame_source.hpp`, `ReplaySource`, `CapturePublisher`, `ScriptedHotkey`, `LockstepDriver`/`VirtualClock`; `SafetyLayer::debug_state()` (C++); CMake `itu_app`, `ITU_BUILD_APPS` | cpp/ | yes | — (parallel with P4.2) |
| **P4.4** | C++: `ControlPipeline` (Mode A + §5.5 rule), `itu_replay --lockstep`, `test_e2e` harness; make all fixtures PASS; perf baseline; HANDOFF.md update (app loop, E2E recipe, revised seam) | cpp/, cpp/HANDOFF.md | yes | P4.2, P4.3 |
| **P4.5** | C++: `AppRunner` threaded mode, shutdown order + explicit joins, Ctrl+C, `--realtime`, soak + stall + event-loss tests; `--publisher udp/mujoco` wiring | cpp/ | yes | P4.4 |
| **P4.6** | Fix `app/record.py` (build tracker via `_build_tracker`, v1 header, frame_id, gravity_up, null for non-finite); validate on a camera | app/record.py | **no** (RealSense) | P4.2; off the critical path |
| **P5.1** | `itu_sidecar/protocol.py` + `cpp/include/itu/ipc_protocol.hpp` codec + `ipc_vectors.json` generator | itu_sidecar/, cpp/ | yes | — |
| **P5.2** | `itu_sidecar/{connection.py, fake.py, __main__.py}` (incl. `dropped` RESULTs) + C++ `IpcFrameSource` (listen + accept loop, spawn w/ Job object, constant-time token check, handshake, READY deadline, post-READY heartbeat, credit release, session loss → E-stop, respawn on reset) + `test_ipc_faults` | both | yes | P5.1, P4.5 |
| **P5.3** | Fault → safety integration tests (lockstep with a simulated IPC timeline) | cpp/tests | yes | P5.2 |
| **P5.4** | `detect_2d()` split in RTMPose/MediaPipe body backends; `itu_sidecar/{pipeline.py, adapters.py}` real backends | tracker/, itu_sidecar/ | partly. Code and schema tests are HW-free; a parity run needs models (CPU OK for MediaPipe, GPU for HMR2/HaMeR) | P5.2 |
| **P5.5** | Define `keypoint_frame.hpp` (`KeypointFrame`, `BodyKind`, `HandObservation`); C++ `SkeletonAssembler` (+ `median_depth_3x3` port) + golden from `gen_golden.py` | cpp/, cpp/tools/golden | yes | P4.3 |
| **P5.6** | `record.py --raw` (keypoint_raw + depth blobs), raw replay E2E | app/record.py, cpp/ | recording needs a camera; replay/compare is HW-free | P5.4, P5.5 |
| **P5.7** | On-target latency measurement; decide v1.1 shm and RTMPose in-process | — | **no** (RealSense + GPU; no robot needed) | P5.4, device capture |
| P6 (outline) | `ITU_BUILD_DEVICE` capture thread + depth ring, Win32 hotkey, `itu_teleop`; Mode N with safety (+ Python Mode N reference). **Robot use requires hw-safety-reviewer + bench → canary per CLAUDE.md** | cpp/ | no | P5.x |

Critical path: P4.1 → P4.2 → P4.4 → P4.5 → P5.2 → P5.3. P4.3, P5.1 and P5.5 can run in
parallel with it. P4.6 needs a camera and is off the critical path.

---

## 9. Open questions (preferences, not codebase facts)

| # | Question | Default if unanswered |
|---|---|---|
| Q1 | ~~On sidecar loss, ramp-then-E-stop, or E-stop immediately?~~ **Resolved:** session loss → immediate E-stop; transient unusable frames → the D8 ramp, E-stop at 3 s | — |
| Q2 | ~~Back-port the D8 policy into Python `app/main.py`?~~ **Resolved: yes** (P4.2), so reference == production | — |
| Q6 | Add automatic respawn with backoff in v1.1 (still requiring a deadman re-press per session)? | no, until operator-reset respawn proves annoying in practice |
| Q3 | Check E2E fixtures into git (small, ~100 KB each [E]) or generate them like golden data? | generate (consistent with HANDOFF §5) |
| Q4 | Should the sidecar also serve the Python viz (`viz_teleop`) through the same protocol, or stay C++-only? | C++-only in v1 |
| Q5 | Mode N (numik + safety) priority vs device layer | after P5 |

---

## 10. Risks

| Risk | Mitigation |
|---|---|
| The E2E 1e-9 tolerance fails due to libm differences (`atan2`, `acos`) between MSVC CRT and CPython | Existing goldens already pass at 1e-9 for the same functions [V HANDOFF §2]. If a mismatch shows up, localise it with `--dump-stages` before loosening the tolerance |
| `TeleopStep` refactor changes Python live behaviour | Per-stage golden dumped from the pre-refactor code, plus `tests/test_e2e_mock.py` (P4.1). The refactor is a move, not a rewrite. The deliberate behaviour change (the D8 back-port) lands separately in P4.2 with its own tests |
| D8 back-port changes the operator experience (align loss for 3 s now E-stops) | Documented here, in HANDOFF and in a log line ("source lost"). The thresholds are config keys |
| The fake sidecar passes but the real sidecar stalls on GIL contention between rx and infer | The RxThread only does `recv_into`, which releases the GIL. P5.4 includes a 5 min run with the real backend + heartbeat jitter histogram |
| Token leak via env inheritance to grandchildren | The sidecar unsets `ITU_SIDECAR_TOKEN` after reading it |
| Job object not supported when itu_teleop runs inside another job (e.g. some IDE terminals) | Fall back to `CREATE_BREAKAWAY_FROM_JOB`, else log a warning that an orphan sidecar is possible. The heartbeat in the sidecar exits it when C++ is gone (no C→S heartbeat for 2 s → exit) |
