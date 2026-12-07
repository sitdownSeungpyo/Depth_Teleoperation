# C++ Port — Resume Guide (HANDOFF)

Self-contained notes to **continue the C++ port on another PC**. Branch:
`feature/c++` (pushed to origin). The Python source stays at the repo root; the
C++ port lives under `cpp/`.

> Note: Claude Code's local "memory" is NOT in this repo (it lives in
> `~/.claude/...` on the original machine). Everything needed to resume is in
> this file.

## 1. What this is — the boundary decision

Port the teleop pipeline to C++. **Only the neural-net forward pass stays Python**
(a sidecar: RTMPose / MediaPipe / HMR2 / HaMeR → 2D pixel keypoints + score).
Everything portable is C++: RealSense capture, deproject, depth_lift, aligner,
retarget, numIK, filter, safety, publishers. ~~The C++/Python seam is at the **2D
keypoint level**~~ — **superseded** by `docs/APP_LOOP_AND_IPC.md` D1/D2: the seam is
the backend-native observation (see §8.4).

Verification strategy: **golden tests**. `cpp/tools/golden/gen_golden.py` (run in
a Python venv) dumps the Python reference I/O to JSON; GoogleTest reads it and
asserts C++ == Python numerically. The JSON is **committed** (with a version +
hash manifest), so the port is pinned to a fixed reference without the C++ build
needing Python at runtime — see §5.

## 2. Status (commits on `feature/c++`)

| commit | content |
|---|---|
| 49d3257 | core scaffolding + group-A pure algorithm + golden tests |
| 694bad6 | verify fixes (foreground-depth test, MSVC /utf-8 /EHsc) |
| 526ddbd | numik + robot_model (MuJoCo C API) + golden test |
| fbd4da4 | publishers (base/mock/udp/dxl-conv/mujoco-headless) + golden tests |
| 1fe5cb0 | review fixes (config include, MuJoCo restart/leak, UDP returns, DXL NaN, log hook) |
| 9a148f3 | SafetyLayer redesign (E-stop hold, deadman fail-closed, watchdog, slew) + golden |
| 1eac2a1 | golden data committed + manifest / `--check`; missing golden fails under ctest; sequence goldens for depth_lift, filter pipeline, KeypointSmoother, retarget hands + calibration, gravity, publisher timing |
| a3f8f0d … cb6b5b1 | P4.1–P4.3 + P5.1: `core/teleop_step.py`, E2E tools + fixtures + D8 back-port, C++ replay infra, IPC v1 codec, NaN rules |
| 4bc00a6 … 98a02d7 | P4.4 + P4.5: `ControlPipeline`, `itu_replay --lockstep`, E2E vs Python (ctest `e2e.*`), perf baseline, threaded `AppRunner` — §8 |
| (next) | P5.2: `itu_sidecar` connection/fake/`__main__`, C++ `IpcFrameSource`, `itu_replay --source ipc`, fault tests — §8.6 |

Done + verified (**ctest 172/172 green** after P4.4, NUMIK + MuJoCo build, VS2022 Build Tools):
- [x] types, config (yaml-cpp), mathutil (numpy-faithful), filter (OneEuro +
      limiter), gravity, aligner, depth_lift, retarget, safety
- [x] numik (DLS IK) + robot_model (MuJoCo C API)
- [x] publishers: InterpolatingPublisherBase, MockPublisher, UdpPublisher,
      Dynamixel rad→unit, headless MuJoCoPublisher

Tolerances: 1e-9 for closed-form modules, 1e-6 for numik (iterative DLS).

Self-collision (`core/self_collision.py` -> `include/itu/self_collision.hpp`,
`src/self_collision.cpp`; SafetyLayer backstop + C1a/C1b/D8 escalation in
`safety.cpp`; avoidance + stall HOLD in `control_pipeline.cpp`; config builders
`self_collision_gate_config` / `build_avoidance` / `command_model_name`).
Golden `self_collision.json` (ubp, upperbody_sim, g1_upperbody): model / FK /
clearance / pair_state / gate_check / SafetyLayer scenarios at 1e-12;
push / track / avoid_arms outputs at 1e-6 with `evaluations` +-4 — the push
step solves a nearly singular system (1e-9 regularisation). Swapping numpy's
`solve(A, b)` for `inv(A) @ b` changes a single step on the same inputs by
<= 1.9e-9 rad (ubp), 9.8e-9 (upperbody_sim), 5.3e-6 (g1_upperbody) on the
golden inputs; over the golden sequences, where each output feeds back as the
next `prev`, the difference grows to 2.3e-3 (ubp) (see test_self_collision.cpp). Relative model paths resolve against the repo
root (`ITU_REPO_ROOT`, as Python's `resolve_model_path`). Non-sim publishers
refuse to start without a listed, robot-matching, sha-verified model, a gate
tolerance <= 0.02 m, `self_collision.avoidance.enabled: true` and
1 <= `avoidance.max_iters` <= 20 (`kMaxHwAvoidIters`; 0 would silently turn avoidance off; per-frame cost, table below).

Self-collision cost per frame, **HOST numbers only** (dev PC, Release, 300
frames, `itu_bench_pipeline --self-collision ROBOT [--stress] [--max-iters N]`;
avoid = avoid_arms, gate = gate_check tol 0.005; µs p50 / p99 / max). The
target PC is still to be measured — do not take these as the robot budget.

| robot | case | avoid p50/p99/max | gate p50/p99/max | allocs/frame mean (max) |
|---|---|---|---|---|
| ubp | walk, max_iters 6 | 152 / 410 / 475 | 41 / 74 / 174 | 2388 (5662) |
| ubp | both arms deep, max_iters 6 | 99 / 370 / 555 | 46 / 87 / 105 | 1986 (4989) |
| ubp | both arms deep, max_iters 50 | 94 / 1905 / 2526 | 40 / 100 / 127 | 4575 (19573) |
| g1_upperbody | walk, max_iters 6 | 4671 / 8013 / 9296 | 1446 / 3475 / 3606 | 6407 (8771) |
| g1_upperbody | both arms deep, max_iters 6 | 3008 / 5715 / 9093 | 1833 / 4199 / 4243 | 5270 (7894) |
| g1_upperbody | both arms deep, max_iters 50 | 17954 / 37840 / 41450 | 338 / 2487 / 3660 | 27155 (42795) |

G1 with max_iters 50 in deep two-arm contact exceeds a 33 ms (30 fps) cycle
at p99 on this host (shipped config: max_iters 6). Heap allocations per
frame come from the per-evaluation results (frames copy, clearance / closest
point vectors, memo nodes) and JointMap copies; the large per-evaluation
scratch buffers (sphere distances, midpoints, endpoints) are reused
(result-identical, ~4 % fewer allocations); removing the rest needs a
non-allocating evaluation layout (not done).

Golden coverage (`cpp/tests/golden/data/*.json`, ~0.54 MB total): mathutil,
aligner, retarget (incl. hand keypoints -> wrist yaw/pitch, degenerate hand
exits, a failing arm, rest offsets), calibration (CalibrationCollector eviction +
circular-mean rest offsets, estimate_arm_length), one_euro + filter
(multi-channel OneEuro with varying / repeated / backward dt + reset,
KeypointSmoother, FilterAndLimiter pipeline: velocity violations, NaN/inf incl.
the first frame, joint drop-out / reappear, max_dt_s gap, ±π unwrap, soft clamps,
default_limits_from_mechanical), depth_lift (seeded synthetic depth: foreground
depth, RobustDepthLifter hole-fill / stale / spike / confirm,
TemporalMedianFilter, BoneLengthStabilizer, SegmentConsistencyGate), gravity
(sequences + tilt), publisher (interpolation timing sequence incl. stale hold),
safety, numik.

Not golden-covered because not ported: `core/aligner.resolve_gravity_up`
(tracker-object dispatch), `core/lower_body.PassThroughLowerBody`, the device
trackers / backends under `tracker/` (RealSense, RTMPose, MediaPipe, HMR2, HaMeR,
mock tracker), and the Dynamixel SDK / PyBullet / MuJoCo-viewer publishers (§3).

## 3. Remaining work (next steps)

**Operator decisions (approved 2026-11-29, `docs/APP_LOOP_AND_IPC.md` D10):**
- D8 source loss: the robot ramps on its own toward `safe_pose` (0 rad) for up to
  3 s, then E-stop("source lost"); usable frames within 3 s resume teleop without a
  reset. Clear the 0 rad path before bench/canary runs.
- Software E-stop = hold last pose, torque on. It is not a safety function: a
  hardware E-stop / STO is required in every cell, separately from this software.


1. Remaining publishers: Dynamixel SDK driver (gated `ITU_BUILD_DYNAMIXEL`),
   PyBullet, MuJoCo GLFW viewer.
2. **Device layer**: librealsense2 capture (color/depth/IMU + deproject) + OpenCV
   viz. Wraps a `cv::Mat` depth into `DepthImageView` (already defined).
3. **Python sidecar + IPC**: designed in `docs/APP_LOOP_AND_IPC.md` §4 (localhost
   TCP v1; codec P5.1; `IpcFrameSource` + fake sidecar P5.2, §8.6; fault → safety
   lockstep tests P5.3, §8.7; `SkeletonAssembler` P5.5, §8.8). Next: P5.4 real
   backends, P5.6 raw-record E2E (needs the device layer for depth).
4. **App main loop**: Mode A lockstep done (P4.4, §8). Next: P4.5 threaded
   `AppRunner` (`--realtime`, shutdown order, soak/stall tests); Mode N (numik +
   safety) after P5.

## 4. Prerequisites on a fresh PC

- **MSVC** (Visual Studio 2019 or 2022 Build Tools, C++ workload). Note the
  `vcvars64.bat` path, e.g.
  `C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat`.
- **CMake ≥ 3.24 + Ninja** — easiest via `pip install cmake ninja` inside the venv.
- **vcpkg** — clone + bootstrap (pulls eigen3/yaml-cpp/nlohmann-json/gtest):
  ```powershell
  git clone https://github.com/microsoft/vcpkg $env:USERPROFILE\vcpkg
  & "$env:USERPROFILE\vcpkg\bootstrap-vcpkg.bat" -disableMetrics
  ```
- **MuJoCo SDK 3.9.0** (for `ITU_BUILD_NUMIK`) — must match the pip `mujoco`
  version used to generate golden data, so compiled models are identical:
  ```powershell
  $u="https://github.com/google-deepmind/mujoco/releases/download/3.9.0/mujoco-3.9.0-windows-x86_64.zip"
  Invoke-WebRequest $u -OutFile $env:TEMP\mj.zip
  Expand-Archive $env:TEMP\mj.zip $env:USERPROFILE\mujoco-3.9.0
  # -> include/ lib/ bin/ ; set MUJOCO_DIR to this folder
  ```
- **Python venv** for golden generation (only needs a few packages; the group-A
  + numik + publisher modules import numpy/yaml/mujoco only — NOT the full
  pyrealsense2/mediapipe stack). Python 3.10–3.12 is fine despite the repo's 3.11
  pin (the ported modules don't use 3.11-only features):
  ```powershell
  python -m venv .venv
  .\.venv\Scripts\python -m pip install numpy pyyaml mujoco==3.9.0 cmake ninja
  ```

## 5. Build + test recipe

Golden data is **committed** under `cpp/tests/golden/data/` together with
`manifest.json` (python / numpy / mujoco / pyyaml versions of the generating env
and a sha256 per file over the canonical JSON — sort_keys, compact — so git
autocrlf does not matter). A fresh clone builds and tests without Python.

- **Verify** that the committed baseline still matches the Python reference in
  your env. `--check` regenerates into a temp dir, diffs at tolerance 1e-12
  (mixed abs/rel), lists every drifted file/key, flags hand-edited files whose
  hash != manifest and missing/extra files, and exits nonzero on any problem:
  ```powershell
  .\.venv\Scripts\python cpp\tools\golden\gen_golden.py --check
  # point it at another copy with --data-dir <dir>
  ```
  When your numpy/mujoco versions differ from the manifest it prints a note; a
  value drift then means the dependency moved the reference — investigate, do
  not just regenerate.
- **Regenerate only intentionally** (the Python reference changed on purpose, or
  a deliberate dependency bump), state the reason in the commit message, and
  review the JSON diff like code:
  ```powershell
  .\.venv\Scripts\python cpp\tools\golden\gen_golden.py   # rewrites data/*.json + manifest.json
  ```
  numik.json needs `mujoco` (same version as the C++ SDK); generation fails
  instead of writing a partial set.
- **Missing golden data FAILS** under ctest: the CMake option
  `ITU_REQUIRE_GOLDEN` (default ON) puts `ITU_REQUIRE_GOLDEN=1` into every
  discovered test's environment. Only an explicit `-DITU_REQUIRE_GOLDEN=OFF` (or
  running `itu_tests.exe` directly without that env var) turns it into a SKIP.

Configure + build + test. The Ninja+MSVC build must run inside the `vcvars64`
environment so `cl.exe` is found. **Critical ordering gotcha**: prepend the venv
Scripts to `PATH` *before* calling `vcvars64.bat`, because `cmd` expands `%PATH%`
at parse time — if you `set PATH=...;%PATH%` *after* vcvars, you wipe the MSVC
paths and CMake can't find the compiler.

**VS2022 gotcha**: VS2022's `vcvars64.bat` sets `VCPKG_ROOT` to its *bundled*
vcpkg, which then errors with "requires a manifest with a specified baseline".
Set `VCPKG_ROOT` **after** vcvars and pass the toolchain explicitly with
`-DCMAKE_TOOLCHAIN_FILE=<vcpkg>\scripts\buildsystems\vcpkg.cmake`. The recipe
below does both, so it works for VS2019 and VS2022:

```powershell
$vcvars = "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
$venv   = "<repo>\.venv\Scripts"
$vcpkg  = "$env:USERPROFILE\vcpkg"
$mjdir  = "$env:USERPROFILE\mujoco-3.9.0"
$cpp    = "<repo>\cpp"
$cfg = "cmake --preset ninja-release -DITU_BUILD_NUMIK=ON -DMUJOCO_DIR=`"$mjdir`" " +
       "-DCMAKE_TOOLCHAIN_FILE=`"$vcpkg\scripts\buildsystems\vcpkg.cmake`""
$cmd = "set `"PATH=$venv;%PATH%`" && `"$vcvars`" && set `"VCPKG_ROOT=$vcpkg`" && " +
       "cd /d `"$cpp`" && $cfg && cmake --build --preset ninja-release && ctest --preset ninja-release"
cmd /c $cmd
```

Without MuJoCo, omit `-DITU_BUILD_NUMIK=ON` (and `MUJOCO_DIR`) — the pure core +
publishers still build and test with only the vcpkg base deps.

CMake feature flags: `ITU_BUILD_NUMIK` (MuJoCo numik + mujoco publisher),
`ITU_BUILD_DEVICE` (RealSense/OpenCV, not implemented yet), `ITU_BUILD_RTMPOSE`,
`ITU_BUILD_DYNAMIXEL` — all OFF by default so the core is cheap to build anywhere.

## 6. Gotchas already hit (don't re-debug these)

- `cmd` `%PATH%` parse-time expansion — set venv PATH *before* vcvars (see above).
- VS2022 vcvars overwrites `VCPKG_ROOT` with its bundled vcpkg ("requires a
  manifest with a specified baseline") — set `VCPKG_ROOT` *after* vcvars and pass
  `-DCMAKE_TOOLCHAIN_FILE` (see §5).
- The root `.gitignore` has a global `data/` rule (SMPL weights);
  `!cpp/tests/golden/data/` re-includes the golden directory — keep it.
- numik.json stores `model_path` repo-relative; the C++ test resolves it against
  the repo root (`GOLDEN_REPO_ROOT`), so the committed file is machine-independent.
- `<windows.h>` defines `min`/`max` macros that break `std::max` → `#define
  NOMINMAX` before including it (done in interpolating_publisher.cpp).
- yaml-cpp exports `yaml-cpp::yaml-cpp` (new) or `yaml-cpp` (old) — CMakeLists
  aliases it.
- MSVC `/utf-8` needed (source comments contain λ/≤/π…) + `/EHsc`.
- MuJoCo is a DLL — the test CMake copies `mujoco.dll` next to `itu_tests.exe`.
- numik golden uses a 1e-6 tol (LAPACK gesv vs Eigen partialPivLu in the DLS solve).

## 7. Layout

```
cpp/
├── CMakeLists.txt, CMakePresets.json (ninja-release/debug), vcpkg.json
├── include/itu/*.hpp     # public headers
├── src/*.cpp             # implementations
├── apps/itu_replay.cpp, apps/itu_bench_pipeline.cpp   # E2E runner, perf baseline
├── docs/APP_LOOP_AND_IPC.md   # app loop / E2E / IPC v1 design (normative)
├── tests/                # GoogleTest + golden tests; golden/data/*.json + manifest.json (committed)
├── tools/golden/gen_golden.py   # venv: regenerate golden data, or `--check` for drift
├── tools/e2e/            # replay_io, run_reference, compare, make_fixtures, run_e2e, fixtures/
└── tools/ipc/            # IPC v1 vectors (gen_ipc_vectors.py --check)
```

## 8. App loop + E2E equivalence (P4.4)

### 8.1 What exists

- `ControlPipeline` (`include/itu/control_pipeline.hpp`, lib `itu_app`): Mode A
  (analytic), line-for-line mirror of `core/teleop_step.py::TeleopStep`: smoother →
  `align_to_torso` → `CalibrationCollector` (+ config `rest_offsets` override, fallback
  `fixed_arm_length` on a singular calibration) → `retarget_full_upper_body` →
  `output_gain` → non-finite check (`nan_hold`, filter NOT called) → `FilterAndLimiter`
  → `safety.update`. Stages `calib/cmd/align_err/retarget_err/no_body/nan_hold`, plus
  `on_source_timeout` → `source_lost` (D8, `docs/APP_LOOP_AND_IPC.md` §5.5:
  `last_usable_t` refreshed by calib/cmd/retarget_err, `last_filtered` by cmd only;
  before the first cmd only `note_alive`; after it conf-0 `update`, and
  `trigger_estop("source lost")` at `source_estop_s`). It talks to safety through a
  small `SafetyCalls` interface (`SafetyLayerCalls` forwards to `SafetyLayer`; tests
  use a spy). `mean_confidence` uses numpy's pairwise sum (`numpy_mean_confidence`)
  so it is bit-identical to `np.mean` (a sequential sum differs in the last bit for
  some 11-value inputs).
- Config builders (same rules as Python): `default_loop_dt`, `cycle_dt_from_cfg`
  (`max(1/loop_rate_hz, 1/fps)`), `source_loss_limits` (`safety.source_timeout_s`
  null/absent → 2 × cycle_dt, `source_estop_s` null/absent → 3.0; both finite,
  timeout > 0, estop ≥ timeout, else `std::invalid_argument`),
  `build_safety_config` (`require_reference` unless publisher ∈ {mock, mujoco,
  pybullet}; `allow_without_deadman = !with_hotkey`), `config_gravity_up`.
- `run_lockstep_replay` / `render_record` (`replay_runner.hpp`): the C++ twin of
  `tools/e2e/run_reference.py` (CapturePublisher, ScriptedHotkey iff the replay has
  operator events or `--deadman-script`, `watchdog_thread=false`, virtual clock, the
  §3.3 schedule via `LockstepDriver`). Records are the §3.4 schema with Python-repr
  floats, so most outputs are **byte-identical** to the Python reference.
- `itu_replay --lockstep` — same flags as `run_reference.py`: `--config --replay --out
  [--mode analytic] [--publisher-kind K] [--feedback none|zeros] [--deadman-script]
  [--proc-delay S] [--log-level L]`. Exit 2 on usage / config / replay errors (and
  after writing the output when > 1 % of replay lines are malformed, §6). `--realtime`
  is the threaded runner (§8.5); `--dump-stages` is not implemented (on demand).
- `RetargetErr` is unreachable with the current retarget: `retarget_full_upper_body`
  swallows per-arm `SingularConfigurationError` (both sides), so it is not covered by
  a fixture — the branch is kept for parity.

### 8.2 E2E recipe

ctest runs it: `e2e.<fixture>` for arm_circle, tpose (`tests/fixtures/`) and
hands_wave, conf_dropout, align_fail, nan_frame, gap, operator (`tools/e2e/fixtures/`),
each with `config/default.yaml` **and** `config/ubp.yaml` (output_gain,
keypoint_smoother params, config gravity_up, 14-DOF safe_pose), plus `e2e.variants`
(`--publisher-kind udp` with/without `--feedback zeros`, `--deadman-script`,
`--proc-delay`). Every case launches the Python reference fresh, `itu_replay`, and
`compare.py` (raw wrapped / filtered + sent unwrapped at 1e-9; stage, estopped,
ramping, source_lost exact) via `tools/e2e/run_e2e.py`. **Decision:** the references
are generated at test time, not committed (2.2 MB per config; fixtures are already
committed and run_reference.py is byte-deterministic). Python is found as
`-DITU_E2E_PYTHON=…`, else env `ITU_E2E_PYTHON`, else the first `python` on PATH at
configure time (the §5 recipe puts the venv first); it needs numpy + pyyaml only. No
Python → the test `e2e.python_missing` fails (opt out: `-DITU_E2E=OFF`).

By hand:

```powershell
.\.venv\Scripts\python cpp\tools\e2e\run_e2e.py --itu-replay cpp\build\ninja-release\itu_replay.exe
# one pair:
.\.venv\Scripts\python cpp\tools\e2e\run_reference.py --config config\default.yaml --replay tests\fixtures\arm_circle.jsonl --out build\e2e\a.ref.jsonl
cpp\build\ninja-release\itu_replay.exe --lockstep --config config\default.yaml --replay tests\fixtures\arm_circle.jsonl --out build\e2e\a.cpp.jsonl
.\.venv\Scripts\python cpp\tools\e2e\compare.py build\e2e\a.ref.jsonl build\e2e\a.cpp.jsonl
```

Result at P4.4 (21/21 PASS, max differences seen): arm_circle, tpose and the
udp/deadman-script variants are byte-identical; every other case differs only by
≤ 1.33e-15 rad (raw / filtered / sent), mean_conf exactly equal.

### 8.3 Perf baseline (control step, lockstep)

`itu_bench_pipeline --config config/default.yaml --replay tests/fixtures/arm_circle.jsonl
--frames 10000` times every `ControlPipeline::on_frame` (smoother → … → filter →
`safety.update` → `CapturePublisher::set_target`), Release, VS2022 Build Tools, dev
PC (host only), 3 runs:

| config / input | p50 | p95 | p99 | mean |
|---|---|---|---|---|
| default.yaml, arm_circle tiled to 10k | 12.4–12.6 µs | 15.4–15.9 µs | 47–48 µs | 16.7 µs |
| ubp.yaml, hands_wave tiled to 10k | 16.1 µs | 19.5 µs | 52 µs | 20.6 µs |

p95 is ~100× under the 2 ms target (§5.4). The max (~11.6 ms, always frame 8121) is
a harness artifact: `CapturePublisher` keeps every command and its `std::vector`
reallocates (MSVC 1.5× growth, capacity 8092 → 12138) inside `set_target`. Real
publishers do not accumulate history. Host numbers only; not measured on the target PC.

### 8.4 Revised seam (supersedes §1)

Per `docs/APP_LOOP_AND_IPC.md` D1/D2: the sidecar sends the **backend-native
observation** (tagged body kind `pixel2d` / `world3d_hip` / `camera3d_model` +
wrist-relative 3D hands); body→hand chaining stays in the sidecar. P4 handles
`SkeletonFrame` (camera-frame 3D, replay v0/v1) only. The `KeypointFrame` /
`SkeletonAssembler` types (depth lift for `pixel2d`, synthetic neck/torso, hand
merge) are **deferred to P5.5**; `FrameItem` / `ControlPipeline` stay unchanged when
they land (the assembler runs on the IPC rx thread).

### 8.5 Threaded runner (P4.5)

- `AppRunner` (`include/itu/app_runner.hpp`, `src/app_runner.cpp`, lib `itu_app`) owns,
  in §5.6 declaration order, the publisher, a `ScriptedHotkey` (iff `with_hotkey`),
  the `SafetyLayer` (`watchdog_thread=true`), the `FrameSource` (built by a factory
  that receives the event-overflow callback → `trigger_estop("event overflow")`), the
  `ControlPipeline` and the control `std::thread`.
- Control thread, every wake-up: `next_frame(min(cycle_dt, next D8 deadline))` →
  (stop flag → exit, no further pipeline/safety call) → drain the event FIFO (deadman /
  estop / reset into the ScriptedHotkey; reset press edge → `reset_estop()`; estop press
  → `trigger_estop("estop hotkey")` at once) → `on_source_timeout(now)` → `on_frame` if a
  frame came → `watchdog_tick()` after a cmd (main.py parity). Events are drained after
  the wait (not before, as the §5.4 table lists) so an event released before a frame is
  applied before it (§3.3 tie order). `now` = `perf_now_seconds()` (the clock the
  interpolating publishers stamp against). End of a non-looping replay (source
  `Stopped`, slot empty) ends the run.
- Shutdown (`stop()`, again guarded in `~AppRunner`): stop flag → join control (≤
  cycle_dt; the source still runs, so no spurious D8) → `safety.stop()` (watchdog join →
  `publisher.stop()` → `hotkey.stop()`) → `source.stop()` → `timeEndPeriod(1)`. The log
  sink is the caller's and must outlive the runner. A failed `start()` unwinds what it
  started. An exception in the control loop → log Error →
  `trigger_estop("control error: <what>")` → `StopReason::ControlError`, ordered shutdown.
- Windows timing: `start()` calls `timeBeginPeriod(1)` (balanced in `stop()`; the
  interpolating publishers' own `timeBeginPeriod(1)` in `start()` is likewise balanced in
  `stop()` / the destructor), so cv
  waits / sleeps resolve to ~1 ms instead of 15.6 ms. The timing tests rely on it.
- `ReplaySource(..., Realtime, on_overflow, loop=true)` repeats the file, shifting every
  item by `k × loop_period()` (soak runs).
- `itu_replay --realtime --config C --replay R [flags]`. Flags (realtime only unless
  noted):

  | Flag | Meaning |
  |---|---|
  | `--publisher mock\|udp\|mujoco` | default mock. `mujoco` only with `ITU_BUILD_NUMIK` (mujoco.dll copied next to the exe; model `publisher.mujoco.model_path`, default `./models/ubp.xml`, cwd-relative) |
  | `--udp-host H` | required with `--publisher udp` (the config default is a robot address) |
  | `--udp-port P` | default `publisher.udp.port`, else 9000 |
  | `--duration S` | stop after S s |
  | `--loop` | repeat the replay (soak) |
  | `--deadman-script` | (both modes) deadman required, scripted by replay events |
  | `--allow-no-deadman` | REFUSED (exit 2) for a non-sim publisher (Python parity, hw-safety re-review #4 F9); a sim publisher does not need it (it runs without a deadman anyway) |
  | `--allow-scripted-operator` | REFUSED (exit 2) for a non-sim publisher; a sim publisher applies the scripted deadman + reset events without it |
  | `--hotkey scripted\|win32` | default scripted. `win32`: human keyboard (§8.10; Windows only); deadman required and satisfied for every publisher |
  | `--hotkey-any-window` | sim publishers only, with `--hotkey win32`: deadman/reset count in whatever normal window has the focus (default: only while the console is foreground; estop counts regardless of our focus, not on the secure desktop) |
  | `--log-level L` | (both modes) DEBUG / INFO / WARNING / ERROR |

  Deadman rule: replay with deadman/estop/reset events or `--deadman-script` → deadman
  required (ScriptedHotkey). Otherwise sim publishers (`is_sim_publisher`: mock, mujoco,
  pybullet) run without one (loud warning, as main.py without `--deadman`); any other
  publisher (udp, future real ones) **keeps the deadman required — nothing is sent
  without a human deadman (`--hotkey win32`)**; no override exists
  (`AppConfig::allow_no_deadman` / `allow_scripted_operator` make the `AppRunner`
  constructor throw for a non-sim publisher).
- Stop handling (`include/itu/stop_signal.hpp`, `StopSignal`): Ctrl+C / Ctrl+Break
  (`SetConsoleCtrlHandler`), SIGINT/SIGTERM elsewhere → `request()` only (atomic store).
  Console close / logoff / shutdown (`CTRL_CLOSE_EVENT` / `CTRL_LOGOFF_EVENT` /
  `CTRL_SHUTDOWN_EVENT`) → `request()` then block in the handler (its own thread) for at
  most `kConsoleCloseWaitS` = 4 s (Windows kills the process ~5 s after, or as soon as the
  handler returns) until main calls `mark_shutdown_done()` after the runner is destroyed
  and output flushed. Windows delivers LOGOFF/SHUTDOWN to console processes only in some
  session types; handled identically when they arrive. The handler is installed before
  any loading.
- Summary line on stdout: `realtime: stop=… frames=… cmds=… events=… dropped=…
  source_timeouts=… wakeups=… estopped=… deadman=required|off rejected_events=…`.
- Scripted operator events (hardware-safety review N1): every operator event in C++
  comes from the source (replay file, `--deadman-script`), i.e. a file — not a human —
  would hold the deadman, and its `reset` (repeated every `--loop` pass) would re-arm
  latched faults. So for a NON-sim publisher (`is_sim_publisher` false) `AppRunner`
  rejects scripted `deadman` / `reset` events (not applied, counted in
  `AppStats::rejected_events`, one warning); `AppConfig::allow_scripted_operator`
  (`--allow-scripted-operator`) is refused for a non-sim publisher (constructor throws).
  `estop` presses are always applied (fail-safe direction). (`AppRunner` still routes
  a non-sim scripted reset through `SafetyLayer::reset_estop_if_reason("estop hotkey")`,
  checked and cleared under one lock, but with the flag refused that path is not
  reached.) Fault latches (`watchdog`, `source lost`, `control error: …`, `sidecar session lost: …`,
  `publisher fault`, `event overflow`) need a real operator: `--hotkey win32` (§8.10,
  the human keyboard backend; a human reset may clear any latch).
  Sim publishers keep the unrestricted scripted behaviour (E2E parity). Python
  divergence: `SafetyLayer::estop_reason()` / `reset_estop_if_reason()` are C++-only
  (Python `core/safety.py` has no reason accessor and does not need one: its operator
  input is a real keyboard). Tests: `Safety.ResetIfReasonOnlyClearsMatchingLatch`,
  `AppRunnerScripted.*`.
- Exit codes:

  | Code | Meaning |
  |---|---|
  | 0 | ok: end of replay, `--duration`, Ctrl+C / console close — also if safety latched an E-stop on the way (`estopped=`) |
  | 1 | other error (e.g. the publisher failed to start) |
  | 2 | usage / config / replay error; > 1 % malformed replay lines (reported after the run) |
  | 3 | realtime: the control thread threw (E-stop("control error: …") latched, ordered shutdown ran) |
- Tests: `AppRunner.*` in itu_tests (3 s soak; EOF stop; stop at a random time ×20 with
  a log capture → no E-stop / ramp logged, `stop()` ≤ cycle_dt + 0.1 s; exception
  mid-run → one E-stop("control error: …"), clean exit; destructor without `stop()`
  joins everything, thread count back to baseline (Windows Toolhelp); failed start
  unwinds; 200 ms control stall → E-stop("watchdog") between 133 ms and 133 + 33 +
  15 ms after the stall began; 2000 events at 1 kHz during a ~2 kHz frame flood → all
  applied, in order, no FIFO overflow; overflow callback → E-stop);
  `AppRunnerDeadman.*` (udp kind without events / flag → deadman required, pipeline
  produces cmds but the publisher receives nothing; with the flag → flows + one loud
  warning; mock → implicit allow); `StopSignal.*` (bounded wait, wait returns on
  `mark_shutdown_done`, `handle_console_ctrl`: C/BREAK no wait, CLOSE/LOGOFF/SHUTDOWN
  block until done or the bound; CTRL_CLOSE itself cannot be injected in CI). ctest
  `app.realtime_soak_mock` (5 s), `app.realtime_udp_loopback` (127.0.0.1 only),
  `app.realtime_udp_needs_host`, `app.realtime_udp_allow_no_deadman`,
  `app.realtime_mujoco` (NUMIK), `app.signal_shutdown`
  (`tests/app_signal_test.py`: real CTRL_BREAK_EVENT / SIGINT at a random 0.3–1.5 s ×20
  → exit 0, `stop=requested`, no E-stop, exit ≤ 1 s after the signal).
- 60 s soak, by hand (host only, dev PC):

  ```powershell
  cppuild
inja-release\itu_replay.exe --realtime --publisher mock --loop --duration 60 `
      --config config\default.yaml --replay testsixturesrm_circle.jsonl --log-level WARNING
  ```

  Result at P4.5: `stop=duration frames=1801 cmds=1772 events=0 dropped=0
  source_timeouts=0 wakeups=1945 estopped=false`, exit 0, wall 60.10 s.
- Stale-input log (review N3, fixed): while E-stopped / deadman released, SafetyLayer
  re-sends the held command with its original timestamp. `set_target` now re-arms the
  "publisher input is stale" warning only when the setpoint changed (timestamp or
  positions), so a hold logs once per hold episode instead of ~30/s. Python
  `publisher/base.py` still re-arms on every `set_target` (logs on every hold) —
  log-only divergence, Python unchanged. Test: `Publisher.StaleInputWarnsOncePerSetpoint`.
- `itu_replay`'s `g_stop` (`StopSignal`) is intentionally leaked (`*new`, never
  destroyed): the console handler thread may still use it after `main()` returns
  (review N4).


### 8.6 Sidecar IPC: IpcFrameSource + fake sidecar (P5.2)

Design: `docs/APP_LOOP_AND_IPC.md` §4 (+ §4.13 for what P5.2 pinned down).

- **Python** (`itu_sidecar/`, stdlib only): `connection.py` (`Session`: connect,
  HELLO → HELLO_ACK, rx thread draining the socket into a capacity-1 latest-wins
  `Inbox` — an overwritten frame gets an immediate `RESULT status:"dropped"` —,
  heartbeat thread every `heartbeat_ms` that also exits the process when nothing came
  from C++ for 2 s, inference loop on the caller thread; sends are serialised by one
  lock instead of a separate TxThread), `fake.py` (`FakeEngine`: answers the k-th FRAME
  with line k mod n of a replay JSONL → `ok` / `camera3d_model`, or of a RESULT JSONL
  used as templates; `Faults`), `__main__.py` (`python -m itu_sidecar --port N
  [--host 127.0.0.1] --fake-from F [--fault name[=v]]...`; token from env
  `ITU_SIDECAR_TOKEN`, popped after reading; SIGINT/SIGBREAK ignored; exit 0 graceful,
  1 lost/protocol, 2 usage, 3 handshake rejected, 4 C++ heartbeat lost, 13 injected
  crash). Real backends (`--config`) are P5.4.
- Fault flags: `crash_after=N hang_after=N slow_ms=M stale_after=N bad_magic_after=N
  seq_gap_after=N error_after=N result_error_after=N no_body_after=N nan_after=N
  bad_version bad_token exit_during_load no_ready no_heartbeat_during_load
  connect_delay_ms=M load_ms=M` (docstring of `itu_sidecar/fake.py`).
- **C++** `IpcFrameSource` (`include/itu/ipc_frame_source.hpp`,
  `src/ipc_frame_source.cpp`, lib `itu_ipc_source` → ws2_32, bcrypt): listen
  127.0.0.1:0 → spawn `<sidecar_cmd> --host 127.0.0.1 --port N` (Windows:
  `CreateProcessW` suspended, `CREATE_NEW_PROCESS_GROUP`, only NUL/stdout/stderr
  inherited via `PROC_THREAD_ATTRIBUTE_HANDLE_LIST`, own Job object with
  `KILL_ON_JOB_CLOSE`; POSIX fork/exec fallback is compile-only, never built here) →
  select()-based accept loop (≤ 8 pending connections, HELLO ≤ 64 KiB within
  `hello_timeout_s`; bad token / major → `HELLO_ACK{accepted:false}` + close; garbage
  / silent → closed; keeps accepting) → HELLO_ACK → Loading → READY → Ready.
  Threads: supervisor (accept, rx, heartbeat tx, watchdogs, process supervision), tx
  (FRAME when a frame is queued and `in_flight < max_in_flight`), optional synthetic
  capture (`capture_fps > 0`: gray `image_w × image_h` frames; there is no camera yet).
- State machine (`state()`, `session_id()` 1, 2, …):

  | From | Event | To | Session-loss handler (→ E-stop) |
  |---|---|---|---|
  | (start / respawn) | spawn | Connecting | — |
  | Connecting | valid HELLO → HELLO_ACK | Loading | — |
  | Loading | READY | Ready | — |
  | Connecting/Loading | process exits (crash, `exit_during_load`) | Lost | yes |
  | Connecting/Loading | READY deadline, no valid HELLO from our sidecar (stray clients' bad HELLOs are only counted) | Lost | **no** (nothing commanded) |
  | Connecting | READY deadline or process exit after a rejected HELLO **whose pid is our spawned process or in its job** (`Child::owns`) | Stopped | no (config bug, no respawn) |
  | Ready | EOF/RST, process exit, no HEARTBEAT for `heartbeat_timeout_s`, protocol error (magic, reserved, type, size, seq, JSON, RESULT for an unsent frame, duplicate READY), fatal ERROR, BYE, send failure/timeout | Lost | yes |
  | Lost | `request_respawn()` (operator reset edge in AppRunner) | Connecting | — |
  | any | `stop()` | Stopped | no |

  The handler runs first (E-stop latched before cleanup), then `state()` turns Lost
  **at once** (review N3; it used to wait for the process cleanup, up to ~6 s, during
  which a reset could not respawn). The cleanup (job kill: launcher **and** the
  interpreter pid from HELLO — a venv `python.exe` is a launcher; that pid is opened at
  HELLO and killed/waited too) follows on the supervisor thread; a `request_respawn()`
  meanwhile is queued (logged "queued until the previous sidecar is gone") and the new
  session is spawned only after the old job is empty. So a Lost source may briefly still
  have a dying sidecar. Pending connections (≤ 8): when full, the oldest one that has
  sent nothing is evicted (else the oldest); listen backlog 64 (review N4).
- New session (review N2): when the control thread sees `session_id()` change (before
  the next frame), `ControlPipeline::on_new_session` resets the keypoint smoother and
  the joint filter's per-joint references (the safety slew limiter still bounds the
  output from the held pose); the D8 hold pose and timer are kept. The calibration is
  carried over (logged) unless `AppConfig::recalibrate_on_new_session` (default false;
  no CLI flag yet). C++-only (Python TeleopStep has no sessions).
- `AppRunner` wiring: `FrameSource::set_session_loss_handler` →
  `trigger_estop("sidecar session lost: <reason>")`; on a reset press edge it calls
  `reset_estop()` and, if the source is Lost, `request_respawn()` (also when the reset
  was refused because the deadman is held: the new session comes up E-stopped). No
  automatic respawn. Interaction with D8 (P5.3 territory): while Lost the D8 rule keeps
  running, so a reset more than `source_estop_s` after the last usable frame is
  re-latched ("source lost") on the next wake-up until frames flow again; the
  respawn tests use a large `source_estop_s`.
- RESULT → `FrameItem`: since P5.5 every `ok` RESULT goes through
  `result_to_keypoint_frame` (trust-boundary sanitising, §8.8) and the per-session
  `SkeletonAssembler`; `no_body` / `error` → `no_body`; `dropped` → credit only.
  Timestamp = our capture time of that frame_id. (P5.2 mapped only `camera3d_model`
  1:1 via `camera3d_body_to_frame`, which the 3D kinds still use for sanitising.)
- Config (all optional; none are in `config/*.yaml` yet): `ipc.ready_timeout_s` (60),
  `ipc.heartbeat_timeout_s` (1.0), `ipc.heartbeat_ms` (200), `ipc.max_in_flight` (2),
  `ipc.max_result_age_s` (0.100, provisional until P5.7), `ipc.max_keypoint_abs_m`
  (10.0), `ipc.max_hand_rel_m` (0.3, P5.5); image size / fps from
  `camera.color_resolution` / `camera.fps`. `IpcSourceConfig` also has
  `hello_timeout_s` 5, `drain_s` 0.5, `exit_wait_s` 2, `send_timeout_s` 0.5 (code only).
- Stats (`IpcFrameSource::stats()`): sessions, frames_submitted, drop_tx, frames_sent,
  results (ok / no_body / error / dropped), delivered, stale, late, nonfinite_keypoints,
  out_of_range_keypoints, clamped_confidences, unsupported_kind, rejected_hellos, heartbeats_rx, in_flight, max_in_flight_seen,
  last_loss_reason. A ≥ 50 % stale share over 1 s logs "sidecar too slow: p95 infer …".
- **App**: `itu_replay --realtime --source ipc --sidecar-cmd "<python> -m itu_sidecar
  --fake-from tests/fixtures/arm_circle.jsonl" --config config/default.yaml
  [--sidecar-cwd DIR] [--publisher mock|udp|mujoco] [--duration S]` (no `--replay`, no
  `--loop` / `--deadman-script`; no operator input, so no respawn in this app). Summary
  line `realtime: source=ipc stop=… cmds=… estopped=… session=… state=… sent=… results=…
  dropped_results=… stale=… drop_tx=… rejected=… loss="…"`. Exit 4 = handshake rejected
  (bad token / major) — the design's "exit code 3" was already taken by control errors.
  A separate `itu_teleop` stays P6 (device capture).
- Tests: pytest `tests/test_sidecar_fake.py` (engine, faults, inbox) and
  `tests/test_sidecar_session.py` (the real sidecar process against a Python stand-in
  server: handshake/READY/BYE, loading→ready heartbeats, inbox overwrite → exactly one
  RESULT per FRAME, rejected ACK → exit 3, C++-silent → exit 4 in 1.5–3.5 s, EOF → 1,
  every wire fault). gtest `IpcFaults.*` / `IpcApp.*` (`tests/test_ipc_faults.cpp`;
  Python = `ITU_E2E_PYTHON`, compiled in as `ITU_IPC_PYTHON`; no Python → FAIL under
  ctest, SKIP when run by hand) — every fault row with state, handler (E-stop) or not,
  detection bound, no auto-respawn, and both pids gone after every session; stray
  clients (bad token, silent, garbage) before the real sidecar; credits under a 5 s
  ~1 kHz flood with `dropped` RESULTs → `in_flight` back to 0 and results == frames sent;
  drop-oldest capture→tx; stale discard; respawn only on request; AppRunner: cmd stage
  reached, E-stop on crash / hang / protocol error, reset with deadman held → refused but
  respawned (still E-stopped), release + reset → cleared, new session, cmds again;
  bad token → run ends `end_of_source`, no E-stop. ctest `app.ipc_fake_sidecar` (3 s,
  cmds > 0, no E-stop) and `app.ipc_bad_token_exit4`.
- Host-only verification (dev PC, no robot/camera/GPU): the fault tests ran ×10
  (`--gtest_repeat=10`) green. The 5 s flood replaces the §7 "10 s flood" to keep ctest
  time down.

### 8.7 Fault → safety in lockstep (P5.3)

- `tests/test_fault_safety.cpp` (`FaultSafety.*`): the real `AppRunner` control loop
  driven on a `VirtualClock` — `AppConfig::manual_step` (no control thread, no
  safety watchdog thread; `AppRunner::step()` = one control wake-up, the same
  `wakeup()` the thread runs; the test ticks `safety().watchdog_tick()` after each)
  and `AppConfig::clock` (SafetyLayer + loop `now`; empty = perf counter, production
  unchanged). Either hook with a NON-sim publisher → the constructor throws
  `std::invalid_argument` (`FaultSafety.TestHooksRefusedForNonSimPublisher`). `SimIpcSource` (test-only `FrameSource`) plays an IPC timeline: 30 fps
  captures, RESULT arrival = capture + latency(capture) (in order), the
  `IpcFrameSource` stale rule (> `max_result_age_s` 0.1 s → discarded), session loss
  (handler → E-stop, then `Lost`), `request_respawn` → READY after 0.3 s (session + 1),
  scripted operator events. No processes, fully deterministic. Assertions on the
  `CapturePublisher` history + per-wake-up `SafetyLayer::debug_state()`:
  - `StaleResultsRampThenEstop`: results 250 ms late from capture 3.0 s → conf-0 from
    t + 66.7 ms (t = last usable frame; ±1 µs), ramp from conf-0 + 0.5 s (≤ 1 wake-up),
    E-stop("source lost") at t + 3.0 s (±1 µs); output converges on the held pose in
    grace, moves monotonically to `safe_pose` during the ramp, frozen after the E-stop.
  - `StaleRecoveryBeforeEstopResumesSlewLimited`: stale 3.0–4.5 s → ramp, then fresh
    again (the first fresh RESULT waits behind the late backlog) → auto resume, no
    E-stop; the tracked target is > v·dt away and the limiter is binding.
  - `CrashEstopsAtOnceResetRespawnNeedsDeadman`: crash at 3.0 s → E-stop at 3.0 s;
    reset with deadman held → refused, respawn requested anyway (§4.13), session 2
    READY still E-stopped; release + reset → cleared, no second respawn; frames flow
    but nothing moves until the deadman press at 5.5 s; one "new source session:
    smoother/filter reset" log; resume slew-bounded from the held pose.
  - Every test: `|Δq| ≤ max_output_velocity · min(dt, cycle_dt · watchdog_factor)` over
    every consecutive pair of the history.
- **Bug found and fixed** (C++ live loop only): `ControlPipeline::next_source_deadline`
  returned `last_usable + limit`, but `on_source_timeout` tests `now − last_usable ≥
  limit`; in floating point that can be false at exactly that time, so the wake-up at
  the deadline missed it and the next came one cycle later — the D8 E-stop fired
  33 ms late (3.033 s). The deadline is now the first double for which the predicate
  holds (`nextafter` loop). `on_source_timeout` itself is unchanged (Python parity;
  the lockstep E2E path does not use the deadline).
- Spec wording vs behaviour: §7 P5.3 (b) says "release, reset → respawn"; the
  implemented (and §4.13-documented) rule requests the respawn already on the refused
  reset, and the second reset only clears the latch. The test pins the documented rule.

### 8.8 SkeletonAssembler (P5.5)

- `include/itu/keypoint_frame.hpp`: `BodyKind {Pixel2D, World3DHip, Camera3DModel}`,
  `HandSide`, `HandObservation {side, landmarks: MediaPipe index → wrist-relative m,
  confidence}`, `KeypointFrame {frame_id, capture_ts, body_kind, body, body_conf,
  image_w/h, wrist_image_xy[2], hands}`.
- `include/itu/skeleton_assembler.hpp`, `src/skeleton_assembler.cpp` (itu_core):
  - `pixel2d` = `RTMPoseBodyBackend.lift`: score < min_visibility / no depth / no
    deprojector / `round()` (banker's) outside the image → [0,0,0], conf 0; depth =
    `RobustDepthLifter` or (lift disabled) `median_depth_3x3 · depth_scale` in (0,
    depth_max]; `deproject(px, py, d)`; then temporal median → segment gate → bone
    stabilizer. All disabled (`AssemblerConfig::mediapipe()`) = MediaPipe's non-world
    path. `median_depth_3x3` is the new port (`_median_depth_3x3`; np.median
    even-count mean).
  - `world3d_hip`: copied (the sidecar already gated it). `camera3d_model` (HMR2):
    copied, the model neck kept (synthesised only when absent).
  - neck = mid-shoulders (conf min), torso = mid(neck, mid-hip) (conf min); a sent
    neck/torso is ignored (§4.5; HMR2 neck excepted). Hand merge as
    `_inject_hand_keypoints` (skip if `{side}_wrist` absent or ‖wrist‖ < 1e-6;
    landmarks 0/5/9/17; a later hand of the same side overwrites). **C++-only
    divergence:** a non-finite body wrist (NaN after IPC sanitising, conf 0) is also
    skipped — Python would merge NaN hand keys with the hand's confidence and inflate
    `mean_confidence`. Golden wrists are finite (rejected = [0,0,0]), so parity holds
    (`Assembler.HandNotMergedOntoNonFiniteWrist`).
  - `AssemblerConfig::from_yaml(cfg, body_backend)`: `tracker.pose.min_visibility`,
    `tracker.realsense.{depth_max_m, depth_lift}` with Python dict semantics
    (present-but-null key → falsy, `int()` truncation); backend "rtmpose" → robust
    path, anything else → MediaPipe path; empty → `tracker.realsense.body_backend`.
  - `Deprojector` = `std::function(px, py, depth_m)`; `pinhole_deprojector` is the
    `rs2_deproject_pixel_to_point` formula for `RS2_DISTORTION_NONE` in double
    (librealsense computes in float32 — the device layer should inject the real one).
- Golden: `gen_golden.py::gen_assembler` → `assembler.json` (≈ 690 KB; depth images as
  hex strings). It runs the real `RTMPoseBodyBackend.detect()` with a stand-in rtmlib
  model (`_body`) and a `RealSenseTracker` built without a device (stand-in hand
  backend) calling `_inject_hand_keypoints` as `_process_one` does — no Python edits.
  Cases: default depth_lift, custom params, legacy 3x3 (= MediaPipe); low scores,
  out-of-image and .5-tie pixels, depth spike, depth hole, a no-depth frame, a rejected
  wrist (hand skipped), a duplicate same-side hand, the non-merged landmark 8; plus 36
  direct `median_depth_3x3` cases. `test_assembler` (`Assembler.*`) matches at 1e-9
  (median exact), plus unit tests for the 3D kinds, rejection paths and config rules.
  `detect()` was used instead of `lift()` so the generator works before and after the
  `detect_2d` split (detect = lift ∘ detect_2d, pinned unchanged by P5.4).
- IPC wiring (`IpcFrameSource`): one assembler per session, built at HELLO
  (`AssemblerConfig::from_yaml(IpcSourceConfig::assembler_cfg, HELLO body_backend)`;
  `ipc_source_config_from_yaml` stores the whole config), so a respawn starts with
  fresh lift/filter state like a fresh Python backend. `result_to_keypoint_frame`
  sanitises: 3D kinds as before (non-finite / > `max_keypoint_abs_m` → NaN, conf 0);
  pixel2d non-finite u/v → conf 0; confidences clamped to [0, 1] (**divergence**:
  Python keeps RTMPose scores > 1 — revisit with P5.6 data); a hand with a
  non-finite landmark or confidence, or a wrist-relative landmark component >
  `ipc.max_hand_rel_m` (default 0.3 m, finite > 0), is dropped (`stats.dropped_hands`;
  `IpcSanitize.HandLandmarkBoundIsWristRelative`).
  Depth hook for the device layer (P6): `submit_frame(w, h, rgb, stride,
  std::shared_ptr<const DepthImage>)` (kept for the 8 newest sent frames, looked up by
  frame_id) + `IpcSourceConfig::deproject` / `depth_scale`. **Today nothing supplies
  depth** (synthetic RGB capture only): a pixel2d RESULT → `no_body`, `stats.no_depth`,
  warning ≤ 1/s "pixel2d body in frame N needs its depth image (device layer, P6)".
  An assembler refusal (depth size ≠ sent frame) → `no_body`, `stats.unsupported_kind`.
  Tests: `IpcSanitize.Pixel2DAndHandsAreSanitisedIntoAKeypointFrame`,
  `IpcFaults.Pixel2DWithoutDepthIsNoBody`, `IpcFaults.Pixel2DWithDepthIsLiftedAndAssembled`
  (fake sidecar with RESULT templates + submitted depth), `IpcFaults.World3DHipIsAssembled`.
  `camera3d_model` from the fake now gets its torso recomputed (P5.2 passed the
  replay's torso through).

### 8.9 Mode N: numerical IK + safety (P6 slice, lockstep only)

- Python reference: `TeleopStep(cfg, safety, cycle_dt, mode="numik")`
  (`core/teleop_step.py`; Mode A is the default and unchanged — pre-refactor golden
  `--check` OK). Composition = `app/sim_teleop.py --ik numeric` **plus safety**:
  smoother → `align_to_torso` → per arm (`right`, then `left`; arms missing from
  `robot.arms` skipped) `RobotModel.solve_arm` → non-finite check → filter →
  `safety.update`. No calibration and no `output_gain` (sim_teleop has neither on the
  numeric path). Robot model = `RobotModel(cfg["robot"])` (`config/ubp.yaml` via
  `robot.yaml` + `joint_limit.yaml`; `default.yaml` has no `robot:` → KeyError /
  `runtime_error`); `robot.model_path` is cwd-relative on both sides (as sim_teleop).
- **Warm start, explicit:** sim_teleop wrote the FILTERED angles back to `qpos` and
  the next IK started there. Now, before each frame's IK, every arm joint's qpos =
  the last filtered value (union of all filtered commands, canonical names), else
  model `qpos0`, then `mj_forward` (Python `TeleopStep._seed_ik`, C++
  `RobotModel::set_seed` via `ArmIkSolver::set_seed`). Whatever a solve left in
  qpos on a non-`cmd` frame is discarded, so a `nan_hold` cannot poison the next warm
  start. `solve_arm` still overrides the elbow with its flex-angle seed (unchanged).
- Stages: `cmd`; `nan_hold` = a non-finite shoulder/elbow/wrist keypoint of either
  arm (checked **before** the solver: MuJoCo never sees NaN; the target-step limiter
  state is not touched) or a non-finite IK result; `no_arms` = torso aligned but no arm
  solvable (keypoint absent, all-zero = sim_teleop `_valid`, or a degenerate direction →
  `solve_arm` None); `align_err` / `no_body` as Mode A. `no_arms` is **NOT usable**
  (hw-safety F1: as `retarget_err` it refreshed `last_usable_t`, so a long arm occlusion
  held the pose forever and auto-resumed); `nan_hold` is not usable either.
  **D8 hold pose (F2, both modes):** `last_filtered` is the per-joint union of every
  filtered command (`TeleopStep._remember_filtered` / `ControlPipeline::remember_filtered`),
  so an arm missing from the last cmd still gets conf-0 updates and ramps to safe_pose.
  F3 (doc only): `velocity_violation_factor: 50` in `config/filter.yaml` (ubp) and
  `loose_visibility.yaml` effectively disables the filter's velocity-violation drop
  (400 rad/s); see `docs/APP_LOOP_AND_IPC.md` §5.5. **IK failure:** core/numik.py has no failure signal — on
  non-convergence it returns the last DLS iterate clamped to the joint limits (finite
  for finite input); Mode N forwards it like any result (pinned by
  `test_ik_nonconvergence_is_best_effort_and_finite`, max_iters=1).
- C++: `ArmIkSolver` (`include/itu/arm_ik_solver.hpp`: `has_arm`, `set_seed`,
  `solve_arm`) keeps `itu_app` free of MuJoCo; `RobotModel` implements it (itu_numik)
  and gains `robot_config_from_yaml(cfg["robot"])`. `ControlPipeline(cfg, safety,
  cycle_dt, ik_solver)` / `(config, calls, ik_solver)`: null = Mode A.
  `ReplayRunOptions::ik_solver`; `itu_replay --lockstep --mode numik` (only with
  ITU_BUILD_NUMIK; `--realtime --mode numik` is refused — live Mode N is P6 proper).
  `on_new_session` keeps the IK seed (last commanded pose).
- E2E: `run_reference.py --mode numik`, `run_e2e.py --mode numik` (ubp.yaml,
  `compare.py --tol 1e-6`; stage / estopped / ramping / source_lost exact); ctest
  `e2e.numik.{arm_circle,tpose,hands_wave,conf_dropout,gap,operator,nan_frame,align_fail}`
  when ITU_BUILD_NUMIK (the Python interpreter then also needs `mujoco`, same version
  as the SDK — 3.9.0 here). Max differences seen: ≤ 1.44e-15 (arm_circle, tpose,
  hands_wave), ≤ 1.13e-12 (others), mean_conf exact; never byte-identical (DLS linear
  solve: LAPACK vs Eigen).
- Tests: `tests/test_teleop_step_numik.py` (incl. sustained occlusion → conf-0 / ramp /
  E-stop at 3 s, one-arm-then-loss → both arms at safe_pose, Mode A union);
  `ControlPipelineNumik.*` (fake solver, no MuJoCo; same F1/F2 cases, one on the real
  SafetyLayer) and `RobotModelSeed.*` (real model, ITU_HAVE_NUMIK) in
  `tests/test_control_pipeline_numik.cpp`.
- Not done: Mode N in `AppRunner` / `itu_teleop` (live), hand/wrist/neck joints (the
  IK drives 4 joints per arm only; the other safe_pose joints are never commanded in
  Mode N). **Robot use requires hw-safety-reviewer + bench → canary.**

### 8.10 Human operator keyboard: Win32HotkeyBackend (`--hotkey win32`)

- `Win32HotkeyBackend` (`include/itu/win32_hotkey.hpp`, `src/win32_hotkey.cpp`, lib
  `itu_app`, links `user32`) implements `HotkeyBackend` for a **human** operator. A poll
  thread (`safety.hotkey_poll_hz`, default 200 Hz, range [20, 1000]) reads three keys
  through an **injected** key-state function (production `win32_key_state()` =
  `GetAsyncKeyState(vk) & 0x8000`; tests a fake: no test reads or writes the real
  keyboard, nothing ever sends key presses) and publishes atomics; `is_pressed()` is
  lock-free (it runs under SafetyLayer's mutex).
- Keys (Python names, case-insensitive): `safety.deadman.key` (space),
  `safety.estop_key` (esc), `safety.reset_key` (r; the key `app/main.py` reads).
  Mapping (`hotkey_vk_from_name`, pynput names -> Windows VK, checked against
  winuser.h by `static_assert`): `a`-`z`, `0`-`9`, `space esc enter tab backspace`,
  `shift[_l|_r] ctrl[_l|_r] alt[_l|_r]`, `f1`-`f12`, `up down left right home end
  page_up page_down insert delete`. Unknown names, two equal / overlapping keys
  (`shift` vs `shift_l`), `poll_hz` or `hotkey_stale_s` out of range ->
  `std::invalid_argument` in the AppRunner constructor -> `itu_replay` exit 2
  (ctest `app.hotkey_unknown_key_exit2`, `app.hotkey_duplicate_key_exit2`; configs in
  `tests/configs/`; they fail before any key is read).
- Semantics: **deadman = level** (held while down and focused); it counts only after a
  physical release was seen **while focused**, and any loss of focus disarms it (a key
  held or stuck at start, held while unfocused, or held across a focus change must be
  released and pressed again in focus; C++-only, Python has no arming). **estop = press edge** -> `trigger_estop("estop hotkey")` at
  once from the poll thread; the level is also visible to `SafetyLayer::update`
  (`check_estop_key`) and an unread edge is kept, so a tap shorter than a control cycle
  is not lost. **reset = a raw key transition released -> pressed seen while focused**
  (prev tracked on the raw key: held at start, or focus regained with it held, is not
  an edge), stamped with two times: `pressed_at` (the poll that saw it pressed) and
  `released_at` (the previous poll, the last time it was seen released) -> on the
  control thread, every wake-up: the edge is discarded (Warn, "press it again") when
  `pressed_at` is older than 2 control cycles, or when `released_at` is older than the
  current latch — so an estop + reset in the same poll, or any latch landing inside
  the poll window that saw the press, refuses the reset (`SafetyLayer::reset_estop_pressed_at(t)`, C++-only: the
  latch-time check and the clear happen under one lock; `estop_latched_at()` exposes
  the latch time); otherwise the reset goes ahead like `reset_estop()` (a human may clear ANY latch, fault latches included,
  unlike scripted resets on non-sim publishers; refused while the deadman is held) and
  `request_respawn()` when the source is Lost (same rule as the sim scripted reset,
  §4.13). Log lines as in `app/main.py` (`E-stop reset by operator (r); press the
  deadman to resume` / `E-stop reset refused (r): release the deadman, then retry`).
- Focus: deadman and reset count only while `GetForegroundWindow()` is this console
  (`GetConsoleWindow()`, or its root owner / owner window): alt-tab drops the deadman.
  **The estop key counts regardless of our focus**, i.e. also while another normal
  window on the same desktop has it. It does **not** count on the secure desktop (UAC
  prompt, Ctrl+Alt+Del, lock screen) or, by UIPI, while an elevated window is in the
  foreground and this process is not elevated: `GetAsyncKeyState` then reads every
  key as up, so the estop is missed — but the deadman reads released too (fail-closed,
  SafetyLayer holds). `--hotkey-any-window` (sim only) makes deadman/reset count in
  whatever normal window has the focus. A Warn is logged on each loss of focus.
- Non-sim publishers (hardware-safety gate; each refusal is `std::invalid_argument` in
  the AppRunner constructor -> `itu_replay` exit 2, before any key is read):
  - The console must be a **classic conhost window** (`win32_console_is_conhost()`:
    `GetConsoleWindow()` non-null, `IsWindowVisible`, no `GW_OWNER`, top-level
    (`GetAncestor(GA_PARENT) == GetDesktopWindow()`), class `ConsoleWindowClass`), and
    the focus check is exact: `GetForegroundWindow() == GetConsoleWindow()` (no
    owner / root-owner match, which sim keeps). Windows Terminal / VS Code / ssh run a ConPTY pseudo console
    whose window is a hidden stand-in, and a terminal's tabs/panes share one top-level
    window, so "our console has the focus" cannot be established. Start it in conhost:
    `conhost.exe build\ninja-release\itu_replay.exe --realtime ...` (or set the Windows
    default terminal to "Windows Console Host"). Sim publishers keep the old behaviour.
  - `--hotkey-any-window` is refused.
  - `safety.hotkey_stale_s` must be <= min(0.25 s, cycle_dt × watchdog_factor)
    (0.133 s with default.yaml; default 0.1 s).
  - A Remote Desktop session (`GetSystemMetrics(SM_REMOTESESSION) != 0`) is refused at
    start, and re-checked on **every poll** (`Win32HotkeyConfig::remote_session`): an
    RDP session that starts later -> permanent fault `E-stop("hotkey error: remote
    session")` (a throwing check is a fault too). `WTSRegisterSessionNotification`
    would add event-driven detection; not done (needs a message window).
  - Both environment checks are injectable (`AppConfig::hotkey_console_is_conhost` /
    `hotkey_remote_session`), but on Windows the REAL checks always run and a hook can
    only ADD a refusal (`nonsim_hotkey_env_refusal`: remote = real || hook, conhost =
    real && hook). Tests that need acceptance (`NonSimAcceptsAConhostConsole`, the
    0.12 s case of `NonSimCapsTheStaleTimeout`,
    `Win32SatisfiesTheNonSimDeadmanRequirement`) GTEST_SKIP unless the real checks
    pass — under ctest they normally skip.
  - **No remote-control tools on the robot PC** (TeamViewer, AnyDesk, VNC, RDP
    shadowing, Chrome Remote Desktop): they inject input that `GetAsyncKeyState` cannot
    tell from a physical key, and only a Remote Desktop session is detected.
  - Not detectable: input injected by software (`SendInput`, AutoHotkey, remote-control
    tools) looks exactly like a physical key to `GetAsyncKeyState`. A `WH_KEYBOARD_LL`
    hook (which sees `LLKHF_INJECTED`) is the future option if that matters.
- Clock: AppRunner passes its own clock to SafetyLayer (one source for the loop, the
  hotkey stamps and the latch time). `SafetyLayer::reset_estop*` now logs refusals
  after releasing its mutex.
- Shutdown note: `SafetyLayer::stop()` stops the publisher before the hotkey, so an
  estop key edge in that window calls `Publisher::on_estop()` concurrently with or after
  `publisher.stop()`; drivers must tolerate that (documented on `Publisher::on_estop`;
  the only override today, CapturePublisher, does).
- Fail-closed: a throwing key-state / focus function -> permanent fault: deadman reads
  released, estop pressed, `trigger_estop("hotkey error: <what>")`, the poll thread
  ends (restart the app; the dead thread cannot deliver a reset edge). No completed poll
  for > `safety.hotkey_stale_s` (default 0.1 s, >= 3 poll periods, <= 5 s) -> deadman
  reads released at once (SafetyLayer holds), and the control thread latches
  `E-stop("hotkey stalled")` on its next wake-up (a pending reset edge is dropped);
  resettable once polling is fresh again. Control thread dead too -> the safety
  watchdog thread's E-stop("watchdog").
- AppRunner: `AppConfig::hotkey = HotkeyKind::Win32` (+ `hotkey_any_window`) creates it
  instead of the ScriptedHotkey; the deadman is then required for every publisher and
  satisfies the non-sim requirement (no `--allow-no-deadman`). Source `deadman`/`reset`
  events are rejected (`rejected_events`, one warning); scripted `estop` presses still
  latch. Shutdown: `safety.stop()` joins the poll thread (step 3, after
  `publisher.stop()`); a failed `start()` and `~AppRunner` stop it again before
  `safety_` (its handler's target) is destroyed. Test hooks `hotkey_key_state` /
  `hotkey_focus` (fake keyboard; with `manual_step` the poll thread is off and the test
  calls `human_hotkey()->poll_once()`) are refused for non-sim publishers, like
  `manual_step`. Off Windows without a fake -> `std::invalid_argument`.
- `itu_replay --realtime [--source replay|ipc] --hotkey win32 [--hotkey-any-window]`
  (default `--hotkey scripted` = the §8.5 rules; `--hotkey-any-window` sim only). Off
  Windows `--hotkey win32` is a usage error (exit 2). Summary lines gain `hotkey=scripted|win32`.
- Tests (`tests/test_win32_hotkey.cpp`, fake keys only): `Win32HotkeyKeys.*` (mapping,
  unknown names, duplicate / overlapping keys, poll_hz / stale_s range),
  `Win32Hotkey.*` (deadman level + arming, estop edge once + tap not lost, estop held at
  start latches, reset edge, focus gates deadman/reset but not estop, stale ->
  fail-closed -> recovers, exception -> permanent fault), `Win32HotkeyThread.*` (poll +
  stop joins, destructor joins, blocked key read -> fail-closed within stale_s,
  exception ends the thread), `AppRunnerHuman.*` (manual_step: deadman gates commands,
  estop latch + reset refused while held, human reset clears a fault latch + respawns,
  stall -> E-stop("hotkey stalled") -> reset after recovery, key error -> E-stop the
  keyboard cannot reset, scripted deadman/reset ignored + scripted estop applied, fake
  keys refused for udp, Win32 satisfies the udp deadman requirement (construction
  only), bad key names -> invalid_argument), `AppRunnerHumanThreaded.*` (estop key from
  the poll thread < 0.1 s, ordered shutdown joins it, destructor without stop, failed
  start stops it), gate fixes `Win32HotkeyGate.*` (deadman held across focus regain /
  unfocused at start -> not held until re-pressed; focus regain with reset held is not
  an edge; edge stamped with the poll time), `AppRunnerHumanGate.*` (stale reset edge
  and an edge older than the latch are discarded; non-sim: conhost accepted, non-conhost
  / any-window / stale_s above the cap / remote session refused, sim unaffected),
  `SafetyLatchTime.*`; ctest `app.hotkey_nonsim_stale_exit2`,
  `app.hotkey_nonsim_any_window_exit2` (udp to 127.0.0.1, refused before the console
  check).
- Not verified: the real `GetAsyncKeyState` / foreground path with a person at the
  keyboard (no test touches the desktop); the conhost detection (`ConsoleWindowClass`,
  visible, unowned) and the claim that a ConPTY window fails it are from memory of
  Windows behaviour, not measured here. Bench check before use: `itu_replay --realtime --publisher mock
  --hotkey win32 --loop --config config\default.yaml --replay
  tests\fixtures\arm_circle.jsonl --log-level WARNING`, then hold space / tap esc /
  release / tap r and watch the log; repeat in conhost and in Windows Terminal, and with
  the window unfocused; then confirm `--publisher udp --udp-host 127.0.0.1 --hotkey
  win32` is accepted in conhost and refused (exit 2) in Windows Terminal and over RDP. **Robot use requires hw-safety-reviewer + bench -> canary; the
  software E-stop is not a hardware E-stop (D10).**

## 9. Pose math / IK conventions (aligner, retarget, numik)

- **Torso frame T** (`core/aligner.py`, `src/aligner.cpp`): +x operator right, +y up,
  +z operator FORWARD. Left-handed on purpose: the proper torso basis (right, up, back)
  mirrored z -> -z, because both repo models' r_ arms are chirally left arms.
  `AlignedFrame.rotation` stays proper; rpy is relative to a neutral operator facing a
  level camera (yaw + = turned left, pitch + = forward lean).
- **Mode A** (`retarget.cpp`): exact per-model decomposition from the `KINEMATICS`
  joint-axis tables (`ubp` default = publisher target, `upperbody_sim`). Continuity with
  the previous command (`prev` = last filtered, gain divided out): shoulder branch
  (pitch, roll) / (pitch+π, …) nearest the previous with hysteresis, nearest
  representative (bounded ±(π+π/4)), singularity cones (hold <= 0.05, exact >= 0.12)
  where pitch / shoulder yaw are held at the previous value. Wrist yaw wraps at the
  unreachable palm-lateral direction. Unmeasured joints (no hand, failed arm) are
  omitted; FilterAndLimiter holds every joint ever output.
- **Arm-coordinated limiting**: FilterAndLimiter and SafetyLayer scale each arm's
  (shoulder pitch/roll/yaw, elbow) step as a unit (`arm_groups()`); no joint exceeds its
  own cap. ubp's forward is -x_ubp (elbow-flex side): forward reach = pitch -π/2.
- **Joint limits**: `load_config` sets `robot.joint_limits` = filter soft limits ∩ IK-only
  tightening (one source of truth). Numik pos_tol 0.5 mm / 32 iters; `last_status`
  converged / stationary (closest reachable) / max_iters.
- **Guards**: a publisher whose robot is not the command's model is refused (Mode A
  kinematics / Mode N robot.model_path; hardware kinds pinned to ubp) — itu_replay exit 2,
  AppRunner throws. Dynamixel `joint_directions` table (placeholder, NOT bench-validated).
- **Open / unvalidated on hardware**: real UBP joint directions and zero offsets; wrist-yaw
  zero (palm forward) vs. the robot hand's real zero; HMR2 joint ordering.
- **Bench checklist additions (hw-safety re-review #3)**: slow T-pose pole crossing
  (arm sideways along the shoulder-pitch axis, elbow bent): expect shoulder pitch and yaw
  to counter-rotate (host probe rr3/pole.py: ~155–170° joint path each, ~15° more than
  before re-review #3; hand within 6.8 cm) — accepted kinematic limitation, CRITERIA.md
  decision 12 addendum.
  Operator HOLD: after `operator_reacquired` or a source / lock loss >=
  `safety.hold_after_loss_s` (0.5 s) the robot holds until a deadman release -> press;
  a saturated shoulder branch (arm over the top past the roll limit) recovers on the
  same edge or by passing the branch junction. Deadman press / E-stop reset / first
  command accelerate at <= 30 rad/s^2 (`filter.max_acceleration_rad_s2`, also the
  safety slew stage).
