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
retarget, numIK, filter, safety, publishers. The C++/Python seam is at the **2D
keypoint level** (narrowest Python surface).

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
| (next) | golden data committed + manifest / `--check`; missing golden fails under ctest; sequence goldens for depth_lift, filter pipeline, KeypointSmoother, retarget hands + calibration, gravity, publisher timing |

Done + verified (**ctest 98/98 green**, NUMIK + MuJoCo build, VS2022 Build Tools):
- [x] types, config (yaml-cpp), mathutil (numpy-faithful), filter (OneEuro +
      limiter), gravity, aligner, depth_lift, retarget, safety
- [x] numik (DLS IK) + robot_model (MuJoCo C API)
- [x] publishers: InterpolatingPublisherBase, MockPublisher, UdpPublisher,
      Dynamixel rad→unit, headless MuJoCoPublisher

Tolerances: 1e-9 for closed-form modules, 1e-6 for numik (iterative DLS).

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

1. Remaining publishers: Dynamixel SDK driver (gated `ITU_BUILD_DYNAMIXEL`),
   PyBullet, MuJoCo GLFW viewer.
2. **Device layer**: librealsense2 capture (color/depth/IMU + deproject) + OpenCV
   viz. Wraps a `cv::Mat` depth into `DepthImageView` (already defined).
3. **Python sidecar + IPC**: the only Python that remains. Design the RGB→2D
   keypoint protocol (recommend shared-memory or local socket; sidecar process so
   a GPU/ML crash can't kill the C++ main). Sidecar reuses the existing
   `tracker/rtmpose_body_backend.py` etc.
4. **App main loop**: tracker → aligner → IK → filter → safety → publisher
   orchestration (mirror `app/sim_teleop.py` / `app/main.py`).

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
├── tests/                # GoogleTest + golden tests; golden/data/*.json + manifest.json (committed)
└── tools/golden/gen_golden.py   # venv: regenerate golden data, or `--check` for drift
```
