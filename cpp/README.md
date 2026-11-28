# imitation_upper (C++) — RealSense D435i upper-body teleoperation

A C++ port of the Python implementation (`../`). **Boundary principle**:
everything portable goes to C++; only the neural-net forward pass
(RTMPose/MediaPipe/HMR2/HaMeR) stays in a Python sidecar.

```
C++ (this directory)                       Python sidecar (../python_sidecar)
  RealSense capture (librealsense)           RGB → 2D pixel keypoints + score
  depth_lift · aligner · retarget · numik      (RTMPose / MediaPipe / HMR2 / HaMeR)
  filter · safety · publishers
```

## Build (CMake + Ninja)

Required tools:
- CMake ≥ 3.24, **Ninja**
- MSVC (Visual Studio 2022 Build Tools) — Windows
- vcpkg (manifest mode)

```powershell
# bootstrap vcpkg (once)
git clone https://github.com/microsoft/vcpkg $env:USERPROFILE\vcpkg
& "$env:USERPROFILE\vcpkg\bootstrap-vcpkg.bat"
$env:VCPKG_ROOT = "$env:USERPROFILE\vcpkg"

# configure + build (Ninja)
cmake --preset ninja-release
cmake --build --preset ninja-release

# test
ctest --preset ninja-release --output-on-failure
```

## Dependency sources

| Library | Source | Use |
|---|---|---|
| Eigen3 | vcpkg `eigen3` | linear algebra (replaces numpy) |
| yaml-cpp | vcpkg `yaml-cpp` | config loading (replaces pyyaml) |
| nlohmann-json | vcpkg `nlohmann-json` | golden-test data I/O |
| GoogleTest | vcpkg `gtest` | unit / golden tests |
| OpenCV | vcpkg `opencv4` | image processing / visualization |
| librealsense2 | vcpkg `realsense2` | D435i color/depth/IMU |
| Bullet | vcpkg `bullet3` | sim publisher (optional) |
| ONNX Runtime | **manual** (vcpkg support is thin) — onnxruntime-gpu release | RTMPose C++ inference (later) |
| MuJoCo | **manual** (official release zip) | numIK backbone (later) |
| DynamixelSDK | **manual** (git submodule) | real-robot servos (later) |

MuJoCo / ONNXRuntime / DynamixelSDK are absent or thin in vcpkg, so they are
located via `cmake/Find*.cmake` + environment variables (`MUJOCO_DIR`,
`ONNXRUNTIME_DIR`). Those modules (numik / rtmpose / dynamixel) are behind
optional build flags, so the pure-algorithm core builds and tests with only the
vcpkg base packages above.

## Golden tests (C++ == Python numeric equality)

The Python reference output is dumped to JSON (committed under
`tests/golden/data/`, with `manifest.json` recording generator versions + hashes)
and the C++ tests assert they match. Missing golden data fails under ctest.

```powershell
# verify the committed golden data still matches the Python reference (venv)
python tools\golden\gen_golden.py --check

# regenerate only intentionally (reference change / dependency bump; say why in the commit)
python tools\golden\gen_golden.py        # -> tests/golden/data/*.json + manifest.json

# C++ tests read that JSON and compare
ctest --preset ninja-release
```

## Progress

- [x] build scaffolding (CMake/Ninja/vcpkg)
- [x] core pure algorithm (types/config/filter/gravity/aligner/depth_lift/retarget/safety) + golden tests
- [x] numIK + robot_model (MuJoCo C API) + golden test (`-DITU_BUILD_NUMIK=ON -DMUJOCO_DIR=<sdk>`)
- [x] publishers — interpolating base + mock + udp + Dynamixel rad→unit + MuJoCo (headless) + golden tests
- [ ] remaining publishers — Dynamixel SDK driver, PyBullet, MuJoCo GLFW viewer (device/app phase)
- [ ] device layer (librealsense capture / OpenCV) + Python sidecar (RTMPose ONNX)
- [ ] app main loop
