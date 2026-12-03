cmake_minimum_required(VERSION 3.24)
project(imitation_upper_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

if(MSVC)
  # /utf-8: sources carry UTF-8 comments (λ, ≤, →, π ...); without this MSVC warns
  #         C4819 on non-UTF-8 locales (e.g. cp949). /EHsc: standard C++ unwind.
  add_compile_options(/utf-8 /EHsc)
endif()

# Optional feature modules. The pure-algorithm core builds with only the
# vcpkg base deps (Eigen/yaml-cpp); device / IK / inference modules need
# external SDKs (MuJoCo, ONNXRuntime, librealsense, DynamixelSDK) and are
# off by default so the core stays cheap to build + test anywhere.
option(ITU_BUILD_NUMIK     "Numerical IK (requires MuJoCo)"          OFF)
option(ITU_BUILD_DEVICE    "RealSense capture + OpenCV viz"          OFF)
option(ITU_BUILD_RTMPOSE   "RTMPose ONNXRuntime backend"            OFF)
option(ITU_BUILD_DYNAMIXEL "Dynamixel publisher"                     OFF)
option(ITU_BUILD_APPS      "App loop: replay source, lockstep driver (base deps only)" ON)
option(ITU_BUILD_TESTS     "Build unit + golden tests"               ON)

find_package(Eigen3 CONFIG REQUIRED)
find_package(yaml-cpp CONFIG REQUIRED)
# Self-collision models (models/collision/*.json) are read by itu_core.
find_package(nlohmann_json CONFIG REQUIRED)
# yaml-cpp's exported target name varies by version: newer exports
# `yaml-cpp::yaml-cpp`, older just `yaml-cpp`. Normalize to the namespaced one.
if(NOT TARGET yaml-cpp::yaml-cpp AND TARGET yaml-cpp)
  add_library(yaml-cpp::yaml-cpp ALIAS yaml-cpp)
endif()

# ---- core library: pure-algorithm port (no hardware deps) ----
add_library(itu_core
  src/config.cpp
  src/mathutil.cpp
  src/filter.cpp
  src/gravity.cpp
  src/aligner.cpp
  src/depth_lift.cpp
  src/skeleton_assembler.cpp
  src/retarget.cpp
  src/safety.cpp
  src/self_collision.cpp
  src/log.cpp
)
target_include_directories(itu_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(itu_core PUBLIC Eigen3::Eigen yaml-cpp::yaml-cpp
                      PRIVATE nlohmann_json::nlohmann_json)
# Relative self-collision model paths resolve against the repository root, as in
# Python (core/self_collision.resolve_model_path), not the working directory.
target_compile_definitions(itu_core PRIVATE ITU_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}/..")

# ---- publisher library: interpolating base + mock + udp (no heavy deps) ----
add_library(itu_publisher
  src/interpolating_publisher.cpp
  src/mock_publisher.cpp
  src/udp_publisher.cpp
  src/capture_publisher.cpp
)
target_include_directories(itu_publisher PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(itu_publisher PUBLIC itu_core)
if(WIN32)
  target_link_libraries(itu_publisher PUBLIC ws2_32 winmm)
endif()

# ---- numik library: numerical IK on the robot model (needs MuJoCo) ----
if(ITU_BUILD_NUMIK)
  if(NOT MUJOCO_DIR AND DEFINED ENV{MUJOCO_DIR})
    set(MUJOCO_DIR "$ENV{MUJOCO_DIR}")
  endif()
  if(NOT MUJOCO_DIR OR NOT EXISTS "${MUJOCO_DIR}/include/mujoco/mujoco.h")
    message(FATAL_ERROR
      "ITU_BUILD_NUMIK=ON needs a MuJoCo SDK. Set -DMUJOCO_DIR=<sdk> (with "
      "include/ lib/ bin/) or the MUJOCO_DIR env var. Got: '${MUJOCO_DIR}'")
  endif()
  add_library(mujoco_imported SHARED IMPORTED GLOBAL)
  set_target_properties(mujoco_imported PROPERTIES
    IMPORTED_IMPLIB "${MUJOCO_DIR}/lib/mujoco.lib"
    IMPORTED_LOCATION "${MUJOCO_DIR}/bin/mujoco.dll"
    INTERFACE_INCLUDE_DIRECTORIES "${MUJOCO_DIR}/include")
  add_library(itu_numik src/numik.cpp src/robot_model.cpp src/mujoco_publisher.cpp)
  target_include_directories(itu_numik PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(itu_numik PUBLIC itu_core itu_publisher Eigen3::Eigen mujoco_imported)
endif()

# ---- app library: frame sources, replay, lockstep schedule (APP_LOOP_AND_IPC.md §5) ----
if(ITU_BUILD_APPS)
  find_package(nlohmann_json CONFIG REQUIRED)
  add_library(itu_app
    src/replay_source.cpp
    src/lockstep_driver.cpp
    src/control_pipeline.cpp
    src/replay_runner.cpp
    src/app_runner.cpp
    src/stop_signal.cpp
    src/win32_hotkey.cpp
  )
  target_include_directories(itu_app PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(itu_app PUBLIC itu_core itu_publisher PRIVATE nlohmann_json::nlohmann_json)
  if(WIN32)
    # Win32HotkeyBackend: GetAsyncKeyState / GetForegroundWindow / GetConsoleWindow.
    target_link_libraries(itu_app PRIVATE user32)
  endif()

  # E2E runner (lockstep, §3/§5.7) and the control-step perf baseline.
  add_executable(itu_replay apps/itu_replay.cpp)
  target_link_libraries(itu_replay PRIVATE itu_app)
  if(ITU_BUILD_NUMIK)
    # --realtime --publisher mujoco; MuJoCo is a DLL, copy it next to the exe.
    target_link_libraries(itu_replay PRIVATE itu_numik)
    target_compile_definitions(itu_replay PRIVATE ITU_HAVE_NUMIK=1)
    add_custom_command(TARGET itu_replay POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different
              "${MUJOCO_DIR}/bin/mujoco.dll" "$<TARGET_FILE_DIR:itu_replay>")
  endif()
  add_executable(itu_bench_pipeline apps/itu_bench_pipeline.cpp)
  target_link_libraries(itu_bench_pipeline PRIVATE itu_app)
  if(ITU_BUILD_NUMIK)
    # --mode numik: Mode N cost (robot.ik.pos_tol / max_iters).
    target_link_libraries(itu_bench_pipeline PRIVATE itu_numik)
    target_compile_definitions(itu_bench_pipeline PRIVATE ITU_HAVE_NUMIK=1)
  endif()

  # IPC v1 wire codec (§4.3-§4.5); nlohmann::json is part of its public API.
  add_library(itu_ipc src/ipc_protocol.cpp)
  target_include_directories(itu_ipc PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(itu_ipc PUBLIC nlohmann_json::nlohmann_json)

  # IpcFrameSource (P5.2, §4.6-§4.9): listen + spawn + supervise the Python sidecar.
  add_library(itu_ipc_source src/ipc_frame_source.cpp)
  target_include_directories(itu_ipc_source PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(itu_ipc_source PUBLIC itu_ipc itu_core itu_publisher)
  if(WIN32)
    target_link_libraries(itu_ipc_source PRIVATE ws2_32 bcrypt)
  endif()
  target_link_libraries(itu_replay PRIVATE itu_ipc_source)
endif()

if(ITU_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
