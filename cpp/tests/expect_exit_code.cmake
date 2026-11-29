# cmake -DEXE=itu_replay -DCONFIG=cfg.yaml -DREPLAY=r.jsonl -DEXPECT=N -P expect_exit_code.cmake
# Runs `itu_replay --realtime --publisher mock --hotkey win32` and fails unless
# it exits with EXPECT and prints an "error:" / "itu_replay:" line.
execute_process(
  COMMAND "${EXE}" --realtime --publisher mock --hotkey win32 --duration 1
          --config "${CONFIG}" --replay "${REPLAY}" --log-level ERROR
  RESULT_VARIABLE rc OUTPUT_VARIABLE out ERROR_VARIABLE err TIMEOUT 20)
message(STATUS "exit=${rc}\nstdout: ${out}\nstderr: ${err}")
if(NOT rc STREQUAL "${EXPECT}")
  message(FATAL_ERROR "expected exit code ${EXPECT}, got '${rc}'")
endif()
if(NOT err MATCHES "error:|itu_replay:")
  message(FATAL_ERROR "no error message on stderr")
endif()
