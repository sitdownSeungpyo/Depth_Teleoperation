# cmake -DEXE=itu_replay -DCONFIG=cfg.yaml -DREPLAY=r.jsonl -DEXPECT=N
#       [-DPUBLISHER=mock|udp] [-DANY_WINDOW=ON] -P expect_exit_code.cmake
# Runs `itu_replay --realtime --publisher P --hotkey win32 [--hotkey-any-window]`
# and fails unless it exits with EXPECT and prints an "error:" / "itu_replay:"
# line. Every case is meant to be refused in the AppRunner constructor, before
# any key is read. udp always targets 127.0.0.1 (never a robot address).
if(NOT PUBLISHER)
  set(PUBLISHER mock)
endif()
set(args --realtime --publisher ${PUBLISHER} --hotkey win32 --duration 1
         --config "${CONFIG}" --replay "${REPLAY}" --log-level ERROR)
if(PUBLISHER STREQUAL "udp")
  list(APPEND args --udp-host 127.0.0.1 --udp-port 39918)
endif()
if(ANY_WINDOW)
  list(APPEND args --hotkey-any-window)
endif()
execute_process(COMMAND "${EXE}" ${args}
  RESULT_VARIABLE rc OUTPUT_VARIABLE out ERROR_VARIABLE err TIMEOUT 20)
message(STATUS "exit=${rc}\nstdout: ${out}\nstderr: ${err}")
if(NOT rc STREQUAL "${EXPECT}")
  message(FATAL_ERROR "expected exit code ${EXPECT}, got '${rc}'")
endif()
if(NOT err MATCHES "error:|itu_replay:")
  message(FATAL_ERROR "no error message on stderr")
endif()
