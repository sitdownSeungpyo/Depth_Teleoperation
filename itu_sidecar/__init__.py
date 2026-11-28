"""Python sidecar for the C++ teleop app (cpp/docs/APP_LOOP_AND_IPC.md §4).

* `itu_sidecar.protocol`   — IPC v1 wire codec (P5.1)
* `itu_sidecar.connection` — one session: handshake, rx/heartbeat threads, inbox (P5.2)
* `itu_sidecar.fake`       — GPU-free fake backend + fault injection (P5.2)
* `itu_sidecar.pipeline`   — real engine: tracker body backend -> hand backend (P5.4)
* `itu_sidecar.adapters`   — backend outputs -> RESULT payloads (P5.4)
* `python -m itu_sidecar`  — the process the C++ app spawns

ML packages are imported lazily (only when a real engine is built / loaded).
"""
