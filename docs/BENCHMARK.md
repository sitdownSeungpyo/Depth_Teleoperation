# Cross-robot retargeting benchmark (WP2)

Implements docs/EXTENSION_SPEC.md WP2. **Simulation and host only**: every robot runs through
`TeleopStep` + `SafetyLayer` with the synchronous capture publisher (`publisher_kind="mock"`).
No publisher, serial port or device is opened. Nothing here has been checked on a real robot.

## What it does

1. **One tracker run per clip, cached.** `bench_run.py cache` runs the sidecar detection
   (`run_eval.run_detection`, MediaPipe on CPU) once and writes the per-frame records and the
   assembled SkeletonFrames to a canonical JSON cache (`tools/eval_video/tracker_cache.py`,
   format `drlabs-tracker-cache/2`). Every SkeletonFrame field is stored (including
   `operator_reacquired`), and floats use Python's repr, so a replayed SkeletonFrame is
   bit-identical to the detected one. Format-1 caches (which dropped `operator_reacquired`) are
   refused: rebuild them.
2. **Every robot replays the same cache.** `bench_run.py replay` loads the cache and checks
   it. It refuses (`CacheMismatch`) when: the format is not 2; the frames payload no longer
   matches its `frames_sha256`; the cache's clip sha256 differs from the clips.json pin; the
   body/hand backend, the `tracker` config section hash (model paths left out: they are
   machine-specific), the installed mediapipe version or the detection source hash differs
   (`detection_code_sha256`: itu_sidecar, core/types.py, run_eval.py and the tracker modules
   the detection imports, listed in `tracker_cache.DETECTION_CODE`); a model file hash
   differs; or a configured model file is missing on the replaying machine, unless
   `--allow-missing-models` is given. With `--hands none` the hand model is neither required
   nor hashed. Each robot's `bench.json` records the cache's `file_sha256` and
   `frames_sha256`. `bench_table.py` refuses to build a table when the robots of one clip
   replayed different `frames_sha256`. `bench_run.py all` reuses an existing
   `OUT/cache/<clip>.json` only if its max_frames, effective target fps (min of
   `--target-fps` and the source fps), max_side, clips.json pin and fingerprint all match the
   request; otherwise it stops with the list of differences (it never rebuilds over it).
3. **Robots**, in table order: `upperbody_sim` (`eval.yaml`, whose IK model is
   upperbody_sim), `g1`, `booster_t1`, `apollo` and `talos` (`eval_<robot>.yaml`). Every robot
   always runs its own config: there is no `--config` override, so no config can run under
   another robot's name. Every robot runs Mode N (`numik`, the robot's own MuJoCo IK). Mode A
   has kinematics tables only for ubp and upperbody_sim, so it cannot be compared across
   robots. **ubp is refused**: it is frozen by the owner and its model is a placeholder.
   Robots run one at a time, each in its own process (R2-5); the replay instrumentation swaps
   `run_eval.TeleopStep` (a module global), which is not thread-safe: one replay per process.
   Every robot gets a table row; a robot without a run shows `N/A(not run)` in every cell.
4. **Metrics.** metrics.json keeps run_eval's `meta`/`metrics`/`gate` layout and adds a `bench`
   section (`tools/eval_video/bench_metrics.py`). All bench metrics are INFO. The A1–A11 gate
   is unchanged. `meta` records `cmd_frames` (on_frame calls that reached stage `cmd`),
   `sent_frames` (cmd frames on which the SafetyLayer had sent something) and the final
   safety state (E-stop reason, arm refusal). bench.json and metrics.json are written via a
   temporary file and a rename.

| key | definition | denominator | N/A when |
|---|---|---|---|
| `selfcol.min_clearance_m.p5` / `.min` | capsule min clearance of the pose SENT (`SafetyLayer.sent_pose()`) on each cmd frame | sent frames | no collision model; `nothing sent (arm refused / E-stopped: <reason>)` when cmd frames exist but nothing was sent |
| `selfcol.penetration_frac` | fraction of those poses with clearance < 0 | sent frames | as above |
| `selfcol.mesh_min_distance_m` | WP3 mesh distance | — | always for now (WP3-M not done) |
| `selfcol.backstop_hold_frac` | fraction of cmd frames with `collision_held()` non-empty | cmd frames | no collision model |
| `safety.hold_events` / `safety.estop_events` | rising edges of the HOLD latch / E-stop, sampled after every frame and source-timeout tick, plus once at the end | — | — |
| `safety.hold_frac` | fraction of frames after which the operator HOLD was latched | all frames | no frames |
| `safety.hold_first_frame` / `safety.estop_first_frame` | frame id of the first frame after which the HOLD / E-stop was latched | — | never latched |
| `avoid.stall_frac` | fraction of cmd frames where the avoidance output differs from its input (the IK target) by > 0.5 rad on some joint (max abs gap) while no HOLD, backstop hold or E-stop is active | cmd frames | avoidance off |
| `cost.step_ms.p50` / `.p95` | wall clock of `TeleopStep.on_frame` in the eval harness on the host shown in the table header | all frames | — |
| `tracking.forearm_err_deg.p95` / `.max` | run_eval's lag-tolerant A11 forearm error, with the clips.json exclusions applied | — | no A11 samples |

A value that is missing is written as `N/A(<reason>)` and never as 0. In CSV/JSON its `value`
is empty, `status` is `NA` and `reason` is filled in. A cell with neither a value nor a reason
is an error, and so is a non-finite clearance of a sent pose (it is never dropped).

**Latches offline.** `run_eval.run_teleop` builds the SafetyLayer without a deadman hotkey.
Without one, `SafetyLayer.latch_hold()` logs the operator HOLD once and ignores it, so
`safety.hold_events` and `safety.hold_frac` are 0, and `safety.hold_first_frame` is N/A, by
construction in this benchmark. They do not show whether a HOLD would have latched on a real
system. An E-stop latches and nothing clears it offline (there is no operator), so
`safety.estop_events` is 0 or 1 (it saturates at 1); `safety.estop_first_frame` gives where
it latched, and every later frame counts as held.

**cost.step_ms is not the production step cost.** It is the wall clock of `on_frame` inside
the eval harness: it includes run_eval's IK residual instrumentation (a wrapper around every
IK solve that computes elbow/wrist residuals) and the bench recorder. It is host-specific and
not reproducible run to run.

**Stall and the avoidance step cap.** `self_collision.avoidance.max_step_rad` (0.3 rad) caps
only the avoidance's own search steps. A target that is clear (≥ margin_m) on a clear joint
path from the last command is returned unchanged, whatever the step size, so a fast
collision-free move gives stall 0. `tests/test_bench.py::test_fast_collision_free_swing_never_stalls`
replays a sideways arm swing on upperbody_sim whose operator arm angle steps by 0.8 rad
between frames and whose IK target moves more than 0.5 rad from the last avoidance output in
one frame: stall_frac is 0, and output equals target on every cmd frame.

## Commands

```
# all in one (cache if absent or matching, then each robot in its own process, then the table)
python tools/eval_video/bench_run.py all --clip wt_sofie [--clip nsl_anthem] --videos-root VIDEOS \
    --pose-model pose_landmarker_heavy.task --hand-model hand_landmarker.task \
    [--max-frames N] --robots upperbody_sim,g1,booster_t1,apollo,talos --out OUT
# replay one robot again on the same cache (reproducibility check)
python tools/eval_video/bench_run.py replay --cache OUT/cache/wt_sofie.json --robot g1 --out RERUN/g1 \
    --pose-model pose_landmarker_heavy.task --hand-model hand_landmarker.task
# table only, from existing runs (every benchmark robot gets a row; --robots narrows it)
python tools/eval_video/bench_table.py --runs OUT/runs --out bench.md bench.csv --json bench.json
# the table is a pure function of the runs: a second build must be byte-identical
python tools/eval_video/bench_table.py --runs OUT/runs --out bench2.md bench2.csv --json bench2.json
cmp OUT/bench.md bench2.md && cmp OUT/bench.csv bench2.csv && cmp OUT/bench.json bench2.json
# clips: download from clips.json download_url and verify the pinned sha256 (stops on a mismatch)
python tools/eval_video/fetch_clips.py --videos-root VIDEOS [--verify-only] [--deadline-s 600] [--max-bytes N]
```

`fetch_clips.py` fetches https URLs only (redirects included), refuses a destination outside
`--videos-root` (a `file` such as `../x`), and stops a download at the overall deadline or the
size limit. An existing file with another sha256 is reported and left untouched.

Time on the dev PC (from the run below, 120 frames per robot): upperbody_sim 2.0 s, g1 6.7 s,
booster_t1 9.4 s, apollo 59.5 s (about 0.5 s per frame), talos 1.2 s per replay process. Run
full clips one at a time. No memory figures are given here: they were measured with a
scratch watchdog script that is not part of the repository.

## Reproducibility

- The table is a pure function of the run files. Two builds from the runs below were
  byte-identical (`cmp` as above reported no difference for md, csv or json).
- Replaying the same cache a second time gave equal `bench` sections, apart from `cost.*`
  (wall clock, not reproducible), and equal A1–A11 statuses, for upperbody_sim, g1 and talos
  on the cache below (`bench_metrics.deterministic_part`), and in `tests/test_bench.py`.
- clips.json pins sha256 for wt_sofie, nsl_anthem and gsl_bicycle. These hashes were
  computed from the local copies. They were **not** checked against the Wikimedia originals.
  The TUM RGB-D entries are not pinned and are not supported by the cache.
- R2-4: no random number generator was found in itu_sidecar, tracker or core (a search found
  no `random` or `np.random` use), so the cache records `rng_seeds: null`.

## Demonstration run (2026-12-10, frame-capped)

This is a demonstration, not a result. Only the first 120 output frames of wt_sofie were used
(25 fps, so 4.8 s). Command (OPENBLAS_NUM_THREADS=1):

```
bench_run.py cache --clip wt_sofie --videos-root VIDEOS --pose-model ... --hand-model ... \
    --max-frames 120 --out-cache OUT/cache/wt_sofie.json
bench_run.py all --clip wt_sofie --videos-root VIDEOS --pose-model ... --hand-model ... \
    --max-frames 120 --robots upperbody_sim,g1,booster_t1,apollo,talos --out OUT
```

Every robot replayed tracker output `frames_sha256 37ec1f2308b67835e4204544e67f385dca666ef3b88c56d0233881dd5fe47735`
(cache format 2, cache file sha256 `4b8b127a58805261e31454bba0a4c71cc8bc71f5bdf7bee5cc3d2ba21bae3353`,
mediapipe 0.10.35). Each robot had 120 frames, 106 cmd frames and 106 sent frames. Commit
9089d95e4fc4, with a dirty working tree because other work was in progress (pipeline diff
sha256 61fd0da7720ce35c). The rows below are pasted verbatim from the generated `bench.md`;
its header notes (cost, latches, denominators) are the ones above.

| robot | wt_sofie<br>selfcol.min_clearance_m.p5 | wt_sofie<br>selfcol.min_clearance_m.min | wt_sofie<br>selfcol.penetration_frac | wt_sofie<br>selfcol.mesh_min_distance_m | wt_sofie<br>selfcol.backstop_hold_frac | wt_sofie<br>safety.hold_events | wt_sofie<br>safety.hold_frac | wt_sofie<br>safety.hold_first_frame | wt_sofie<br>safety.estop_events | wt_sofie<br>safety.estop_first_frame | wt_sofie<br>avoid.stall_frac | wt_sofie<br>cost.step_ms.p50 | wt_sofie<br>cost.step_ms.p95 | wt_sofie<br>tracking.forearm_err_deg.p95 | wt_sofie<br>tracking.forearm_err_deg.max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| upperbody_sim | 0.01342 | 0.004543 | 0 | N/A(WP3-M mesh distance not implemented) | 0 | 0 | 0 | N/A(never latched on a frame) | 0 | N/A(never latched on a frame) | 0 | 8.235 | 17.54 | 22.14 | 23.52 |
| g1 | 0.01169 | 0.00805 | 0 | N/A(WP3-M mesh distance not implemented) | 0 | 0 | 0 | N/A(never latched on a frame) | 0 | N/A(never latched on a frame) | 0.06604 | 40.49 | 98.76 | 30.29 | 34.16 |
| booster_t1 | 0.01435 | 0.01403 | 0 | N/A(WP3-M mesh distance not implemented) | 0 | 0 | 0 | N/A(never latched on a frame) | 0 | N/A(never latched on a frame) | 0 | 55.07 | 150 | 13.75 | 13.97 |
| apollo | 0.01504 | 0.01343 | 0 | N/A(WP3-M mesh distance not implemented) | 0 | 0 | 0 | N/A(never latched on a frame) | 0 | N/A(never latched on a frame) | 0 | 491.9 | 713.5 | 32.27 | 32.64 |
| talos | N/A(no collision model: talos_upperbody not in self_collision.models) | N/A(no collision model: talos_upperbody not in self_collision.models) | N/A(no collision model: talos_upperbody not in self_collision.models) | N/A(WP3-M mesh distance not implemented) | N/A(no collision model: talos_upperbody not in self_collision.models) | 0 | 0 | N/A(never latched on a frame) | 0 | N/A(never latched on a frame) | N/A(avoidance off: no collision model for talos_upperbody) | 1.65 | 2.264 | 7.063 | 11.47 |

Host: Windows 10.0.26300, Intel64 Family 6 Model 183, 32 logical CPUs, Python 3.11.9.
`cost.*` is eval-harness wall clock and holds only for this host.

**Not done.** A2-1 (all 5 robots × 2 full clips) has **not** been run: this demonstration
covers 120 frames of one clip. nsl_anthem was not run at all.

## Known gaps

- `run_eval.py --save-tracker-cache / --from-tracker-cache` (R2-3) is not implemented as a
  run_eval flag. The cache lives in `bench_run.py` so that run_eval's CLI and output stay
  unchanged.
- The robot order and `collision_reason` text come from `bench_run.BENCH_ROBOTS`, not from
  the WP0 registry.
- The A1–A11 statuses of a replay have not been compared with a live `run_eval.py` run on
  the same frames. The cache is what removes detector nondeterminism from the comparison, and
  MediaPipe's own determinism has not been checked.
- The offline harness cannot show operator HOLD latches (no deadman hotkey; see above).
- `DETECTION_CODE` is an explicit file list; a test checks that it covers every tracker /
  itu_sidecar module the detection imports today, but a new import must be added to it.
