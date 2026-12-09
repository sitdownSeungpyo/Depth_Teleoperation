# Robot registry

`config/robots.yaml` lists every robot profile in this repository and the files that belong to it.
`tools/robots/check_registry.py` checks that list against the files on disk.
Both come from work package WP0 in `docs/EXTENSION_SPEC.md`.

## What the registry is (and is not)

- **Tool-only metadata.** Tools read it, for example the checker, and later the WP1 recorder and the WP2 benchmark.
  Nothing in `core/` reads it.
- **It grants nothing.** Hardware stays pinned in code: `HARDWARE_ROBOT_MODEL = "ubp"` in `core/teleop_step.py` and
  `kHardwareRobotModel = "ubp"` in `cpp/include/itu/control_pipeline.hpp`. `sim_only` only records that pin. The
  checker fails if any robot other than the pinned one has `sim_only: false`.
- **It does not configure self-collision.** The runtime reads `config/self_collision.yaml`. The registry's
  `collision` entry must match that file, and the checker enforces this.
- **ubp is frozen** by owner decision (EXTENSION_SPEC §1.3, §6.9). Its entry records the files as they are. If a check
  fails on ubp, report it to the owner. Do not edit ubp files to make it pass.

## Current robots

| Robot | Profile | Collision model | Eval config | Sim only | Golden | Licence |
|---|---|---|---|---|---|---|
| `ubp` | `config/ubp.yaml` (Mode A, mujoco `ubp.xml`) | `models/collision/ubp.json` (shoulder housing is a placeholder) | `eval.yaml` | no (code pin) | yes | in-house, repo licence TBD |
| `upperbody_sim` | `config/ubp.yaml` (Mode N `robot.model_path`) | `models/collision/upperbody_sim.json` | `eval.yaml` | yes | yes | project-original, repo licence TBD |
| `g1_upperbody` | `config/g1.yaml` | `models/collision/g1_upperbody.json` | `eval_g1.yaml` | yes | yes | BSD-3-Clause (`models/g1/LICENSE`) |
| `apollo_upperbody` | `config/apollo.yaml` | `models/collision/apollo_upperbody.json` | `eval_apollo.yaml` | yes | yes (stable cases only) | Apache-2.0 (`models/apollo/LICENSE`) |
| `booster_t1_upperbody` | `config/booster_t1.yaml` | `models/collision/booster_t1_upperbody.json` | `eval_booster_t1.yaml` | yes | yes (stable cases only) | Apache-2.0 (`models/booster_t1/LICENSE`) |
| `talos_upperbody` | `config/talos.yaml` | **none**: no measured fit met the targets (p5 no result, p6 export only), so avoidance and backstop are off | `eval_talos.yaml` | yes | no | Apache-2.0 (`models/talos/LICENSE`) |
| `talos_upperbody_gripper` | `config/talos_gripper.yaml` (WP4(a) gripper on; refused with non-sim publishers) | **none** (same arms as `talos_upperbody`) | `eval_talos_gripper.yaml` | yes | no | Apache-2.0 (`models/talos/LICENSE`) |

Eval configs are in `tools/eval_video/`. The registry file holds the authoritative values and the source of each one.

## Running the check

```powershell
python tools/robots/check_registry.py              # this repository
python tools/robots/check_registry.py --root PATH  # another checkout
```

The checker exits with 0 when everything matches. On any mismatch it prints one `ERROR [robot] ...` line per
problem and exits with 1. `tests/test_robot_registry.py` runs the checker on this repository and on broken copies.

What the checker verifies:

- **Registry format.** No duplicate keys (in `robots.yaml` and `self_collision.yaml`), no unknown keys, the right
  types. Every path is repo-relative: no absolute path and no `..`.
- **Model and profile.** The model file exists and its stem is the robot name. The merged profile
  (`core.config.load_config`) sets each key in `profile_model_keys` to `model_path`.
- **Collision model.** The entry matches `self_collision.models` (a missing or renamed `self_collision.models` is
  reported). The JSON's `robot` and `source.model` fields match, and `source.sha256_lf` equals the model file's sha256
  after CRLF is converted to LF. `collision: none` needs a non-empty `collision_reason`.
- **Eval config.** It exists, includes the profile, and its merged config also sets each key in `profile_model_keys`
  to `model_path`, so it cannot override the model with another robot's.
- **Other files.** The generator and test files exist. `license_dir/LICENSE` exists and contains `model_path`, and
  `license_note` is not empty. `license_dir: null` is refused when a `LICENSE` file sits next to the model or the
  model is in a subfolder of `models/` (both mean a third-party model).
- **Nothing left unregistered.** Every `self_collision.models` entry, every `models/collision/*.json` file, every MJCF
  model anywhere under `models/` (recursive; `assets` folders are skipped) and every `tools/eval_video/eval*.yaml`
  file is registered.
- **Golden membership.** The robots marked `golden` equal `SC_ROBOTS` in `cpp/tools/golden/gen_golden.py` and the
  `robots` keys in `cpp/tests/golden/data/self_collision.json`.
- **Hardware pin.** The Python and C++ pins agree. The pinned robot is the only one with `sim_only: false`, and it has
  a collision model. Each pin must be read without doubt: in Python, `HARDWARE_ROBOT_MODEL` is bound exactly once, by
  a module-level assignment of a string constant (checked with `ast`); in C++, with comments removed,
  `kHardwareRobotModel` is defined exactly once, as `inline constexpr const char* kHardwareRobotModel = "...";`.
  Anything else (a second assignment, a value from the environment, a different declaration) is an error.

Malformed input (a JSON `source` that is not an object, `SC_ROBOTS` that is not a tuple of strings) is reported as an
`ERROR` line, not a traceback.

## Adding a robot

Add the model, the profile, the eval config and, if one exists, the collision model and its `self_collision.models`
entry. Then add a `robots.<name>` entry, run the checker and fix every reported mismatch. A robot without a collision
model needs `collision: none` and a `collision_reason`. Adding a registry entry never enables hardware.
