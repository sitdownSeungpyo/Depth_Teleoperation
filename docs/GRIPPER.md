# Gripper open/close (WP4(a)): simulation only

Implementation of `docs/EXTENSION_SPEC.md` WP4(a). Code: `core/gripper.py` (signal, gating, rate limit),
`core/teleop_step.py` (`_with_gripper`, `check_gripper_publisher`), `tracker/hand_backend.py` /
`tracker/frame_tracker.py` (thumb / index tips). Profile: `config/talos_gripper.yaml`; model:
`models/talos/talos_upperbody_gripper.xml` (`models/talos/README.md` "Gripper variant").

**Status: simulation only, default off.** `gripper.enabled` is absent (off) in every other profile. With it on, any
publisher that is not a simulator (`mock`, `mujoco`, `pybullet`) is refused at start, before a device opens. All
thresholds are proposed values, not validated by measurement.

## What it does

Per hand: `r = |thumb_tip - index_tip| / |hand_wrist - hand_middle_mcp|` (MediaPipe landmarks 4, 8, 0, 9).

- `binary` (default): hysteresis, `r < r_closed` (0.35) closes, `r > r_open` (0.55) opens, in between the state is
  kept.
- `proportional`: `g = clip((r_open - r) / (r_open - r_closed), 0, 1)`. **No deadband**: measurement noise reaches
  `g` (and the joint, through the rate limit) directly. The chatter criterion A4-1 and the jitter tests apply to
  `binary` mode only.
- `q = q_open + g (q_closed - q_open)`, rate limited to `max_velocity_rad_s` (1.0) on the target and again on the
  filter output; then the gripper is an ordinary joint through the filter and the SafetyLayer (position limits,
  3 rad/s slew, acceleration limit).

The tips are added to the SkeletonFrame only when the feature is on, as keypoints without a confidence entry, so
`mean_confidence` (the SafetyLayer's tracking-loss input) does not change.

## When the gripper command is frozen

The gripper command stays at the value last sent in every state that is not normal tracking:

| State | Where |
|---|---|
| Frame confidence below `safety.confidence_threshold` (frames still arriving; SafetyLayer grace, then ramp to `safe_pose`) | `TeleopStep._with_gripper`: target = sent value, filter reseeded to it for the gripper joints |
| D8 ramp running (`ramping`) | same |
| Operator HOLD pending, E-stop, deadman released, withheld frame | same; the SafetyLayer also re-sends the sent pose |
| Source lost (no frames: grace -> ramp -> E-stop) | no gripper update; the gripper is not in `safe_pose`, so the ramp blends the sent value with itself (within 1e-12, tested) |
| Hand not seen, hand confidence < `min_confidence`, non-finite / degenerate hand | `GripperChannel.observe`: `g` unchanged (the joint finishes moving to the held state at the rate limit) |

A gripper joint in `safety.safe_pose` is refused at start: the defined behaviour on loss is hold (EXTENSION_SPEC
§7 Q7, owner decision still open for hardware).

## Known behaviours (simulation)

- **Re-engage (F3).** After a deadman press, HOLD clear or confidence recovery, the gripper moves from the sent value
  toward the operator's *current* hand state at the rate limit. It does not require the hand state to match first.
- **Start (F4).** Until a hand is seen, the target is the configured `initial` state (`open`), not a measured one. With
  the MuJoCo publisher the channel starts from the simulator's pose feedback and moves to that state at the rate
  limit; with `mock` there is no feedback.
- **Bounds (F5).** The model's open bound is 0 rad and the filter's soft range gives no margin at a 0 bound, so
  `q_open` is -0.03 rad (0.03 rad inside; tip gap 97.8 mm vs 101.8 mm at 0, MuJoCo 3.9.0). `q_closed` -0.85 is
  inside the soft range [-0.8639, 0]; the fingers touch at about -0.84. These are simulation-model bounds, not
  measured hard stops.
- **No tips (F6).** HaMeR (landmarks 0 / 5 / 9 / 17 only), no hand backend, or a mock replay without tip keypoints
  gives the gripper no measurement; it holds its initial state. A WARNING is logged once at start
  (`tracker.hand_backend.warn_if_no_gripper_landmarks`, `app/main.py`, `tools/eval_video/run_eval.py`).
- **Visibility.** State changes (binary) and `lost` transitions (no valid measurement for > `lost_hold_ms`) are logged
  at INFO, at most one line per joint per second (`core/gripper.py` `STATE_LOG_INTERVAL_S`); `TeleopStep.gripper_status()`
  returns `g`, `r`, `lost` per joint.

## Open items

- **C++ (F2).** C++ refuses to start when `gripper.enabled` is true; gripper itself not ported. `load_config`
  (`cpp/src/config.cpp`, after include merging) throws with a message naming `gripper.enabled` and this file;
  a non-bool `enabled` or a non-mapping `gripper` is refused as in Python, an absent section or `enabled: false`
  is unchanged. Port needs: assembler forwarding landmarks 4 / 8 without confidence, config parse + validation,
  the gripper filter velocity, the channel, `_with_gripper` (including the freeze) and the publisher refusal.
- WP1 recorder integration (R4-4) is not done.
- A4-1 / A4-2 are not measured on recorded video.

## Conditions before the gripper could ever be enabled on hardware

**None met — simulator only.** Each one is required; this list does not authorise any hardware use.

1. The owner decides the loss / E-stop / re-engage policy for the gripper (hold vs open; EXTENSION_SPEC §7 Q7).
   Not met.
2. Re-engage requires the operator's hand state to match the held gripper state before the gripper follows again.
   Not met (F3: it follows the current hand state).
3. Start is seeded from measured gripper feedback, never from a configured state. Not met (F4).
4. `q_open` / `q_closed` margins come from measured hard stops, and a servo-side force / current limit is set.
   Not met (F5: simulation-model bounds only).
5. C++ parity: the C++ app implements the gripper including the freeze, or refuses `gripper.enabled`. The refusal is in place
   (C++ refuses to start); the gripper itself is not ported (F2).
6. The conflict between the gripper being deliberately absent from `safe_pose` and the Dynamixel publisher's joint
   coverage is resolved (reviewer's condition; its exact form is set by that review). Not met.
7. The UI shows the gripper state from the acknowledged (sent / fed-back) state, not the operator's hand. Not met.
8. The ratio thresholds (and `min_confidence`, `lost_hold_ms`) are measured on recordings. Not met.
9. Bench measurements on the target gripper servo (latency, force, behaviour on loss / E-stop). Not met.
10. A separate hardware-safety review of the hardware gripper path. Not met.
