# PAL Robotics TALOS upper body (simulation model)

`talos_upperbody.xml` is the simulation robot of the numerical-IK (Mode N) TALOS profile
`config/talos.yaml`. It is **sim only**: the hardware publishers (dynamixel / udp) stay
pinned to the UBP (`core/teleop_step.py` `HARDWARE_ROBOT_MODEL`) and refuse this model.

It is here as a third, structurally different arm for the numerical IK (after G1 and
Apollo): TALOS's shoulder is z -> x -> z (arm_1 vertical at the torso, arm_2 forward,
arm_3 along the upper arm) and its first axis does **not** meet the other two (0.1365 m
apart), so the IK shoulder point moves with the first joint (see "Measured kinematics").
The generator only renames the joints; their order and axes are TALOS's.

## Source

- Repository: https://github.com/google-deepmind/mujoco_menagerie, folder `pal_talos`
- Commit: `526cc497b73413ecd990200b926be9357c6e6b26`
- Files: `pal_talos/talos.xml` (model `talos`) and the arm `<position>` actuators plus the
  `position` default class of `pal_talos/talos_position.xml` (talos.xml has no actuators).
- License: Apache License 2.0 — see `LICENSE` in this folder (copied unchanged from the
  source folder). That file is the plain Apache-2.0 text with no copyright line; the
  menagerie README describes the model as "a simplified robot description (MJCF) of the
  TALOS Robot by PAL Robotics", derived from PAL Robotics' public `talos_description` URDF.
  The license of that upstream `talos_description` repository was not checked in this work.
- `assets/**.stl`: copied unchanged (only the 36 mesh files still referenced, 6.12 MB;
  the `v2/` leg meshes are not copied).

## Regenerate

```
python tools/models/make_talos_upperbody.py --src <mujoco_menagerie>/pal_talos --out models/talos
```

## Changes from talos.xml

(Apache-2.0 section 4(b): this file states the changes.) Geometry, masses, inertias, visual
and collision geoms of the kept bodies are unchanged; with the source joints at q (elbow
-q, see below) and the removed joints at 0 every kept body is placed exactly as in the source
model (checked: 0 difference in body positions / rotations over 200 random poses). Then:

- Fixed base: the `reference` free joint of `base_link` is removed (`base_link` welded to
  the world at z = 1.1 m, its model position).
- Legs removed (both `leg_*_1_link` subtrees). `torso_1` / `torso_2` and `head_1` / `head_2`
  joints removed: torso and head are rigid at 0; their meshes stay.
- Gripper: all gripper joints removed (fingers rigid at 0, meshes kept) and the
  `<equality>` block that coupled them removed. Mode N does not command the grippers.
- `<contact>`: excludes that name a removed leg body are dropped; two excludes
  `torso_2_link` <-> `arm_{left,right}_1_link` are added. In the source these pairs are
  parent / child of a floating body and MuJoCo filters them; once the base is welded to the
  world that filter no longer applies and the two collision meshes overlap by 0.12 m at
  every pose (measured: 2 contacts at the zero pose without the excludes, 0 with them).
- Arm joints renamed to the pipeline's canonical names (`core/types.py`). TALOS's kinematic
  order and axes are kept:

| TALOS joint (axis at 0)                         | canonical joint            | range (rad)                 |
|-------------------------------------------------|----------------------------|-----------------------------|
| `arm_right_1` (z, vertical, at the torso)       | `r_shoulder_pitch_joint`   | [-0.785398, 1.5708]         |
| `arm_right_2` (x, forward)                      | `r_shoulder_roll_joint`    | [-2.87107, -0.00872665]     |
| `arm_right_3` (z, along the upper arm)          | `r_shoulder_yaw_joint`     | [-2.42601, 2.42601]         |
| `arm_right_4` (y; elbow)                        | `r_elbow_joint` (-q, axis -y) | [0.00349066, 2.23402]    |
| `arm_right_5` (z, along the forearm)            | `r_wrist_yaw_joint`        | [-2.51327, 2.51327]         |
| `arm_right_6` (x)                               | `r_wrist_pitch_joint`      | [-1.37008, 1.37008]         |
| `arm_right_7` (y)                               | removed (fixed at 0)       | —                           |
| `arm_left_*`                                    | `l_*` (same; `l_shoulder_pitch` [-1.5708, 0.785398], `l_shoulder_roll` [0.00872665, 2.87107]) | |

- Shoulder names: TALOS has no shoulder joint with a lateral (pitch) axis. `arm_2`
  (ab/adduction, axis forward) = roll and `arm_3` (rotation about the upper arm) = yaw, as
  Apollo's `aa` / `ie`; `arm_1` is the one left and takes the pitch name. The IK only needs
  four distinct joint names with the elbow last (`core/numik.py`); with this assignment the
  IK-only +-1.57 rad `shoulder_yaw` narrowing of `config/joint_limit.yaml` acts on the
  upper-arm twist, as on G1 / Apollo. Signs are TALOS's: + roll moves the left arm out / the
  right arm in (as G1 / Apollo); + `shoulder_pitch` turns the arm about +z (up) on both
  sides, so it swings an abducted left arm backward but an abducted right arm forward
  (unlike G1 / Apollo, whose + pitch swings both arms backward). Reaching straight forward
  needs `shoulder_pitch` = -1.5708 (left) / +1.5708 (right), the model limit; the filter's
  soft limit (x `joint_limits_factor` 0.9) stops it at 1.41372, leaving ~5 deg of
  upper-arm direction error for a straight-forward reach (Mode N probe, this session).
- Wrist: as on Apollo, the forearm twist (`arm_5`) is the canonical `wrist_yaw`, the joint
  after it (`arm_6`) `wrist_pitch`, and the distal one (`arm_7`) is removed (held at 0).
- Elbow: the repo convention is 0 = straight arm, + = flexion (the IK seeds the elbow with
  the operator's flexion angle, `core/robot_model.py`). TALOS's `arm_4` is straight at 0 and
  flexes with -q, so only the hinge axis is negated: `canonical = -q_talos`, range negated
  and swapped; the elbow actuator's `ctrlrange` likewise. At canonical 0 the shoulder-elbow-
  wrist points are 8.439 deg hyper-extended (the elbow axis sits 0.02 m in front of the
  upper-arm and forearm axes), and 0 itself is 0.2 deg outside the range (lower limit
  0.00349066). The shoulder roll range also excludes 0 (|roll| >= 0.00872665).
- Actuators: the `talos_position.xml` position actuators of the 12 arm joints (kp 100,
  `dampratio` 1 via its `position` class; renamed `*_act`; used by
  `publisher/mujoco_publisher.py`). Torso / head / gripper / leg actuators and the source
  keyframes are not taken; one directional light is added.

## Gripper variant (`talos_upperbody_gripper.xml`)

The simulation model of the WP4(a) gripper profile `config/talos_gripper.yaml`
(docs/EXTENSION_SPEC.md WP4). Sim only, like the base model.

```
python tools/models/make_talos_upperbody.py --src <mujoco_menagerie>/pal_talos --out <dir> --keep-gripper
```

writes `<dir>/talos_upperbody_gripper.xml` (model `talos_upperbody_gripper`). Generated from the same source
commit; without `--keep-gripper` the generator still reproduces `talos_upperbody.xml` byte for byte (checked when
this variant was made). Same as the base model except:

- `gripper_<side>_joint` (axis x, range [-0.959931, 0]) is kept and renamed `<p>_gripper_joint` (pipeline joint
  `r_gripper` / `l_gripper`), with talos_position.xml's position actuator (kp 1000, forcerange +-10) renamed
  `<p>_gripper_act`.
- The three joints the source couples to it (`gripper_<side>_motor_single`, `_inner_double`, `_inner_single`) and
  the six `<equality>` joint constraints are kept under their source names.
- The fingertip joints (`gripper_<side>_fingertip_{1,2,3}_joint`: no actuator and no constraint in the source) are
  removed, i.e. rigid at 0 as in the base model.

Every body of the base model is placed identically with the gripper joints at 0 (`tests/test_talos_gripper_profile.py`).
Measured in MuJoCo 3.9.0 (1 s of simulation per value, arms at their position-actuator rest): `q = 0` is OPEN
(fingertip gap 101.8 mm), -0.3 -> 59.1 mm, -0.6 -> 12.2 mm; a -0.95 command stops at -0.9424 with the fingers in
contact; -0.03 -> 97.8 mm; a -0.85 command stops at -0.8446 (fingers in contact, 10.6 mm). The profile uses
`q_open` -0.03 (0.03 rad inside the 0 bound, where the filter's soft range gets no margin) and `q_closed` -0.85
(inside the soft range [-0.8639, 0]); these and the profile's ratio thresholds are proposed values, not validated.
Behaviour, limits and the conditions for any hardware use: `docs/GRIPPER.md`.

## Measured kinematics (MuJoCo 3.9.0, this model)

- Shoulder axes at the zero pose: `arm_2` and `arm_3` meet in the origin of
  `*_arm_2_link` (distance 0); `arm_1` is 0.136500 m from `arm_2` and 0.136589 m from that
  point. `*_arm_2_link` is the IK shoulder point: |elbow - shoulder| is pose-independent
  with it (0.278918 m, spread 3.9e-16 m over 500 random poses), whereas with the fixed
  `*_arm_1_link` origin the same length varies 0.263 to 0.423 m.
- Consequence: the IK shoulder point is not fixed to the torso. It moves only with
  `shoulder_pitch` (`arm_1`), on a 0.136589 m-radius circle about that axis; over the full
  `arm_1` range two positions are up to 0.252384 m apart. `core/robot_model.py` (and
  `cpp/src/robot_model.cpp`) read the shoulder body every frame, so the arm directions are
  reproduced about the current shoulder point; reaching forward moves it ~0.18 m forward.
- |wrist - elbow| = 0.265056 m with `*_arm_5_link` as the wrist (the `arm_5` / `arm_6` /
  `arm_7` origins coincide; spread 5.0e-16 m over 500 random poses including the wrist
  joints).
- Left / right: the right arm is the left one mirrored in the sagittal plane (body
  positions and rotations identical, 0 difference over 200 poses) with q_r = -q_l for
  pitch / roll / yaw / wrist and q_r = q_l for the elbow.

## Self-collision model

Not made (`models/collision/talos_upperbody.json` does not exist and `talos_upperbody` is not
registered in `config/self_collision.yaml`). Without the registration `build_safety_config`
returns `self_collision=None` for this profile, i.e. no self-collision avoidance or backstop.
The two sim-start tests and the safe-pose test in `tests/test_talos_profile.py` are marked
`xfail(strict=True)` until a model is registered.

Capsule fits to these meshes (`tools/models/export_collision_model.py` solid fit; p1-p3: collision +
visual meshes, 2.5 mm voxels, coverage 1.0000 on every body) were tried and none met the
targets used for G1 / Apollo together: pose at rest (all joints 0, where the MuJoCo sim starts)
>= -5 mm (gate tolerance, else the sim refuses to arm), safe pose >= the 15 mm avoidance
margin, a usable share of the avoidance test's random poses (seed 11, all joints uniform in
+-1.6 rad) with the right arm >= 15 mm clear, and <= ~600 capsules:

| prototype | capsules / pairs | group_clearance | rest | safe pose | random poses >= 15 mm |
|---|---|---|---|---|---|
| p1: fine near the shoulders, no crop | 1275 / 555208 | 48.4 ms | -11.4 mm | -5.2 mm | 0.000 |
| p2: coarse, 80 mm crop (below) | 651 / 133761 | 12.6 ms | -19.4 mm | +3.6 mm | 0.000 |
| p3: as p2, arm links' columns across the arm, 6 mm at the elbow | 1027 / 386466 | 36.1 ms | -21.7 mm | +10.3 mm | 0.017 |
| p4: visual meshes only, pelvis columns vertical, 8 mm torso / pelvis cells near the hanging arm, no crop | 1458 / 747373 | 47.4 ms | -5.0 mm | -2.5 mm | 0.000 |
| p5: adaptive columns (refit in quarter cells where a column wall leaves the solid by > 3-4 mm), 80 mm crop | - | - | - | - | - (killed by the 1.5 GB memory watchdog, no result) |
| p6: adaptive columns, 3 mm only in zones where the arms hang, 25 mm elsewhere, 80 mm crop | 3783 / - | - | - | - | - (export only) |
| p7: visual meshes, pelvis vertical, 80 mm crop, arm cells 10-20 mm, 10 mm torso / pelvis near the hanging arm | 940 / 271901 | 16.4 ms | -11.2 mm | +8.0 mm | 0.000 |
| p8: as p7, coarser (arm_2 15 mm, 12 mm near the arm, 40 mm elsewhere), forearm - upper arm (arm_5 - arm_3) pair dropped | 756 / 169053 | 9.7 ms | -15.4 mm | +18.2 mm | 0.049 |

(G1: 266 capsules, 17696 pairs, 1.3-1.8 ms per call.) Mesh-level reasons, measured on the
collision + visual meshes (4 mm surface samples; values may read up to ~3 mm high):

- The upper end of `arm_*_2_link` (shoulder housing, top ~16 cm of the upper arm) stays within
  13.9-15.9 mm of the torso mesh for every shoulder roll from -0.49 to -2.87 at the middle
  pitches (-0.196 / +0.393 / +0.982), 14.8 mm at the safe pose: any covering capsules leave
  less than the margin. Without the part within 80 mm of the `arm_*_2_link` origin it is
  31.6-34.1 mm (70 mm: 21.8-23.9 mm). That origin moves with `shoulder_pitch` on the
  0.1366 m circle, so such a crop is not a fixed region of space. At the pitch limits
  (-0.785 / +1.571) the meshes touch (0.1-0.3 mm) with or without the crop (closest point
  ~94 mm from the origin).
- At rest the arm hangs beside the torso / pelvis: `arm_*_2_link` 8.7 mm, `arm_*_3_link`
  13.2 mm, `arm_*_4_link` 23.3 / 23.0 mm (torso / pelvis), `arm_*_5_link` 20.9 mm (pelvis)
  from the meshes. The elbow sits at the torso's lower edge and the pelvis's upper edge, where
  the capsule columns end in caps that reach up to a cell radius past the mesh.
- `arm_*_1_link` (on the torso, turned by `shoulder_pitch`) is 0.1 mm from `torso_2_link` and
  `arm_*_2_link` 0.2 mm from it at rest; it would not be modelled (as G1's / Apollo's
  torso-side shoulder links).
- Forearm (`arm_*_5_link`) vs upper arm (`arm_*_3_link`): 32.2-33.2 mm up to elbow 1.6
  (7 wrist yaw values over the range), 20.4-31.1 mm at elbow 2.0, 4.9-17.7 mm at the elbow limit 2.234
  (4.9 mm at wrist yaw -1.5): the pair has to be checked.

p4-p8 (second round) fit the visual meshes only (as Apollo / T1; the collision hulls are larger:
at the safe pose `arm_*_2_link` - `torso_2_link` is 25.5 mm on the visual meshes, 14.8 mm on
the collision meshes) and the exporter's solid fit plus two trial exporter options that were
removed again (none of them led to a registered model): a per-body column axis (pelvis columns
vertical instead of along its 444 mm width; p4, p7, p8) and an adaptive column fit (p5, p6). Worst pairs, with how far each capsule reaches past its own mesh
along the contact normal:

- p4 rest: `arm_*_4_link` - `base_link` -5.0 mm (pelvis capsule r 24.4 mm, 13.5-13.8 mm past
  the mesh: a coarse column next to the fine region; mesh gap 24.3 mm); safe pose
  `arm_left_2_link` - `torso_2_link` -2.5 mm (upper-arm column 11.5 mm past the mesh at the
  uncropped shoulder housing; mesh gap 25.4 mm).
- p7 rest: `arm_*_4_link` - `torso_2_link` -11.2 mm (coarse torso capsule r 37.3 mm, 35 mm past
  the mesh); safe pose `arm_*_5_link` - `arm_*_3_link` +8.0 mm. With the crop the shoulder
  housing is no longer the limit at the safe pose (`arm_*_2_link` - torso +18.4 mm).
- p8 rest: `arm_left_4_link` - `base_link` -15.4 mm (pelvis capsule r 52.3 mm, 27.3 mm past the
  mesh) and `arm_*_4_link` - `torso_2_link` -12.3 mm (torso capsule 23.8-24.1 mm past the mesh);
  safe pose +18.2 / +18.6 mm (`arm_*_2_link` - torso).
- Adaptive columns (p5 / p6): a column parallel to body axis L reaches past an oblique face on
  the side away from it at every height (arm_3 at 5 mm cells: wall points up to 11.7 mm from the
  solid), so a "wall within tolerance" rule refines every oblique face down to the minimum cell
  (arm_3 alone: 580-958 capsules at 3-6 mm; p6: torso 1059, pelvis 517, `arm_*_4_link` 513).

So the rest pose (elbow 23-24 mm from the torso's lower edge and the pelvis's upper edge) needs
fine cells on the torso / pelvis around the elbow AND on the arm, and the coarse columns next to
the fine region still bulge into it; within <= 600 capsules no tried split reached -5 mm (best
-5.0 mm at 1458 capsules). Dropping the `arm_*_5_link` - `arm_*_3_link` pair (p8) rests on
round-1 values (mesh >= 4.9 mm over the elbow range, 7 wrist yaw values); re-measured here
only for elbow 0.003-0.747 (>= 31.1 mm, 9 wrist yaw values), not at the elbow limit.
