# Booster Robotics T1 upper body (simulation model)

`booster_t1_upperbody.xml` is the simulation robot of the numerical-IK (Mode N) T1 profile
`config/booster_t1.yaml`. It is **sim only**: the hardware publishers (dynamixel / udp) stay
pinned to the UBP (`core/teleop_step.py` `HARDWARE_ROBOT_MODEL`) and refuse this model.

T1 is the fourth arm for the numerical IK (after G1, Apollo and TALOS) and the first with
**four arm joints and no wrist**, whose **zero pose is a T-pose** (arms straight out
sideways). The joint T1 calls `Elbow_Pitch` turns about the upper arm (axis y = along the
arm at zero) and is the upper-arm twist; `Elbow_Yaw` (axis z) is the elbow. The generator
only renames the joints (and negates the left elbow axis); their order and axes are T1's.

## Source

- Repository: https://github.com/google-deepmind/mujoco_menagerie, folder `booster_t1`
- Commit: `526cc497b73413ecd990200b926be9357c6e6b26`
- File: `booster_t1/t1.xml` (model `T1`), including its arm `<position>` actuators.
- License: Apache License 2.0 — see `LICENSE` in this folder (copied unchanged from the
  source folder). That file is the Apache-2.0 text whose appendix copyright line is the
  unfilled template `Copyright [yyyy] [name of copyright owner]`. The menagerie README
  describes the model as "a simplified robot description (MJCF) of the T1 Humanoid Robot
  developed by Booster Robotics", derived from the publicly available URDF
  `BoosterRobotics/booster_gym` `resources/T1/T1_serial.urdf`. The license of that upstream
  `booster_gym` repository was not checked in this work.
- `assets/*.stl`: copied unchanged (only the 12 mesh files still referenced, 4.84 MB; the
  leg meshes are not copied).

## Regenerate

```
python tools/models/make_booster_t1_upperbody.py --src <mujoco_menagerie>/booster_t1 --out models/booster_t1
```

## Changes from t1.xml

(Apache-2.0 section 4(b): this file states the changes.) Geometry, masses, inertias, visual
and collision geoms of the kept bodies are unchanged; with the source joints at q (left
elbow -q, see below) and the removed joints at 0 every kept body is placed exactly as in
the source model (checked: 0 difference in body positions / rotations of the 12 kept
bodies over 200 random poses, MuJoCo 3.9.0). Then:

- Fixed base: the free joint of `Trunk` is removed (`Trunk` welded to the world at
  z = 0.7 m, its model position).
- Legs removed (both `Hip_Pitch_*` subtrees). The `Waist` joint and the head joints
  `AAHead_yaw` / `Head_pitch` removed: waist and head are rigid at 0; their meshes stay.
- Arm joints renamed to the pipeline's canonical names (`core/types.py`). T1's kinematic
  order and axes are kept:

| T1 joint (axis at the zero pose)                   | canonical joint           | range (rad)   |
|----------------------------------------------------|---------------------------|---------------|
| `Right_Shoulder_Pitch` (y, lateral)                | `r_shoulder_pitch_joint`  | [-3.31, 1.22] |
| `Right_Shoulder_Roll` (x, forward)                 | `r_shoulder_roll_joint`   | [-1.57, 1.74] |
| `Right_Elbow_Pitch` (y, along the upper arm)       | `r_shoulder_yaw_joint`    | [-2.27, 2.27] |
| `Right_Elbow_Yaw` (z; elbow)                       | `r_elbow_joint` (unchanged) | [0, 2.44]   |
| `Left_Shoulder_Pitch` (y)                          | `l_shoulder_pitch_joint`  | [-3.31, 1.22] |
| `Left_Shoulder_Roll` (x)                           | `l_shoulder_roll_joint`   | [-1.74, 1.57] |
| `Left_Elbow_Pitch` (y, along the upper arm)        | `l_shoulder_yaw_joint`    | [-2.27, 2.27] |
| `Left_Elbow_Yaw` (z; elbow)                        | `l_elbow_joint` (-q, axis -z) | [0, 2.44] |

- Shoulder names: pitch / roll are T1's own; T1's `Elbow_Pitch` is a rotation about the
  upper arm (as Apollo's `ie` / TALOS's `arm_3`) and takes the `shoulder_yaw` name, so the
  IK-only +-1.57 rad `shoulder_yaw` narrowing of `config/joint_limit.yaml` acts on the
  upper-arm twist as on G1 / Apollo / TALOS. Signs are T1's: + pitch swings a hanging arm
  backward on both sides; + roll raises the left arm and lowers the right arm from the
  T-pose.
- Elbow: the repo convention is 0 = straight arm, + = flexion (the IK seeds the elbow with
  the operator's flexion angle, `core/robot_model.py`). Both T1 elbows are straight at 0
  (0.069 deg between upper arm and forearm). `Right_Elbow_Yaw` flexes (forearm forward)
  with +q and is kept; `Left_Elbow_Yaw` flexes with -q, so only its hinge axis is negated:
  `canonical = -q_T1`, range [-2.44, 0] -> [0, 2.44]. The actuators take their `ctrlrange`
  from the joint range (`inheritrange="1"` in the source `t1` class), so it follows.
- Wrist marker bodies (added): T1 has no wrist joint and no body at the wrist; the
  forearm / hand link's origin is the elbow. The IK needs a body at the end of the forearm
  (`robot.arms.*.wrist_body`), so `left_hand_tip` / `right_hand_tip` are added as children
  of `*_hand_link` at (0, +-0.24646, 0): on the forearm axis at the distal end of the hand
  mesh (mesh max |y| = 0.2464597 m, measured). They have no joint, geom or inertia
  (mass 0) and do not change the dynamics.
- Actuators: the 8 arm position actuators of t1.xml (kp 75, kv 5 via the `t1` class;
  renamed `*_act`; used by `publisher/mujoco_publisher.py`). Head / waist / leg actuators
  and the `home` keyframe are removed; one directional light is added. The IMU site and
  sensors on `Trunk` are kept.

## Measured kinematics (MuJoCo 3.9.0, this model)

- Shoulder axes at the zero pose: `shoulder_pitch` (y) and `shoulder_roll` (x) meet in the
  origin of `AL2` / `AR2` (distance 0), the IK shoulder point. The upper-arm twist
  (`shoulder_yaw`, y) passes 0.00025 m from it and is **parallel to the pitch axis at the
  zero pose** (angle 0): the T-pose zero is a pitch / twist singularity.
- |elbow - shoulder| = 0.207600 m (`*_hand_link` origin, on the twist and elbow axes),
  |tip - elbow| = 0.246460 m; spread <= 3.6e-16 m over 500 random poses; the shoulder
  point does not move (spread 0). With `AL1` as shoulder the length varies 0.205 to 0.255 m.
- Left / right: the right arm is the left one mirrored in the sagittal plane (body
  positions and rotations identical, 0 difference over 200 poses) with q_r = +q_l for
  pitch / twist / elbow and q_r = -q_l for roll.
- Mode N probe (30 warm-started frames per target; before the IK-only roll limit of the
  next section): seeded from the
  `home` safe pose, a straight-forward reach converges to 0.27 deg (roll soft limit) and
  "arm straight up" stops 9.0 deg short at the roll / pitch soft limits; seeded from the
  T-pose zero (`qpos0`), the straight-forward reach stops at the limits with 28.3 deg
  upper-arm error (the singular seed sends the solver to the "raise, then pitch" branch).
- No contacts between the source collision primitives at the zero pose or at the `home`
  keyframe arm pose.

## Self-collision model

`models/collision/booster_t1_upperbody.json` (`tools/models/export_collision_model.py --robot
booster_t1_upperbody`, registered in `config/self_collision.yaml`; sim only): capsules fitted
to the solid of the visual meshes, as for G1 / Apollo (2.5 mm voxels; every solid sample
covered, coverage 1.0000 on every body). t1.xml's collision primitives are not used: they
leave visual vertices up to 21.5 mm (Trunk), 36.5 mm (head), 34 mm (upper arm / hand link),
45 mm (shoulder links) and 144 mm (Waist) outside.

| body | cell (half-size) | axial split depth | capsules |
|---|---|---|---|
| Trunk, within 120 mm of either shoulder (AL2 / AR2 origin, `region_fit`) | 8 mm | 2 | 137 |
| Trunk, elsewhere | 15 mm | 2 | 132 |
| upper arm (AL3 / AR3) | 8 mm | 2 | 43 / 43 |
| forearm + hand (`*_hand_link`) | 10 mm | 2 | 24 / 24 |
| Waist (pelvis), H1 / H2 (head) | 20 / 25 mm | 0 | 9, 4 + 9 |

425 capsules, 43483 capsule pairs (G1: 266 / 17696). `group_clearance` 3.22 ms per call vs
G1 1.58-1.91 ms in the same run (host PC, Python; ~2x). Export ~102 s, peak working set
215 MB, so `tests/test_self_collision.py` does not re-fit it by default (`EXPENSIVE_EXPORTS`;
`ITU_FULL_EXPORT_CHECK=1` does). One prototype run, chosen from a one-body trial (Trunk 15 mm,
upper arm / hand link 12 mm overshot the meshes by ~10-13 mm each toward the other body).

Clearances (capsules): zero pose (T-pose, where the MuJoCo sim starts) +66.6 / +67.4 mm
(right / left); safe pose +22.4 / +22.9 mm (upper arm vs trunk). Test sampler (seed 11, all
joints uniform in +-1.6 rad, 1000 poses): right arm >= 15 mm in 78.6 % (G1 21.4 %), in
(-50, 0) mm in 8.5 % (G1 63.2 %).

**Safe pose differs from upstream `home`**: shoulder roll +-1.1 instead of +-1.4 (pitch 0,
twist 0, elbow 0.4 as `home`). At `home` the upper arm mesh is 13.9 mm from the trunk mesh,
less than the 15 mm avoidance margin before any capsule overshoot; capsule clearance by roll:
+-1.4 +2.5 mm, +-1.3 +9.1, +-1.2 +15.7, +-1.1 +22.4 mm (right arm); +-1.1 is the smallest
change with >= ~18 mm. It lies inside the mechanical and soft limits.

Not modelled (no capsule, neither avoided nor held by the backstop):

- the shoulder pitch / roll links `AR1` / `AR2` (`AL1` / `AL2`) that sit on the trunk (as
  G1's / Apollo's torso-side shoulder links). Mesh level (4 mm samples): `AR1` is 0.4 mm from
  the trunk and 0.0 mm from `AR2`; `AR2` stays 9.2-10.9 mm from the trunk for every roll
  0.8-1.4 / pitch -1..1 (0.2-1.2 mm at roll 1.57 / 1.74), so covering capsules would keep the
  arm inside the avoidance margin in every pose.
- same-arm contact: the hand link and the upper arm are 0.1 mm apart at the elbow for every
  elbow 0-2.44 / twist +-2.27 (adjacent; no pair), so the forearm folding onto the upper arm
  is not checked; the hand link's other same-arm neighbours are the unmodelled `AR2`
  (>= 48.6 mm at elbow 2.44) and `AR1` (>= 69 mm).

Avoidance and the Mode N start (measured through `TeleopStep` + `SafetyLayer`, mock publisher,
scripted operator, 180 frames at 30 Hz):

- In simulation the IK seed of the first frame is the model's `qpos0` (the T-pose): nothing is
  sent before it and the sim publishers report no start pose to seed from
  (`core/teleop_step.py` `_seed_ik`); later frames start from the last filtered command.
- Operator reaching straight forward from the first frame: the IK stays 28.3 deg off for all
  180 frames without avoidance (34.9 deg with it): the T-pose seed's branch never recovers.
- Operator arms down for 1 s, then forward, without the roll limit below: without avoidance
  the IK follows (0.27 deg); with avoidance the arm stops near roll 1.2 / pitch 0 (85.94 deg
  off at the end, +15.3 mm): T1's straight-forward solution (roll 1.566, the upper arm along
  the trunk side) is -0.5 mm from the trunk capsules, and the straight joint path to it runs
  into the trunk.

**IK-only shoulder-roll limit** (`config/booster_t1.yaml` `robot.joint_limits`, applied):
`r_shoulder_roll` <= 1.2, `l_shoulder_roll` >= -1.2 (the arm-lowering side; checked on the
model: right +roll / left -roll lower the arm from the T-pose, at +-1.2 the upper arm is
68.75 deg below horizontal). The filter's mechanical limits and the safe pose (+-1.1) are
unchanged. Same scripted motion with the limit: 21.25 deg off at the end with and without
avoidance (the roll cap's tilt; upper arm direction cosine sin(1.2) = 0.932), +23.5 / +23.7 mm
(right / left) clearance, no stall (`tests/test_booster_t1_profile.py`
`test_t1_arms_down_then_forward_does_not_stall_with_avoidance`). Cost: straight down and
straight forward are no longer reachable; a hanging arm also stays 21.25 deg out from the
trunk side. The reach seeded from the T-pose (first frame forward) is unchanged (34.94 deg
off with avoidance).
