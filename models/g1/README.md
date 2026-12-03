# Unitree G1 upper body (simulation model)

`g1_upperbody.xml` is the simulation robot of the numerical-IK (Mode N) G1 profile
`config/g1.yaml`. It is **sim only**: the hardware publishers (dynamixel / udp) stay
pinned to the UBP (`core/teleop_step.py` `HARDWARE_ROBOT_MODEL`) and refuse this model.

## Source

- Repository: https://github.com/google-deepmind/mujoco_menagerie, folder `unitree_g1`
- Commit: `79a68d43c43bf2a2b281495be4c0fe7759506db2` (2026-11-27)
- File: `unitree_g1/g1.xml` (model `g1_29dof_rev_1_0`, derived by menagerie from
  Unitree's `unitree_ros/robots/g1_description/g1_29dof_rev_1_0.xml`)
- License: BSD-3-Clause, Copyright (c) 2016-2023 HangZhou YuShu TECHNOLOGY CO.,LTD.
  ("Unitree Robotics") — see `LICENSE` in this folder (copied unchanged).
- `assets/*.STL`: copied unchanged (only the 23 meshes still referenced, 15.2 MB).

## Regenerate

```
python tools/models/make_g1_upperbody.py --src <mujoco_menagerie>/unitree_g1 --out models/g1
```

## Changes from g1.xml

Geometry, masses, inertias, visual and collision geoms are unchanged. Then:

- Fixed base: the pelvis free joint is removed (pelvis welded to the world at z = 0.793 m).
- Legs removed (both `*_hip_pitch_link` subtrees). Waist yaw / roll / pitch joints removed:
  waist and torso are rigid at 0; the pelvis, torso, logo and head collision meshes stay.
- Arm joints renamed to the pipeline's canonical names (`core/types.py`):

| G1 joint                      | canonical joint            | range (rad)              |
|-------------------------------|----------------------------|--------------------------|
| `right_shoulder_pitch_joint`  | `r_shoulder_pitch_joint`   | [-3.0892, 2.6704]        |
| `right_shoulder_roll_joint`   | `r_shoulder_roll_joint`    | [-2.2515, 1.5882]        |
| `right_shoulder_yaw_joint`    | `r_shoulder_yaw_joint`     | [-2.618, 2.618]          |
| `right_elbow_joint`           | `r_elbow_joint` (pi/2 - q) | [-0.523604, 2.617996]    |
| `right_wrist_roll_joint`      | `r_wrist_yaw_joint`        | [-1.97222, 1.97222]      |
| `right_wrist_pitch_joint`     | `r_wrist_pitch_joint`      | [-1.61443, 1.61443]      |
| `right_wrist_yaw_joint`       | removed (fixed at 0)       | —                        |
| `left_*`                      | `l_*` (same; `l_shoulder_roll` [-1.5882, 2.2515]) | |

- Wrist: the canonical `wrist_yaw` is the forearm twist between the elbow and the wrist
  pitch. On G1 that is `wrist_roll` (axis along the forearm), so it takes that name;
  G1's distal `wrist_yaw` has no canonical joint and is removed (held at 0).
- Elbow: the repo convention is 0 = straight arm, + = flexion (the IK seeds the elbow with
  the operator's flexion angle, `core/robot_model.py`). G1's elbow is ~90 deg flexed at 0
  and straightens with +q. The elbow body gets a fixed `R_y(pi/2)` and the hinge axis is
  negated, so `canonical = pi/2 - q_G1` and every body is placed exactly as G1 at
  `q_G1 = pi/2 - canonical` (checked to 1e-15 m on random poses). At canonical 0 the
  shoulder-elbow-wrist points are 9 deg hyper-extended (G1's link offsets).
- Actuators: G1's position actuators kept for the 12 arm joints (renamed `*_act`; used by
  `publisher/mujoco_publisher.py`). Leg / waist / wrist-yaw actuators, the IMU sensors and
  the `stand` keyframe (wrong qpos size now) are removed; one directional light is added.
- No neck / head joints: G1's head is a fixed mesh on the torso.
