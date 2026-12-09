# Apptronik Apollo upper body (simulation model)

`apollo_upperbody.xml` is the simulation robot of the numerical-IK (Mode N) Apollo profile
`config/apollo.yaml`. It is **sim only**: the hardware publishers (dynamixel / udp) stay
pinned to the UBP (`core/teleop_step.py` `HARDWARE_ROBOT_MODEL`) and refuse this model.

It is here as a second, structurally different arm for the numerical IK (G1 is the first):
Apollo's shoulder is roll -> yaw -> pitch (base -> tip), G1's pitch -> roll -> yaw, and
Apollo's pitch axis is tilted 15 deg about the vertical. The generator only renames the
joints; their order and axes are Apollo's.

## Source

- Repository: https://github.com/google-deepmind/mujoco_menagerie, folder `apptronik_apollo`
- Commit: `526cc497b73413ecd990200b926be9357c6e6b26`
- File: `apptronik_apollo/apptronik_apollo.xml` (model `apptronik_apollo`)
- License: Apache License 2.0, Copyright 2024 Apptronik — see `LICENSE` in this folder
  (copied unchanged from the source folder).
- `assets/*.stl`, `assets/ability_hand/*.STL`: copied unchanged (only the 32 meshes still
  referenced, 51.8 MB).

## Regenerate

```
python tools/models/make_apollo_upperbody.py --src <mujoco_menagerie>/apptronik_apollo --out models/apollo
```

## Changes from apptronik_apollo.xml

(Apache-2.0 section 4(b): this file states the changes.) Geometry, masses, inertias, visual
and collision geoms of the kept bodies are unchanged; with the source joints at q (elbow
-q, see below) and the removed joints at 0 every kept body is placed exactly as in the source
model (checked: 0 difference in body positions / rotations over 200 random poses). Then:

- Fixed base: the `floating_base` free joint of `base_link` is removed (`base_link` welded
  to the world at z = 1.0813 m).
- Legs removed (both `*_hip_ie_link` subtrees). Torso yaw / roll / pitch and neck yaw / roll /
  pitch joints removed: torso, neck and head are rigid at 0; their meshes stay.
- Arm joints renamed to the pipeline's canonical names (`core/types.py`). Apollo's kinematic
  order and axes are kept:

| Apollo joint (axis at 0)                       | canonical joint            | range (rad)           |
|------------------------------------------------|----------------------------|-----------------------|
| `r_shoulder_aa` (x, forward)                   | `r_shoulder_roll_joint`    | [-1.6057, 0.122173]   |
| `r_shoulder_ie` (z, along the upper arm)       | `r_shoulder_yaw_joint`     | [-0.471239, 0.471239] |
| `r_shoulder_fe` (y tilted 15 deg about z)      | `r_shoulder_pitch_joint`   | [-2.18166, 0.610865]  |
| `r_elbow_fe` (y tilted as above)               | `r_elbow_joint` (-q)       | [-0.174533, 2.61799]  |
| `r_wrist_roll` (z, along the forearm)          | `r_wrist_yaw_joint`        | [-1.65806, 1.65806]   |
| `r_wrist_pitch`                                | `r_wrist_pitch_joint`      | [-1.588, 0.75]        |
| `r_wrist_yaw`                                  | removed (fixed at 0)       | —                     |
| `l_*`                                          | `l_*` (same; `l_shoulder_roll` [-0.122173, 1.6057], `l_wrist_pitch` [-0.75, 1.588]) | |

- Shoulder names: `aa` (ab/adduction, axis forward) moves the arm sideways in the frontal
  plane = roll; `ie` (internal / external rotation, axis along the hanging upper arm) = yaw;
  `fe` (flexion / extension, lateral axis) swings the arm forward / back = pitch. Signs are
  Apollo's and agree with G1's: + pitch swings the arm backward, + roll moves the left arm
  out / the right arm in.
- Wrist: the canonical `wrist_yaw` is the forearm twist between the elbow and the wrist
  pitch; on Apollo that is `wrist_roll`, so it takes that name. Apollo's `wrist_yaw` has no
  canonical joint and is removed (held at 0), as G1's distal wrist yaw.
- Elbow: the repo convention is 0 = straight arm, + = flexion (the IK seeds the elbow with
  the operator's flexion angle, `core/robot_model.py`). Apollo's elbow is straight at 0 and
  flexes with -q, so only the hinge axis is negated: `canonical = -q_apollo`, range negated
  and swapped; the elbow actuator's `ctrlrange` likewise. At canonical 0 the shoulder-elbow-
  wrist points are 13.3 deg hyper-extended (Apollo's link offsets).
- Actuators: Apollo's position actuators kept for the 12 arm joints (renamed `*_act`; used by
  `publisher/mujoco_publisher.py`). Leg / torso / neck / wrist-yaw actuators, the IMU sensors
  and the `stand` keyframe (wrong qpos size now) are removed; one directional light is added.
- The Ability hand meshes (fixed, no finger joints in the source) are kept: dropping the
  finger meshes would save 0.1 MB of 51.8 MB.

## Measured kinematics (MuJoCo 3.9.0, this model)

- The three shoulder axes meet in one point (largest pairwise axis distance 4.4e-8 m over
  200 random poses): the origin of `*_shoulder_aa_link`, used as the IK shoulder point.
- |elbow - shoulder| = 0.318575 m (spread 6.5e-8 m over 500 random arm poses);
  |wrist - elbow| = 0.264244 m with `*_wrist_pitch_link` as the wrist (spread 5e-16 m). The
  wrist point is 25 mm off the forearm-twist axis, so over the full `wrist_yaw` range that
  length is 0.2605 to 0.2680 m; Mode N does not command the wrists (held at 0).

## Self-collision model

`models/collision/apollo_upperbody.json` (`tools/models/export_collision_model.py --robot
apollo_upperbody`): capsules fitted to the solid of the visual meshes, as for G1 (2.5 mm
voxels; every modelled solid sample covered, coverage 1.0000 on every body). 1052 capsules
(G1: 266). Menagerie's own collision primitives are not used: they leave mesh vertices up
to 91 mm (torso) and 67 mm (hand) outside.

Fit parameters differ from G1's because with them (torso 12.5 mm cells, upper arm and forearm
20 mm) the capsule overshoot left the upper arm at most ~11 mm from the torso in every pose
(mesh gap at rest 26 mm), so the 15 mm avoidance margin was unreachable:

| body | cell (half-size) | axial split depth | capsules |
|---|---|---|---|
| torso, within 100 mm of either shoulder centre (`region_fit`) | 6 mm | 3 | 287 |
| torso, elsewhere | 25 mm | 2 | 128 |
| upper arm (`*_shoulder_fe_link`, cropped, below) | 8 mm | 4 | 144 / 130 (l / r) |
| forearm (`*_elbow_fe_link`, `*_wrist_roll_link`) | 10 mm | 1 | 33 + 60 / 33 + 59 |
| pelvis (`base_link`), waist, head, hand | as before (12.5 / 20 / 25 / 20 mm) | 0 | 105 + 8 + 2, 33, 17 / 13 |

Resulting clearances (capsules): upper arm-torso +19.7 / +20.1 mm at rest and +25.7 / +22.3 mm
at the safe pose (left / right); safe pose worst pair +22.3 mm (>= the 15 mm margin); at rest
the worst pair is forearm-pelvis +12.8 mm (right). Over 6000 random right-arm poses inside
the joint ranges, 25 % have a right-arm clearance >= 15 mm (before: 0 %). Coarsening the
pelvis to 25 mm was tried and rejected: forearm-pelvis went to -3.2 mm at rest.

Cost (host PC, Python, `core/self_collision.py`): 356369 capsule pairs (G1 17696); per call
`group_clearance` 28.4 ms (G1 1.8 ms), `track_arm_clear` 125-139 ms (G1 ~14.5 ms),
`avoid_arms` 407 ms mean (G1 48 ms) on the same kind of colliding targets: about 8-16x G1,
well over a 33 ms control cycle (simulation only; C++ not measured). The export takes
~24 min and ~1.2 GB working set on the development PC.

**Py/C++ parity is weaker for Apollo.** Apollo's avoidance push solve is ill-conditioned at the
1e-5 level: in Python alone, doing the linear solves as inv(A) @ b instead of LAPACK moved
the golden `avoid_arms` outputs by up to 8.9e-6 rad (Booster T1: 1.4e-8), C++ differed by up
to 8.5e-6 rad there (tolerance 1e-6), and one `track_arm_clear` case sat on a branch edge (a
1e-12 input perturbation switched Python between its own result and the C++ one, 0.048 rad
apart). The golden data (`cpp/tools/golden/gen_golden.py`, `_SC_STABLE_ONLY`) therefore keeps
only Apollo avoidance cases that are stable in Python; rejected while drawing: push 4 of 8,
track 0 of 6, avoid_arms 23 of 47 (recorded in `self_collision.json` "stability"). The C++
parity evidence for Apollo covers these stable cases only.

Because of that export time, `tests/test_self_collision.py::test_exported_models_are_current_and_cover_their_geometry`
does **not** re-fit Apollo in a default run (it did: 1343 s for that test). For
`apollo_upperbody` it checks the model sha256, the fit parameters and arm entries recorded in
the JSON against the current Spec, and that every mesh vertex of every modelled mesh (outside
the 65 mm crop) lies in a stored capsule of its body (3.3 s, ~0.7 GB). It does not check that
the stored capsules are what the current exporter would fit, nor the 2.5 mm surface grid /
interior samples (the grid alone took 205 s). The full re-fit check runs with the
environment variable `ITU_FULL_EXPORT_CHECK=1` (or directly:
`python tools/models/export_collision_model.py --robot apollo_upperbody --check`).

Not modelled (no capsule, so neither avoided nor held by the backstop):

- the shoulder `aa` / `ie` links that sit on the torso (as G1's shoulder pitch / roll links);
- the shoulder housing at the proximal end of the upper arm: the part of the
  `*_shoulder_fe_link` solid within 65 mm of the shoulder centre (`*_shoulder_aa_link`
  origin, where the three shoulder axes meet, so this is the same 65 mm ball around the
  shoulder in every pose). Modelled, it sits ~2 mm from the torso mesh at rest and its
  covering capsules put the upper arm 16-17 mm into the torso capsules at rest and at the
  safe pose, so SafetyLayer would refuse to arm. With 60 mm the left arm keeps only +0.7 mm;
  with 65 mm (and G1's cells at the time) the upper arm-torso capsule clearance was
  +9.3 / +9.5 mm at rest (right / left); the finer fit above raised it to ~20 mm.
  **This housing does reach the body meshes within the joint limits**: over 944 shoulder
  poses (7 x 7 x 7 grid over the full roll / yaw / pitch ranges + 600 random; elbow and
  wrists do not move it), mesh-surface samples (2.5 mm) of the cropped housing come within
  1 mm of the torso / pelvis / head meshes in 76 (left) / 83 (right) poses, down to 0.0 mm,
  e.g. left roll +1.428, yaw +0.221, pitch -2.099 (arm raised forward and out) and right
  roll -1.370, yaw +0.092, pitch -2.135. At rest it is 1.9 / 2.0 mm. Such contact is not
  avoided; the part of the upper arm just outside the crop (modelled) reaches the same
  region in other poses and is avoided.
