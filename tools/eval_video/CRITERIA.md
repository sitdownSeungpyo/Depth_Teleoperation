# Video / synthetic evaluation — PASS/FAIL criteria

Thresholds are **fixed** (`tools/eval_video/metrics.py::CRITERIA`, `synth_gt.py::B_THRESH`).
Do not loosen them to make a clip pass. A criterion that fails because of a
*model* limitation (not this repo's code) may be reported as **BLOCKED** with
`run_eval.py --blocked "ID=evidence"`; the reason is written into `metrics.json`
and `report.md`. BLOCKED never hides a PASS, and evidence (frames, numbers, a
diagnostic) is mandatory.

Statuses: `PASS`, `FAIL`, `BLOCKED`, `N/A` (input not available, e.g. no 3D on
an RTMPose 2D-only run), `INFO` (reported, not gated) and `OUT_OF_DOMAIN` (clip
outside the operating domain; the in-domain verdict is kept as `verdict`).
`--gate` exits 1 if any criterion is `FAIL`.

## Decisions (orchestrator, 2026-11-29)

Thresholds unchanged; these change what is gated and on which denominator.

1. **A3 denominator** = wrists whose hand region (0.75 × forearm around the
   wrist) lies inside the image — a hand outside the frame cannot be detected.
   The all-wrists rate stays in `metrics.hand_rate` (info). Evidence: wt_sofie
   all-wrists 0.800 vs region-inside 0.914 (n = 2170); 421 of its 608 misses are
   wrists at the bottom edge with the hand resting below the frame, where a
   full-frame MediaPipe call finds no hand either (frames 3, 514).
2. **Operating domain** = teleop framing: one operator, upper body, ~1–2 m,
   median shoulder width ≥ 12 % of the image width (`metrics.DOMAIN_MIN_SHOULDER_FRAC`,
   measured automatically from the in-view 2D shoulders). A clip outside it is
   evaluated and reported, but every criterion gates as `OUT_OF_DOMAIN` (never a
   gate failure). Evidence: gsl_bicycle median shoulder width 165 px / 1878 =
   8.8 % (standing ~4 m, backlit); hand rate 0.27 even at 100–150 px forearms
   where the in-domain clips reach 0.82–0.86. nsl_anthem 521 px / 1080 = 48 %,
   wt_sofie 326 px / 1920 = 17 %.
3. **A5 = BLOCKED (model)**, standing (`metrics.STANDING_BLOCKED`): MediaPipe
   world-landmark bone lengths are the model's raw output (the lift copies
   `world_xyz`), and retarget / IK use segment directions only. Still measured
   and reported; a PASS stays PASS. Evidence: forearm CV 0.28 (anthem),
   0.13 (sofie), 0.20 (bicycle), computed on unmodified model output.
4. **A8 = INFO** (it measures clip content: the operators' own segments turn
   0.12–0.15 rad/frame at p95, above 0.05). New gated **A8b**: pipeline-added
   jitter ratio = commanded max-joint `|Δq|` p95 / operator segment turn-rate p95
   ≤ **1.2** per mode, and max sent velocity ≤ 3 rad/s. Evidence (run of
   2026-11-29, pre-fix tree): ratios 1.35–2.50.
5. **A8b per joint group (2nd decision, 2026-11-29)**: each group against its
   own driver, each ≤ 1.2 per mode, max sent velocity ≤ 3 rad/s unchanged.
   *Arm* (shoulder pitch/roll/yaw, elbow): max-joint `|Δq|` p95 / operator
   upper-arm + forearm turn-rate p95. *Wrist* (wrist yaw/pitch/roll): max-joint
   `|Δq|` p95 / operator hand-orientation turn-rate p95, hand frame from the hand
   wrist, index MCP (5) and pinky MCP (17) keypoints (the landmarks the retarget
   uses; x = index − pinky, y = wrist → MCP midpoint orthogonalised); a side-frame
   pair without a hand frame in both frames is excluded from numerator and
   denominator. A group a mode does not command (numik: wrist) is not gated; a
   commanded group with no ratio is a FAIL. Reported with it: per wrist joint the
   fraction of deltas at the filter velocity cap (`filter.max_velocity_rad_s`,
   8 rad/s) — the evidence for whether hand-orientation smoothing is needed.
   Evidence (90-frame nsl_anthem smoke, current tree): Mode A max-joint ratio
   4.75 came from the wrist joints (0.25–0.27 rad/frame at the cap) while arm
   joints stayed ≤ 0.053; per group: arm 0.94 (ubp), wrist 0.30 against an
   operator hand-orientation rate of 0.88 rad/frame p95.

6. **A10 (3rd decision, 2026-11-29)**: operator hand-frame orientation turn rate
   (hand wrist / index MCP / pinky MCP frame on the aligned IK input, consecutive
   cmd frames) p95 ≤ **0.35 rad/frame at 30 fps** (≈ 10 rad/s, above realistic
   wrist rotation speed; other frame rates scaled by fps/30), in-domain clips.
   While A10 is not PASS, the A8b wrist group is `INVALID` (counts as FAIL).
   Evidence: with the wrist A8b denominator at 0.88 rad/frame (≈ 26 rad/s) the
   wrist group "passed" (0.30) on noise. Root cause (nsl_anthem, full clip, raw
   sidecar hand output, `scratchpad/diag`):
   - the 3D palm orientation from MediaPipe `hand_world_landmarks` flips while
     the image-plane orientation is stable (361 of 579 jumps > 0.35 rad: image
     angle change < 0.15 rad); edge-on palms are near-degenerate (index–pinky
     vector mostly along camera z, |z| share 0.70 vs 0.53), but excluding them
     still leaves p95 0.54–0.96, and the point choice (0/5/17, 0/9 + 5–17, palm
     SVD over 0/5/9/13/17) changes p95 by < 10 %;
   - IMAGE-mode crops (no MediaPipe tracking) doubled the raw noise vs the
     VIDEO-mode full-frame landmarker (p95 2.20 vs 1.17 rad/frame; near-π
     flips 3.7 % vs 0.8 % of pairs);
   - crop/full source switches (47), wrong-hand jumps (54) and body-vs-hand
     wrist mismatches (27) are minor contributors;
   - hand dropouts: core/retarget.py sets the wrist joints to 0 when the hand is
     missing, so the wrist slews toward 0 and back; wrist-yaw deltas at the
     filter cap are 0.38 (anthem) / 0.31 (sofie) within 6 frames after a
     dropout vs 0.08 elsewhere.
   Fix in the sidecar hand path (tracker/hand_backend.py): per-side VIDEO-mode
   crop landmarkers, crop-size hysteresis (15 %), an orientation outlier gate
   (> 24 rad/s vs the last accepted hand → hold it, at most 3 frames) and a
   ≤ 100 ms dropout bridge; no added latency (nothing is delayed). 90-frame
   nsl_anthem smoke, A10 p95: 0.876 (IMAGE crops) → 0.738 (VIDEO crops) →
   0.353 (+ gate) → 0.348 (+ hold, PASS).

**FK models (harness fix, 2026-11-29).** Mode A emits joints for the table named
by `retarget.robot.kinematics` (core/retarget.py `KINEMATICS`; production
default `ubp`). A6 / B1 / B3 therefore run Mode A once per table and check each
run with **its own** model: `ubp` → `models/ubp.xml` (T → ubp world
`(x, y, z)_ubp = (−z, −x, y)_T`, shoulder body `*_shoulder_pr_link`), and
`upperbody_sim` → `models/upperbody_sim.xml` (T = local frame, root rotation to
world). `run_eval.ANALYTIC_FK_MODELS` holds the mapping; `FkEvaluator(...,
kinematics=k)` asserts at load that all four arm joints per side map by name
and that each joint axis, mapped back into T, equals the table's axis (and the
arm hangs along −y_T). Mode N is checked with the numik model (`cfg.robot`).
Modes in `metrics.json`: `analytic_ubp`, `analytic_upperbody_sim`, `numik`.

## Running

```powershell
$S = "<scratchpad>"                      # videos + weights live outside the repo
python tools/eval_video/run_eval.py --clip nsl_anthem --videos-root $S\videos `
    --pose-model $S\models\pose_landmarker_heavy.task --hand-model $S\models\hand_landmarker.task `
    --out $S\eval\nsl_anthem --gate
python tools/eval_video/synth_gt.py --n 24 --gate --out $S\eval\synth_gt\metrics.json
```

Outputs (`--out`): `metrics.json` (meta, all metrics, `gate`), `report.md`,
`frames.jsonl` (per frame: 2D keypoints + scores, hands, assembled SkeletonFrame,
per mode: stage, aligned endpoints, raw/filtered joints, IK residuals),
`key_*.png` (overlay keyframes incl. worst-FK and swap frames), optional
`overlay.mp4` (`--overlay-video`).

Config: `tools/eval_video/eval.yaml` = `config/ubp.yaml` + `output_gain` 1.0 and
zero `rest_offsets` (production elbow gain 3.0 and the auto rest offsets make the
command deliberately differ from the operator pose, which would make A6/A9
meaningless). `--config config/ubp.yaml` evaluates the production mapping.

## A. Public video (no 3D ground truth), per clip

Clips (`clips.json`): `nsl_anthem` (waist-up signer, 1080×1920), `wt_sofie`
(teleop-like framing: seated signer at ~1.5–2 m, 1920×1080, 25 fps) and
`gsl_bicycle` (full body standing at ~4 m, shoulder width ≈ 9 % of the frame
width, backlit — out of the teleop domain for hands; kept for body/L-R tests).

"In view": a manually noted source-frame range per clip (`clips.json`
`in_view` + `in_view_note`, decided from a 12-frame contact sheet) in which one
person's upper body (shoulders, elbows, wrists) is inside the image. Overridable
with `--in-view a:b`. All rates below use in-view frames only. Video is
resampled to `--target-fps` (default 30, never above the source fps — a 25 fps
clip runs at 25; the control cycle is set to the same). `metrics.json` `meta.git`
records HEAD and sha256 of the tracked diff (whole tree and pipeline dirs) the
run used.

| id | metric | threshold | how it is measured |
|---|---|---|---|
| A1 | upper-body detection | ≥ 95 % | 6 arm keypoints of the **assembled SkeletonFrame** finite, non-zero, confidence > 0 (visibility-gated joints are `[0,0,0]`/0). RTMPose without depth: 2D score ≥ `tracker.pose.min_visibility`. |
| A2 | TeleopStep usable | ≥ 95 % per mode | stage not in {no_body, align_err, nan_hold, no_arms}. |
| A3 | hand present | ≥ 85 % | denominator (decision 1): wrists with score ≥ min_visibility whose hand region (0.75 × forearm around the wrist) is inside the image; numerator: a `HandDetection` assigned to that side with all forwarded landmarks finite (MediaPipe backend: all 21, wrist-centred crop + full-frame fallback, sides assigned 1:1 to the body wrists). Info: `hand_rate` = all wrists inside [0,1]² (the pre-decision denominator). |
| A4 | L/R identity swaps | = 0 | measured on the 2D detection the pipeline USES, i.e. after the sidecar's temporal L/R guard (`tracker/lr_guard.py`); the raw model output's count and the guard's swapped/rejected frames are reported next to it (note: guard and metric are both continuity-based, so confirm corrected frames visually on the keyframes). 2D, consecutive frames only: (a) sign of `right_shoulder.x − left_shoulder.x` flips while both widths ≥ 25 % of the clip median; (b) crossing the (elbow, wrist) pairs is < 0.5 × the same-side cost and wrists are ≥ 25 % median shoulder width apart. |
| A5 | bone-length CV (world3d only) | upper arm ≤ 10 %, forearm ≤ 10 %, shoulder width ≤ 5 % | std/mean over frames with both endpoints valid, on the assembled SkeletonFrame; max over left/right. FAIL → BLOCKED (decision 3). |
| A6 | analytic FK consistency | p50 ≤ 2°, p95 ≤ 5°, every kinematics table | MuJoCo FK of the model named by the run's `retarget.robot.kinematics` (see FK models) of the **raw** analytic command (after output gain, before filter) vs the aligned operator upper-arm (elbow) and forearm (wrist) directions mapped by `operator_to_robot_R`; max of the two; arm-frames with any arm joint within 1e-3 rad of a soft/IK limit excluded (count reported). Filtered-command FK reported too. |
| A7 | numik IK | residual p95 ≤ 1.0 cm, convergence ≥ 99 % | per solve, `|target − FK|` for elbow and wrist (targets as `RobotModel.solve_arm` built them, incl. the step limiter); "reachable" = solution not at an IK joint limit; converged = `‖[e_elbow; e_wrist]‖ < robot.ik.pos_tol` (the DLS stop rule). Both over reachable solves; all-solve rate also reported. |
| A8 | smoothness — INFO (decision 4) | filtered `|Δq|` p95 ≤ 0.05 rad/frame (max over arm joints); sent velocity ≤ 3 rad/s | filtered = TeleopStep filter output (consecutive cmd frames); sent = what `SafetyLayer` passed to the (capture) publisher, velocity per joint between consecutive sends on the virtual clock. Context metric: operator segment turn rate (rad/frame). `a8_supplement` = commanded max-joint `|Δq|` p95 vs operator turn-rate p95 (`ratio`, `pipeline_added_p95`). |
| A8b | pipeline-added jitter (decisions 4, 5) | per joint group ratio ≤ 1.2 per mode; max sent velocity ≤ 3 rad/s | arm group: filtered max-joint `|Δq|` p95 / operator upper-arm + forearm turn-rate p95; wrist group: filtered max-joint `|Δq|` p95 / operator hand-orientation turn-rate p95 (hand frame from hand wrist / index MCP / pinky MCP, pairs without a hand excluded from both); both on the smoothed aligned input of the IK, consecutive cmd frames; missing ratio of a commanded group = FAIL. Also reported: `wrist_at_velocity_cap`. |
| A10 | hand-orientation input (decision 6) | p95 ≤ 0.35 rad/frame at 30 fps (× fps/30) | operator hand frame (hand wrist / index MCP / pinky MCP on the aligned IK input) relative rotation between consecutive cmd frames; max over modes. Not PASS → the A8b wrist group is INVALID. Info: the same rate without sidecar-held hands. |
| A9 | limit saturation | ≤ 10 % per joint | filtered command within 1e-3 rad of `filter.mechanical_limits × joint_limits_factor`. (Elbow at 0 = a straight arm also counts.) |

## B. Synthetic ground truth (offline, deterministic: `synth_gt.py`, `tests/test_eval_synthetic_gt.py`)

GT: random arm configs (seeded; upper arm ≥ 25° from vertical, elbow 0.35–2.2 rad,
inside limits, no two keypoint discs overlapping in the image, all keypoints
≥ 20 px inside; shoulder roll inside the analytic decomposition's canonical
range: ubp 0.3–1.4 rad, upperbody_sim 0.5–2.3 rad) → MuJoCo FK of the lane's GT
model (Mode A: the model of its kinematics table, once per table; Mode N:
`cfg.robot`) → a human skeleton read in the torso frame T (+x right, +y up,
**+z forward**) → camera (person facing a 1280×960, f = 1200 px pinhole at 2 m).

Paths: **world3d_hip** (`Raw2D.world_xyz` → `MediaPipeBodyBackend.lift` → sidecar
adapter, schema-validated) and **pixel2d + depth** (stand-in rtmlib model →
`detect_2d` → pixel2d adapter → `RTMPoseBodyBackend.lift` with the config's full
depth_lift chain on a z-buffered disc depth image), plus a **selfie mirror** case
(image flipped and L/R names swapped; expected output = the mirrored config, the
mirror rule derived numerically from the model). Each config is held 40 frames
after a 32-frame rest/calibration lead-in; the raw (pre-filter) command of the
last frame is compared.

| id | threshold |
|---|---|
| B1 | noise-free: analytic max joint error ≤ 0.5°; numik max wrist position error ≤ 1 mm |
| B2 | σ = 1 px 2D noise, σ = 5 mm depth (and 5 mm world-landmark) noise: joint error p95 ≤ 5° |
| B3 | one joint of one arm +0.3 rad from a base pose: that joint moves with the GT sign by ≥ 0.5 × 0.3 rad, the other arm by < 0.5° |

`--gt-forward-sign -1` builds GT in the convention the *current* aligner/model
pair implies (model −z = forward). It is a **harness self-check** only (numik
must pass it), not an acceptance run.
