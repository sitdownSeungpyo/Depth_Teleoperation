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
   and a ≤ 100 ms dropout bridge; no added latency (nothing is delayed). The
   gate (as committed in 91e84d2): a hand whose palm frame (landmarks 0 / 5 / 17)
   differs from the last ACCEPTED hand by more than `ORI_MAX_RATE_RAD_S` (24 rad/s)
   × the frame step — the time since the previous temporal call (`detect()`),
   not the time since the last accepted hand — is replaced by that last accepted
   hand ("held"), at most `ORI_CONFIRM` = 3 frames in a row, then the new
   orientation is accepted; the reference is dropped after `ORI_RESET_MS` = 200 ms
   (right after a reset, with no previous call, the step is the time since the
   last accepted hand). Before 91e84d2 the allowance was 24 rad/s × the time
   since the last accepted hand, so it widened with every held frame (≥ π after
   4 frames at 25 fps) and let MediaPipe's palm flips through during exactly
   the flip sequences (wt_sofie: alternating ~2.5 rad flips accepted on the
   2nd–3rd held frame). Since hw-safety re-review #7 F2 the dropout time counts
   too: the reference time is the later of the side's last accepted and last
   gate-held frame, and the gap beyond one frame step adds
   `ORI_BRIDGE_RATE_RAD_S` (10 rad/s, the real-wrist bound) × that time (with the
   one-frame allowance a real 7.5 rad/s turn across a 3-frame dropout was held
   ~100 ms, then emitted as one 1.75 rad step; at 24 rad/s a 2.5 rad flip after
   a 2-frame dropout at 25 fps would pass). Cached detection, 896b29e → F2:
   wt_sofie A10 0.4034 → 0.4005 (25 fps), A8b wrist 0.714 → 0.719, A3 0.978 →
   0.980; nsl_anthem A10 0.313 → 0.316, A9 0.099 → 0.099, A8b wrist 0.851 → 0.843,
   A3 0.979 → 0.979. wt_sofie on 91e84d2 (cached detection, hand
   post-processing replayed): A10 0.403 rad/frame at 25 fps = 0.336 at 30 fps
   (PASS), A8b wrist 0.714. 90-frame
   nsl_anthem smoke, A10 p95: 0.876 (IMAGE crops) → 0.738 (VIDEO crops) →
   0.353 (+ gate) → 0.348 (+ hold, PASS). Full clips on 1babfe9 still failed
   (anthem 0.374, sofie 0.424 at 30 fps); second step (sidecar): One-Euro
   smoothing of the palm orientation on SO(3), speed estimate capped by the 2D
   image-shape change, cutoff lowered for edge-on palms (`ORI_SMOOTH_*`; lag
   ≤ 50 ms at 3 rad/s for a well-spread palm, up to 3.3× for edge-on ones):
   anthem 0.327 → 0.310, sofie 0.361 → 0.349 at 30 fps (PASS, sofie marginal).
   A 2D-veto variant of the outlier gate gave no measurable gain and was dropped.

7. **B4 + A11 (hw-safety review, 2026-11-29; thresholds fixed before the fix
   lands).** A6 excludes limit-saturated frames and is per-frame direction only,
   so it hid: on ubp a sideways arm crossing horizontal flips the shoulder
   pitch/yaw branch (forearm error up to 176°, wrist 1.5 m/s); a straight arm's
   shoulder yaw jumps ±π under 0.5–2° keypoint noise; the wrist yaw swings on
   hand dropout / engage (reviewer scripts `scratchpad/hwrev/`). New criteria,
   evaluated on what the robot is SENT (TeleopStep filter + SafetyLayer 3 rad/s
   slew), forward kinematics of the lane's model:
   - **B4a** (synthetic, noise-free, both Mode A kinematics + Mode N): slow
     continuous trajectories (smooth ease-in/out profile s = (1 − cos πx)/2,
     no velocity step) — sideways raise through horizontal −5° → +5°
     over 2 s with the forearm straight / up / forward, forward reach (hanging
     → horizontal), elbow bend 0 → 100° from straight, hanging: at **every**
     frame (saturated included) FK forearm direction error ≤ **5°** and FK wrist
     speed ≤ **1.5 ×** operator wrist speed **+ 0.05 m/s**.
   - **B4b**: operator still at hanging / forward reach / T-pose with i.i.d.
     keypoint direction noise 0.5° and 1°: FK wrist speed p99 ≤ **0.05 m/s**
     and every arm joint's excursion ≤ **5°**.
   - **B4c**: 5-frame hand dropout with arm and hand otherwise steady (wrist
     joints at ≈ +26° / ±32°): wrist joints move ≤ **2°** (Mode A only).
   - **A11** (public video, per mode): commanded FK wrist speed / (operator
     wrist speed scaled by robot / operator arm length + 0.05 m/s) p95 ≤ **1.5**,
     and **no** cmd frame with FK forearm direction error > **30°** (all
     frames, saturated included).
   Implementation: `tools/eval_video/dynamics.py` (B4, `--gate`),
   `run_eval._a11` (A11); operator link lengths in B4 = the lane's robot link
   lengths, so speeds are directly comparable.

8. **Lag-tolerant B4a / A11 (2026-11-29).** B4a and A11 are meant to catch
   branch flips and overshoot, not the approved 3 rad/s output slew or filter
   lag. Evidence (zero-lag definition, 1babfe9): B4a forward reach / elbow bend
   failed on every lane, numik included, with 10.6–11.9° at the mid-motion
   peak returning to ~0 at the end hold; A11 forearm errors > 30° came in
   consecutive runs on all modes (anthem 76–117 frames, sofie 23–58) while the
   pre-slew command stayed ≤ 23–44°, the signing operators turning at ~3.7
   rad/s (above the slew). Redefinition, thresholds unchanged:
   - forearm error per frame = **min over delay d ∈ [0, D]** of the FK forearm
     direction vs the operator's at t − d; B4a D = **150 ms**, A11 D = **250 ms**;
     B4a ≤ 5° every frame, A11 no frame > 30°;
   - speed: the reference is the best-matching delayed operator wrist speed
     (max over the same d); a frame where the robot wrist moves toward the
     operator's current wrist (cos ≥ 0.7, ending closer, no overshoot) no
     faster than the slew-limited joints can produce (3 rad/s × Σ_j ‖J_j‖, FK
     Jacobian) is catching up and not penalised; anything faster, or moving
     away, counts (B4a: excess ≤ 0; A11: ratio p95 ≤ 1.5 with catching-up
     frames capped at 1);
   - the zero-lag numbers are reported as INFO, plus **L1** (INFO): command lag
     = cross-correlation peak of the commanded vs operator forearm direction
     (ms, per mode / scenario; none when the operator does not move ≥ 2°).
   Sanity check: the ubp forearm-forward horizontal crossing (forearm error
   175°) still FAILs under the lag-tolerant definition.

9. **A11 exclusions, nsl_anthem (2026-11-29).** Frames (k, 30 fps) 298–300,
   348–349, 659 of the LEFT arm are BLOCKED (model) for A11 only. Evidence
   (`scratchpad/scripts/{a11diag,cons2d3d,zoom}.py`): 2D detection is correct
   (zoomed keyframes; scores 0.70–0.93; no swap / occlusion / elbow-wrist
   confusion), but MediaPipe's world-landmark left forearm contradicts its own
   2D: 3D length 0.065–0.146 m vs ≥ 0.087–0.185 m implied by the 2D projection
   (a segment cannot be shorter than its image), in-plane direction 30–43° off
   at 296–302, 64–81 % along depth at 344–351 while the 2D forearm is in-plane,
   3D direction jumping 10–22°/frame while 2D moves 0.4–4.6°. Mode N fails on
   the same frames (same input). Mechanism: `clips.json` → `"blocked": {"A11":
   {side, frames, reason}}`; the excluded side-frames leave the gated forearm
   statistics but are printed by the CLI and listed in `metrics.json` /
   `report.md` with their errors; every other frame still gates (> 30° → FAIL).
   No other criterion and no other clip is affected.
   Addendum (2026-11-30, diagnosis only, no gate change; A11 nsl_anthem stays
   FAIL): the left-arm frames that still fail right after the exclusions
   (k = 301–304 on 91e84d2: ubp 301–302 at 33.9 / 32.0°, upperbody_sim 301–303
   up to 37.9°, numik 301–304 up to 38.0°; 301–306 in the earlier diagnosis) are
   the command catching up, not a pipeline flip. At 294–300 the operator's
   aligned forearm turns 7–11 rad/s (upper arm < 1 rad/s) and the raw
   analytic_ubp command moves shoulder yaw at up to 16.3 rad/s and the elbow at
   7–10 rad/s, while the approved output limits are 3 rad/s slew + 30 rad/s²
   acceleration. The filtered command trails the raw one by up to 0.94 rad
   (shoulder yaw, k 296) / 0.88 rad (elbow, k 300), which at 3 rad/s is
   ≥ 0.3 s of catch-up. The orchestrator's diagnosis puts the catch-up of the
   sent pose at > 0.5 s, beyond the 250 ms lag tolerance of decision 8 (sent-pose
   timing not re-measured here; `scratchpad/fx/d1314/slew_probe.py` measures the
   operator and raw / filtered rates).
10. **Operator lock (SAFETY, 2026-11-29; `tracker/operator_lock.py`).** Both
    body backends keep ONE operator with continuity instead of "person 0"
    (RTMPose returned people in detector order: 104 person-switch jumps in 668
    frames on tum_sitting_static). Acquisition: full upper body (both shoulders,
    elbows, wrists at score >= 0.5), largest shoulder width x centrality.
    Tracking: label-agnostic torso distance / torso scale (max of shoulder
    width and shoulder-to-hip-midpoint distance); best > 0.5 or a second
    candidate within 0.25 of it -> no body this frame (D8 holds / ramps /
    E-stops). Released after > 5 consecutive frames without the operator
    (re-acquisition is restricted to the enrolled operator: decision 13); the
    re-acquisition frame carries `Raw2D.reacquired`, on which RTMPose rebuilds
    its temporal depth-lift state (temporal median, segment gate, bone
    stabiliser, robust lifter) and the sidecar resets the L/R guard and the
    hand backend's temporal state. MediaPipe keeps `num_poses=1` (the lock
    still refuses a different person in its single output): `num_poses=2`
    degraded the single operator's landmarks on nsl_anthem (A11 frames > 30 deg
    0 -> 83, A8b arm 1.17 -> 1.77). Selection happens in the sidecar; the C++
    runtime receives one body per RESULT and needs no change
    (`cpp/tools/golden/gen_golden.py --check` still OK with the lock on: its
    stand-in model returns one full-upper-body person). The detect/lift split
    goldens in `tests/test_detect_2d_split.py` and the single-person lift tests
    in `tests/test_rtmpose_body_backend.py` use `operator_lock=False`.
11. **world3d arm self-consistency gate: measured, OFF (2026-11-29).**
    `itu_sidecar/pipeline.world3d_arm_inconsistency`: per arm, a segment whose
    3D length < 0.8 x its weak-perspective 2D-implied length (scale = 2D / 3D
    in-plane shoulder width) or whose in-plane direction is > 25 deg off its 2D
    sets that arm's elbow + wrist confidence to 0 (no corrected 3D). On
    nsl_anthem it rejected 354 left + 431 right of 928 arm-frames (279 on the
    LEFT UPPER arm: a systematic scale bias of MediaPipe world limb lengths vs
    shoulder width, not frame outliers): A2 numik 0.81, A11 frames > 30 deg
    0 -> 227; wt_sofie 799 + 470 of 1500, A2 numik 0.79, A11 0 -> 407 (holding
    an arm while the operator keeps moving is itself an A11 error). A looser
    0.5 / 45 deg variant (31 / 66 arm-frames) still made A11 worse on both
    clips. So the gate stays off by default (`PipelineEngine(
    world3d_consistency=False)`, `run_eval --world3d-gate` to measure), and
    decision 9's exclusion list stays: A11 on nsl_anthem does not pass without
    it (`run_eval --ignore-blocked`).
12. **B4b residual accepted, keypoint smoother kept at 1.5 / 0.03 (2026-11-29).**
    After the hw-safety F-A..F-F fixes, B4a and B4c PASS; B4b fails only on
    still poses with 1° keypoint noise (analytic wrist speed p99 0.055–0.077 m/s
    > 0.05, excursion ~1°, well under the 5° limit). A keypoint smoother of
    0.2 / 8 passed B4b, but regressed the real clips: nsl_anthem A7 0.977 →
    0.937, A10 0.31 → 0.45 (FAIL), A11 max forearm error 25 → 52.5°; wt_sofie A7
    0.998 → 0.971, A10 → 0.67 (FAIL), A11 11 → 30.0° (FAIL). It also failed
    synth B1_numik (1.11 mm). 0.3 / 4 and 0.5 / 2 did not satisfy both either.
    The residual B4b is not a hazard (sub-degree jitter of a still pose), so
    production keeps 1.5 / 0.03 and `filter.max_acceleration_rad_s2: 30`.
    With that smoother (L1 command lag 167 ms) and the acceleration limit, B4a
    forward_reach also exceeds 5 deg on the upperbody_sim pole departure
    (analytic 5.62 deg; accel 60 / off: 5.02 / 4.84) and in numik (5.79 deg;
    off: 5.07, pre-existing — 6.41 on 1babfe9). Both are accepted here as
    well; every other B4a scenario, incl. all of analytic_ubp (the hardware
    model), stays strict.
    `tests/test_eval_dynamics.py` gates B4a (minus those two) + B4c strictly
    and marks B4b and the two forward_reach cases `xfail(strict=True)`, so they flip loudly
    once a per-keypoint-group
    smoother (arm vs hand / wrist points) passes B4b without regressing the
    clips.
    Addendum (2026-11-29): the per-keypoint-group smoother was tried and
    abandoned — splitting the hand points off only fixed A10; every arm-point
    setting below 1.5 Hz that helped B4 regressed nsl_anthem A11 / A7 (arm
    0.7 / 1.0: B4b PASS, A11 38–41°, A7 0.969; 0.5 / 2.0: A11 43–44°, A7 0.959;
    0.2 / 8: B4 PASS, A11 52.5°, A7 0.937; baseline 30.5 / 36.3°, 0.978). The
    xfails stay. Known kinematic limitation (accepted, not gated): a slow
    crossing of the ubp lateral pole (arm sideways, along the pitch axis,
    passing ~3° off it with a bent elbow) counter-rotates shoulder pitch and
    yaw by ~155–170° of joint path with a bounded 6.8 cm hand deviation
    (`rr3/probe/pole.py`); the shoulder cone is not widened (that re-fails
    B4a forward_reach).

13. **Operator identity + `operator_reacquired` (SAFETY, hw-safety re-review #3,
    2026-11-29).** Decision 10's lock released after a 6-frame gap and then
    acquired *anyone* with a full upper body (a bystander, steered with the
    operator's calibration); an occluder in the operator's image spot was
    tracked. Now (`tracker/operator_lock.py` module doc):
    - the first acquisition enrolls the operator: torso clothing-colour
      signature (12 soft hue bins of chromatic + 4 brightness bins of
      achromatic pixels of the shoulder-hip box shrunk 25 %, arm/hand pixels
      masked out; mean of the first 30 accepted frames), torso scale and
      position;
    - tracking rejects a frame (no body; D8) on a signature step > 0.45
      (Hellinger, vs the EMA of accepted frames), a distance > 0.72 from the
      enrolled signature, or a torso-scale change > x1.3 vs the last 5 frames;
    - after a loss only a candidate matching the signature (<= 0.72), within
      1.5 torso scales of where the operator was last seen and x1.3 of its
      scale, for 5 consecutive frames, is re-acquired; nobody else ever is.
      A session never re-enrolls (new operator = sidecar / tracker restart);
    - every acquiring frame (the first one included) sets
      `Raw2D/BodyDetection.reacquired` -> RESULT `body.operator_reacquired`
      (protocol minor 1) and `SkeletonFrame.operator_reacquired` (Python live
      path, `RealSenseTracker`, which also resets the hand backend; RTMPose
      rebuilds its depth-lift state itself). Core latches a HOLD on it that
      only a deadman release -> press clears. `run_eval` records the flag per
      frame but does not forward it (no deadman offline);
    - the flag is one frame long, so its producers keep it sticky until a frame
      with a body is delivered (hw-safety re-review #4): the sidecar puts it on
      the next RESULT with a body when the acquiring frame produced none (L/R
      guard reject, exception after detection), and `RealSenseTracker` moves
      it to the next frame when a flagged frame is replaced in its latest-slot
      before any reader took it. Downstream (app loop slot, C++ RESULT drops)
      is handled there;
    - the HOLD does NOT block D8: during a loss the grace -> ramp -> E-stop
      sequence still runs; the HOLD only blocks *resuming* teleoperation until
      a deadman release -> press;
    - the FIRST acquisition has no identity check by design (nothing enrolled
      yet; whoever is acquired is enrolled). Its barrier is the startup HOLD:
      that frame is flagged too, so the robot does not move until the person at
      the deadman releases and presses it.

    Measured margins (`scratchpad/scripts/idcal.py`; enrolled = mean of 30
    frames): signature distance to the enrolled one, same person max 0.671
    (nsl_anthem), 0.669 (wt_sofie), 0.347 (TUM right person); a different
    person (TUM fr3 sitting_static, the other of two) min 0.499, p50 0.767,
    10.4 % of frames < 0.7. Step vs EMA, same person max 0.443 / 0.435 /
    0.416; at a person switch min 0.462. Frame-to-frame scale, same person max
    1.055 in domain, 1.19 at TUM range. **Colour alone does not separate
    people** (0.72 accepts ~10 % of the other TUM person's frames; the step
    margin is 0.02): position, scale and the 5-frame confirmation make the
    re-acquisition conservative, and the deadman re-press latch is the barrier.
    Not detected: a person in the same clothes who takes the operator's place
    at the same scale without a step (continuous track) or within 1.5 torso
    scales after a loss -- the latch forces the operator to re-arm.
    On the gate clips the identity checks rejected 0 of 927 (nsl_anthem) /
    1486 (wt_sofie) tracked frames and 1 of 667 on tum_sitting_static
    (RTMPose, scale jump); the sidecar output on nsl_anthem / wt_sofie is
    identical to 1e17044 frame for frame.

14. **A8b arm group per side (2026-11-30).** Decision 5 divided the fastest arm
    joint's `|Δq|` p95 (either arm) by the p95 of all four segment series
    pooled over both arms, so a quieter arm and the slower upper arms lowered
    the denominator of the busier arm's joints. Now each arm's ratio = that
    arm's max-joint `|Δq|` p95 (shoulder pitch / roll / yaw, elbow) / that same
    arm's upper-arm + forearm turn-rate p95 (same consecutive aligned pairs as
    before, split by side); the group passes when both sides are ≤ **1.2**. A
    side without joint deltas or without driver samples is excluded; no side
    at all = FAIL (as before); a side with data whose driver p95 is 0 is inf
    (FAIL), never excluded (`metrics.group_ratio_per_side`). The pooled value is
    still reported (`info_arm_pooled`, INFO). Wrist group, velocity limit and
    threshold unchanged. Evidence (91e84d2, cached detection, hand
    post-processing replayed; `scratchpad/fx/a8bdefs.py`, `d1314/`): the
    filtered arm-joint `|Δq|` p95 is ≤ the raw (pre-filter) command's for every
    arm joint, mode and clip (the filter removes motion, it adds none); driver
    p95 per side nsl_anthem left 0.160 / right 0.087 vs pooled 0.124 rad/frame,
    wt_sofie 0.161 / 0.100 vs 0.129. Arm ratio left / right (pooled):
    nsl_anthem ubp 0.861 / 0.850 (1.114), upperbody_sim 1.268 / 1.450 (1.640),
    numik 1.246 / 1.335 (1.611) → still FAIL on upperbody_sim and numik;
    wt_sofie ubp 0.822 / 0.936 (1.023), upperbody_sim 1.093 / 1.168 (1.360),
    numik 1.086 / 0.780 (1.352) → PASS. On nsl_anthem the remaining excess is
    not filter jitter (filtered ≤ raw): the raw retarget / IK command turns the
    joints faster than the segments turn (joint-space amplification), which
    this criterion still reports as a FAIL.

15. **A11 rule-based model-inconsistency exclusion: evaluated 2026-11-30 and
    REJECTED (not a gate mechanism; do not retry in this form).** Proposal: on
    MediaPipe world landmarks, exclude an A11 side-frame automatically when the
    model's 3D forearm contradicts its own 2D (instead of decision 9's
    hand-picked list), failing A11 when > 5 % of a mode's gated side-frames are
    excluded. Tested definition (pinhole, principal point at the image centre,
    long-side FOV <= 75 deg so f >= f_min; scale k = 2D / 3D in-plane shoulder
    width): *length* = 3D forearm < 0.8 x L_min, L_min = (l2 / k) * max(0, 1 +
    min(dz_near, 0) * k / f_min) / sqrt(1 + r^2), r = |elbow px - centre| / f_min;
    *direction* = in-plane 3D vs 2D direction > 30 deg + asin(r |dz| / |dxy|)
    for a 2D forearm >= 0.25 x shoulder width. A true pinhole projection is
    never flagged (checked on 400 random arms), so every flag is a real
    disagreement. Evidence (91e84d2, cached detection; `scratchpad/fx/d1314/`,
    code kept in `d1314/d15_backup/`):
    - nsl_anthem: 129 / 129 / 130 of 1798 / 1798 / 1856 side-frames (ubp /
      upperbody_sim / numik) = 7.2 / 7.2 / 7.0 % -> A11 FAIL on the 5 % guard
      alone. Most flagged frames are *length* flags with a length ratio of
      about 0.75 and the in-plane direction within 5 deg (e.g. right arm 170-183,
      582-586), with A11 errors < 5 deg: the test catches MediaPipe's systematic
      limb / shoulder-width scale bias (as decision 11 found for the sidecar
      gate), not outliers. Of decision 9's frames it flags only 298; 299-301
      (direction 31.5 / 29.6 / 31.1 deg vs allowance 31.6 / 32.2 / 35.0 deg, length
      ratio 0.88-0.91) would be re-gated at 34.9-39.1 deg.
    - wt_sofie: 19 of 2908 / 2908 / 2966 (0.65 %), all left arm, A11 errors
      <= 5.1 deg; A11 PASS with or without it.
    Decision 9's list stays in `clips.json` unchanged.

**In-domain validation of the production path requires a RealSense capture on
the real rig (hardware step for the user).** See "A on RGB-D" below.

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
| A8b | pipeline-added jitter (decisions 4, 5, 14) | per joint group ratio ≤ 1.2 per mode (arm: each side); max sent velocity ≤ 3 rad/s | arm group, per side (decision 14): that arm's filtered max-joint `|Δq|` p95 / that arm's operator upper-arm + forearm turn-rate p95 (pooled two-arm ratio = INFO); wrist group: filtered max-joint `|Δq|` p95 / operator hand-orientation turn-rate p95 (hand frame from hand wrist / index MCP / pinky MCP, pairs without a hand excluded from both); both on the smoothed aligned input of the IK, consecutive cmd frames; missing ratio of a commanded group = FAIL. Also reported: `wrist_at_velocity_cap`. |
| A10 | hand-orientation input (decision 6) | p95 ≤ 0.35 rad/frame at 30 fps (× fps/30) | operator hand frame (hand wrist / index MCP / pinky MCP on the aligned IK input) relative rotation between consecutive cmd frames; max over modes. Not PASS → the A8b wrist group is INVALID. Info: the same rate without sidecar-held hands. |
| A11 | commanded motion vs operator (decisions 7, 8) | wrist speed ratio p95 ≤ 1.5; lag-tolerant FK forearm error ≤ 30° on every frame | per mode, every cmd frame incl. limit-saturated ones; commanded = the SENT pose at the frame time; forearm error = min over d ∈ [0, 250 ms] vs the operator at t − d; ratio = FK wrist speed (relative to the shoulder) / (best-matching delayed operator wrist speed relative to the shoulder × robot/operator arm length + 0.05 m/s), slew-limited catch-up capped at 1. INFO: zero-lag versions, L1 command lag. |
| A9 | limit saturation | ≤ 10 % per joint | filtered command within 1e-3 rad of `filter.mechanical_limits × joint_limits_factor`. (Elbow at 0 = a straight arm also counts.) |

## A on RGB-D (production path)

`--rgbd-dir DIR --rgbd-preset tum-fr3|tum-fr2|camera.json` (or a `clips.json`
entry with `rgbd_preset`; `camera.json` = the file a `capture_realsense.py`
recording carries, used automatically when present) feeds an aligned RGB + depth sequence (TUM RGB-D layout,
`tools/eval_video/rgbd_source.py`) through the production path: RGB → RTMPose
`detect_2d` (sidecar pixel2d, schema-validated) → `RTMPoseBodyBackend.lift`
with the recorded depth frame, the sequence's pinhole intrinsics and depth
scale (the `tracker/depth_lift` chain: robust depth, temporal median, segment
gate, bone stabilizer) → assembly → TeleopStep. No synthetic depth. A5 gates on
this path (decision 3 covers MediaPipe world landmarks only). The same
sequence with `--backend mediapipe` gives the world-landmark A5 for comparison.

**In-domain validation of the production path requires a RealSense capture on
the real rig (hardware step for the user).** No legally downloadable RGB-D
recording with teleop framing was found (2026-11-29: TUM RGB-D, CC BY 4.0 —
side-on / two-person / moving-camera scenes, all OUT_OF_DOMAIN; Berkeley MHAD
unreachable; CMU Panoptic non-commercial with unregistered Kinect depth; NTU
RGB+D needs an agreement). A short recording of one operator facing the camera
at 1–2 m is enough to run this gate in domain.

### Recording procedure (user, on the rig; camera only)

`tools/eval_video/capture_realsense.py` records colour + depth aligned to colour
(640×480 @ 30 by default) into the TUM layout above plus `camera.json`
(colour intrinsics, depth scale, serial, firmware, frame/timeout counts, the
prompts). It only starts, reads and stops the camera streams: no device option
is set, nothing is reset or flashed, and nothing robot-side is imported. Run it
with the teleop app / robot **not** running (the camera can be opened by one
process only). A failed or aborted run leaves no capture directory (exit 2 bad
arguments / OUT exists, 3 no device, 4 frame timeout / disconnect, 5 disk
write, 130 aborted); `--keep-partial` keeps the temporary directory for
inspection.

```powershell
# 1. camera check (read-only, 3 s)
python -m app.check_camera
# 2. record: 35 s after a 5 s countdown, live preview with the current prompt
#    (ESC aborts, nothing saved); --no-preview for console prompts only
python tools/eval_video/capture_realsense.py --out captures\rig_01
# 3. gate on the production path (RTMPose + recorded depth; camera.json picked up automatically)
python tools/eval_video/run_eval.py --rgbd-dir captures\rig_01 --backend rtmpose `
    --hand-model <models>\hand_landmarker.task --out <out>\rig_01_rtmpose --gate
# 4. optional comparison: MediaPipe world landmarks on the same frames
python tools/eval_video/run_eval.py --rgbd-dir captures\rig_01 --backend mediapipe `
    --pose-model <models>\pose_landmarker_heavy.task --hand-model <models>\hand_landmarker.task `
    --out <out>\rig_01_mediapipe --gate
```

Setup: one operator, camera at the rig's mounting position, operator 1–2 m
away, upper body and both hands in view, no one else in view (an optional
second recording with a bystander walking behind exercises the operator lock,
decision 10). Keep captures outside the repo or uncommitted (they contain a
person's images). Prompts (printed before the countdown, announced on the
console and in the preview at their time):

| Time | Motion |
|---|---|
| 0–3 s | Calibration: face the camera 1-2 m away, upper body and both hands in view, arms relaxed hanging at your sides, hold still |
| 3–7 s | Both arms: slow forward reach to shoulder height and back, twice |
| 7–11 s | Both arms: slow sideways raise to shoulder height and back down, twice |
| 11–15 s | Elbows: bring both hands up to your shoulders and back down, twice |
| 15–19 s | Wrists: forearms pointing forward, turn the palms up and down slowly, three times |
| 19–23 s | Cross-body: right hand to the left shoulder and back, then left hand to the right shoulder |
| 23–26 s | Fast: one quick forward reach and back with the right arm, then the left arm |
| 26–28 s | Arms relaxed at your sides, hold still |
| 28–31 s | Step fully out of the camera view, wait 2 s, return to the same spot |
| 31–35 s | Back in position: arms relaxed at your sides, hold still (end) |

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
| B4a/b/c | closed-loop dynamics through filter + 3 rad/s slew (decision 7; `python tools/eval_video/dynamics.py --gate`) |

`--gt-forward-sign -1` builds GT in the convention the *current* aligner/model
pair implies (model −z = forward). It is a **harness self-check** only (numik
must pass it), not an acceptance run.
