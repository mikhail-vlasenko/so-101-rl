# TODO

## Wrist-only lift

- Compare global and adaptive GRU spread with both independent and correlated
  noise across matched seeds. Hold full-DR updates and their learning rates
  equal, then compare unassisted lifts and recoveries alongside time to each gate.
- Match active steps for the 1× and 6× wrist GRU runs and compare independent
  and persistent noise at 6×. Evaluate on held-out clutter and matched
  disturbances that force a retry. Track empty closures separately from
  completed recoveries.
- Isolate remaining jaw-mesh contact and initial sponge-floor differences
  on matched CPU and Warp states. Check whether these change grasp retention
  across harder approaches and sponge orientations.
- Compare feedforward and recurrent recovery under identical 10 s training
  budgets. Track loss of sponge visibility and repeated empty closures on
  cluttered desks.
- Include mid-reach shifts during training and compare live, frozen and
  constant frames on held-out shifts in both directions.
- Inspect the highest-force table strikes and peak penetration on missed
  grasps. Test whether slowing the last few centimeters reduces these peaks
  without increasing table sliding, then replay the setpoints on CPU.
- Measure the HiWonder 2 MP intrinsics and distortion at the chosen focus.
  Compare the 1080-square crop, foam and scrub colors, blur and area reduction
  with matched stills and moving clips before powered trials.
- Capture actual desk edges with and without yellow distractors. Compare
  paired lift rates on those backgrounds and synthetic desk clutter.
- Separate partial occlusion from color confusion by swapping the raised
  props' colors in place. Track which failed starts lose sight of the
  sponge during approach and test whether a short RGB history helps.
- Weigh the printed wrist bracket and uncabled camera separately. Fit the
  payload inertia and contact boxes to the mounted hardware. Check the lens
  pose and fingertip visibility through closure on the 20 mm board.
- Once the camera is mounted, recheck clearance and encoder compliance, repeat
  System ID with the measured payload in the replay scene, and compare the
  original bare-arm fit plus payload against the new mounted recordings.
- Measure the real board extent and position relative to the arm. Check
  visibility of the board edges at typical starts against the simulator.
- Check the wrist-flex setpoint drift on matched CPU and Warp commands near
  saturation. Isolate gravity precision from the braking law and compare
  loaded grasp timing on the recorded commands.
- Compare learning curves for 16- and 32-channel encoders with native 32²
  and averaged 64² inputs at 4,096 worlds and minibatches of 6,144. Track
  held-out lift success per hour and per step against the 1,024-world
  reference across multiple seeds.
- Calibrate the wrist mount and encoder noise ranges. Evaluate lighting
  direction, actuation and contact variation before hardware evaluation.

## Real-arm shake

- Check shoulder-lift bias across loaded holds and the reach trajectory before
  selecting a fitted drive for deployment.
- If the links visibly wobble while the encoder is quiet, check the base clamp,
  horns and fasteners and repeat the opposite-direction backlash measurement.
- Verify servo speed units against measured motion before changing the profile
  model.
- Replay the seven- and ten-packet soft stops against the same bare-arm
  fit. Compare tracking and settling across postures to decide whether
  the new packet cadence warrants a refit.

## Before frozen hardware evaluation

- Check close focus, distortion, mounting clearance and cable travel. Record
  camera timestamps, frame gaps, encoder ages and command arrival times on
  the target setup. Fit the wrist timing model and check for burst losses.
- Verify temperature, overload protection and torque limits on each servo,
  check supply headroom and test the stop procedure before powered rollouts.
  Start clear of fixtures and table edges.
- Test whether enabling LeRobot's gripper-style overload protection
  (`protection_current=250`, `overload_torque=25`) across all arm servos hurts
  normal rollouts on the real arm (starting from live readback via
  `real.diagnostics.read_kp`). If it doesn't trip or degrade motion during
  normal lifts, enable it on the arm and enforce it in preflight. Follow the
  [frozen rollout bench checklist](research/frozen_wrist_rollout_report.md#bench-checklist)
  and compare the ten-packet policy stream against measured response.

## Drawer retrieval

- Compare scratch and transferred drawer GRUs across independent lift
  parents at equal active steps. Pair PPO seeds and compare fixed progress,
  visit decay, Dirichlet and no bonus. Measure retention and time to
  retrieval. Branch from failed grasps to test for viable continuations.
- Vary cabinet pose, drawer resistance and hidden sponge position separately.
  Check for side pulls, collisions and lost grasps under combined variation.

## Sponge machine memory

- Repeat identical GRU evaluations without clearing memory to measure
  run-to-run variation in placements and solver limits. Compare that
  variation with the effect of clearing memory at machine acceptance.
- Train two-drawer delivery from 30762032 with a visible cue marking the
  requested tray, then fade that cue while retaining the color rule. Check
  left and right success separately and compare against a policy conditioned
  on the GRU's predicted destination at matched rule updates.
- Repeat the single-tray and full-rule comparisons on fresh seeds with the
  updated placement and wrist camera settings. Track how often the GRU
  correctly encodes a right goal but still deposits on the left.
- Measure recall across processing delays with and without the GRU reset.
  Match arm pose, velocity, controller history and output pose across
  opposite source cases to isolate information carried by the arm.

## Workbench

- Measure the [catalog](research/tabletop_catalog.md) samples and compare
  wrist crops against the simulated palette. Measure first-slip and first-crease
  loads for the empty servo box before fitting its yield model and selecting
  hardware pinch limits.
- Profile the shaped [tabletop](research/tabletop_catalog.md) on CUDA with
  and without the mesh objects and carton slide. Compare steps per second
  and check the eraser jaw load against CPU MuJoCo at transfer.

- Compare 4,800 and 6,400 updates across all four omitted bindings on the
  [clean desk](research/language_capacity_report.md#had-training-plateaued).
  Separate the effect of extra practice from the final learning-rate drop.
- Fit the [first-stop verifier](research/language_capacity_report.md#can-we-trust-the-first-done-signal)
  on the 3D actor. Log its signals alongside independent physical labels on
  held-out simulation and real rollouts before using Done to chain tasks.
  Track false stops, timeouts and post-stop retention by request.

- Compare [dense queries with a goal skip and FiLM](research/language_followup_report.md#first-warp-comparison)
  against raw text and structured controls in the fixed-dynamics wrist
  task. Pair literal and new wording, then test hold-to-place switches
  with and without loaded starts. Keep completion predictions diagnostic.

- Measure wrist image age, motor feedback age and command response separately.
  Train with matched delay distributions and compare clean delivery, forced
  drops and joint feedback delays on the same held-out placements.

- Run the [six-command wrist comparison](research/transfer_report.md#recommended-first-3d-comparison)
  with the current shared CNN, historical object readout and separate item
  and destination readouts under matched supervision. Track wrong lifts by
  requested object and distance. Hold each placement out in turn and
  separate travel direction from rim clearance, release and withdrawal.
- Compare wrist PPO with and without disturbances during training. Cross
  this with geometry and grip supervision. Vary drop phase on omitted
  combinations and score regrasp and delivery by episode deadline and by
  elapsed time from each actual drop. Compare clean wins on matched starts.
- Replay a frozen 3D controller with exact instruction fields and a learned
  text reader. Inject parsed fields into actor inputs only and verify that
  wrong nouns and sides still fail against the requested goal. Use matched
  hold and placement requests with the same noun, check verb and destination
  predictions, and score the full centered hold.

- Compare matched direct-instruction policies with a penalty for moving
  the unrequested object. Report placement wins and displacement split by
  near and far targets before promoting a new reward.

- Review held-out placement replays where the center entered the tray
  during a grasp but the corners cleared only after release. Decide
  whether to count these drops, checking for pushes and rim bounces
  before changing the shared carry rule.

- Repeat the Sort curriculum with the initial tray colors reversed and
  matched seeds. Compare all four color and side combinations to isolate
  whether the failure follows the physical side, color or training order.

- Move the left tray clear of the full drawer sweep and check a pinch,
  lift and withdrawal from inside the open drawer before adding retrieval.
  Compare 100 and 125 mm travel with the offset handle.
- Replay the [tabletop paths](research/workbench_3d_audit_and_diversity_report.md)
  through the quantized policy interface from randomized wrist starts. Check
  retention and solver overflows on CUDA against the fitted CPU replays.

- Evaluate a local LLM/VLM English-to-command front end on the 4090 workstation
  (mapping arbitrary user prompts and multi-step instructions into the motor
  policy's dense/structured task interface, gated on `p_done` between steps),
  with an independent task scorer and adversarial hold/place/synonym checks.
- Train in-episode task switches without resetting GRU state and at varied
  pre-completion ticks (not gated on `p_done`), so the policy decouples
  switching from `p_done` accuracy, preserves world/grasp memory across handoffs,
  and handles both loaded continuations and mid-task interrupts cleanly.

## After wrist lift

- Start wrist pick-and-place with one fixed bin. Score release,
  withdrawal and settling. Test that a held sponge cannot score placement.
- Randomize the bin position and provide deployable goal observations. Let
  the bin leave the wrist view during pickup.
  Measure time to placement, initial travel toward the bin after grasping
  and how often the arm scans again before moving toward the bin.
- Compare 30-second memory using dense recent and subsampled older tokens
  with a fast GRU and slower transformer on the random-bin task.
- Add object and bin selection. Compare saved overviews, recurrent memory and
  causal attention with bin swaps that leave the final wrist view unchanged.

## Perception explainer

- Review pacing with a new viewer and revise unclear beats within the duration
  limit. Decide whether to include a synchronized real camera and cloud insert.

## Mini-workbench exploration

- Compare an active second view with a time-matched stationary wait on
  [ambiguous rim releases](research/language_followup_report.md#can-the-wrist-see-the-difference).
  Charge motion against the deadline and measure both correct pairs and false handoffs.
- Train a grip-loss check with matched recoveries and compare it with late
  intent matching. Reserve a separate combination for validation and track
  worst-pair coverage alongside invalid chain signals.
- Rehearse prompt-switch snapshots from the loaded-start desk policy at a
  fixed update budget. Compare resetting the GRU with keeping physical
  history and replacing the goal, scoring losses before valid release.
- Test [movement sharing and visual focus](research/language_everyday_report.md)
  with asymmetric 3D reaches. Pair a Cartesian reflection with a policy
  trained in the native frame. Randomize tray offsets during training, then
  hold out directions of displacement and measure suspended carries.
- Compare a low-grip correction toward the table with zero vertical velocity
  after contact. Track height violations, grip retention at the deadline
  and whether the arm can still lift when requested.
- Collect human requests independently of the [synthetic speakers](research/language_dataset_report.md).
  Compare a local rewrite-or-clarify front end with direct dense goals on
  matched layouts. Measure wrong lifts, abstentions and lost deliveries.
- Replicate the BGE-base matched and partial losses with a new combination
  held out for selection. Measure confusion between objects on the same
  side alongside withheld-pair accuracy and physical delivery.

- Isolate the contribution of the [two RGB queries](research/transfer_rerun.md)
  from their instruction encoding. Hold the verb, noun and side residuals,
  initialization, minibatches and auxiliary losses fixed across readouts.
- Replay variable-grip failures after full footprint clearance. Separate
  premature opening, loss of containment and incomplete withdrawal, then
  compare correction labels at those states across the four omissions.

- Compare a learned estimate of which item is covered with the exact
  membership features on the language desk. Pair identical pickup requests
  across open and closed starts, hide the target during approach and measure
  unnecessary opening and premature closure.
- Test whether contrasting touch and grasp on paired layouts improves grip
  choice for unseen two-step commands. Reserve a fresh set of human-written
  prompts and color synonyms before tuning.

- Use the [32×32 wrist crop](mini_workbench/transfer/camera.py) to compare
  raw-pixel, inverse-dynamics and contrastive temporal-distance features for
  curiosity and goal conditioning. Include same-colored distractors and
  suppress later views of the tray on paired starts.
- Test `goal_contrastive` (HILP) and `goal_exemplar` (+ HER) under randomized
  fixture layouts across both stages, and compare terminal-only vs. full-scene
  goal snapshots when intermediate prerequisites are not visible in the final
  goal state.
- Compare off-policy flat continuous RL (TD3 / SAC + N-step + Gated BN-RND +
  SIL) against on-policy PPO on 4-step and 5-step flat continuous chains.
- Test decoupled intrinsic/extrinsic Q-heads (or higher-entropy exploration
  policy) for off-policy Discrete SAC on 5-step `double_lock_pick_place` to
  isolate why single-Q `SAC + RND` discovered only 1/5 fixed and 2/5 randomized
  seeds.

## Infrastructure

- Rename the top-level `lift:` Hydra config namespace to a task-neutral name
  (e.g. `train:`) across `conf/`, `src/`, `panel/`, and tests while keeping
  boundary compatibility when loading older saved `config.yaml` checkpoints.
  Update W&B config/schema publishing (`src/metrics/schema.py`,
  `src/metrics/wandb.py`) and existing W&B runs/dashboards to match.
