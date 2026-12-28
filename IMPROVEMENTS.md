# What helped the SO-101

This history tracks changes worth carrying into future experiments. Each entry
compares against its own baseline. Gains across rows can overlap, especially
when a faster start leaves more time for harder training.

## 2026-12-28 · Capacity and completion on the clean 2.5D desk

- [Widening the controller and vision network](research/language_capacity_report.md#which-part-of-the-network-mattered)
  raised success from 68.8% to 75.8% at 4,800 updates across five seeds.
  Omitted success reached just 18.5%. Wrong lifts rose from 644 to 993 in 61,440 starts.
- [Checking the first Done signal with a second model](research/language_capacity_report.md#can-we-trust-the-first-done-signal)
  raised precision from 87.8% to 96.9% on fresh scenes. Correct stops fell
  from 63.6% to 47.2% of starts. Omitted precision was 46.2%.

## 2026-12-27 · Sharing movements across desk requests

- [Tripling practice on 24 goals](research/language_everyday_report.md#how-much-motor-practice-helps)
  raised ordinary success from 43.7% to 68.4% on the 2.5D wrist desk.
- [Sharing motion and retrieving visual goals](research/language_everyday_report.md#fresh-execution-check)
  with the same reader and longer budget raised fresh omitted deliveries
  from 40.5% to 73.8% and cut wrong lifts across tasks from 731 to 70.
  Low-grip retention fell from 24.5% to 22.6%. Mirroring assumes desk symmetry.

## 2026-12-27 · Reading varied desk instructions

- [Swapping a distilled reader into the frozen skip actor](research/language_dataset_report.md#physical-verification)
  raised indirect holds from 41.5% to 81.0% across five seeds on synthetic
  English. Wrong lifts on omitted placements with unseen nouns increased
  from 662 to 967 of 1,440. The gain is specific to interpreting holds.
- [BGE-base with a linear probe](research/language_dataset_report.md#embedders-order-and-objectives)
  raised exact offline accuracy on unseen nouns from 35.0% to 64.7% over
  BGE-small. Ordered double touches still scored only 46.3%.

## 2026-12-27 · Checking the tray rim before a completion signal

- **[Independent 64² wrist check](research/language_followup_report.md#what-improved-p_done).**
  On five seeds of the frozen loaded-start desk policy, vetoing likely
  overhangs raised average signal precision from 69.1% to 74.2% and
  reduced coverage from 72.3% to 69.4%. On fresh matched policy motions,
  [correct ±5 mm pairs](research/completion/boundary.csv) rose from 8 to
  261 of 466. Invalid two-prompt signals fell from 252 to 93 while clean
  confirmed handoffs fell from 359 to 336 of 2,560. Synthetic colors,
  top-down views and a shared pixel segmenter limit the result. The check
  still misses grip loss and wrong requests.

## 2026-12-27 · Language and handoffs on the variable-grip desk

- **[Dense spatial queries and goal skip](research/language_followup_report.md#where-to-inject-the-goal).**
  On a frozen linear text projection, switching from late concatenation
  to four anonymous queries raised delivery on omitted requests in new
  wording from 6.0% to 35.9%. Adding a goal skip reached 40.2%. On the
  separate literal test it delivered 81.6% with zero wrong lifts.
  New wording still caused 352 wrong lifts in 2,560 starts. These are
  five-seed wrist imitation results on synthetic commands and layouts.
- **[Practicing loaded starts](research/language_followup_report.md#chaining-a-hold-and-a-placement).**
  Starting a quarter of placement examples already holding the object
  raised clean two-prompt completions with two valid signals and a GRU
  reset from 0 to 359/2,560. On fresh layouts the counts were 2 versus
  166 out of 1,280. Literal wrong lifts rose from 2 to 35. The completion
  estimate remains unsafe to rely on for automatic switching.

## 2026-12-27 · Corrected desk and learned wrist features

- **[Post-shove grasps and placement-only tray shifts](research/transfer_rerun.md#isolating-the-simulator-fixes).**
  Recomputing contact after a sweep changed two clean command and distance
  rows out of 8,860 with frozen actors. Restricting shifts removed 43,197
  invalid tray interventions. Retraining all 680 fits with both fixes changed
  clean wins for 128 actors. The original BGE early-drop result below became
  96.2% from 97.3%. The corrected test still uses simplified contact.
- **[Separate item and destination queries on raw RGB](research/transfer_rerun.md#what-the-policies-can-do-without-assigned-landmarks).**
  After removing calibrated landmarks and adding width-dependent grips,
  learned queries with explicit instruction fields raised exact withheld
  delivery from 24.7% to 88.1% against concatenation, with 0 versus 173
  wrong lifts in 2,560 trials. Both RGB treatments took about 1.9× the
  original landmark training time. Rehearsal raised [halfway recovery](research/transfer_rerun.md#does-disturbance-training-still-help)
  from 37.5% to 66.8% at equal recovery time. Under one tick of camera
  and motor delay, it reduced delivery from 49.2% to 36.3%. These are
  local imitation studies on synthetic scenes and instructions.

## 2026-12-27 · Recovery scoring on the local desk

- **[Measuring from the drop separated recovery speed from completion](research/transfer_review.md#recovery-depends-on-both-the-clock-and-the-phase).**
  With the same frozen rehearsal and geometry policies, delaying the drop
  until halfway through transport cut delivery by episode tick 40 from
  2,491/2,560 to 1/2,560. Allowing 40 ticks after the drop gave 99.9%
  early and 57.0% halfway, with 99.8% and 56.3% on fresh layouts. This
  longer test conditions on actual drops and costs extra simulation ticks.
  Keep the original deadline to measure task speed alongside it.

## 2026-12-26 · Local wrist-camera transfer study

- **[Rehearsing missed grips and drops improved recovery](research/transfer_report.md#can-a-single-policy-recover).**
  On the kinematic color desk, the plain MiniLM role GRU recovered 0 of
  2,560 forced drops over five fresh seeds. Adding disturbances to
  corrective imitation recovered 2,305. Adding geometry and grip targets
  as well recovered 2,471, with 100.0% clean placement success rounded
  to one decimal. In the [combined test](research/transfer_report.md#final-combined-test-on-new-seeds-and-layouts)
  on omitted placements and new wording, the full treatment recovered
  2,491/2,560 drops. One-tick delay reduced mean placement success from
  95.4% with clean training to 77.4%. [Randomizing feedback timing](research/transfer_report.md#timing-follow-up)
  raised joint one-tick latency success from 52.0% to 89.9% but reduced
  drop recovery from 97.3% to 77.1%. The experiment used expert labels and
  calibrated visual landmarks. The PPO comparison in 3D remains open.
  [Paired counts](research/transfer/stress.csv)
- **[Independent item and destination examples helped the text reader](research/transfer_report.md#freeze-the-motor-weights-and-change-only-the-reader).**
  With frozen movement policies, twelve extra contexts raised BGE
  placement success from 0% to 94.6% on missing combinations in two
  reserved phrasings. Repeating one context as often reached 88.5%.
  One hold phrasing was consistently misread as placement and achieved
  only 1.8% under a [centered one-second hold](research/transfer/sustain.csv).
  These results cover synthetic prompts and local simulation only.

## 2026-12-26 · Language on the 2D Mini-Workbench

- **[Checking whether the requested object was covered improved retrieval](research/language_goal_report.md#what-replicated).**
  With a plain pickup request, the original MiniLM policy solved 0% of
  paired open and closed starts. Reusing the same attention to estimate
  whether the selected item needed the latch raised paired success to
  98.4% across five fresh training seeds. This costs another attention
  pass and relies on privileged scene features. Swapping two cover labels
  reduced blocked pickup to 52.6%. Novel wording on the unseen open-and-touch
  sequence reached only 35%. [Per-seed counts](research/language_eval.csv)
  cover the local setpoint desk only.

## 2026-12-24 · Ten Workbench commands on A100

- **[A two-layer GRU with curriculum and segmentation solved the most commands](research/multitask.md#single-cnn-on-a100).**
  At seed 241 and 60 minutes, adding mask supervision to the two-layer
  curriculum raised final success from 3,139 to 4,035 of 4,800 trials.
  It reduced active steps from 34.7M to 27.8M. Only this setting solved
  all ten commands on any paired starts (209/480). The policy still
  succeeded just once in 720 requests for the farther sponge.
  [Run counts and W&B links](research/one_cnn.csv) include the separate
  six-command comparisons, where the older object readout retained an
  advantage on unseen brick right.

## 2026-12-23 · Multitask transfer on A100

- **[Object selection helped unseen brick right](research/multitask.md#a100-holdouts-checked-on-23-december).**
  At seed 241 with 48 minutes of training, the object readout raised
  held-out brick-right success from 153/480 to 372/480. Transfer still
  varied sharply by instruction. The sponge-left holdout lifted the target
  469 times but completed only 50 deliveries, compared with 467 when
  trained on all commands. The [run counts](research/multitask_snellius.csv)
  cover one training seed with different active step counts.

## 2026-12-21 · Direct multitask control

- **[Select object features after shared vision](research/multitask.md).**
  On an RTX 4090, one GRU policy trained on all six direct commands
  improved from 1,398 to 2,862 wins in 2,880 trials. The number of
  starts solving every instruction rose from **0 to 464 of 480**.
  The original policy solved only one of 1,440 far-target trials.
  Both used seed 241, about 21.1M active steps, both object orders,
  fixed sensors and dynamics. The new readout adds parameters and
  removes the direct subject input to the controller. Transfer to
  withheld placements varied across two seeds, reaching 85–97% on
  brick right and 27–56% on sponge left. The remaining omissions at
  seed 241 scored only 6% on brick left and 55% on sponge right.
  Some successful policies also disturbed the other object. See [the full counts](research/multitask.csv)
  and [the separate placement replays](research/multitask_placements.csv).
  In [48-minute A100 comparisons](research/multitask_snellius.csv) at the
  same seed, all-six success was 0/480 with the original architecture,
  194/480 with the position curriculum and 446/480 with the readout.
  Active step counts differed across these wall-time runs.

## 2026-12-21 · Workbench sorting

- **[Practice both delivery directions before swapping tray colors](research/sort_layout.csv).**
  Starting from identical GRU-128 weights on a local RTX 4090, training
  on fixed sides until both colors cleared 80% for a ten-update window,
  then increasing tray swaps to 50% over 100 updates, raised held-out
  success from [766/1,152](https://wandb.ai/mvlasenko/robot-arm/runs/wrist-local-sort-gru128-s43)
  to [946/1,152](https://wandb.ai/mvlasenko/robot-arm/runs/wrist-local-sort-layout-gru128-s43).
  The layout ramp began at update 140 and finished at 239. Both runs
  used seed 43, about 24M active steps, fixed sensors and dynamics,
  the same reward and goal-independent visual encoders. Both final
  policies were scored with the same evaluator on 384 starts repeated
  for hold, teal and orange. Each layout contributed 192 starts.
  Following both tray instructions from one start rose from **0 to
  185/384**, all on the original layout. After swapping, the curriculum
  policy scored 189/192 for teal but **0/192 for orange**, including
  zero orange wins with sampled actions. Wrong placements fell from
  384 to 190, while timeouts rose from 2 to 16. The intermediate
  checkpoints use a separate evaluation seed. This single-seed gain
  leaves one color and side combination unsolved.

## 2026-12-20 · Workbench

- **[Keep nearby obstacles visible](tests/env/test_wrist_clipping.py).**
  In a drawer pose with the pull bar 13 mm from the wrist camera, the
  20 mm near plane made the center pixels show the floor. A 0.2 mm near
  plane in the shared lift scene restored the handle before and during
  lens contact. This changes rendering, leaves collision geometry alone
  and trades some distant depth precision for close visibility. Tested
  with CPU MuJoCo and EGL, without a training comparison.
- **[Score placements against the actual drawer interior](tests/env/test_workbench.py).**
  In Search seed 31, the symmetric footprint check rejected a released
  sponge 1 mm inside the front wall. Measuring each wall separately and
  allowing soft contact with the destination walls accepts that pose and
  a 0.1 mm front contact. A temporary corner crossing no longer cancels
  carriage while the center stays inside. A settled placement still needs
  full footprint clearance within 0.5 mm for walled containers, floor
  support and gripper withdrawal. The initial fix covered Workbench only.
- **[Share release checks with the sponge machine](tests/env/test_sponge_machine.py).**
  The Warp machine previously treated tray walls like fingers. A regression
  with 0.1 mm soft contact at both the partition and base now registers
  release in all eight worlds. Table support alone cannot qualify.
  [Scalar and batch tests](tests/env/test_placement.py) also check transient
  rim crossings and stale carries. This changes the machine scoring rule,
  so re-evaluate older checkpoints before comparing edge placements.
  Drawer retrieval still requires an opening and sustained lift.
- **[Lower Workbench container walls](tests/env/test_workbench.py).**
  Replaced 53 mm boxes in Search and Arrange with 12 mm trays. Sampled
  open-jaw descents reached object height without striking a rim at both
  Search positions on seeds 2, 6, 26 and 31. These kinematic checks do
  not establish grasp success. Search still starts with both objects
  outside the wrist view, but a shallower rim can reveal them sooner.

## 2026-12-20 · Sponge machine

- **[Practice with one visible drawer on either side](research/sponge_single_tray.csv).**
  Job 30762032 learned delivery from the center to the available drawer
  on **61/64 left and 59/64 right** held-out starts. Its parent 30759286
  had only begun delivery training. Starting from the later left-only
  policy 30760107 gave 63/64 left and **0/64 right** in delivery practice,
  or 60/64 left and 0/64 right starting directly with round trips.
  The original lift parent 30749996 picked up every output but made no
  deliveries. All ran for 37 minutes on A100s with 10 s episodes, reset
  exploration and one seed. These comparisons vary the parent’s training
  history, including its horizon. The visible drawer makes this a test of
  choosing an available side. Neither color memory nor a full round trip
  was required for the 120/128 delivery score.

- **[Test what the GRU encodes separately from where it places](research/sponge_rule.csv).**
  From 30762032, all three 53-minute A100 runs restored both drawers,
  increased inherited exploration widths by 1.5× and shaped return
  progress toward the requested side during rule training. They shared
  one training seed, 10 s episodes, eight processing ticks and 16 held-out
  starts per case. **All 347 completed transfers went left** across the
  three intact policies. The direct PPO control scored 63/128. With
  explicit supervision of five GRU units, starting directly on the rule
  scored 61/128 and practicing transfers first scored 64/128.
  At the output pickup, the designated destination unit predicted the
  correct side on **123/123 and 128/128** eligible trials respectively.
  Clearing the GRU at deposit reduced that to **59/123 and 64/128**.
  Visible color stayed perfectly decodable. This demonstrates retained
  information in the supervised GRUs without a corresponding change in
  drawer choice. The direct supervised run completed only 93 placements
  and failed to place in all 32 trials of cases 1 and 7, inflating its accuracy
  conditional on completion. Score all starts and inspect side counts.
  Both waves used the placement implementation at `4770dad`, before
  the concurrent Workbench contact and camera changes.

- **[Reset exploration when transferring the lift GRU](research/sponge_machine.csv).**
  From lift job 30749996, keeping learned action spreads led to **0/128**
  held-out deposits after 30 minutes at both episode lengths. Both policies
  carried the sponge over the machine in at least 110 trials but never
  touched its floor there. With `lift.ppo.reset_spread=true` (initial
  standard deviation 0.32), the first checkpoints passing the rolling
  training gate deposited **126/128 at 10 s** and **117/128 at 30 s**.
  The original reward, 128 worlds and eight episodes per minibatch were
  shared. One seed, no DR, A100s. Shorter episodes allowed more updates.
- **Check retention after delivery practice.** With 12.5% deposit rehearsal,
  the 10 s run trained delivery for 178 updates, delivered 86/128 from the
  center and retained just 35/128 deposits. The 30 s run had 30 delivery
  updates, delivered 11/128 and retained 97/128 deposits. Solver limits
  were flagged in 46/128 of the latter delivery trials. These are separate
  single-leg scores. Neither run tested the color rule. Job 30760104
  (`2b7c22f`) replayed deposits at promotion and at the end on the same
  seed. The delivery scores come from the training jobs’ final evaluations.
- **[Reward setting down the sponge](research/sponge_retention.csv).**
  On the same 10 s setup with the inherited spread, adding
  `lift.machine.reward.set_down=2` took deposits from 0/128 to **120/128**
  at promotion. Job 30759937 finished with 94/128 deliveries but retained
  only 26/128 deposits. This optional reward leaves acceptance unchanged.
- **[Rehearse deposits more often during delivery](research/sponge_retention.csv).**
  Starting from 30759680, increasing rehearsal from 12.5% to 50% retained
  **109/128** deposits versus **6/128** at the delivery gate. Reaching
  that gate took 322 updates versus 194. The higher rehearsal run
  completed 117/128 transfers after 35 minutes but had yet to enter rule
  training. These single-seed comparisons use job 30761140 (`2b7c22f`)
  to evaluate deposits at each policy’s own gate, with unequal training time.
- **[Continue delivery into full transfers](research/sponge_transfer.csv).**
  From 30759680, another 35 minutes of 10 s episodes with 12.5%
  rehearsal completed **121/128** two-leg transfers in held-out trials.
  From 30759286, another 40 minutes with 30 s episodes and a fresh
  exploration reset completed **119/128**. Both always chose the left
  drawer. They got **63 and 62** trials correct, respectively, versus
  **63 and 61** when the GRU was cleared at deposit. Cases 0, 3, 5 and 6
  require the left drawer. Every completed placement in those cases
  was correct and all other placements were wrong.
  The policies had only 90 and 12 updates at full rule strength. This
  is evidence of a one-sided strategy, leaving memory capacity unresolved.
  Initial states and cases matched across resets, though solver flags
  and even some first-leg outcomes varied. Small differences between
  these paired scores should be treated cautiously.

## 2026-12-20 · Wrist PPO memory

- **[Pool wrist frames once and reuse encoder features](research/ppo_memory.csv).**
  In five staged GRU updates per revision on an RTX 4090, the float32
  rollout buffer fell from **3.52 to 0.88 GiB** (512 worlds × 150 ticks).
  Peak PyTorch allocation fell from **6.59 to 3.16 GiB**, measured with
  `torch.cuda.max_memory_allocated()` per update including collection.
  This excludes Warp allocations. GPU load varied during the comparison,
  so the timings cannot establish a speedup or predict training quality.
  [Matched CPU checks](tests/training/test_ppo.py) cover shared segmentation
  gradients and all three image modes. Only `area2` reduces frame storage.

## 2026-12-20 · Training and evaluation metrics

- **[Use one success measure per evaluation condition](tests/snellius/test_wandb.py).**
  Lift audits previously emitted counts converted to fractions under
  `eval/mean/ten` and full episodes used `eval/policy/success`. The W&B
  logger now reports `eval/success` at the training deadline across tasks.
  A test with 50% success by the deadline, 75% over the full episode and
  87.5% nominal keeps all three scores distinct. Existing W&B histories
  retain their previous keys. This changes reporting only.
- **[Keep panel training independent of saved weights](tests/panel/test_policy_panel.py).**
  The old form inferred a recipe from partial settings. A local CPU check
  on 21 final policies found 17 exploration changes, including six shortened
  holds and one critic mismatch. The panel now accepts fresh training,
  evaluation and video rendering. Explicit transfers remain available by CLI.

## 2026-12-20 · Visual exploration in the closed drawer

- **[Combine visible masks, a privileged critic and episodic novelty](conf/recipe/drawer_visual.yaml).**
  From [global-spread lift](https://wandb.ai/mvlasenko/robot-arm/runs/wrist-snellius-30749996),
  [job 30762168](https://wandb.ai/mvlasenko/robot-arm/runs/wrist-snellius-30762168)
  retrieved **256/256** after 19m55s on one A100. With identical masks,
  [no bonus](https://wandb.ai/mvlasenko/robot-arm/runs/wrist-snellius-30762169)
  opened zero drawers and [a fresh sensor critic](https://wandb.ai/mvlasenko/robot-arm/runs/wrist-snellius-30762170)
  opened 107 but retrieved none. Same seed 49201, default learning rate
  and evaluation seed 7849. The successful policy had no table strikes
  but 74 solver flags. The result is specific to this learning rate and
  training seed. The 30-minute lift parent is a separate training cost.
  The critic comparison changes both inputs and initialization. Visible
  handle labels are a perception prior. The wrist bonus has no event
  labels and the original delayed external reward is unchanged.
- **[Slower PPO also solved it without a bonus](https://wandb.ai/mvlasenko/robot-arm/runs/wrist-snellius-30762891).**
  On the same parent and training seed, 0.00008 → 0.00003 with the split
  masks and privileged critic also retrieved **256/256** with zero table
  strikes and 57 solver flags. The [matched sensor-only run](https://wandb.ai/mvlasenko/robot-arm/runs/wrist-snellius-30757883)
  opened 49 and retrieved none. With novelty difference the same change
  took retrievals from [0/256](https://wandb.ai/mvlasenko/robot-arm/runs/wrist-snellius-30757888)
  to [197/256](https://wandb.ai/mvlasenko/robot-arm/runs/wrist-snellius-30762876).
  This supports the supervision package on this seed. It does not show
  that exploration requires a curiosity bonus or isolate the effect of
  the handle mask.
- **[Extend the hold after retrieval](research/visual_results.md).**
  On desktop seed 31951, the default-rate episodic policy retrieved
  1,021/1,024 at 20 minutes but held only 73 at the deadline. Ten more
  minutes without the bonus at a lower learning rate, requesting a two-second
  hold, gave 1,024 retrievals and 1,023 retained on those starts. On two
  further evaluation seeds it retrieved 2,046/2,048 and retained 2,038.
  Fixed cabinet and sponge layout, simulator only. One training lineage
  with three changes made together. The lift parent took a separate
  30 minutes.

## 2026-12-20 · Drawer retrieval

- **[Transfer the lift GRU with correlated exploration](research/drawer.md#initial-spread-and-correlated-noise).**
  From scratch, even progress rewards that taught 256/256 openings gave
  zero pinches in 30 minutes. From the global lift checkpoint, PPO with
  the original delayed reward and 1.7× the learned exploration widths
  retrieved 1,024, 0 and 1,022 of 1,024 on three seeds at ρ = 0.9.
  Independent noise gave zero across those seeds. One correlated run
  used an A100 while the others used H100s.
- **[Reward the first crossing of progress thresholds](research/drawer.md#matched-global-spread-comparison).**
  At about nine minutes, the three-seed mean rose from 57.8% with
  delayed reward alone to 99.4% with fixed milestone rewards and 99.1%
  with visit decay. Both supply intermediate task knowledge. With no
  explicit progress reward, Dirichlet uncertainty reached 100% retrieval
  by 30 minutes but only 88.9% retention at the deadline. The effect
  depended on the lift parent and training seed.
- **[Train a longer hold after learning to retrieve](research/drawer.md#recommended-fixed-budget).**
  On the desktop, the first 14 minutes with decaying rewards left 915
  of 1,024 sponges held at 20 s. A further 15 minutes without bonuses
  at a lower learning rate and a two-second hold raised this to 1,023.
  Starting with a two-second hold failed on that seed. The resulting
  policy retrieved and retained 3,071 of 3,072 on three other sets.
  Across three first-stage seeds the same schedule retrieved 9,207
  of 9,216 and retained 9,204.
  This uses a separate 30-minute lift parent, a fixed cabinet and a
  fixed initial sponge position in simulation.

## 2026-12-20 · Snellius desktop

- **[Restore the terminal after it closes](snellius/README.md#automatic-terminal-recovery-on-the-desktop).**
  Losing the Ghostty window twice prompted a recovery test. With the optional
  timer active, detaching the viewer reopened one window on the same SSH
  process. The running job remained accessible. An attached window suppressed
  duplicates. This covers a lost viewer while tmux and SSH are still alive.

## 2026-12-20 · Wrist-camera lift

- **[Use one motor calibration across RGB tasks](training.md#lift-training-with-mujoco-warp-and-torchrl).**
  Previously the ordinary GRU and transformer used the older XML dynamics
  unless explicitly overridden. All RGB recipes and replays now use the
  [validated bare-arm fit](#matching-the-arm-and-camera), including when
  randomization is off. [CPU and Warp checks](tests/env/review_lift_geometry.py)
  matched every raw motor command over 12 ticks at each of three payloads.
  Independent gravity estimates produced up to 0.00127 rad of setpoint drift.
  Replaying an older policy now measures it on this calibration.
- **[Bake the fit into the shared XML](so101/so101.xml).** The SB3 environments
  previously kept the older drive and RGB runs patched the compiled model.
  [Replaying the recorded session](tests/sysid/test_session_fit.py) directly
  from XML reproduced the fitted joint errors of **0.503° RMS** on 21 fitting
  trajectories and **0.412° RMS** on two held-out trajectories. The controller
  uses the matching servo profile throughout. Startup was checked on a fake
  bus. Powered performance with the current packet timing remains unverified.

- **[Keep the transformer's history during evaluation](training.md#transformer-memory-check-on-the-local-rtx-4090).**
  Clearing the cache every tick gave **393/512** ten-second lifts on nominal
  workspace starts. Keeping the same policy's cache gave **478/512**.
  Both lifted all 512 easy starts. With full randomization the counts were
  **60 and 84** before training on that variation. Training through 71%
  of the randomization ramp raised full-randomization lifts to **144/512**
  with history, while nominal lifts fell to **459/512**. This single-seed
  check uses two layers of up to 150 cached keys and values per head. It
  tests history use within each checkpoint and leaves the GRU comparison open.

### Exploration with the fitted arm

**A simpler global spread learned fastest on this seed.** We changed one
setting at a time from B (adaptive spread, initial σ = 0.32, ρ = 0.9).
Each GRU trained from scratch for 30 minutes on one A100 with seed 31951,
the original 19–42 mm starts and the same shared initial weights. The gate
is 90% workspace lifts in training. Each evaluation used mean actions for
10 s on 512 matched starts per condition (seed 918731), without scripts or
demonstrations. Recoveries count lifts after an empty closure and reopening.

| Run | Easy gate | Workspace gate | Updates at full DR | Nominal lifts | Full DR lifts | Recovered / retried at full DR |
|---|---:|---:|---:|---:|---:|---:|
| [B](https://wandb.ai/mvlasenko/robot-arm/runs/wrist-snellius-30749280) | 1m57s | 20m43s | 15 | 449 | 188 (36.7%) | 13 / 43 |
| [Global spread](https://wandb.ai/mvlasenko/robot-arm/runs/wrist-snellius-30749996) | 2m06s | 17m34s | 57 | 466 | 321 (62.7%) | 42 / 96 |
| [Independent noise](https://wandb.ai/mvlasenko/robot-arm/runs/wrist-snellius-30749998) | 3m48s | 19m31s | 33 | 464 | 314 (61.3%) | 19 / 65 |
| [Narrow start, σ = 0.16](https://wandb.ai/mvlasenko/robot-arm/runs/wrist-snellius-30749999) | 1m42s | Missed | 0 | 466 | 56 (10.9%) | 0 / 70 |

- **Correlation helped early.** At ten minutes, B averaged 64.7% lifts over
  ten training updates versus 43.9% with independent noise.
  Independent noise then passed the workspace gate sooner and finished ahead
  of B. The [frozen-policy result](research/wrist.md#frozen-gru-exploration-audit)
  shows improved discovery after a miss. It does not establish a general
  training advantage.
- **Earlier progress bought more practice under DR.** Over just the first
  15 full-DR updates, training lifts already averaged 26.7% for B, 40.8%
  for global spread and 44.6% for independent noise. Learning rates still
  differed because they decayed with time. Narrow spread finished at 88.75%
  in workspace training and never saw DR. The top two policies differ by
  only seven held-out lifts and change two settings relative to each other.
- **[Continue training at full DR](https://wandb.ai/mvlasenko/robot-arm/runs/wrist-snellius-30749995).**
  Another hour raised B from **188 to 334 lifts (36.7% to 65.2%)**. On the
  same 512 starts it gained 167 lifts and lost 21. Recoveries rose from 13
  to 33, while nominal lifts slipped from 449 to 445. This continuation
  kept the policy, learned spread and auxiliary decoder, with a fresh Adam
  optimizer and training seed 31952. Training lifts rose from 55.3% at
  30 minutes to 59.9% at 60 minutes. The extra hour had diminishing returns.

## 2026-12-20 · Panel run history

- **[Keep run links across restarts](tests/panel/test_panel_runner.py).**
  Previously a panel restart lost every run URL and could reuse a log filename.
  SQLite now preserves launch details and exit codes beside the logs. Two
  startup checks recovered all 118 existing log files with their exit codes.
  Those older runs are read-only because the command echoes lack the original
  form values. A restart still stops live jobs and never reattaches to a process.

## 2026-12-19 · Wrist-camera lift

### Learning the task from scratch

- **[Reward finishing the lift](training.md#reward-on-early-termination).**
  A secure partial lift for 15 ticks used to pay **8.40** discounted reward
  versus **6.64** for finishing in six. A per-tick cost now caps reward before
  success at zero. This removes an incentive to stall when success ends the
  episode. We changed the starts too, so the training gain is shared.
- **[Learn above the sponge first](training.md#gradual-lift-curriculum).**
  Start with basic reach, grip and lift rewards, nominal sensors and no
  domain randomization (DR). At 90% lifts over ten training updates, replace
  close starts with workspace starts over 25 updates. At 90% again, gradually
  add extra shaping and DR over 100 updates.
  [All 16 runs starting at full difficulty](research/wrist.md#starting-with-the-final-reward-and-full-randomization)
  finished with zero evaluation lifts. With the new reward and curriculum,
  [B](https://wandb.ai/mvlasenko/robot-arm/runs/wrist-snellius-30749111)
  reached 90% workspace training success in **26 min 41 s**, then scored
  **465/512 nominal** and **77/512 full DR** without demonstrations or
  scripted retries. Budgets differed. B is the 32 × 32 RGB GRU with
  state-dependent spread starting at 0.32 and noise correlation 0.9.
- **[Give the easy stage a longer approach](training.md#varying-the-initial-approach).**
  Starting 34–69 mm above sponge center with wider position and yaw variation,
  up from 19–42 mm, raised lifts in the first ten workspace updates from
  **3.34% to 5.53%**. By workspace update 30 the trailing rates were **8.87%
  and 23.52%**. On this one seed the easy stage took 23 s longer and the
  gap largely closed by 100 workspace updates.

### Finding useful actions

- **[Keep exploration noise correlated across ticks](research/wrist.md#frozen-gru-exploration-audit).**
  At the same 6× spread, independent noise rescued **49/2,840** failed
  continuations. Correlated noise (ρ = 0.9) rescued **191/2,840**. This
  diagnostic intervened after a miss with frozen weights on 284 failed
  starts × 10 draws. [Short fine-tuning at low spread](research/wrist.md#learning-the-exploration-spread)
  showed little lift gain from correlation alone.
- **[Widen exploration when fine-tuning](research/wrist.md#wider-initial-exploration).**
  With correlation fixed at 0.9 and learned state-dependent spread, multiplying
  the checkpoint spread by six once raised mean-action lifts from **63.35%
  to 78.39%**. Recoveries after empty closure rose from **8.7 to 31.3** per
  1,024 starts. Most of the gain came from better first attempts. Global
  spread at 6× also reached **76.99%**. Across three seeds, wider adaptive
  exploration used 11% more active steps at equal update counts. Evaluation
  allowed 10 s without scripted actions.

### Matching the arm and camera

- **Fit the drive at the actual servo settings.** We recorded 23 bare-arm
  trajectories at [speed 1500 and acceleration 254](sysid_logs/sessions/20261219-230156-123663/fit.json).
  Across [six coordinated motions](sysid_logs/sessions/20261219-230156-123663/coordinated_validation.json),
  simulated versus recorded joint angle error fell from **3.26° to 0.49° RMS**
  over shoulder pan, shoulder lift and elbow. This measures replay accuracy
  without the wrist assembly. Real-arm lifting remains unverified.
- **Train with the fitted drive and vary the dynamics.** In 30 minutes on one
  A100, [original B](https://wandb.ai/mvlasenko/robot-arm/runs/wrist-snellius-30749111)
  reached the 90% workspace threshold at update 323 (26 min 41 s).
  [Fitted B](https://wandb.ai/mvlasenko/robot-arm/runs/wrist-snellius-30749280)
  reached it at update 256 (20 min 43 s). Replaying both on the fitted arm
  gave **81 → 188 lifts out of 512** with full DR and **436 → 449** nominally.
  Both used the original close starts and seed 31951. The new run also varied
  motor and payload parameters and reached full DR sooner. These results
  cannot isolate the acceleration setting.
- **[Train with camera and control delays](research/wrist.md#timing-randomization).**
  On 2,048 delayed starts, fine-tuning raised 10 s lifts from **87.6% to
  90.2%** and reduced mean sliding from **50.3 to 42.8 mm**. Table contact
  rose from 51.2% to 54.2%. This earlier controller used scripted recovery
  in both evaluations and assumed delay ranges.

### Running experiments

- **[Move batched physics to MuJoCo Warp](research/warp-bench.md#existing-environments-and-matched-physics).**
  The RTX 4090 replayed **992,890 lift steps/s** at 8,192 worlds versus
  **51,885** on 16 CPU threads. The 19.1× speedup covers physics replay
  only. Rendering, inference and PPO have separate costs.
- **[Allow more constraint rows](training.md#constraint-capacity-during-wrist-training).**
  Increasing capacity from 384 to 768 rows per world cost **0.2%** in
  median rollout time across six paired RTX 4090 batches, within timing
  variation. If a batch still overflows, training logs it and discards
  that batch without advancing PPO or the curriculum. Evaluation still
  rejects overflows.
