# Lift training with MuJoCo Warp and TorchRL

The default training run uses the staged GRU with wrist RGB and motor feedback.
Train with `python -m src.train --run outputs/policies/my-run` and evaluate
with `python -m src.eval --run outputs/policies/my-run --checkpoint final.pt --lift policy`.
Use `recipe=sort`, `recipe=drawer`, `recipe=sponge_machine` or `recipe=transformer` to change the experiment.

Use Hydra overrides such as `lift.dr.scale=0.5`, `lift.latency.enabled=false`
and `lift.init_checkpoint=path/to/final.pt`. Quote the path inside the override
when it contains punctuation, for example `'lift.init_checkpoint="run 1, a/final.pt"'`.
For lift, `lift.memory` selects `gru`, `transformer` or `feedforward`. For a feedforward
ablation, also set `lift.ppo.noise_rho=0 lift.ppo.adaptive_spread=false`.
The transformer recipe includes its attention depth.

Load compatible configs and weights from their original run directories. The panel reads
`outputs/wrist` alongside `outputs/policies`, with current runs taking precedence.
Panel training starts a fresh policy. Use the CLI for intentional transfers
and continuations. Wrist policies run in simulation only.

For CPU inference from a run directory, load the policy once and start a fresh
episode for each rollout. This uses PyTorch and Hydra without Warp or TorchRL.

```python
import torch
from src.policy.checkpoint import load_policy

net = load_policy("outputs/policies/my-run")
actor = net.episode()
with torch.inference_mode():
    action = actor.mean(rgb, state)
```

Use the original wrist frames as floats in [0, 1] with shape `(batch, H, W, 3)`.
For simulator observations, move both `env.rgb` and `env.observe()[0]` to the
policy device. Keep the same actor across ticks so it retains recurrent state.

All tasks use the [SO-101 motor parameters](so101/so101.xml) calibrated from
[23 bare-arm trajectories](sysid_logs/sessions/20261219-230156-123663/fit.json).
CPU MuJoCo and Warp use the compiled model directly. [System ID](sysid/fitted_drive.py)
can apply candidate fits offline. The scene adds the wrist payload separately.
RGB runs record the calibration as `drive_session`. Older policies now run
on the same calibration, so historical scores may differ.

The [servo profile](src/control/servo_profile.py) and real control loop share
[the recorded register settings](real/twin/constants.py). Speed is 1500,
acceleration is 254, and the torque limits are 667 for arm joints and 500
for the gripper. MuJoCo stiffness differs from the hardware P register.
[Calibrated startup](real/twin/servo_io.py) checks the EEPROM lock, mode
and D/I gains, sets the acceleration ceiling, stages the measured pose and
checks the requested settings before enabling torque. The supervised motion
trials retain their original reference condition for comparisons. The fit
was recorded with seven packets per tick. Current control uses ten.

Motor and payload randomization remains independent. `lift.dynamics.scale=0`
keeps the calibrated dynamics fixed. At `1` the configured ranges apply at full
curriculum strength. Neither setting changes the nominal controller.

## TorchRL training

Use the [MuJoCo Warp overlay](research/warp-bench.md#reproduce) and PyTorch 2.10
from `mujoco_env`. From the repository root, install the learner once in an
isolated environment and activate it for training.

```bash
conda activate mujoco_env
python -m venv --system-site-packages outputs/torchrl
source outputs/torchrl/bin/activate
python -m pip install -r requirements/torchrl.txt
export PYTHONPATH="$PWD/outputs/warp_bench/packages"
python -m pytest -v tests/training/test_ppo.py tests/env/review_lift_long.py
python -m src.train --run outputs/policies/torchrl-example lift.updates=2
```

`src/training/ppo.py` uses TorchRL for GAE, Gaussian log probabilities,
clipped policy loss, entropy and squared critic error. It keeps whole GRU and transformer
episodes together and removes padding before evaluating the losses.
The actor sees RGB, motor feedback and any explicit goal. Simulator state enters the value
operator and training labels only. The optional correlated policy scores
each raw action conditional on the previous standardized residual.

For `area2`, the rollout stores the 32 × 32 float RGB frame after sensor
effects and pooling. The actor, PPO update and visual curiosity use those
same pixels. The segmentation decoder reuses the policy’s spatial features.
One Adam optimizer applies the learning-rate schedule to every trainable
policy and decoder parameter. The curiosity model keeps its own optimizer.

The logged loss includes the Gaussian entropy constants
(including the fixed correlation factor when enabled), so its absolute
value shifts relative to older runs. The policy gradients are unchanged by
these constants. The `kl` metric retains the previous nonnegative estimator.

## Workbench direct instructions

All Workbench recipes, including color sorting, use the [same policy](conf/recipe/sort.yaml).
One three-layer CNN takes 32 × 32 wrist RGB. At every tick the GRU receives
128 visual features, 24 motor values and the complete goal vector. The
GRU starts at zero and drives a single action head. It defaults to one
layer of 256 units. Use `lift.network.layers=2` for two layers.
Earlier two-encoder Workbench weights are incompatible.

During training, a decoder attached to the second convolution predicts
visible sponge, brick, jaw and tray masks. Set `lift.hiwonder.segmentation_weight=0`
to disable it. The actor uses only the wrist image, motor feedback and goal
at evaluation. All Workbench recipes vary task setup with fixed sensors,
lighting and dynamics.

`recipe=direction` uses identical left and right trays and a sponge.
One third of episodes request a one-second hold above the lift threshold
near the center line. The other instructions require a carried, released
and settled placement on the requested side. The actor sees six fixed
bits for relation, subject and destination alongside motor state.
Target coordinates remain private. Compare `eval_sort/all_goals`
on identical starts as well as left, right and hold success.

### Object selection and composition

These three recipes share a six-bit goal vector.
The wrist must see both the sponge and the red Workbench brick at reset.
Their near and far slots swap equally often within every instruction.
Each pose has its own XY and yaw jitter. Raising the other object to
50 mm terminates the trial as a failure. The actor never receives the
slot, segmentation, world pose or target geom.

| Recipe | Physical trays | Training instructions |
|---|---|---|
| `selection` | left | hold either object or deliver either to the left |
| `combined` | both | hold or deliver each object to either side |
| `composition` | both | the same set excluding `lift.sort.holdout=brick_right` |

Set `lift.curriculum.enabled=true` on these three recipes to fix the
sponge in the near slot until the weakest training instruction averages
70% over ten updates. The swap rate then increases to 50% over 100
updates. This changes neither lighting nor sensors. Evaluation always
balances both orders, even if training stalls at the first gate.

For transfers between compatible direct instruction runs, set
`lift.init_checkpoint` to an absolute path. Saved
`goal_history` is the union of allowed commands over the parent chain.
Composition rejects a parent exposed to the held-out instruction.
The six evaluation commands are identical between combined and composition.
Compare `eval_sort/held_out_success` to that exact command from a matched
combined run. The within-run `generalization_gap` subtracts held-out accuracy
from the average over seen placements only, excluding holds. Report
`all_placements` and `all_goals` for the fraction of scene resets that
pass every corresponding instruction on separate trials.

Preview the actual policy frames with `python -m pytest -q tests/env/review_multitask.py`.
Use `python -m research.instructions RUN_DIR ...` for validated, per-instruction
counts across finished runs or `--progress` for the latest ten training updates.
On the cluster, numeric job IDs resolve to the local policy directories.

To diagnose placement timeouts, run
`python -m research.placement_audit RUN_DIR --goal sponge_left brick_right`.
The official rule requires a gripped object fully over the tray before
release. This separate replay also counts `center_settled` when only the
center crossed into the tray while gripped above the rim. Both require
the whole object inside at rest, support on the floor, no foreign contact
and withdrawal for six ticks. The alternative never affects training,
episode termination or checkpoint scoring. Compare counts in the same
replay since contact trajectories can vary slightly across GPU runs.
`timeout_overhang` counts ungripped targets touching the tray floor with
center inside and footprint outside at the deadline. `wins_moved_other`
counts wins where the other object's center moved at least 30 mm in XY
during the trial. `far_wins` and `far_wins_moved_other` restrict this
comparison to reaching for the farther object.

### Drawer and switch

`recipe=interactions` adds open and close for the drawer and high and low
for the vertical switch. The indicator lights in the high position.
The ten-bit vector adds four device commands to the six existing bits.
The mask decoder also predicts the drawer and switch. The optional
`lift.curriculum.enabled=true` keeps only the requested loose object for
the first 20% of the budget, then ramps up full scenes through 50%.
Object order stays balanced and evaluation always uses full scenes.

## Workbench sort

The [sort recipe](conf/recipe/sort.yaml) trains one policy from scratch on
holding the sponge or placing it in the teal or orange tray. The actor gets
four extra bits (hold, inside, teal, orange) and has to infer tray side
from wrist RGB. Each rollout balances all six instruction and color layouts.
The sponge starts visible. Its pose, arm start and tray color assignment vary.
Lighting, sensors, delays and dynamics stay fixed. No other objects are added.

```bash
run=outputs/policies/sort-gru128-s43
python -m src.train --run "$run" recipe=sort lift.run_name=shuffled lift.network.hidden=128 lift.total_steps=24000000
python -m src.eval --run "$run" --checkpoint final.pt
```

Change both the folder name and hidden width to compare with 256 units.
Progress rewards pay only increases in the best score within the episode.
A placement needs a carry, release onto the tray floor, withdrawal and
settling. Placing in the other tray ends the attempt. The evaluation repeats
each held-out start for every instruction and writes metrics only.
Check `both_trays` for success at both destinations from identical starts.
This tests instruction following on new poses, with all instructions seen
in training.

### Tray layout curriculum

Use `recipe=sort_curriculum lift.run_name=fixed-then-shuffled` in a new run
folder with the same budget, seed and 128-unit GRU to isolate the effect of
tray order. All three goals, poses and reward rules stay active.

Teal starts on the left and orange on the right. Once **each** color has
at least 80% training success over ten updates, increase the fraction of
swapped layouts from zero to half over 100 updates. Every goal sees the
same fraction. The threshold, window and ramp use `lift.curriculum`.
The budget never extends if a gate stalls. Check `curriculum/stage`,
`sort/swap_fraction`, `sort/original_success` and `sort/swapped_success`.
The last two count placement trials only.

Evaluation always balances tray sides. It pairs mean and sampled actions
on the same starts, under `dr_off` only. Compare `eval_sort/both_trays`
and `eval_sort/sample_both_trays` alongside `eval/success`. The two
placement attempts share their initial state, and each starts with fresh
memory. Terminal failure includes wrong-tray placements, while timeouts
include attempts that never settled on either tray.

## Sponge machine

The [machine recipe](conf/recipe/sponge_machine.yaml) is a simulation-only
memory experiment. Use the existing staged lift GRU with 32 × 32 wrist
RGB and 24 motor features. Training uses 450 control ticks (30 s), fixed
lighting, colors, drive and timing, no clutter or sensor noise. Resets
vary the collision-free arm pose and jitter the source sponge within
its open tray. The replacement always starts centered and stationary.

The actor receives no task flags, goal or reward. A separate critic gets
task state, with the destination hidden until the output appears. Loading
an ordinary lift checkpoint zero-initializes the extra critic columns and
keeps the final eight geometry labels aligned. For a local smoke check,
use a new run directory and an existing lift GRU with its decoder.

```bash
parent=outputs/policies/lift-global32-drive-s31951
run=outputs/policies/machine-example
python -m src.train --run "$run" recipe=sponge_machine lift.init_checkpoint="$parent/final.pt" \
  lift.init_decoder="$parent/segmentation.pt" lift.worlds=8 lift.updates=2
python -m src.eval --run "$run" --checkpoint final.pt
python -m src.eval --run "$run" --checkpoint final.pt lift.machine.stage=rule
```

[Task settings](conf/config.yaml) live under `lift.machine`. Start at
`stage=deposit` or select a stage explicitly with `lift.machine.stage=...`.
Use `lift.machine.advance=false` for a fixed stage. Each gate requires
a new ten-update window. Promotion saves a checkpoint and keeps the
optimizer and policy. Starting a new job from weights resets the optimizer
and curriculum, so select the intended stage for continuations.

| Stage | Required behavior | Gate |
|---|---|---:|
| deposit | Lift from a random outer tray and release in the machine | 90% |
| deliver | Take the machine output to either outer tray | 90% |
| transfer | Complete both legs, either destination | 85% |
| rule | Same color returns to source, changed color goes opposite | 80% |
| delay | Repeat the rule at successively longer delays | 80% per delay |

Use [single_tray](conf/recipe/single_tray.yaml) to practice both directions
before the two-drawer rule. This 10 s variant reflects one physical tray
around the central machine each reset. Delivery starts with the sponge in
the machine and the tray rim visible in wrist RGB. A quarter of the worlds
rehearse deposits. The gate uses the ten-update mean of the lower of the
two side success rates at each update. Transfer then practices a round trip
to the same tray regardless of color. It stays there until a new run with
the two-drawer recipe. Compare `left_success` and `right_success` separately.

Two opt-in training signals leave the actor inputs and success test unchanged.
In rule and delay, `lift.machine.directed_carry=true` only rewards return
progress toward the requested tray. Positive `lift.machine.memory_weight`
adds a supervised loss on five GRU units for source, original color, where
red would go, visible color and destination. Targets are signed, with
zero for unknown values. One-tray practice uses only the source unit.
The labels never enter the actor. During evaluation `probe_*` reports
sign accuracy at the first successful output pickup, conditional on reaching
that milestone. Compare behavior as well as predictions after clearing
the GRU. The probes only measure the explicitly supervised units.

In deliver training one eighth of worlds rehearse deposit. They do not
vote on promotion. In rule training, wrong placements end the episode
as failures immediately. Their delivery bonus fades to zero over 25
updates before the next gate can count. Processing initially takes eight
ticks, then 2, 5, 10 and 15 seconds. The output waits for a clear gripper.
These delays consume part of the same 30-second budget.

The [machine](src/tasks/sponge_machine.py) scores opposed, unsupported pickups,
transport into the target tray, full box containment, support, low motion
and six consecutive release ticks with the gripper withdrawn. Only new
best progress on each leg earns shaping. The test-only motion in
[the physical exchange test](tests/env/test_sponge_machine.py) exercises
all eight combinations. No scripted actions enter PPO or evaluation.

For a fresh transfer from a lift GRU, try `lift.ppo.reset_spread=true`
([first deposit comparison](IMPROVEMENTS.md#2026-12-20--sponge-machine)).
Keep the learned spread when resuming unless testing another reset.
Check `over_machine`, `on_machine` and `released_at_machine` to distinguish
carrying the sponge into the machine footprint, contacting the floor and
losing all non-floor contact. Each is a fraction of trials that reached
the milestone. Only settled deposits with the arm withdrawn count for
promotion. Re-evaluate deposits after delivery training to check retention.

For full episodes `case = 4*source + 2*input + output`. Left (+Y) and red
are zero, right and green are one. Every batch balances the eight cases.
The output bit is reserved at reset for paired trials. Stage, processing
delay, pickups, deposit, placement, time and case counts are logged to
`train.jsonl`. Read `destination_accuracy` only when there were placements.
`correct_placement` counts correct deliveries over all trials.

[Evaluation](src/evaluation/machine.py) defaults to the checkpoint's logged stage.
For complete tasks it repeats the same starts and colors with the GRU
cleared at deposit. The `reset/` metrics retain the physical posture and
motor feedback. This tests dependence on the GRU while allowing physical
memory. The panel and `src.video` can replay the saved live views. The
[cluster launcher](snellius/README.md) supports `--machine-from JOBID`
and W&B logging. Short smoke runs stay local.

## Comparing tasks in W&B

The [publisher](snellius/README.md#submit-an-experiment) reads local
`config.yaml`, `train.jsonl` and evaluation files. Snellius streams updates.
For a desktop run, publish the completed folder with
`python -m snellius.log_wandb --local --revision REVISION RUN_DIR`.
Set `lift.run_name` at training time to label the variant in W&B. For example,
use `lift.run_name=low-lr` and `lift.run_name=high-lr` for a learning rate
comparison. Reuse labels across seeds. Run IDs stay distinct and stable.
If you omit the name, the publisher uses the experiment label.

Use `training_stack=torchrl` to separate current training from archived SB3
experiments. Filter on `task`, `experiment`, `memory`, `origin`, `hardware`, `seed`,
`critic_inputs` (privileged or sensors), `critic_init` and `actor_init`.
A transferred actor may have a fresh critic. Compare `exploration`,
`action_spread`, `action_noise`, `segmentation`, `geometry_supervision`,
`memory_supervision`, `curriculum_type`, `latency_enabled`,
`domain_randomization`, `sensor_randomization` and `motor_randomization`.
The original nested configuration retains the actual strengths and ranges.

| Question | Shared charts |
|---|---|
| Is the task getting solved? | Plot `train/success`, `train/success_short`, `train/timeout` and `train/terminal_failure` against `progress/seconds` (default). Compare `train/return` within one reward scheme. It excludes curiosity. |
| How quickly? | `train/time_to_success_fraction` and `eval/time_to_success_fraction` average the first successful tick divided by the full deadline **among successful episodes**. No wins means no data point. |
| Where does progress stop? | `manipulation/{touch,grasp,pickup,empty_close}` measure the fraction of episodes with a jaw touch, loaded opposing grasp, unsupported grasp or unloaded closed jaw at a control tick. |
| Are commands aggressive? | `control/{action_magnitude,action_delta,action_saturation,joint_limit_rate,tracking_error_rad}` measure mean absolute bounded action and change, fraction of raw actions outside the bounds, fraction of servo commands at calibrated limits and mean absolute target error. |
| Does the arm hit the table? | `contact/{table_rate,table_peak_n,table_peak_p95_n,table_impulse_ns}` report episode incidence, mean and 95th percentile of per-episode peak force, and mean cumulative impulse in N·s. |
| Is the curriculum advancing? | `curriculum/progress` gives each configured transition equal weight, including the lift ramps and machine delays. 1 means target settings reached. Check `curriculum/stage` for the actual objective. Fixed tasks omit progress. |
| What is the learner doing? | `ppo/{policy_loss,value_loss,entropy,kl,clip_fraction,gradient_norm,explained_variance,std,lr}` and enabled auxiliary losses. Value targets include exploration bonuses. |
| How much work was useful? | `progress/{episodes,episodes_per_second,sps,active_fraction,skipped_batches}`. Active steps include rehearsals. Target-level rolling success first crossing 50% or 90% records `progress/steps_to_50`, `progress/seconds_to_50` and their 90% counterparts. |

Elapsed training time starts after setup and includes rollout collection and
optimization. It excludes final evaluation and works for delayed uploads.
Switch to `progress/steps` to compare sample efficiency.

The primary objective excludes machine rehearsals. Score through the first
terminal tick inclusive. An incorrect rule-based placement ends a trial
without a win. Episodes still unfinished at the deadline time out.
Keep task-specific measures such as `drawer/open` and
`sponge_machine/destination_accuracy` separate.

### Held-out conditions

Use `src.eval --checkpoint final.pt --lift policy` or the matched lift audit.
The final summary uses `eval/success` for mean actions under the evaluated
profile. The matrix uses **fractions** under
`eval/success_{short|full}_{mean|sample}_{dr_on|dr_off}`.
Both deadlines use the same rollouts. `short_ticks` is the run's `horizon`.
The full deadline is `episode_ticks` or the short horizon for fixed-length
policies. Longer videos and scripted recovery never extend this deadline.

DR on uses the configured perturbations, including desk appearance and
lighting even for a drawer with fixed sensors. DR off uses nominal settings
and still varies starts. Machine runs use only DR off. Each profile matches
initial states across actions. Changing the profile can change visibility
rejection and thus the accepted starts. Budget for an extra sampled trial
per profile plus the nominal mean trial when applicable.
`eval/sampling_gap_*` subtracts sampled from mean success,
`eval/randomization_gap_*` subtracts varied from nominal, and
`eval/late_success_*` subtracts short from full. Worst-group success includes
the group name and count. Groups use sponge orientation, wrist starting side,
or machine case (source side for a single tray). Missing groups suppress
the comparison. `eval/best_success` requires multiple comparable checkpoints.

A paired lift audit takes precedence over video evaluations. The newest
complete policy matrix supplies the summary as one unit. The publisher accepts
current trainer and evaluation files only. Publishing again skips uploaded
history. Archived runs can have standardized summary scores while their
original curves still use earlier metric names.

## Drawer retrieval

The [drawer recipe](conf/recipe/drawer.yaml) keeps the staged GRU, 32 × 32
wrist input, motor feedback and PPO settings. It uses the fitted drive,
256 worlds and 300 ticks (20 seconds). The drawer and sponge start in fixed
positions. The arm starts in a random collision-free pose with the pull bar
visible and the sponge hidden. Desk appearance varies, with clutter, sensor
noise, latency and the ordinary lift curriculum disabled.

```bash
run=outputs/policies/drawer
python -m src.train --run "$run" recipe=drawer lift.updates=1
python -m src.eval --run "$run" --checkpoint final.pt --lift policy
```

For longer runs replace the smoke-test budget with `lift.total_steps` or
`lift.seconds`. The same recipe works with `snellius/train.sbatch`.
To initialize from a compatible lift GRU, pass `lift.init_checkpoint=path/to/final.pt`
and `lift.init_decoder=path/to/segmentation.pt`.
Only the critic receives the three extra inputs for position, velocity
and whether the drawer has opened. Their initial weights are zero on transfer.
Set `lift.ppo.reset_spread=true` to replace imported exploration parameters
with the configured initial standard deviation, including when switching
from adaptive to global spread. This is mutually exclusive with scaling
the imported spread. Evaluation always loads the trained weights unchanged.

The tray travels 125 mm towards the arm. By default, pulling earns no bonus. Only time,
effort and table costs apply until the slide first reaches 100 mm at a
control tick boundary. From the next tick the lift shaping and success
condition remain active even if the drawer slides back. The sponge must
be held between opposing jaws, unsupported, with its center at least 100 mm
above the table continuously for 0.4 seconds. The usual geometry and mask
auxiliary losses stay active throughout.

Read `handle_touch`, `drawer_peak_mm`, `drawer_open`, `grasp` and `success`
in `train.jsonl`. Evaluation records live wrist footage and uses `pinch`
for grasp contact. It omits the tabletop shift and scripted recovery tests.
[Physical reachability tests](tests/env/test_drawer.py) use a separate
test-only trajectory, never supplied to PPO.

See the [drawer experiments](research/drawer.md) for trained checkpoints,
transfer commands, time to retrieval and the effect of exploration bonuses.
`lift.drawer.curiosity.method=none` keeps the original delay. The optional
`fixed` and `counts` modes reward intermediate progress. The `ensemble` and
`dirichlet` modes reward uncertain interactions. These signals affect PPO
targets during training only. The logged task return excludes them.

For [visual curiosity](research/visual_curiosity.md) use `recipe=curious`
and set `lift.drawer.curiosity.method` to `none`, `rnd`, `disagreement`,
`icm`, `episodic`, `impact` or `noveld`. Only wrist frames and motor
commands are used to estimate novelty. The GRU's detached state and motor
feedback replace simulator inputs to the value function. Use
`lift.init_checkpoint` alone to transfer a global-spread lift GRU.

For the [closed-drawer study](research/visual_results.md), use
`recipe=drawer_visual` with `lift.init_checkpoint` from a global-spread lift
GRU. The CLI transfers the privileged critic and scales the inherited
exploration spread once. Leave `lift.init_decoder` unset for this transfer.
The new decoder predicts visible sponge, jaws, moving tray and handle.
`lift.drawer.masks=tray` combines tray and handle into one channel. The
default `lift.drawer.masks=lift` on other recipes keeps the original two
channels. Only the wrist frames determine the episodic novelty bonus.

## Causal transformer for ten-second lift

The [transformer recipe](conf/recipe/transformer.yaml) inherits the GRU
curriculum, CNNs, reward, critic, PPO and exploration settings. Only the
actor's temporal module changes. Each tick projects 192 visual features and
24 motor features to one 128-wide token. Two pre-normalized blocks each
use four heads and a 256-wide feedforward layer. The output supplies the
action residual and state-dependent exploration spread. Both output heads
start at zero. The critic and auxiliary labels remain separate.

[TemporalTransformer](src/policy/temporal.py) uses a causal mask and head-specific
linear biases on tick distance (ALiBi). The key/value cache belongs to one
episode and is discarded at reset. Each layer attends to at most 150 ticks,
including the current observation, during longer audits. PPO recomputes
whole prefixes in parallel from observations with current weights. A
world's terminal padding cannot affect earlier ticks. Training and rollout
use the same attention biases and no dropout.

Use a new run directory and the TorchRL environment above. For the panel,
launch `python -m panel` in that same environment. The default is `recipe=staged`. Keep the resolved settings with each
checkpoint because the two memory modules have different weights.

```bash
run=outputs/policies/transformer-lift
python -m src.train --run "$run" recipe=transformer lift.seed=31951 \
  lift.dynamics.scale=1 lift.updates=360
python -m src.eval --run "$run" --checkpoint final.pt --lift policy --nominal
python -m src.eval --run "$run" --checkpoint final.pt --lift policy
WRIST_MEMORY="$run" WRIST_CHECKPOINT=final.pt \
  python -m pytest -sv tests/env/review_lift_memory.py
```

For staged runs, `--nominal` applies curriculum level zero to held-out
workspace starts while keeping the fitted drive. This also restores nominal
lighting, desk appearance and timing. Setting only `lift.dr.scale=0` changes
sensor noise alone. The evaluator writes separate nominal results. Read
`history[-1].by_deadline` for success at ten seconds. `success` covers the
entire longer audit. The memory check stops at the training deadline,
replays identical starts with history cleared every tick, and reports
paired counts for each stage. All three use deterministic mean actions
without scripted retries.

### Transformer memory check on the local RTX 4090

The first run above stopped after 190 updates (9,626,193 active steps).
It received SIGTERM after saving `step190.pt`. The learning rate schedule
had a 360-update budget. To reproduce the continuation, use that periodic
checkpoint with a new optimizer and segmentation decoder. Keep the workspace
pose distribution and skip the completed easy stage.

```bash
next=outputs/policies/transformer-lift-workspace
python -m src.train --run "$next" recipe=transformer lift.init_checkpoint="$run/step190.pt" \
  lift.seed=31951 \
  lift.dynamics.scale=1 lift.updates=140 lift.curriculum.easy_start_updates=0 \
  lift.ppo.lr=0.00015
WRIST_MEMORY="$next" WRIST_CHECKPOINT=step38.pt WRIST_EVAL_SEED=918731 \
  python -m pytest -sv tests/env/review_lift_memory.py
python -m src.eval --run "$next" --checkpoint step38.pt --lift policy --nominal lift.eval_seed=918731
```

The first gate passed at update 33. At the continuation's update 38
(11,040,589 total active steps), validation seed 519869 reached 473/512
nominal lifts. The following paired test used fresh seed 918731. Each row
counts 512 starts. The live and cleared policies share all weights and the
test asserts identical starting poses and sponge sizes within each pair.

| Condition | Live by 3.2 s | Live by 10 s | Cleared by 10 s | Live only | Cleared only |
|---|---:|---:|---:|---:|---:|
| Above sponge | 512 | 512 | 512 | 0 | 0 |
| Nominal workspace | 309 | 478 | 393 | 100 | 15 |
| Full randomization | 26 | 84 | 60 | 48 | 24 |

The [memory audit](tests/env/review_lift_memory.py) includes solver iteration
limits (31 live nominal trials). The standard 20-second replay scored 477/512
by ten seconds on the same seed, one fewer. At 20 seconds 425/512 still held
the sponge and 460/512 had touched the table at least once. The checkpoint
predates the randomization and table-penalty ramp. Clearing the cache tests
dependence on history. It cannot determine the shortest useful context or
compare architectures.

The second gate passed after 69 continuation updates (259 overall,
12,134,146 active steps, about 15 min 21 s of training including contention
with tests). The ten-update window had 4,609/5,120 lifts with exploration
noise. On the same held-out workspace the gate checkpoint had 476/512
mean-action lifts and 389/512 with memory cleared.

The final checkpoint reached 71% of the randomization ramp at 330 total
updates (15,578,215 active steps). Repeating the paired test with
`WRIST_CHECKPOINT=final.pt` gave 512/512 easy, 459/512 nominal and 144/512
fully randomized lifts on 918731. With memory cleared these counts were
512, 355 and 85. The earlier `step38.pt` is the stronger choice for
nominal lifts. Full randomization remained well beyond the training level.

## Gradual lift curriculum

Run one of these commands with the TorchRL environment above. Both train
the 32 × 32 HiWonder GRU from scratch. The [base settings](conf/config.yaml)
define the camera, reward and randomization. The [staged recipe](conf/recipe/staged.yaml)
selects the memory and PPO settings.
Override individual values on the same command line.

```bash
python -m src.train --run outputs/policies/staged-time \
  lift.seconds=1800
python -m src.train --run outputs/policies/staged-steps \
  lift.total_steps=40000000 \
  lift.curriculum.threshold=0.90 lift.curriculum.ramp_updates=100 \
  lift.reward.table=0.1 lift.dr.scale=0.8
```

Use `lift.curriculum.enabled=false` to train at the target settings from the first update.

1. Start just above a flat, nominal-size sponge. Jitter the arm, sponge
   position and yaw using the curriculum ranges in `config.yaml`. Keep the
   workspace camera, real pixel visibility and contact rejection checks.
   Use the basic reach, grip, lift, success and effort weights in
   `lift.curriculum.basic`. Lighting and sensors are nominal. Delay,
   clutter, table, sliding and alignment terms are off.
2. At 90% lift success, linearly replace close starts with random workspace
   starts over 25 updates. Each batch contains a fixed count of each kind,
   rounded to the nearest world. Set `lift.curriculum.easy_start_updates=0`
   to begin directly with workspace starts.
3. Begin a fresh success window on the first fully random workspace batch.
   Once that window reaches 90%, blend the reward weights and increase
   noise, delays and visual variation together over 100 updates. Both ramps
   are one-way and keep the optimizer, LR schedule and exploration parameters.

Both gates count lifts across the last 10 complete training batches,
with one episode per world even if a lift ends early. The preset therefore
requires 4,608 lifts in 5,120 episodes at each gate. A lift requires a
continuous 0.4 s hold by the deadline. Mixed batches contribute to PPO
only. Each promotion saves `stepN.pt`. The gates reuse noisy rollouts
without extra evaluation, demonstrations or scripted actions.

The clock starts after setup. Alternatively,
`lift.total_steps` counts active training transitions, excluding padding
after success. It stops at the first complete rollout meeting
the target, so it can exceed the target by less than one rollout.
`lift.updates` is a separate fixed-update option. Either count overrides
the time budget. No budget is restarted or extended to finish the ramp.

`train.jsonl` records `easy_fraction`, `easy_success` and `workspace_success`
for the groups present, the applied reward and DR fraction as
`curriculum_level`, and `rolling_success` once a window fills.
`curriculum.json` records `easy_passed_at`, `passed_at` for the workspace
gate, and the final fractions. The saved `config.yaml` describes the target
environment. Evaluation uses workspace starts even before either gate opens.

### Fitted-arm runs and paired evaluation

The [staged_drive preset](conf/recipe/staged_drive.yaml) reproduces the original
19–42 mm approach and the motor and payload randomization ramp. The regular
staged preset keeps its longer approach and fixed motor and payload parameters.
The [continuation](conf/recipe/continue_drive.yaml) starts at full difficulty,
loads the policy and auxiliary decoder and starts fresh Adam at 0.00008.
It uses the staged_drive preset's exploration settings. Repeat any changes to
the parent's network or exploration settings when continuing a variant.

For example, with a fitted B run saved under `outputs/policies/snellius-12`:

```bash
python -m src.train --run outputs/policies/continued recipe=continue_drive \
  lift.parent_job=12 lift.seed=31952 lift.eval_seed=918731 lift.seconds=3600
python -m src.lift_replay --run outputs/policies/continued \
  --reference outputs/policies/snellius-12/final.pt
```

Set `lift.parent_run` to the actual directory for a parent elsewhere.
The [cluster commands](snellius/README.md#paired-lift-experiments) also find
older jobs in `outputs/wrist`.

The replay command evaluates a recurrent workspace lift run with a separate
evaluation seed, latency and sensor DR. It scores mean and sampled actions
at both the target settings and nominal starts. A reference
checkpoint uses its own network but the candidate's simulator and starts.
Each pair must have identical initial joint and sponge states and dimensions.
The two domains can have different starts because of visibility rejection.
There are no scripted actions or interventions after a miss.

`eval_unassisted/metrics.json` stores counts and packed lift outcomes.
`short` uses the short horizon. The historical field `ten` uses the episode
deadline, ten seconds in the fitted preset. `recovered` requires closing
empty, reopening and then sustaining a lift. Use a fresh output directory
for another audit. Regular `src.eval` still produces the visual replays.

### Reward on early termination

When `lift.episode_ticks` is set, the first completed hold earns its
bonus once, then the rest of the episode is masked out of PPO. Previously,
an agent could earn 0.60 per tick with a secure grasp at 80% of the lift
distance, even ignoring reach. At γ = 0.99, fifteen ticks like that paid
8.40 before effort. Finishing in six ideal ticks paid just 6.64 including
the bonus of 2.

Subtract `reach + max(grip + lift, narrow)` each live tick, including the
winning tick. Alignment pays only before grasping. This bounds all
nonterminal rewards at zero. At the basic weights the cost is 0.81,
and at the preset target it is 0.39. Recompute it as the weights change.
For paths of equal length this shifts all returns equally. Delaying an
otherwise identical finish now incurs extra costs and discounts the bonus.
Rewards for the original fixed-horizon setup stay unchanged.

### Varying the initial approach

The staged trainer draws a coefficient from `lift.curriculum.approach_range`
along the line between the two legacy arm poses, with the original joint
jitter. Coefficients above one extend the approach past `arm_high`.
`lift.curriculum.approach_noise` gives the half-ranges for x, y and yaw.
The first recipe on Snellius (`4a1b799`) is reproduced by adding
`lift.curriculum.approach_range=[0,1] lift.curriculum.approach_noise=[0.007,0.014,0.08]`.
Standalone close starts are available only when evaluating historical weights.
New runs use the workspace and can sample close starts through the curriculum.

Two ten-minute RTX 4090 pilots used the staged recipe, seed 31951, the
same initial weights and 512 worlds per update. The measured gripper
height is relative to the sponge center. Each workspace rate is the
trailing ten updates at the indicated number of workspace-only batches.

| Start | Easy gate | First 10 | After 30 | After 50 | After 100 | Final nominal | Final full DR |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original, 19–42 mm | 23 | 3.34% | 8.87% | 24.98% | 63.93% | 395/512 | 36/512 |
| Farther, 34–69 mm | 31 | 5.53% | 23.52% | 43.81% | 64.20% | 391/512 | 51/512 |

The farther start took 95 s to pass the first gate versus 72 s originally.
It gave more early workspace lifts. The gap had largely closed after
100 workspace updates. Neither pilot reached the second gate. Final
evaluation used mean actions for ten seconds on matched held-out starts
(seed 918731) in each condition. The farther start yielded more nominal
recoveries (46 versus 13) and more empty closures (129 versus 54).
This one seed cannot establish an improvement in final success.

### Constraint capacity during wrist training

Warp reserves 768 constraint rows per world. An active six-dimensional
jaw contact consumes six rows. A world can exceed its row limit even
when the shared contact array still has room. If the NEFC flag occurs
alone or with solver iteration warnings during PPO collection, discard
the whole rollout before computing advantages. The next collection starts
from a fresh reset. Keep the optimizer, update index, active step count
and curriculum window unchanged. The elapsed time still counts against
the wall-clock budget.

Each discarded batch prints a JSON event and appends it to
`overflows.jsonl`, including the flag bits, world indices, allocation,
elapsed time and completed updates. `train.jsonl` contains only completed
updates and includes the cumulative `skipped_batches` count. Evaluation
still rejects constraint overflows. Unexpected overflow flags remain fatal.

On a local RTX 4090, the median paired change in rollout time was +0.3%
for 512 rows and +0.2% for 768 relative to 384, within the variation of
six matched batches. Rotate the test order after each batch, exclude one
warm-up per size, and use 1,024 worlds × 150 ticks with the same frozen
GRU and nominal environment. Timing includes inference, rendering and
physics, excluding resets and PPO optimization. Reproduce in the Warp
environment with a compatible checkpoint.

```bash
WRIST_CAPACITY_POLICY=outputs/wrist/wider/31951/adaptive-ar-6x/final.pt \
  python -m pytest -sv tests/env/review_lift_capacity.py
```

## CPU reference and older studies

`src.observations.cpu_env.SO101LiftEnv` provides camera, contact and actuator diagnostics.
Its binary Gym reward indicates a grasped height crossing. Use the Warp
evaluator for sustained holds. For replay of archived FK recordings,
`python -m sysid.replay_rollout --csv PATH --seed N` compares the issued
actions from the first recorded pose. The missing initial controller state
limits accuracy. System ID fitting and analysis each take `--session` with
a completed bare-arm session timestamp.

[Earlier wrist results](research/wrist.md) preserve comparisons. Git
revision `a023ced` contains the retired SB3 workflows, ZIP migrations,
panel gain search, imitation warm-ups and older benchmark scripts.
