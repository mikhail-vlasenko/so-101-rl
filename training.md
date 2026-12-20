# Lift training with MuJoCo Warp and TorchRL

The default policy uses wrist RGB and motor feedback. Train with
`python -m src.train --run outputs/policies/my-run +recipe=staged` and evaluate
with `python -m src.eval --run outputs/policies/my-run --checkpoint final.pt --lift policy`.
The base config keeps fixed task settings unless a recipe or overrides enable the curriculum.

Use `lift.*` for trainer overrides. Existing flat run configs and PyTorch state
dicts still load directly from their original directories. The panel reads
`outputs/wrist` alongside `outputs/policies`, with current runs taking precedence.
The old Stable-Baselines3 commands are `python -m src.bps_train env=lift` and
`python -m src.bps_eval env=lift model=best`. Those use separate ZIP checkpoints.

All tasks use the [SO-101 motor parameters](so101/so101.xml) calibrated from
[23 bare-arm trajectories](sysid_logs/sessions/20261219-230156-123663/fit.json).
CPU MuJoCo and Warp use the compiled model directly. [System ID](sysid/fitted_drive.py)
can apply candidate fits offline. The scene adds the wrist payload separately.
RGB runs record the calibration as `drive_session`. Older policies now run
on the same calibration, so historical scores may differ.

The [servo profile](src/servo_profile.py) and real control loop share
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

`src/ppo.py` uses TorchRL for GAE, Gaussian log probabilities,
clipped policy loss, entropy and squared critic error. It keeps whole GRU and transformer
episodes together and removes padding before evaluating the losses.
The actor sees RGB and motor feedback. Simulator state enters the value
operator and training labels only. The optional correlated policy scores
each raw action conditional on the previous standardized residual.

Existing `.pt` weights load unchanged. Evaluation needs only the original
environment. The logged loss now includes the Gaussian entropy constants
(including the fixed correlation factor when enabled), so its absolute
value shifts relative to older runs. The policy gradients are unchanged by
these constants. The `kl` metric retains the previous nonnegative estimator.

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
python -m src.train --run "$run" --init "$parent/final.pt" +recipe=sponge_machine \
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

In deliver training one eighth of worlds rehearse deposit. They do not
vote on promotion. In rule training, wrong placements end the episode
as failures immediately. Their delivery bonus fades to zero over 25
updates before the next gate can count. Processing initially takes eight
ticks, then 2, 5, 10 and 15 seconds. The output waits for a clear gripper.
These delays consume part of the same 30-second budget.

The [machine](src/sponge_machine.py) scores opposed, unsupported pickups,
transport into the target tray, full box containment, support, low motion
and six consecutive release ticks with the gripper withdrawn. Only new
best progress on each leg earns shaping. The test-only motion in
[the physical exchange test](tests/env/test_sponge_machine.py) exercises
all eight combinations. No scripted actions enter PPO or evaluation.

For full episodes `case = 4*source + 2*input + output`. Left (+Y) and red
are zero, right and green are one. Every batch balances the eight cases.
The output bit is reserved at reset for paired trials. Stage, processing
delay, pickups, deposit, placement, time and case counts are logged to
`train.jsonl`. Read `destination_accuracy` only when there were placements.
`correct_placement` counts correct deliveries over all trials.

[Evaluation](src/machine_eval.py) defaults to the checkpoint's logged stage.
For complete tasks it repeats the same starts and colors with the GRU
cleared at deposit. The `reset/` metrics retain the physical posture and
motor feedback. This tests dependence on the GRU while allowing physical
memory. The panel and `src.video` can replay the saved live views. The
[cluster launcher](snellius/README.md) supports `--machine-from JOBID`
and W&B logging. Short smoke runs stay local.

## Drawer retrieval

The [drawer recipe](conf/recipe/drawer.yaml) keeps the staged GRU, 32 × 32
wrist input, motor feedback and PPO settings. It uses the fitted drive,
256 worlds and 300 ticks (20 seconds). The drawer and sponge start in fixed
positions. The arm starts in a random collision-free pose with the pull bar
visible and the sponge hidden. Desk appearance varies, with clutter, sensor
noise, latency and the ordinary lift curriculum disabled.

```bash
run=outputs/policies/drawer
python -m src.train --run "$run" +recipe=drawer lift.updates=1
python -m src.eval --run "$run" --checkpoint final.pt --lift policy
```

For longer runs replace the smoke-test budget with `lift.total_steps` or
`lift.seconds`. The same recipe works with `snellius/train.sbatch`.
To initialize from a compatible lift GRU, pass `--init path/to/final.pt`
before the recipe and `lift.init_decoder=path/to/segmentation.pt` after it.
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

For [visual curiosity](research/visual_curiosity.md) use `+recipe=curious`
and set `lift.drawer.curiosity.method` to `none`, `rnd`, `disagreement`,
`icm`, `episodic`, `impact` or `noveld`. Only wrist frames and motor
commands are used to estimate novelty. The GRU's detached state and motor
feedback replace simulator inputs to the value function. Use
`lift.init_checkpoint` alone to transfer a global-spread lift GRU.

## Causal transformer for ten-second lift

The [transformer recipe](conf/recipe/transformer.yaml) inherits the GRU
curriculum, CNNs, reward, critic, PPO and exploration settings. Only the
actor's temporal module changes. Each tick projects 192 visual features and
24 motor features to one 128-wide token. Two pre-normalized blocks each
use four heads and a 256-wide feedforward layer. The output supplies the
action residual and state-dependent exploration spread. Both output heads
start at zero. The critic and auxiliary labels remain separate.

[TemporalTransformer](src/temporal.py) uses a causal mask and head-specific
linear biases on tick distance (ALiBi). The key/value cache belongs to one
episode and is discarded at reset. Each layer attends to at most 150 ticks,
including the current observation, during longer audits. PPO recomputes
whole prefixes in parallel from observations with current weights. A
world's terminal padding cannot affect earlier ticks. Training and rollout
use the same attention biases and no dropout.

Use a new run directory and the TorchRL environment above. For the panel,
launch `python -m panel` in that same environment. The staged GRU remains
available as `+recipe=staged`. Keep the resolved settings with each
checkpoint because the two memory modules have different weights.

```bash
run=outputs/policies/transformer-lift
python -m src.train --run "$run" +recipe=transformer lift.seed=31951 \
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
python -m src.train --run "$next" --init "$run/step190.pt" +recipe=transformer \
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
the 32 × 32 HiWonder GRU from scratch. The [staged preset](conf/recipe/staged.yaml)
sets the final reward, randomization, camera and exploration parameters.
Override individual values on the same command line.

```bash
python -m src.train --run outputs/policies/staged-time \
  +recipe=staged lift.seconds=1800
python -m src.train --run outputs/policies/staged-steps \
  +recipe=staged lift.total_steps=40000000 \
  lift.curriculum.threshold=0.90 lift.curriculum.ramp_updates=100 \
  lift.reward.table=0.1 lift.dr.scale=0.8
```

For a custom run use `lift.curriculum.enabled=true` with the desired
target settings. Existing runs default to a fixed environment. The lift
trainer has its own reward and DR settings, independent of the SB3 stages.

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
python -m src.train --run outputs/policies/continued +recipe=continue_drive \
  lift.parent_job=12 lift.seed=31952 lift.eval_seed=918731 lift.seconds=3600
python -m src.lift_replay --run outputs/policies/continued \
  --reference outputs/policies/snellius-12/final.pt
```

Set `lift.parent_run` to the actual directory for a parent elsewhere.
The [cluster commands](snellius/README.md#paired-lift-experiments) also find
older jobs in `outputs/wrist`.

The replay command evaluates a recurrent workspace lift run with a separate
evaluation seed, latency and sensor DR. It scores mean and sampled actions
at the target settings and mean actions on nominal starts. A reference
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
The separate historical `lift.start=close` mode is unchanged.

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

## Ten-second recurrent training

Set `lift.episode_ticks=150` to allow ten seconds at 15 Hz. The first
continuous 60-sample hold at 150 Hz ends the episode on that control tick.
Losing contact after completing the hold within the same tick still counts.
A timeout is terminal. The short evaluation window remains 48 ticks.
With the override unset, older runs retain their original fixed horizons and
sampled training rewards.

The Warp batch advances in lockstep. Completed worlds receive zero command
deltas until the next synchronized reset. Only the valid prefix through
the terminal action enters the returns, advantage normalization, training
metrics, PPO and auxiliary losses. The GRU starts at zero on every reset.
It replays complete prefixes in order. The logged step count excludes
padding, though padding still costs physics and rendering time.

Both experiments continue `factor-32-gru` and its segmentation decoder with
the same 32 × 32 RGB observations, latency and appearance randomization.
The lift bonus increases to 20 because termination removes post-lift
shaping. Each batch contains 640 episodes, with 32 per PPO minibatch.

* `gru-ten` uses 64 updates of unassisted PPO.
* `gru-reopen` first fits the GRU and its action projection to 16 batches
  of 10-second trajectories. The teacher follows the original GRU and
  demonstrates the existing 14-tick opening motion on an empty closure.
  The student controls an increasing fraction of the trajectories.
  The teacher never demonstrates the high-grasp stop. The resulting
  `initial.pt` is followed by 32 unassisted PPO updates.

The paired audit runs for 20 seconds to check retention, including after
the training cutoff. The retry diagnostic uses simulated jaw angle only for
scoring. It requires an empty closure below the recovery threshold with
no opposed pinch that tick, then reopening past 0.1 rad before the first
successful hold and before 10 seconds. A late lift alone can also be a slow
first grasp.

### Matched outcomes

The audit used the same 1,024 random starts (302257) for all rows. Scripted
recovery combines the empty-gripper reopening and high-grasp stop. Each
unassisted row uses only RGB, motor observations and the policy's own state.

| Controller | Lift by 3.2 s | By 10 s | By 20 s | Held at 20 s |
|---|---:|---:|---:|---:|
| Original GRU | 60.3% | 65.0% | 65.6% | 59.3% |
| Longer PPO | 60.6% | 64.7% | 65.2% | 58.8% |
| Reopening imitation | 59.2% | 74.5% | 81.6% | 75.7% |
| Reopening imitation + PPO | 60.3% | 76.0% | 82.3% | 76.0% |
| Same weights, memory cleared every tick | 59.0% | 69.1% | 71.5% | 66.4% |
| Original GRU with script | 60.2% | 77.5% | 83.3% | 79.7% |
| Reopening imitation + PPO with script | 60.2% | 78.1% | 83.8% | 77.9% |

Unassisted success at ten seconds rose by 10.94 percentage points after
imitation and PPO (approximate paired 95% interval +8.49 to +13.39).
Of 231 early empty closures, 223 reopened and 90 resulted in a confirmed
lift by ten seconds. The original had 288 empty closures, 111 reopenings
and 7 such lifts. Any arm/table contact over the full 20 seconds increased
from 19.2% to 26.3%. These intervals describe variation over starts for
fixed checkpoints. The two continuations used different PPO schedules.

On the five-view unassisted check (512 matched starts, 204817), ten-second
success rose from 62.9% to 77.1% on a clear board and from 64.1% to 77.1%
on plain tan. Across notes and rings, boxes and cups, and busy oak the
mean rose from 48.8% to 60.5%. The corresponding 3.2-second clutter scores
were 44.4% and 44.5%.

### Reproduction

Use the Warp environment from the resolution experiment
below, with `factor-32-gru` already trained. Use fresh output directories.

```bash
root=outputs/wrist
parent="$root/factor-32-gru"
long=(--init "$parent/final.pt" --dr 1 --latency true
  lift.init_decoder="$parent/segmentation.pt" lift.alignment=true
  lift.hiwonder.enabled=true lift.size=64 lift.hiwonder.samples=1
  lift.input_mode=area2 lift.gru=true lift.episode_ticks=150
  lift.workspace.min_pixels=16 lift.bank_size=2048 lift.seed=31951
  lift.worlds=640 lift.ppo.batch=4800 lift.ppo.epochs=3 lift.ppo.gamma=0.99
  lift.ppo.base_lr_ratio=0.3 lift.hiwonder.wood_probability=0.35
  lift.hiwonder.plain_probability=0.28 lift.hiwonder.blur_max=0.6
  lift.hiwonder.decoy_probability=0.8 lift.hiwonder.raised_probability=0.22
  lift.reward.reach=0.04 lift.reward.grip=0.08 lift.reward.lift=0.18
  lift.reward.success=20 lift.reward.table=0.35 lift.reward.slide_per_m=16
  lift.reward.narrow=0.35 lift.reward.table_per_n=0.04)
python -m src.train --run "$root/gru-ten" "${long[@]}" \
  lift.updates=64 lift.ppo.lr=0.000085 lift.ppo.final_lr=0.00003
python -m src.train --run "$root/gru-reopen" "${long[@]}" \
  lift.reopen_batches=16 lift.updates=32 lift.ppo.lr=0.00005 lift.ppo.final_lr=0.00002
for run in gru-ten gru-reopen; do
  WRIST_LONG="$root/$run" WRIST_LONG_SEED=302257 WRIST_LONG_WEIGHTS=initial,final \
    python -m pytest -sv tests/env/review_lift_long.py -k recovery_audit
done
python -m research.summarize_long "$root" --seed 302257
WRIST_RUN="$root/gru-reopen" WRIST_COMPARE_LIFT=policy \
  WRIST_COMPARE="$parent/final.pt,$root/gru-reopen/final.pt" \
  WRIST_CASES='clear board,plain tan,notes and rings,boxes and cups,busy oak' \
  WRIST_VISION_SEED=204817 WRIST_VISION_WORLDS=512 \
  python -m pytest -sv tests/env/review_lift_vision.py -k desk_comparison
```

## Frozen GRU exploration audit

Use the unassisted pre-demonstration `gru-ten/initial.pt` and the saved
302257 audit above. This diagnostic enables MuJoCo Warp deterministic
reductions and contact ordering before graph capture. The starting poses
and dimensions match the older audit exactly. Recompute the mean-action
baseline in this mode since contact trajectories can change.

```bash
export PYTHONPATH="$PWD/outputs/warp_bench/packages"
WRIST_EXPLORE=outputs/wrist/gru-ten python -m pytest -sv tests/env/review_lift_exploration.py
python -m research.summarize_exploration outputs/wrist/gru-ten/noise_302257
```

Each motor gets noise in units of its checkpoint standard deviation, before
the normal command clamp. The first active draw is standard normal. Later
draws use `z[t] = ρ z[t-1] + sqrt(1-ρ²) ε[t]` with fresh independent
standard normal innovations. Each spread and persistence setting uses the
same underlying draws. The action generator is separate from sensor noise,
lighting, start and latency randomization.

* **Full episodes** use four draws per start. Measure lift success within
  3.2 and 10 seconds, including damage to previously successful approaches.
* **After a miss** use ten draws per start. Replay the mean policy up to the
  first unloaded closure and start perturbing the next command. Assert that
  the closure tick, positions, velocities, motor targets and GRU state agree
  exactly with the reference. The 10-second deadline stays fixed. The
  simulated contact signal selects the intervention time for this diagnostic
  only. The network receives its usual RGB and motor inputs.

Count a new recovery only on a start with an empty closure and no lift
in the mean-action reference. A distinct recovery counts that start once
if any draw succeeds. Overall success includes losses on starts that
previously succeeded. Force summaries include the first successful tick
and exclude subsequent ticks. Solver iteration flags cover the full run.
Paired intervals average over draws within each start before estimating
variation across starts.

On the RTX 4090, the deterministic reference lifted 665 of 1,024 starts.
Of 291 empty closures, 284 ended without a lift. All 60 post-miss batches
matched the replay checks. At six times the checkpoint spread, independent
noise rescued 49 of 2,840 failed continuations and persistent noise
(ρ = 0.9) rescued 191. The paired difference was 5.0 ± 1.1 percentage
points (approximate 95% interval). Across ten draws, persistent noise
found at least one lift on 116 of the 284 starts. In a single rollout
the mean overall lift rate with this trigger was 66.2%, including losses
on previously successful starts. Applying it throughout reduced success
to 51.8%. These results measure discovery with frozen weights. They do
not measure whether PPO learns the successful continuations.

## Learning the exploration spread

`lift.ppo.adaptive_spread=true` adds a 64-unit SiLU layer and a zero-initialized
six-output projection. It reads the 216 current features (both image encoders
and motor observations) plus the 128 current GRU outputs. Its residual is
added to the learned per-motor log standard deviation and bounded using
`spread_min` and `spread_max` in standard deviation units. This preserves
the initial distribution for parent spreads within the bounds. The actor
gets no extra inputs. There is no recovery controller or miss signal in
training. Both spread variants keep learning the global parameters.

`lift.ppo.noise_rho` selects persistence independently of the spread
architecture. At each episode start draw fresh unit Gaussian noise. With
nonzero ρ the next standardized residual has conditional mean ρ times
the previous residual, and conditional variance 1−ρ². PPO reconstructs
that previous residual from the recorded raw action and the candidate
policy's own mean and spread. This preserves the gradient through the
preceding prediction. Replay uses contiguous prefixes with padding removed.
TorchRL includes the fixed ρ term in the reported entropy. Deterministic
inference uses only the mean command.

Use the Warp environment and the saved ten-second run above. Each run
continues its initial checkpoint and original segmentation decoder.
The four conditions differ only in adaptive spread and persistence within
each training seed. The comparison fixes episodes and optimizer updates,
so successful early termination can change the active step count.

```bash
export PYTHONPATH="$PWD/outputs/warp_bench/packages"
python -m pytest -v tests/env/review_lift_spread.py
root=outputs/wrist/spread
python -m research.spread outputs/wrist/gru-ten "$root" \
  --seeds 31951 49201 76853 --worlds 320 --updates 32 --rho 0.9
WRIST_SPREAD="$root" WRIST_EVAL_SEED=481633 WRIST_SEEDS=31951,49201,76853 \
  python -m pytest -sv tests/env/review_lift_exploration.py -k spread_audit
python -m research.summarize_spread "$root" --audit 481633 --seeds 31951 49201 76853
```

The audit compares final checkpoints without best-checkpoint selection.
The primary measure is the mean-action lift rate at 10 seconds on fresh
starts. A second rollout samples each model's training distribution from
the first tick. Miss labels are diagnostics only. For each unloaded closure
with complete one-second windows, divide each motor's average predicted
spread after the first closure by its average over the preceding second.
Only the first such closure in each episode contributes. Exclude windows
that would extend beyond the first lift or deadline.

Before the TorchRL migration, the 12 continuations on the RTX 4090
used 10,738,666 active steps in total. On 1,024 held-out starts (481633) the parent lifted 644 sponges
and recovered four. The following averages give each training seed equal
weight. A recovery requires an empty closure, reopening and a confirmed
lift by the deadline.

| Training distribution | Mean-action lifts | Recovered per 1,024 | Sampled lifts |
|---|---:|---:|---:|
| Global, independent | 63.22% | 0.7 | 62.83% |
| Adaptive, independent | 63.05% | 3.0 | 63.87% |
| Global, ρ = 0.9 | 62.73% | 3.0 | 62.24% |
| Adaptive, ρ = 0.9 | 63.18% | 2.7 | 62.47% |

With adaptive spread the paired effect of persistence on mean-action
lifts was +0.13 percentage points (approximately ±1.08 points across
starts at 95%, treating the three trained pairs as fixed). The effect
varied from −0.98 to +1.17 points by training seed. On the mean-action
rollouts, the predicted gripper spread changed by +0.07% on average
after a miss with independent noise and +0.43% with persistent noise.
Even the largest single paired one-second gripper increase was below 5%.
These are short continuations from a low-noise parent. The comparison
does not establish what would happen with larger initial spreads.

### Wider initial exploration

`lift.ppo.init_spread_multiplier` scales the six checkpoint standard
deviations once at initialization, before creating the optimizer. In the
adaptive case the new head starts with zero residual. The imported means
and GRU weights are unchanged. The multiplier is independent of gripper
state and is never reapplied during inference. Use the same TorchRL
environment as above for the 1× controls and both wider settings.

```bash
root=outputs/wrist/wider
python -m research.spread outputs/wrist/gru-ten "$root" \
  --seeds 31951 49201 76853 --worlds 320 --updates 32 --rho 0.9 --initial-spreads 3 6 1
WRIST_SPREAD="$root" WRIST_EVAL_SEED=519869 WRIST_SEEDS=31951,49201,76853 \
  WRIST_INITIAL_SPREADS="1 3 6" python -m pytest -sv tests/env/review_lift_exploration.py -k spread_audit
WRIST_SPREAD="$root" WRIST_EVAL_SEED=519869 WRIST_REFERENCE=outputs/wrist/gru-reopen/final.pt \
  python -m pytest -sv tests/env/review_lift_exploration.py -k spread_reference
python -m research.summarize_spread "$root" --audit 519869 \
  --seeds 31951 49201 76853 --initial-spreads 1 3 6
```

Each checkpoint receives a deterministic rollout and one stochastic
rollout per start with no interventions. For starts where the parent
closed empty and failed, count lifts with no empty closure separately
from lifts following an empty closure and reopening. The trajectories
can diverge before the first grasp. These counts describe the same
starting conditions. Each policy generates its own trajectory.

The 18 runs used 16,999,283 active steps on the RTX 4090. Each row averages
three training seeds on the same 1,024 held-out starts. The sampled and
mean-action rollouts start with independent GRU states reset to zero.
Recovery counts require an empty closure, reopening and a confirmed lift
within 10 seconds. Table contact counts positive force through first
success or timeout in the mean-action evaluation.

| Initial spread | Active steps/run | Sampled lifts | Sampled recoveries | Mean-action lifts | Mean-action recoveries | Table contact |
|---|---:|---:|---:|---:|---:|---:|
| Global 1× | 896k | 62.60% | 4.3 | 63.77% | 8.7 | 18.91% |
| Adaptive 1× | 897k | 62.92% | 6.3 | 63.35% | 8.7 | 19.17% |
| Global 3× | 924k | 66.34% | 25.0 | 68.07% | 10.7 | 18.46% |
| Adaptive 3× | 924k | 65.85% | 22.0 | 68.68% | 12.0 | 17.22% |
| Global 6× | 1,026k | 69.73% | 60.3 | 76.99% | 30.0 | 16.93% |
| Adaptive 6× | 1,000k | 71.22% | 60.0 | 78.39% | 31.3 | 17.64% |

With adaptive spread the mean-action lift gain at 6× over 1× was 15.04
percentage points (paired approximate 95% interval +12.74 to +17.34
over starts, holding the three training seeds fixed). At 6× the adaptive
head added 1.40 points relative to global spread. Each run used the same
episode and update budgets. Early termination gave the 6× adaptive runs
about 11% more active steps than the 1× adaptive runs.

The parent lifted 629 sponges and failed after closing empty on 300 starts.
On those 300, the 6× adaptive policies averaged 162 lifts without closing
empty and 19 after reopening. Their gripper spread increased by 2.5% on
average across the one-second windows around empty closure. Of their 60
sampled recoveries per run, 47 of those starts also yielded a mean-action
lift, with only 3.3 recovering in both trajectories. The demonstration
checkpoint lifted 772 sponges and recovered 89 times across all 1,024
starts. It used a different training budget and is a reference only.

### Longer credit assignment

The four settings cross the discount γ (0.99 or 0.995) with GAE λ
(0.95 or 0.99). At 15 Hz the direct weight of a TD error three seconds
later is `(γλ)^45`. Raising λ alone increases that weight from 6.3% to
40.5%. Raising γ alone gives 7.9%, and raising both gives 50.8%.
These weights describe one term of GAE. The critic can also predict
future rewards at earlier ticks. Changing γ changes the discounted
objective as well.

Reuse the three adaptive 6× runs above as controls. Start each of the
nine new continuations from the same pre-demonstration GRU as its control,
with ρ = 0.9, 32 updates of 320 episodes and early termination on success.
Score final checkpoints on 1,024 fresh starts (651719), then repeat on
the previous 1,024 (519869). Each set pairs the starts across all runs
and the action noise across settings within each training seed. The audit
checks identical initial weights within each seed and replays the archived
control outcomes when available.

```bash
root=outputs/wrist/credit
python -m research.credit outputs/wrist/wider "$root" \
  --seeds 31951 49201 76853 --gamma 0.995 --gae-lambda 0.99
for seed in 651719 519869; do
  WRIST_CREDIT="$root" WRIST_EVAL_SEED="$seed" \
    python -m pytest -sv tests/env/review_lift_exploration.py -k credit_audit
done
python -m research.summarize_credit "$root" --fresh 651719 --previous 519869
```

The nine new runs used 9,167,810 active steps on the RTX 4090. Each row
averages three training seeds. All lift rates use mean actions except
the sampled column. Counts refer to fresh starts per 1,024. A recovery
requires an empty closure, reopening and a confirmed lift within 10 s.
The archived control outcomes matched on every previous start.

| γ | λ | Fresh 3.2 s | Fresh 10 s | Previous 10 s | Fresh sampled 10 s | Empty closures | Reopenings | Recoveries |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.990 | 0.95 | 56.80% | 76.92% | 78.39% | 71.03% | 110.0 | 100.3 | 29.0 |
| 0.995 | 0.95 | 55.57% | 76.11% | 79.30% | 70.48% | 100.3 | 93.0 | 27.3 |
| 0.990 | 0.99 | 57.03% | 73.08% | 75.10% | 66.34% | 122.7 | 110.3 | 24.7 |
| 0.995 | 0.99 | 55.73% | 72.07% | 74.25% | 65.63% | 138.0 | 121.3 | 29.0 |

Raising both reduced fresh lift success by 4.85 percentage points
(paired approximate 95% interval −6.38 to −3.32 over starts, holding
the three training seeds fixed). The loss came mostly from lifts without
an empty closure, down from 758 to 709 per 1,024. Table contact fell from
17.09% to 14.81%. Higher λ alone lost 3.84 points, with almost all
the difference appearing after 3.2 s. Higher γ alone changed the two
10 s results in opposite directions.

Warp reached an iteration or line-search limit in 3.7–5.0% of fresh
mean-action rollouts, counting all ten seconds including time after a
successful hold. On the 2,625 start and training-seed pairs where none of
the four policies hit either limit, the fresh lift rates were 79.39%,
78.21%, 76.04% and 74.67% in table order. This subset depends on
the policies' trajectories, so the primary comparison uses all starts.

The intermediate λ check used the same controls and seeds, with
`root=outputs/wrist/credit97` and `--gae-lambda 0.97` in place of
`--gamma 0.995 --gae-lambda 0.99`. This keeps γ at 0.99. The direct
three-second weight is 16.2%. Fresh lifts fell from 787/791/785 to
772/767/757 per 1,024 starts (74.74%, paired change −2.18 points,
approximate 95% interval −3.54 to −0.82 conditional on these seeds).
The previous set also declined in all three seeds, averaging 76.40%.
On fresh starts the short test scored 57.16%, sampled actions scored
69.21% by 10 s, and mean actions recovered 30.7 lifts per 1,024.
These are continuations from the pre-demonstration GRU.

### Starting with the final reward and full randomization

Snellius revision `220813057727d11c575da52001201600b0bc9767` used
`snellius/scratch.yaml`, with no policy or decoder loaded, no reopening
demonstrations and no scripted actions at evaluation. For the entropy arm,
fix initial std at 0.32 and set `lift.ppo.entropy=0.005`. The two λ values
were 0.95 and 0.97, with γ = 0.99 and ρ = 0.9 throughout. At each seed,
initial policy weights excluding logstd matched. All 16 completed runs
shared the same 512 held-out starts (818737). Each used 160 updates of
512 episodes, up to 150 ticks each, averaging 22,589 active steps/s
between updates 2 and 160 on one A100.

| Initial std | Entropy coefficient | Completed | Training episodes with grip | Training lifts | Final average std |
|---:|---:|---:|---:|---:|---:|
| 0.055 | 0.0005 | 6 | 3 | 0 | 0.035 |
| 0.32 | 0.0005 | 6 | 37 | 12 | 0.089 |
| 0.32 | 0.005 | 4 | 25 | 6 | 0.162 |

Both wider groups stopped grasping after update 3, while average spread
was still above 0.31. All final policies had zero lifts, empty closures
and table contacts with either mean or sampled actions. These outcomes
cannot distinguish the exploration methods for learning recovery.
The early workspace recipe below used simpler rewards and nominal sensors.
A separate 64-update RTX 4090 pilot (31951, λ = 0.95, std = 0.32)
kept full DR and zeroed table, force, sliding and narrow-side terms.
Its mean actions closed empty 450 times and contacted the table on
479 of 512 starts, with zero lifts. It used a shorter LR schedule and
different starts, so it cannot isolate any individual penalty.

Slurm jobs 30747956, 30747957, 30747960, 30747961, 30747963–30747970
and 30747975–30747978 completed. Jobs 30747980 and 30747981 (strong
entropy, seed 76853) were cancelled after 573 and 523 s and excluded.
Including the 81 s smoke job 30747937, elapsed time totaled 10,641
of 21,600 A100 seconds.

### Workspace-only acquisition before the termination fix

These are historical runs. They used the original positive per-tick reward
and never reached the 90% gate. A used global spread initialized at 0.16
and independent noise. B used state-dependent spread initialized at
0.32 and correlated noise (ρ = 0.9). Each ran from scratch for 30 minutes
on one A100 with 1,024 worlds, 150 ticks, minibatches of 4,800 transitions,
γ = 0.99 and λ = 0.95. Shared initial weights matched by seed.

Grip and lift rates below cover the last ten training updates. Final
evaluation used mean actions on 1,024 held-out workspaces per condition,
seed 918731, with a ten-second deadline. All four policies shared the same
starts within each condition. No scripted actions or demonstrations were used.

| Job | Arm | Seed | Updates | Grip | Lift | Nominal lifts | Full DR lifts | Active steps/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 30748649 | A | 31951 | 234 | 95.59% | 7.25% | 38 | 3 | 19,568 |
| 30748651 | A | 49201 | 234 | 94.83% | 5.92% | 17 | 0 | 19,595 |
| 30748650 | B | 31951 | 213 | 98.89% | 4.25% | 31 | 27 | 17,845 |
| 30748946 | B | 49201 | 211 | 97.96% | 8.96% | 21 | 29 | 17,567 |

Across the first 211 updates, success rates were 7.92% and 8.38% for
A versus 6.58% and 7.64% for B. Short windows varied more, especially
for B. Both A seeds peaked near 17% rolling success and both B seeds
below 14%. B reopened after empty closure on 227 and 225 full DR
episodes but completed only four and one of those retries. Two seeds
and three simultaneous exploration changes cannot isolate spread learning.

Throughput above excludes updates 1–2 and padding. In the shorter
updates 3–24 benchmark window A averaged 21,803 active steps/s and B
19,260. These were 31.5% and 39.5% below the earlier 31,835 steps/s
with 4,096 worlds and 48 ticks. The old 6,144-transition minibatch
cannot hold a whole number of 150-tick sequences. Sequence length,
masking, training trajectories and batch sizes all changed.

The first three completed jobs ran revision `82fffc0`. Job 30748652
failed after 63 s on the 384-row constraint limit. Its replacement
30748946 used `cf131af` with 768 rows and skipped zero batches.
Total elapsed GPU time including the failure was 7,531 s. Combined
with the earlier scratch runs this used 18,172 of 21,600 A100 seconds.

## Matched resolution and memory experiments

The four continuations use `desk-mid` weights, its mask decoder and the same
64 × 64 raw sensor. Lens, field of view, latency, reward and training scenes
are shared. The minimum visible area is 16 sensor pixels, equivalent to
four pixels after reduction. Blur and read noise are applied on the common
sensor before reducing to 32 × 32. Previous runs applied them after area
reduction, so use the new control for comparisons.

* `area2` averages each 2 × 2 block before the first convolution.
* `detail2` packs all four RGB samples per block into 12 channels without
  discarding samples. Replicated first-layer weights and a factor of 1/4
  preserve the original predictions at initialization. The four weights
  can then diverge. Subsequent feature maps and the 16 × 16 auxiliary
  segmentation targets have the same size for both resolutions.
* `gru=true` adds a 128-unit GRU to the actor. It consumes both RGB feature
  vectors and the 24 motor features. Its zero-initialized action projection
  preserves the parent policy. Each episode starts with zero hidden state,
  which persists during reopening. The critic has no GRU.

All four use the same time-ordered PPO minibatches of 64 whole episodes
with 48 ticks each. Backpropagation covers all 48 steps. Evaluation keeps
the existing 300-tick motor-based recovery wrapper. For the memory control,
the same trained GRU gets zero hidden state every tick and recovery still
operates. For the resolution control, averaging each group of four learned
input kernels removes within-block differences from the 64 × 64 models.
Each evaluation start is independently sampled from the workspace
and reused across conditions. The summary checks identical starting pose,
sponge dimensions, motor observations and raw image hashes across policies.
Paired intervals use the start as the sampling unit, averaging the repeated
views within each start first. These runs share one training seed.

### Results

Each run received 3,145,728 steps. The parent scored 82.6% on the 1,024
randomized audit starts (206401). The 23 visual conditions reuse 512
other starts (204817). Clutter averages the yellow notes, raised objects
and busy oak conditions. Rates include solver iteration limits.

| Input | Steps/s | Lift by 3.2 s | Lift by 20 s | Held at end | Visual mean | Clutter |
|---|---:|---:|---:|---:|---:|---:|
| 32 × 32 | 24,893 | 58.8% | 84.8% | 80.4% | 76.2% | 67.4% |
| 64 × 64 | 20,379 | 59.1% | 82.5% | 77.6% | 76.5% | 68.4% |
| 32 × 32 GRU | 25,888 | 58.0% | 83.5% | 79.2% | 76.2% | 68.0% |
| 64 × 64 GRU | 21,131 | 57.8% | 85.2% | 80.0% | 76.6% | 69.9% |

Relative to 32 × 32 feedforward, the 64 × 64 GRU gained 0.39 percentage
points on the audit (approximate paired 95% interval −1.49 to +2.27) and
2.54 points on clutter (+0.59 to +4.49). Resetting its memory every tick
gave 84.8% on the audit and 68.8% on clutter. Pooling away its fine detail
gave 83.7% on the audit. On clutter, at least two reopenings without any
loaded pinch occurred in 19.5% of baseline episodes and 19.7% for the
64 × 64 GRU. The small differences apply to short continuations from a
32 × 32 parent with the same 48-tick training horizon.

### Reproduction

Run in `mujoco_env` with the Warp overlay. Use fresh training directories.

```bash
export PYTHONPATH="$PWD/outputs/warp_bench/packages"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
root=outputs/wrist
common=(--init "$root/desk-mid/final.pt" --dr 1 --latency true
  lift.init_decoder="$root/desk-mid/segmentation.pt" lift.alignment=true
  lift.hiwonder.enabled=true lift.size=64 lift.hiwonder.samples=1
  lift.workspace.min_pixels=16 lift.bank_size=2048 lift.seed=21249
  lift.updates=64 lift.ppo.batch=3072 lift.ppo.epochs=3 lift.ppo.gamma=0.99
  lift.ppo.lr=0.00014 lift.ppo.final_lr=0.00005 lift.ppo.base_lr_ratio=0.3
  lift.hiwonder.wood_probability=0.35 lift.hiwonder.plain_probability=0.28
  lift.hiwonder.blur_max=0.6 lift.hiwonder.decoy_probability=0.8
  lift.hiwonder.raised_probability=0.22 lift.reward.reach=0.04
  lift.reward.grip=0.08 lift.reward.lift=0.18 lift.reward.success=10
  lift.reward.table=0.35 lift.reward.slide_per_m=16 lift.reward.narrow=0.35
  lift.reward.table_per_n=0.04)
for variant in 32 64 32-gru 64-gru; do
  mode=area2
  gru=false
  if [[ $variant == 64* ]]; then mode=detail2; fi
  if [[ $variant == *-gru ]]; then gru=true; fi
  python -m src.train --run "$root/factor-$variant" "${common[@]}" \
    lift.input_mode="$mode" lift.gru="$gru"
done
WRIST_FACTOR_ROOT="$root" WRIST_FACTOR_SEED=206401 \
  python -m pytest -sv tests/env/review_lift_factorial.py -k random_desks
for variant in 32 64 32-gru 64-gru; do
  WRIST_RUN="$root/factor-$variant" WRIST_VISION_SEED=204817 WRIST_VISION_WORLDS=512 \
    python -m pytest -sv tests/env/review_lift_vision.py -k vision_benchmark
done
for variant in 32-gru 64-gru; do
  WRIST_GRU_RUN="$root/factor-$variant" WRIST_VISION_SEED=204817 WRIST_VISION_WORLDS=512 \
    python -m pytest -sv tests/env/review_lift_vision.py -k clutter_memory
done
python -m research.summarize_factorial "$root" --audit 206401 --vision 204817 --worlds 512
```

## HiWonder 2 MP and randomized desks

Use the center 1080 × 1080 of the 1920 × 1080 image and area-resize to
32 × 32 RGB. The [HiWonder specifications](https://www.hiwonder.com/products/2-megapixel-usb-wide-angle-camera)
give 125° horizontally and 160° overall. The equidistant approximation gives
70.31° across the square. A 94° pinhole square is an alternative projection
stress test. Both the lens curve and the 30 g camera mass need measurement.
The bracket, alignment, loaded contact criterion and recovery controller
are carried over from the mounted runs below.

The training renderer uses four GPU rays per output pixel. Lens scale varies
by up to 10% per rollout batch. World-fixed patterns, exposure, blur, light,
white balance, encoder errors, mount offsets and timing vary independently
across environments. The board spans 8 × 10 squares of 20 mm. It moves by
up to 25 mm relative to the workspace center, fades in contrast or disappears.
Grain and flat colored stationery remain fixed in table coordinates. The last
stage randomly fills eight slots around three edges with colored cylinders
and boxes, including yellows close to the foam. These props only affect
rendering. The benchmark uses its own fixed arrangement of raised objects.
Every benchmark condition reuses the same starts, even if an object or a
different lens subsequently hides the sponge.

The actor uses RGB and motor feedback. A separate decoder learns the visible
coverage of the sponge and jaws at 16 × 16 from early layers of both encoders.
Labels come from the same delayed subrays as the image and survive a dropped
frame with it. Dice and binary cross-entropy train the decoder and shared
features. Only training and the mask diagnostic load the decoder. Rollout
uses `final.pt` and the saved config. The evaluation includes the motor-based
reopening and holding rule. Success requires opposed loaded contact at or
above 100 mm for 0.4 continuous seconds within 20 s.

On 256 validation starts (seed 72331), adding masks during 96 PPO updates
changed success from 78.1% to 78.9% on randomized desks, 80.9% to 81.6%
on keyboards, 50.8% to 51.6% on notes, 56.6% to 55.1% on tan and 39.5%
to 41.0% on busy oak. A single training pair gives little evidence of a
lift benefit from the extra loss.

For the clutter comparison we evaluated the flat-distractor policy, its
raised-object fine-tune and the midpoint of their weights on seven matched
conditions (seed 76991, 256 starts). We selected the midpoint by mean lift
rate across conditions. It runs one network. The diagnostic decoder, saved
config and training log in `desk-mid` are from `desk-raised`. See `blend.json`
for the two policy sources. The diagnostic uses the interpolated encoders.

### Selected policy

On seed 98287 the frozen midpoint lifted 846 of 1,024 sponges (82.6%)
with timing and sensor noise enabled. It scored 57.4% by 3.2 s, and 77.8%
held through the end. Table contact occurred in 30.0% of episodes, with
7.6% touching the table before the sponge. Solver iteration limits occurred
in 6.25% and those trials count. Of 970 eligible starts, 83.4% lifted with
live images versus 2.3% with the frame frozen from tick three. The 16 × 16
diagnostic had 0.588 sponge IoU and 0.813 jaw IoU on 1,024 unseen reset
images (seed 78181, 50% coverage threshold).

On 512 separate matched starts (99457) the clear board gave 84.2% lift,
the keyboard 80.9%, tan grain 83.0%, notes and rings 69.7% and raised
objects 65.2%. Changing only note color from cyan to yellow lost 79 lifts
and gained 34. A 94° pinhole gave 54.3% even though 99.6% of starts still
met the visible area threshold. These synthetic tests measure sensitivity
to the image model. Hardware performance remains unknown.

### Reproduction

Run in `mujoco_env` from the repository root with the mounted teacher from
the following section. Training creates fresh output directories. For the
ablation, reuse the exact initial weights after transfer. The two PPO runs
have equal update budgets and different sampled trajectories. The stage
with decoys also trains the decoder during transfer. It sees foam-colored
pens, discs and ruled cards. Keyboards, notes and rings and the particular
stacked books, cups and boxes layout are reserved for evaluation. Validation
results informed the choice of decoys, so the final test uses fresh starts with known stress
categories.

```bash
export PYTHONPATH="$PWD/outputs/warp_bench/packages"
export WRIST_RUN=outputs/wrist/desk-decoys
teacher=outputs/wrist/lift-mounted-30g/final.pt
common=(--dr 1 --latency true lift.alignment=true lift.hiwonder.enabled=true
  lift.bank_size=2048 lift.ppo.gamma=0.99 lift.ppo.epochs=3
  lift.reward.reach=0.04 lift.reward.grip=0.08 lift.reward.lift=0.18
  lift.reward.success=10 lift.reward.table=0.35 lift.reward.slide_per_m=16
  lift.reward.narrow=0.35 lift.reward.table_per_n=0.04)
first=(lift.seed=10803 lift.updates=96 lift.ppo.lr=0.00022
  lift.ppo.final_lr=0.00008 lift.ppo.base_lr_ratio=0.35)
python -m src.train --run outputs/wrist/desk-aux --init "$teacher" \
  "${common[@]}" "${first[@]}" lift.checker.transfer_batches=56
python -m src.train --run outputs/wrist/desk-control \
  --init outputs/wrist/desk-aux/initial.pt "${common[@]}" "${first[@]}" \
  lift.hiwonder.segmentation_weight=0
WRIST_RUN=outputs/wrist/desk-aux WRIST_VISION_SEED=72331 WRIST_VISION_WORLDS=256 \
  WRIST_COMPARE=outputs/wrist/desk-aux/final.pt,outputs/wrist/desk-control/final.pt \
  WRIST_CASES='trained,keyboard,notes and rings,plain tan,busy oak' \
  python -m pytest -sv tests/env/review_lift_vision.py -k desk_comparison
warm=(lift.hiwonder.teacher="$teacher" lift.hiwonder.wood_probability=0.35
  lift.hiwonder.blur_max=0.6)
python -m src.train --run outputs/wrist/desk-robust \
  --init outputs/wrist/desk-aux/final.pt "${common[@]}" "${warm[@]}" \
  lift.seed=11749 lift.updates=132 lift.checker.transfer_batches=144 \
  lift.checker.transfer_lr=0.00055 lift.hiwonder.plain_probability=0.32 \
  lift.ppo.lr=0.00018 lift.ppo.final_lr=0.00006 lift.ppo.base_lr_ratio=0.25
python -m src.train --run "$WRIST_RUN" \
  --init outputs/wrist/desk-robust/final.pt "${common[@]}" "${warm[@]}" \
  lift.seed=13267 lift.updates=64 lift.checker.transfer_batches=128 \
  lift.checker.transfer_lr=0.0007 lift.hiwonder.plain_probability=0.28 \
  lift.hiwonder.decoy_probability=0.70 lift.hiwonder.transfer_masks=true \
  lift.ppo.lr=0.00014 lift.ppo.final_lr=0.00005 lift.ppo.base_lr_ratio=0.3
python -m src.train --run outputs/wrist/desk-raised \
  --init "$WRIST_RUN/final.pt" "${common[@]}" "${warm[@]}" \
  lift.seed=17123 lift.updates=48 lift.checker.transfer_batches=96 \
  lift.checker.transfer_lr=0.0006 lift.hiwonder.plain_probability=0.28 \
  lift.hiwonder.decoy_probability=0.85 lift.hiwonder.transfer_masks=true \
  lift.hiwonder.raised_probability=0.46 lift.ppo.lr=0.00014 \
  lift.ppo.final_lr=0.00005 lift.ppo.base_lr_ratio=0.3
export WRIST_RUN=outputs/wrist/desk-mid
python -m research.blend --run outputs/wrist/desk-raised --out "$WRIST_RUN" --fraction 0.5
WRIST_VISION_SEED=76991 WRIST_VISION_WORLDS=256 \
  WRIST_COMPARE=outputs/wrist/desk-decoys/final.pt,outputs/wrist/desk-raised/final.pt,outputs/wrist/desk-mid/final.pt \
  WRIST_CASES='trained,clear board,keyboard,notes and rings,boxes and cups,busy oak,plain tan' \
  python -m pytest -sv tests/env/review_lift_vision.py -k desk_comparison
WRIST_MASK_RUN="$WRIST_RUN" python -m pytest -sv tests/env/review_lift_desk.py -k decoder
WRIST_VISION_SEED=99457 WRIST_VISION_WORLDS=512 \
  python -m pytest -sv tests/env/review_lift_vision.py -k vision_benchmark
python -m src.eval --run "$WRIST_RUN" --checkpoint final.pt \
  --lift recovery lift.eval_seed=98287
```

## Mounted wrist on the 20 mm board

New wrist runs use the [Menagerie SO-101 camera pose and bracket](https://github.com/google-deepmind/mujoco_menagerie/blob/main/robotstudio_so101/so101.xml).
The bracket STL and camera form a welded payload on the fitted gripper.
The print contributes 12 g. The [FIT0892 listing](https://www.dfrobot.com/product-2537.html/)
gives about 30 g without specifying cable inclusion. The simulation assigns
18 g to a 32 mm board and 12 g to the lens barrel, with approximate collision
boxes and no cable. The 90° vertical pinhole view is provisional. The
advertised 140° has no specified axis or calibrated distortion model.

The white jaws and the two sponge layers follow their physical geometry.
Green scrub covers one face and occupies 20% of the sponge's local thickness
in every orientation. The original single contact box and inertia remain.
Each episode samples the light direction, brightness, color balance and
table tint independently of the sensor noise preset. The checker pitch stays
at 20 mm. As before, the actor receives only 32 × 32 RGB and motor feedback.

With delays, sensor randomization and recovery enabled, the frozen second
stage scored as follows on the same 2,048 starts across two seeds. Each lift
requires opposed loaded contact at or above 100 mm for 0.4 continuous seconds.
The last column counts holds through the final 0.4 s of the 20 s episode.

| Camera + bracket | Surface | Lift by 3.2 s | Lift by 20 s | Held at end |
|---|---|---:|---:|---:|
| 30 + 12 g | Checker | 70.2% | 1,939 (94.7%) | 91.1% |
| 15 + 12 g | Checker | 70.4% | 1,946 (95.0%) | 91.7% |
| 30 + 12 g | Uniform mean shade | 4.9% | 328 (16.0%) | 14.1% |

With the nominal payload and board, 30.0% touched the table and 5.6% hit
a solver iteration limit at least once. These trials count in the score.
The contrast test measures reliance on the pattern. It cannot establish
whether the policy uses square size to infer depth.

The saved rollout on seed 93217 scored 955/1,024 on Warp. A separate
open-loop audit replayed the first 128 recorded setpoint streams in CPU
MuJoCo 3.5.0. Warp scored 117 and CPU scored 104 with 17 disagreements.
The CPU replay cannot react to diverging contacts. In the 12-tick drive
test all raw bus commands matched on both payloads. Given identical targets
the profiles agreed to 1e-6 rad. With independently computed gravity terms,
the largest target difference was 1.23e-7 rad and the largest accumulated
profile difference was 0.00197 rad. This drive discrepancy cannot explain
the replay discrepancy since the replay bypasses the controller.

On a separate 1,024 starts (94159), baseline success was 94.3%. Warm and
cool light gave 94.2% and 93.0%. Cream foam gave 80.5% and blue scrub 66.4%.
Changing only the vertical angle to 61°, 75° or 110° gave 33.7%, 82.8% and
80.9%. Averaging a 3 × 3 neighborhood **at policy resolution** gave 14.6%.
This is a severe blur stress test, not a measured physical camera response.

Training used an original blue-floor teacher for 48 paired batches, 160
PPO updates with a 15 g module, then 64 with the 30 g estimate. Use fresh
output paths for retraining. The two evaluation tests write separate JSON
summaries into the run directory.

```bash
export PYTHONPATH="$PWD/outputs/warp_bench/packages"
export WRIST_LIGHT_RUN=outputs/wrist/lift-mounted
export WRIST_RUN=outputs/wrist/lift-mounted-30g
common=(--dr 1 --latency true lift.alignment=true lift.bank_size=2048
  lift.ppo.gamma=0.99 lift.reward.reach=0.04 lift.reward.grip=0.08
  lift.reward.lift=0.18 lift.reward.success=10 lift.reward.table=0.35
  lift.reward.slide_per_m=16 lift.reward.narrow=0.35 lift.reward.table_per_n=0.04)
python -m src.train --run "$WRIST_LIGHT_RUN" --init outputs/wrist/lift-force/final.pt \
  "${common[@]}" lift.seed=6209 lift.updates=160 lift.ppo.lr=0.0002 lift.ppo.final_lr=0.00007 \
  lift.checker.transfer_batches=48 lift.mount.board_kg=0.009 lift.mount.lens_kg=0.006
python -m src.train --run "$WRIST_RUN" --init "$WRIST_LIGHT_RUN/final.pt" \
  "${common[@]}" lift.seed=7327 lift.updates=64 lift.ppo.lr=0.00012 lift.ppo.final_lr=0.00005
python -m src.eval --run "$WRIST_RUN" --checkpoint final.pt --lift recovery lift.eval_seed=93217
python -m pytest -sv tests/env/review_lift_payload.py
WRIST_VISION_SEED=94159 python -m pytest -sv tests/env/review_lift_vision.py -k benchmark
```

The experiments below used the earlier bare arm. Saved checkpoints without
a mount section retain that scene. To reproduce the older training commands
add `lift.mount.enabled=false` and, for blue-floor runs, `lift.checker.enabled=false`.

## Wide lens preview

Use the mounted checkpoint for both passes. Run the first command in the Warp
overlay and the second in the regular MuJoCo environment. The second pass
draws the arm poses alongside the initial RGB frames in `framing.png`.

```bash
WRIST_RUN=outputs/wrist/lift-mounted-30g PYTHONPATH="$PWD/outputs/warp_bench/packages" \
  python -m pytest -sv tests/env/review_lift_wide.py
WRIST_WIDE=outputs/wrist/lift-mounted-30g/wide_97333 MUJOCO_GL=egl \
  python -m pytest -sv tests/env/review_lift_wide_preview.py
```

Treat the [2 MP](https://www.hiwonder.com/products/2-megapixel-usb-wide-angle-camera)
and [5 MP](https://www.hiwonder.com/products/5-megapixel-usb-wide-angle-camera)
horizontal angles as scenarios. Both pages quote 160° overall. Neither gives
calibrated lens parameters. Equidistant rays assume 125° across 16:9 or
86° across 4:3. A rectilinear 125° trial checks sensitivity to that assumption.
Each full frame is letterboxed. The crop uses the central square at full
sensor height. The policy sees 32 × 32 RGB averaged from nine rays per pixel.
Pixel area counts only rays hitting foam or scrub, divided by nine.
The matched control applies this same averaging to the training optics.
The trained control keeps the original one-ray sampler.

Starts come from the training camera's visibility filter. Far means the
most distant tenth by lens-to-sponge range. Preview rows use the median
distance, median far 2 MP full-frame area, and maximum distance. The
simulation keeps the same mount and payload for all comparisons and omits
real focus, exposure timing differences between models and sensor artifacts.

## Frozen visual benchmark

On seed 83893 the frozen `lift-force` policy made 973/1,024 sustained lifts
on its original floor. White jaws alone gave 895 lifts, pale foam gave 951
and pale foam with a dark green scrub layer gave 769. Plain tan gave zero
and adding grain to tan gave three. Changing only to the Menagerie camera
pose at 90° vertical left at least four sponge pixels in 96.0% of starts,
yet only 331 trials succeeded. These are simulated transfer failures of
one specific checkpoint. They do not predict the performance of a camera
or a policy trained at the new pose.

Run in `mujoco_env` with the Warp packages and a delayed workspace checkpoint.
Each case uses the same reset seed, motor observations at reset, sponge sizes,
poses and latency draws. The original training camera accepts or rejects
starts **before** the test camera moves. Losing sight of the target counts.
The benchmark runs the 20 s recovery controller and checks the 0.4 s lift
criterion on every physics sample. It does not update the policy.

```bash
export PYTHONPATH="$PWD/outputs/warp_bench/packages"
WRIST_RUN=outputs/wrist/lift-force WRIST_VISION_SEED=83893 \
  python -m pytest -sv tests/env/review_lift_vision.py
```

In `$WRIST_RUN/vision_83893/`, `views.png` shows the first eight starts
across conditions, `metrics.json` contains aggregate scores and the NPZs
contain per-episode outcomes. `visible` requires at least four sponge pixels
at reset for this checkpoint. `action_rms` averages the per-start RMS change
in the six initial actor outputs relative to the original view.

The white material applies to the two jaw meshes. Warm and cool cases
change the scene's directional light. The scrub layer tints the top 20%
of the pale foam in sponge-local coordinates at the exposure timestamp.
The tan grain is a world-fixed procedural pattern. Soft focus uses a
3 × 3 pixel box filter. Combined uses white jaws, two-tone foam and tan
grain together. These are exploratory stimuli. Neither masks nor depth
enter the actor, and the collision model is unchanged.

The mount cases use the [Menagerie SO-101 wrist camera](https://github.com/google-deepmind/mujoco_menagerie/blob/main/robotstudio_so101/so101.xml)
pose with the same mount jitter as the original camera. The lens center
shifts 20.96 mm along the gripper's negative X axis and the view rotates.
All angles are vertical pinhole fields of view on square images. These
trials do not model a specific lens, housing occlusion, payload or cable.

## 20 mm checkerboard

The 20 mm board improved a supervised height estimate. It did **not**
show a clear reduction in table strikes. On 2,048 matched starts with
delays, full observation randomization and recovery, the adapted policy
lifted 1,958 sponges and the original lifted 1,957.

| Policy and surface | Lift by 3.2 s | Lift by 20 s | Table contact | Table before sponge | Mean peak force |
|---|---:|---:|---:|---:|---:|
| Original on coarse blue | 70.4% | 95.6% | 45.3% | 12.9% | 8.15 N |
| Original on board | 2.2% | 2.8% | 11.4% | 8.3% | 1.31 N |
| Direct PPO on board | 1.8% | 2.0% | 6.9% | 5.0% | 0.77 N |
| Paired images then PPO on board | 73.8% | 95.6% | 44.1% | 13.8% | 7.71 N |

Contact counts include the full 20 seconds. Table before sponge counts
trials with an arm-table contact strictly before any arm-sponge contact,
including trials that missed the sponge entirely. Most table contacts
occurred after or at first sponge contact. The two unsuccessful policies
rarely reached a pinch, so their low contact rates offer little benefit.

For the adapted policy versus the original on blue, the difference in
table contact was −1.2 percentage points (approximate paired 95% interval
−3.3 to +0.9 points). Mean peak force fell 0.44 N. Solver iteration limits
occurred in 5.2% and 6.3% of these trials respectively. All trials count.
The intervals describe held-out starts for one pair of checkpoints. The
adapted run also changes contrast and adds supervised training, so this
comparison cannot isolate the effect of square size on the policy.

Use `lift.checker.enabled=true` to cover the simulated table with matte
black and white squares. Each square measures 20 mm on a side. The
32 × 32 Warp view and the offline video use the same material. Both
renderers passed a pitch check with a downward-looking 90° camera at
160 mm. The pattern is aligned with the table axes and has no borders.
The calibration file specifies 7 × 9 inner corners. A single 8 × 10
board of this size covers only 160 × 200 mm, smaller than the 200 × 200 mm
sponge-center region even before allowing for the camera's wider view.
Disabling the checker restores the coarse blue floor.

### Can the wrist view measure height?

Separate supervised regressors estimated the clearance of the lower of
the two tip spheres from the delayed observations available to the policy.
The target came from the current simulated pose. The actor never receives
this label. The data cover clearances of 0–60 mm before a loaded grasp or
arm contact with the table. The original force-penalty policy drove every
trajectory. We rendered each exposure with four textures, preserving
the pose, noise, latency and dropped frames across textures. We trained
on 138,394 frames and tested on 17,098 frames from a separate pose bank.

| Table | RGB error | RGB + motor error | RGB + motor error within 15 mm |
|---|---:|---:|---:|
| Coarse blue, 200 mm | 5.93 mm | 1.65 mm | 1.70 mm |
| Blue, 40 mm | 3.41 mm | 1.62 mm | 1.69 mm |
| Blue, 20 mm | 3.19 mm | 1.55 mm | 1.59 mm |
| Black and white, 20 mm | 2.56 mm | 1.35 mm | 1.35 mm |

These are mean absolute errors. A motor-only model scored 1.85 mm.
Forward kinematics from the measured joint angles scored 2.14 mm.
The results quantify information in the inputs. They cannot establish
how much of it the lift policy uses. Tip clearance also misses contacts
elsewhere on the jaws.

### Adapting the policy

Both grid runs used the contact penalties, delay distribution, seed,
initial checkpoint and 135 PPO updates of the force run below. The
adapted run also used 32 batches of 49,152 paired images before PPO.
At each exposure, the original actor saw the blue floor and the student
saw the board. Only the two visual encoders were trained to match the
teacher's visual features and actions. Progressively more worlds followed
the student, so the data include its mistakes. The reward and motor
interface are unchanged. `initial.pt` is saved after this extra training.
Only one render is needed at inference.

To reproduce, use the `settings` array and `WRIST_RUN` for the force run
below. Run these commands in the same shell with fresh output paths.

```bash
export WRIST_GRID_RUN=outputs/wrist/lift-grid
export WRIST_ADAPTED_RUN=outputs/wrist/lift-grid-adapt
board=("${settings[@]}" lift.reward.table_per_n=0.04 lift.checker.enabled=true)
python -m src.train --run "$WRIST_GRID_RUN" "${board[@]}"
python -m src.train --run "$WRIST_ADAPTED_RUN" "${board[@]}" lift.checker.transfer_batches=32
WRIST_TEST_SEEDS=33799,64123 python -m pytest -sv tests/env/review_lift_grid.py
```

## Arm and jaw contact costs

On two fresh delayed workspace banks (2,048 starts), the combined
penalty produced **1,954 sustained lifts (95.4%)**. Of these, 1,118
avoided all arm and jaw contact with the table through the end of the
20 s episode. The original latency policy managed 936 such lifts.
The previous end-of-tick sampling would have missed 23.3% of its contact
ticks. All three evaluations use the same recovery controller.

| Policy | By 3.2 s | By 20 s | Held at end | Table contact | Lift without contact | Mean slide |
|---|---:|---:|---:|---:|---:|---:|
| Latency checkpoint | 70.0% | 96.2% | 93.1% | 52.6% | 45.7% | 42.8 mm |
| Fixed cost 0.35 | 71.0% | 95.1% | 92.3% | 50.6% | 47.2% | 41.8 mm |
| Fixed plus 0.04/N | 68.6% | 95.4% | 92.5% | 43.6% | 54.6% | 46.1 mm |

| Policy | Mean contact ticks | Mean peak | Mean peak when touching | 95th percentile peak when touching | Mean impulse |
|---|---:|---:|---:|---:|---:|
| Latency checkpoint | 4.43 | 9.55 N | 18.15 N | 30.83 N | 3.41 N·s |
| Fixed cost 0.35 | 4.69 | 9.50 N | 18.77 N | 32.04 N | 3.62 N·s |
| Fixed plus 0.04/N | 3.59 | 7.60 N | 17.42 N | 31.41 N | 2.56 N·s |

The main benefit was fewer contacts. The upper tail of impact forces
among trials with contact did not improve. These are simulation estimates
from one training seed per setting. The combined run also slid the sponge
farther. Keep the original checkpoint for comparisons.

The combined weights are `outputs/wrist/lift-force/final.pt`. The
fixed-only process stopped at update 139 of 160. Its saved update 135
(`outputs/wrist/lift-table/step135.pt`) and the combined run both used
6,635,520 transitions. The paired test checks the initial weights,
training step counts, learning-rate schedules, starting poses and sizes.
The two fine-tunes took 180.45 s and 175.13 s through update 135,
respectively, excluding startup. The baseline uses the starting weights
without further training, so comparisons to it also include extra PPO
updates. The two fine-tunes isolate the added force penalty.

Every 15 Hz wrist policy tick now checks **all ten** 150 Hz physics
substeps for table contact. A nonpositive distance at any arm or jaw
contact with the floor costs `lift.reward.table` once for that tick.
An inactive contact can incur this fixed cost even with zero force.
Sponge support never counts. The old training reward only checked the
last substep. The historical runs below predate this change.

At each substep, sum the magnitudes of normal forces across simultaneous
arm and jaw contacts with the table. The scene uses elliptic friction cones
and no adhesion, so this is the first solver row of each active contact.
Subtract `lift.reward.table_per_n` times the largest substep total in
newtons. For example, with 0.35 per contact tick and 0.04 per newton, a
10 N peak costs 0.75. The per-newton term is linear and uncapped. No
contacts or force readings were added to the actor's observations.

Evaluation reports the fraction of episodes with any contact (`floor`),
mean contact ticks per episode (`floor_ticks`), ticks missed by sampling
only the final substep (`missed_ticks`), mean episode peak force
(`table_peak_n`) and integrated normal force (`table_impulse_ns`, N·s).
The averages include trials with zero contact.

To reproduce the matched training budgets in the Warp overlay, start
both runs from the delayed policy and use new directories. The fixed
update count overrides the usual wall-time budget.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/outputs/warp_bench/packages"
export WRIST_BINARY_RUN=outputs/wrist/lift-table
export WRIST_RUN=outputs/wrist/lift-force
settings=(--init outputs/wrist/lift-latency/final.pt --dr 1 --latency true
  lift.alignment=true lift.seed=5711 lift.bank_size=2048 lift.updates=135
  lift.ppo.lr=0.0002 lift.ppo.final_lr=0.00011150943396226415 lift.ppo.gamma=0.99
  lift.reward.reach=0.04 lift.reward.grip=0.08 lift.reward.lift=0.18
  lift.reward.success=10 lift.reward.table=0.35 lift.reward.slide_per_m=16
  lift.reward.narrow=0.35)
python -m src.train --run "$WRIST_BINARY_RUN" "${settings[@]}"
python -m src.train --run "$WRIST_RUN" "${settings[@]}" lift.reward.table_per_n=0.04
WRIST_TEST_SEEDS=24231,51593 python -m pytest -sv tests/env/review_lift_table.py
```

## Timing randomization

The latency fine-tune scored **1,955/2,048 sustained lifts (95.5%)**
with delays on fresh workspace banks 81017 and 91081. Each run uses the
same motor-feedback recovery controller. Success requires 0.4 continuous
seconds with the sponge center at least 10 cm high, no table support
and loaded opposing jaws. The original weights scored 1,918/2,048 with
the same delays. The 20 s episode permits retries without resets.

| Timing | Weights | By 3.2 s | By 10 s | By 20 s | Held at end | Arm or jaw on table | Mean slide |
|---|---|---:|---:|---:|---:|---:|---:|
| Delayed | Original | 66.9% | 87.6% | 93.7% | 90.6% | 51.2% | 50.3 mm |
| Delayed | Fine-tuned | 70.8% | 90.2% | 95.5% | 91.9% | 54.2% | 42.8 mm |
| Immediate | Original | 74.7% | 89.6% | 94.8% | 92.1% | 48.6% | 39.0 mm |
| Immediate | Fine-tuned | 77.2% | 92.1% | 95.9% | 92.4% | 49.4% | 35.2 mm |

With delays, 27.6% of fine-tuned trials reopened the gripper, 11.6%
dropped after reaching height and 6.0% touched a solver iteration limit.
Only 44.1% succeeded without any arm or jaw contact with the table.
The checkpoint is for simulation. We have no hardware measurements here.

Before training, the original checkpoint on seed 63019 scored 69.0%
by 3.2 s and 94.0% by 20 s with delays. On the separate validation bank
7849, adding only camera age had the largest effect on early success
(74.2% to 69.2%). Encoder age alone scored 75.7%, command delay alone
73.9%, dropped frames alone 75.5% and all four together 67.8%. Small
differences can vary with GPU contact ordering.

The 4090 ran 261 PPO updates and 12,828,672 transitions in 357.74 s
(35,860 steps/s including rendering, resets and updates), plus 4.25 s
startup. Some evaluation and testing shared the GPU. The final weights
are in `outputs/wrist/lift-latency/final.pt`. The table uses the paired
test's `transfer.json` and per-trial `transfer_*.npz`. The separate
visual intervention run on seed 81017 supplies the video.

`lift.latency.enabled=true` adds delays independently of `lift.dr.scale`.
The original checkpoints default to immediate observations and commands.
The timing ranges are assumptions pending measurement on the target
camera and controller. All timing draws are per world, use a separate
random stream and leave the workspace and appearance distributions intact.

- Draw a new camera age uniformly from 30–80 ms per decision. Render the
  arm and sponge together from the nearest 150 Hz physics sample in a
  separate kinematic buffer. This models the age of the image available
  at decision time. It does not simulate a specific camera's frame clock.
  Drop 2% of frames independently, holding the previous delivered image,
  including its pixel noise. Initialize from the stationary reset pose.
- Sample 2–10 ms encoder age per decision. Interpolate joint positions
  and velocities between physics samples before adding sensor noise.
  The tracking error uses the issued target and the delayed reading.
- Draw 5–20 ms combined inference and transmission delay per episode.
  Shift the fitted motor profile by that amount using linear interpolation
  across control tick boundaries. Record the applied setpoints for replay.
  The live physics, critic geometry labels, reward and hold audit continue
  on the current clock. There is no sleep or extra action tick.

The fine-tune uses the same RGB network, motor feedback, workspace,
recovery settings and success criteria as the original run. The controller
uses the same delayed observations as the network. Held-out tests compare
`initial.pt` and `final.pt` with timing both disabled and enabled. The
test asserts identical starting poses and sponge sizes across all four
conditions for each seed.

```bash
# In mujoco_env at the repository root, with the existing Warp overlay
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/outputs/warp_bench/packages"
export WRIST_RUN=outputs/wrist/lift-latency
python -m src.eval --run outputs/wrist/lift-dr --checkpoint final.pt \
  --lift recovery --latency true lift.eval_seed=63019
python -m src.train --run "$WRIST_RUN" --init outputs/wrist/lift-dr/final.pt \
  --dr 1 --latency true lift.alignment=true lift.seed=4627 lift.bank_size=2048 \
  lift.seconds=360 lift.ppo.lr=0.00022 lift.ppo.final_lr=0.000095 lift.ppo.gamma=0.99 \
  lift.reward.reach=0.04 lift.reward.grip=0.08 lift.reward.lift=0.18 \
  lift.reward.success=10 lift.reward.table=0.07 lift.reward.slide_per_m=16 lift.reward.narrow=0.35
WRIST_TEST_SEEDS=81017,91081 python -m pytest -sv tests/env/review_lift_latency.py
python -m src.eval --run "$WRIST_RUN" --checkpoint final.pt --lift recovery lift.eval_seed=81017
```

## Held-out workspace lift without timing randomization

The frozen 32 × 32 PPO policy with motor-feedback recovery scored
**1,945/2,048 sustained lifts (95.0%)** on two new workspace banks with
wrist randomization enabled. With 20 s available, 91.7% were still held
for the final 0.4 s. The median time to the first qualifying hold among
successful trials was 2.37 s. The identical short benchmark gave 75.1%
by 3.2 s, and 90.1% had scored by 10 s. No resets or retries from a
saved state are allowed within a trial.

| Sensors and controller | Seed | Trials | By 3.2 s | By 20 s | Held at end |
|---|---:|---:|---:|---:|---:|
| Randomized, with recovery | 63019 | 1,024 | 75.2% | 93.9% | 90.6% |
| Randomized, with recovery | 83029 | 1,024 | 75.0% | 96.0% | 92.9% |
| Randomized, network alone | 63019 | 1,024 | 75.2% | 79.8% | 72.4% |
| Nominal, with recovery | 63019 | 1,024 | 77.6% | 95.5% | 92.7% |

Across randomized recovery runs, 26.9% reopened the jaws, 82.1% succeeded
on the first loaded pinch and 10.7% dropped after reaching height. Mean
sliding was 38.3 mm. At least one jaw or arm contact with the table occurred
in **48.5%** of trials. Only 49.2% both succeeded and avoided such contact.
Solver iteration limits occurred in 5.7%. All trials count toward the main
score. These simulation results do not establish hardware readiness.

Initial resting face mattered little in the full episode. Success was
93.3% on end, 96.2% on side and 95.3% flat. On the 1,940 eligible paired
starts, live video scored 95.1% without displacement and 94.2% after the
±14 mm shift at tick three. Frozen video scored 2.2% and 2.0% respectively.
The identical-image control scored zero. Fresh images are important even
without a shift, so this comparison alone does not isolate a special
response to the displacement.

On the first 128 trials of seed 63019, Warp scored 121 lifts. CPU
MuJoCo 4.2 scored 115 with eight disagreements and CPU 3.5 scored 110
with thirteen disagreements. Median final sponge position errors were
0.21 mm and 2.69 mm, with 95th percentiles of 180 and 215 mm. These
are open-loop replays of the GPU servo setpoints over all 20 seconds.
The CPU trajectories receive no fresh policy corrections.

The selected run is `outputs/wrist/lift-dr` on the training host. It
contains the final `workspace-align` weights, resolved recovery settings,
selection metadata and training log. The weights alone omit the recovery
rule. Run with the Warp overlay in the repository root.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/outputs/warp_bench/packages"
run=outputs/wrist/lift-dr
for seed in 63019 83029; do
  conda run --no-capture-output -n mujoco_env python -m src.eval \
    --run "$run" --checkpoint final.pt --lift recovery lift.eval_seed="$seed"
done
conda run --no-capture-output -n mujoco_env python -m src.eval \
  --run "$run" --checkpoint final.pt --lift policy lift.eval_seed=63019
conda run --no-capture-output -n mujoco_env python -m src.eval \
  --run "$run" --checkpoint final.pt --lift recovery lift.eval_seed=63019 lift.dr.scale=0
export WRIST_RUN="$run/eval3_final_63019_dr1_lift_recovery"
conda run --no-capture-output -n mujoco_env python -m pytest -sv tests/env/review_lift_cpu.py
unset PYTHONPATH
conda run --no-capture-output -n mujoco_env python -m pytest -sv tests/env/review_lift_cpu.py
MUJOCO_GL=egl conda run --no-capture-output -n mujoco_env python -m src.video --folder "$WRIST_RUN"
```

### Training and selection

The initial 299 s workspace PPO run scored 58.9% on nominal validation
starts. After continuing PPO and calibrating action gains it reached 66.9%.
The first DR run started at 63.8% on randomized validation and was at
66.7% after four minutes, the transfer point for the correction network.
These scores use the short test. Changing the training and validation
bank size from 512 to 2,048 coincided with enabling wrist DR.

| Stage | Startup s | Training s | Transitions | Transitions/s |
|---|---:|---:|---:|---:|
| Workspace PPO | 4.25 | 299 | 18,087,936 | 60,470 |
| Table and sliding costs | 4.30 | 599 | 34,603,008 | 57,775 |
| Action calibration | — | 103 | 8,257,536 | 80,550 |
| Wrist DR | 4.28 | 478 | 23,494,656 | 49,154 |
| Correction warm-up | 5.80 | 99 | 1,818,624 | 18,367 |
| Narrow-side shaping | 5.88 | 718 | 23,150,592 | 32,254 |

Action calibration uses population rollouts. Other rates include PPO.
Several stages shared the GPU with validation and other training. On
validation seed 7849, the last stage reached the following scores with
the recovery settings used for the final test. Repeated evaluation can
vary with GPU contact ordering. The last two saves had comparable lift
scores, with fewer drops and less sliding at the final save.

| Approximate minutes | 2 | 4 | 6 | 8 | 10 | 11 | 12 |
|---|---:|---:|---:|---:|---:|---:|---:|
| By 3.2 s, % | 70.6 | 70.8 | 72.5 | 73.1 | 74.5 | 75.2 | 74.3 |
| By 20 s, % | 92.9 | 92.4 | 93.2 | 93.4 | 94.5 | 95.0 | 94.8 |
| Held at end, % | 89.4 | 89.0 | 90.2 | 91.1 | 92.1 | 91.6 | 92.4 |

## Workspace starts (default)

`lift.start=workspace` uses the lift task's sponge-center bounds and the
IK dataset's gripperframe box. Both span 10–30 cm forward and ±10 cm
sideways, with gripper height 3–20 cm. The 512 arm poses are drawn in joint
space at startup and filtered by forward kinematics, camera direction,
clearance and contacts. They are spread across the box, with a nonuniform
Cartesian density. Evaluation builds a separate bank.

Each reset samples fresh sponge centers, uniform yaw, one of the CPU lift's
six resting faces, and three independently jittered side lengths. The full
DR preset gives 6 × 4 × 2.5 cm nominal sides with ±1 cm jitter, conditioned
on descending length. The corresponding half-extent sets the resting
height. Size changes apply to per-world collision and render geometry,
bounds, the evaluation-only tag offset, CPU replay and offline video.
Mass and inertia stay fixed as in CPU lift.

On GPU, project each sponge center into the candidate cameras and draw an
arm uniformly among the candidates in view with enough camera clearance.
Use the renderer's first-hit IDs to require at least
`lift.workspace.min_pixels` (default 4) unoccluded sponge pixels in the
actual 32 × 32 frame. The actor only receives RGB and joint feedback.
Occlusion triggers another pose draw. A collision or no candidate in view
also triggers a new sponge XY draw, since the shoulder can obstruct the
inner edge of the box. Keep accepted worlds unchanged. Fail explicitly
if the retry budget is exhausted.

An RTX 4090 audit of 100 batches of 1,024 starts found a median of 32
visible pixels, minimum 4, and median horizontal gripper-to-sponge distance
of 76 mm. Reset averaged 13.2 ms per batch vs 4.1 ms in close mode.
Run `python -m pytest -sv tests/env/review_lift_resets.py` with the Warp
overlay for the audit. A 29.4 s smoke run averaged 66,798 transitions/s,
with 19.2% of held-out trials achieving a pinch and no sustained lifts.
This is a short pipeline check. The ten-minute results below use close starts.

## Wrist randomization and fine-tuning

The workspace already varies the arm pose, sponge size, position, yaw
and resting face. `lift.dr.scale=1` adds observation randomization.
For each episode, rotate the optical frame by up to 2° around a random
axis, move the mount by up to 2 mm on each gripper axis, and hold fixed
exposure (±12%), color balance (±4% per channel) and Gaussian encoder bias
(σ = 0.01 rad). Resample RGB noise (σ = 0.01 on [0, 1]) and encoder jitter
(σ = 0.005 rad) every tick. Add the finite difference of the jitter to
the simulated velocity. The measured position also changes the perceived
tracking error. Rejection sampling checks actual visibility after moving
the camera. These are exploratory ranges. The encoder sigmas come from
the existing DR preset. There are no marker, centroid or BPS inputs.
No light direction, latency, friction or motor dynamics variation is implied.

Use `--init path/to/weights.pt` to transfer weights and start with a new
optimizer. The new run's config determines the task and training settings.
Use `--dr 1` for the above ranges or `--dr 0` for nominal sensors. Evaluation
uses the saved config unless explicitly overridden. Keep the validation
seed separate from the final test and use the same pose bank size when
comparing models. Nominal and randomized views can reject different starts.

`src.refine` fits per-joint log gains and biases before the
actor's final tanh by cross-entropy search. Every candidate sees the same
starts in a generation, with new training starts in the next generation.
Scoring uses continuous holds, first-attempt and final retention, drops,
table contact and sliding. The resulting checkpoint has the PPO architecture.

With `lift.alignment=true` a second CNN learns an additive action
correction. Its last layer starts at zero to preserve the trained policy.
An auxiliary head predicts the sponge center and projected half-lengths
in gripper coordinates and the nearest face normal relative to the jaw
axis. The extra eight labels are available only to the loss and critic.
They enter the critic through zero-initialized weights on transfer.
The actor still uses only the live wrist frame and the 24 motor features.
The last stage favors narrower projected widths before the pinch. This
encourages turning the jaws while there is still space above the sponge.

### Full lift episodes

The original wrist test runs 48 ticks (3.2 s). `--lift policy` uses the
lift task's full 300 ticks (20 s). `--lift recovery` uses that same time
with a deterministic motor-feedback controller around the trained network.
An apparently empty closure triggers 14 ticks of opening, backing away and
turning the wrist. The network resumes from the live image. The object,
camera, arm and noise process continue uninterrupted. A second rule checks
for a loaded jaw via target tracking error and estimates gripper height
by forward kinematics from the noisy joint observations. Once high enough
it stops issuing arm deltas and regulates jaw pressure by tracking error.
Both rules use the same action limits and servo model as the network.
No actual contact, measured force or success signal enters this controller.

Count a trial once, at its first continuous 0.4 s above 10 cm with loaded
opposition and no table support. The episode continues to the time limit.
`short` reports how many have scored by tick 48, `final` reports continuous
holds over the last 0.4 s, and `reopened` counts episodes with at least one
recovery motion, including cases after scoring. `first` refers to the first
loaded pinch, so it can include a prior empty closure.

### Workspace training recipe

Run inside the Warp overlay described below. Each output directory must be
new. Step numbers depend on elapsed time and other GPU load. For a repeat
use the checkpoint near four minutes in the first DR stage in place of
`step276.pt`. The two correction runs overlapped other GPU jobs.

```bash
base=outputs/wrist
python -m src.train --run "$base/workspace-ppo" lift.seconds=300
python -m src.train --run "$base/workspace-tune" \
  --init "$base/workspace-ppo/final.pt" lift.seed=144 lift.seconds=600 \
  lift.ppo.lr=0.00035 lift.ppo.final_lr=0.00009 lift.reward.table=0.1 lift.reward.slide_per_m=20
python -m src.refine --run "$base/workspace-gains" \
  --init "$base/workspace-tune/final.pt" lift.seed=1950
dr_args=(--dr 1 lift.bank_size=2048 lift.ppo.gamma=0.985 lift.reward.reach=0.045 \
  lift.reward.grip=0.04 lift.reward.lift=0.35 lift.reward.success=8 \
  lift.reward.table=0.08 lift.reward.slide_per_m=16)
python -m src.train --run "$base/workspace-dr" \
  --init "$base/workspace-gains/final.pt" "${dr_args[@]}" lift.seed=2274 \
  lift.seconds=480 lift.ppo.lr=0.00024 lift.ppo.final_lr=0.00010
python -m src.train --run "$base/workspace-align-probe" \
  --init "$base/workspace-dr/step276.pt" "${dr_args[@]}" lift.seed=3019 \
  lift.alignment=true lift.seconds=100 lift.ppo.lr=0.00055 lift.ppo.final_lr=0.00035
python -m src.train --run "$base/workspace-align" \
  --init "$base/workspace-align-probe/final.pt" --dr 1 lift.alignment=true \
  lift.seed=3499 lift.bank_size=2048 lift.seconds=720 lift.ppo.lr=0.00042 \
  lift.ppo.final_lr=0.00015 lift.ppo.gamma=0.99 lift.reward.reach=0.04 \
  lift.reward.grip=0.08 lift.reward.lift=0.18 lift.reward.success=10 \
  lift.reward.table=0.07 lift.reward.slide_per_m=16 lift.reward.narrow=0.35
WRIST_RUN="$base/workspace-align" python -m pytest -sv tests/env/review_lift_recovery.py
```

## First experiment with close starts

**The close-start lift learned quickly. Fresh images did not improve
recovery from a displacement.** The final policy held 1,022 of 1,024 unseen
starts. Even one identical image repeated for every world yielded 1,011
holds. The initial weights scored zero.

The single scratch run on 2026-12-19 completed 749 updates and 36,814,848
transitions in **599.17 s** (61,443 transitions/s), plus 4.03 s startup
with cached kernels. The first minute already saturated this task. There
was a dip near minute eight. All comparisons below use the final weights.

| Training minute, rounded | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Held-out sustained lift, % | 0 | 100 | 100 | 100 | 100 | 99.9 | 99.4 | 99.5 | 89.6 | 99.9 | 99.8 |

On unshifted starts, 98.7% succeeded on their first attempt, 0.7% had
a drop and mean table sliding was 3.64 mm. **30.9% contacted the table
with the arm or jaws** at least once. This reached 99.6% with the constant
frame, which also more than doubled mean sliding to 7.93 mm. One of the
1,024 live trials encountered a solver iteration limit. No capacity
overflow was detected. These are simulation results on a narrow spawn
distribution without a penalty for pressing the jaws into the table.

### Visual correction

Apply ±x displacement along the jaw opening after one or three decisions.
Each row reports hold percentages on the same eligible starts across all
four conditions. The last column is the extra advantage of fresh video
on shifted trials, in percentage points with one paired standard error.

| Shift | Time | Pairs | Original live | Original frozen | Shift live | Shift frozen | Interaction |
|---|---:|---:|---:|---:|---:|---:|---:|
| ±14 mm | 67 ms | 993 | 99.8 | 98.1 | 39.9 | 56.3 | −18.1 ± 1.5 |
| ±7 mm | 67 ms | 1,012 | 99.8 | 98.1 | 98.3 | 96.6 | 0.0 ± 0.6 |
| ±14 mm | 200 ms | 543 | 100 | 100 | 48.6 | 61.3 | −12.7 ± 2.1 |

The early 14 mm shift showed a strong direction effect. Live video succeeded
on 33/481 negative shifts and 363/512 positive shifts. Frozen succeeded on
67/481 and 492/512. The projected gripper correction reached only +1.63 mm
by the third post-shift decision, then reversed. Contact can also move the
gripper, so later motion is hard to interpret. Live video did reduce sliding
after this shift from 27.2 to 16.8 mm. Both shift sizes test poses outside
the training range on some starts. The paired estimates describe a single
trained policy and do not capture training-seed variability.

CPU 3.5 and 4.2 each retained 128/128 recorded unshifted lifts through
the end. Median final sponge displacement vs Warp was 0.69 mm and 0.007 mm
respectively, with maxima of 15.63 mm and 3.14 mm. These replays do not
establish physics parity on failed reaches, new scenes or hardware.

## Reproduce

The commands below repeat the close-start baseline. Omit `lift.start=close`
to train on the workspace. Evaluation reads the saved reset configuration.

Run from the repository root in the existing Python 3.12 `mujoco_env`.
Use the isolated [Warp overlay](research/warp-bench.md#reproduce) for training and
evaluation. The overlay is already installed on the benchmark host.
Training refuses to overwrite an existing run. Choose a new name to
repeat the run. The saved run is `outputs/wrist/lift32`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/outputs/warp_bench/packages"
export WRIST_RUN=outputs/wrist/repeat
conda run --no-capture-output -n mujoco_env python -m pytest -v tests/env/review_lift_geometry.py
conda run --no-capture-output -n mujoco_env python -u -m src.train --run "$WRIST_RUN" lift.start=close
conda run --no-capture-output -n mujoco_env python -u -m src.eval --run "$WRIST_RUN"
conda run --no-capture-output -n mujoco_env python -u -m src.eval --run "$WRIST_RUN" lift.shift_tick=1
conda run --no-capture-output -n mujoco_env python -u -m src.eval --run "$WRIST_RUN" lift.shift_tick=1 lift.shift_m=0.007
conda run --no-capture-output -n mujoco_env python -m pytest -sv tests/env/review_lift_cpu.py
unset PYTHONPATH
conda run --no-capture-output -n mujoco_env python -m pytest -sv tests/env/review_lift_cpu.py
MUJOCO_GL=egl conda run --no-capture-output -n mujoco_env python -m src.video --folder "$WRIST_RUN/eval1"
```

Hydra overrides follow the run directory, e.g. `lift.seconds=60`.
Use the same scene, lift configuration and calibration for training and
evaluation. CUDA contact ordering and the wall-clock cutoff can change
results even at the same seed. The wrist weights are standalone Torch state
dicts. They do not load into the legacy SB3 rollout stack.

## What the close-start experiment measures

- One transition is one 15 Hz policy decision and ten 150 Hz physics
  substeps. Each synchronized batch contains 1,024 worlds × 48 decisions.
  The clock includes randomized resets, inference, servo processing,
  physics, rendering, scoring, GAE, four PPO epochs and periodic saves.
  It starts after setup, warm-up, graph capture and saving initial weights.
  Each batch finishes before beginning the next one. The loop reserves its
  longest observed iteration at the end of the budget.
- The fitted SO-101 lift scene, command quantization, calibrated raw
  limits, compliance and servo profile are retained. The isolated Warp
  input model selects primitive box pairs in 4.2 with multi-contact CCD on.
  A reset samples a precomputed bank of 512 arm poses and their calibrated
  raw commands. A separate seed generates the evaluation bank. Each world
  independently samples a flat sponge at x = 218 ± 7 mm, y = 0 ± 14 mm,
  yaw = 1.52 ± 0.08 rad. The open jaws start just above it. Geometry,
  friction, lighting and latency are fixed.
- The actor gets a single 32 × 32 RGB frame, six joint angles, velocities,
  previous actions and limited target errors. Three stride-two convolutions
  retain a 4 × 4 feature grid before projection. Only the critic sees
  relative and absolute sponge pose features, contact state, progress and
  time. There is no demonstration data or pretrained network.
- The only active camera is attached to the fixed gripper. MuJoCo Warp
  renders visual geoms and the table after forward kinematics. Camera
  stand-ins, collision proxies and marker sites are excluded. The 90°
  vertical field of view and shifted virtual mount are uncalibrated.
  The overview in the video is an offline render from recorded poses.
- Training pays for proximity, a loaded opposing pinch, and airborne
  height during that pinch, with an effort cost and a one-time bonus for
  six consecutive high samples. The sponge center must be at least 100 mm
  above the table, with both jaws loading opposite faces, gripper distance
  under 50 mm and no supporting table contact. The episode continues after
  success. The stricter evaluation requires 60 consecutive physics samples
  meeting the same conditions (0.4 seconds).
- First-attempt success requires a continuous hold before releasing the
  first pinch that lasted at least one full control interval. A drop is a
  full interval without a loaded pinch after reaching the height threshold.
  Sliding sums planar movement on control ticks ending in table contact,
  subtracting the imposed shift. Final retention means meeting the hold
  criterion throughout the last 0.4 seconds.
- Evaluation uses mean actions on identical held-out starts. Fresh video
  and a frame frozen immediately before the intervention both keep joint
  feedback live. Both are repeated without a shift. Exclude a start from
  all four cells if the arm has touched the sponge by the intervention or
  overlaps its new pose. The interaction is the live advantage with shift
  minus the live advantage without shift. Project gripper displacement onto
  the shift direction and subtract the same unshifted difference. A separate
  control supplies one identical initial frame to every world at every tick.
- `train.jsonl` contains per-update stochastic training results. The
  `eval1/metrics.json` history evaluates the initial weights, approximately
  minute-spaced checkpoints and the final weights on the same held-out
  starts. CPU replay uses the first 128 starts with their recorded motor
  setpoints. It measures open-loop physics sensitivity only.
