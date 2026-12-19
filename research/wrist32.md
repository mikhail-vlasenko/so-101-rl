# Wrist-only lift on the RTX 4090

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

Use `wrist.checker.enabled=true` to cover the simulated table with matte
black and white squares. Each square measures 20 mm on a side. The
32 × 32 Warp view and the offline video use the same material. Both
renderers passed a pitch check with a downward-looking 90° camera at
160 mm. The pattern is aligned with the table axes and has no borders.
The calibration file specifies 7 × 9 inner corners. A single 8 × 10
board of this size covers only 160 × 200 mm, smaller than the 200 × 200 mm
sponge-center region even before allowing for the camera's wider view.
The coarse blue floor remains the default for checkpoint compatibility.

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
board=("${settings[@]}" wrist.reward.table_per_n=0.04 wrist.checker.enabled=true)
python -m research.train_wrist --run "$WRIST_GRID_RUN" "${board[@]}"
python -m research.train_wrist --run "$WRIST_ADAPTED_RUN" "${board[@]}" wrist.checker.transfer_batches=32
WRIST_TEST_SEEDS=33799,64123 python -m pytest -sv tests/env/review_wrist_grid.py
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
contact with the floor costs `wrist.reward.table` once for that tick.
An inactive contact can incur this fixed cost even with zero force.
Sponge support never counts. The old training reward only checked the
last substep. The historical runs below predate this change.

At each substep, sum the magnitudes of normal forces across simultaneous
arm and jaw contacts with the table. The scene uses elliptic friction cones
and no adhesion, so this is the first solver row of each active contact.
Subtract `wrist.reward.table_per_n` times the largest substep total in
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
  wrist.alignment=true wrist.seed=5711 wrist.bank_size=2048 wrist.updates=135
  wrist.ppo.lr=0.0002 wrist.ppo.final_lr=0.00011150943396226415 wrist.ppo.gamma=0.99
  wrist.reward.reach=0.04 wrist.reward.grip=0.08 wrist.reward.lift=0.18
  wrist.reward.success=10 wrist.reward.table=0.35 wrist.reward.slide_per_m=16
  wrist.reward.narrow=0.35)
python -m research.train_wrist --run "$WRIST_BINARY_RUN" "${settings[@]}"
python -m research.train_wrist --run "$WRIST_RUN" "${settings[@]}" wrist.reward.table_per_n=0.04
WRIST_TEST_SEEDS=24231,51593 python -m pytest -sv tests/env/review_wrist_table.py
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

`wrist.latency.enabled=true` adds delays independently of `wrist.dr.scale`.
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
python -m research.eval_wrist --run outputs/wrist/lift-dr --checkpoint final.pt \
  --lift recovery --latency true wrist.eval_seed=63019
python -m research.train_wrist --run "$WRIST_RUN" --init outputs/wrist/lift-dr/final.pt \
  --dr 1 --latency true wrist.alignment=true wrist.seed=4627 wrist.bank_size=2048 \
  wrist.seconds=360 wrist.ppo.lr=0.00022 wrist.ppo.final_lr=0.000095 wrist.ppo.gamma=0.99 \
  wrist.reward.reach=0.04 wrist.reward.grip=0.08 wrist.reward.lift=0.18 \
  wrist.reward.success=10 wrist.reward.table=0.07 wrist.reward.slide_per_m=16 wrist.reward.narrow=0.35
WRIST_TEST_SEEDS=81017,91081 python -m pytest -sv tests/env/review_wrist_latency.py
python -m research.eval_wrist --run "$WRIST_RUN" --checkpoint final.pt --lift recovery wrist.eval_seed=81017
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
  conda run --no-capture-output -n mujoco_env python -m research.eval_wrist \
    --run "$run" --checkpoint final.pt --lift recovery wrist.eval_seed="$seed"
done
conda run --no-capture-output -n mujoco_env python -m research.eval_wrist \
  --run "$run" --checkpoint final.pt --lift policy wrist.eval_seed=63019
conda run --no-capture-output -n mujoco_env python -m research.eval_wrist \
  --run "$run" --checkpoint final.pt --lift recovery wrist.eval_seed=63019 wrist.dr.scale=0
export WRIST_RUN="$run/eval3_final_63019_dr1_lift_recovery"
conda run --no-capture-output -n mujoco_env python -m pytest -sv tests/env/review_wrist_cpu.py
unset PYTHONPATH
conda run --no-capture-output -n mujoco_env python -m pytest -sv tests/env/review_wrist_cpu.py
MUJOCO_GL=egl conda run --no-capture-output -n mujoco_env python -m research.wrist_video --folder "$WRIST_RUN"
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

`wrist.start=workspace` uses the lift task's sponge-center bounds and the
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
`wrist.workspace.min_pixels` (default 4) unoccluded sponge pixels in the
actual 32 × 32 frame. The actor only receives RGB and joint feedback.
Occlusion triggers another pose draw. A collision or no candidate in view
also triggers a new sponge XY draw, since the shoulder can obstruct the
inner edge of the box. Keep accepted worlds unchanged. Fail explicitly
if the retry budget is exhausted.

An RTX 4090 audit of 100 batches of 1,024 starts found a median of 32
visible pixels, minimum 4, and median horizontal gripper-to-sponge distance
of 76 mm. Reset averaged 13.2 ms per batch vs 4.1 ms in close mode.
Run `python -m pytest -sv tests/env/review_wrist_resets.py` with the Warp
overlay for the audit. A 29.4 s smoke run averaged 66,798 transitions/s,
with 19.2% of held-out trials achieving a pinch and no sustained lifts.
This is a short pipeline check. The ten-minute results below use close starts.

## Wrist randomization and fine-tuning

The workspace already varies the arm pose, sponge size, position, yaw
and resting face. `wrist.dr.scale=1` adds observation randomization.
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

`research.refine_wrist` fits per-joint log gains and biases before the
actor's final tanh by cross-entropy search. Every candidate sees the same
starts in a generation, with new training starts in the next generation.
Scoring uses continuous holds, first-attempt and final retention, drops,
table contact and sliding. The resulting checkpoint has the PPO architecture.

With `wrist.alignment=true` a second CNN learns an additive action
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
python -m research.train_wrist --run "$base/workspace-ppo" wrist.seconds=300
python -m research.train_wrist --run "$base/workspace-tune" \
  --init "$base/workspace-ppo/final.pt" wrist.seed=144 wrist.seconds=600 \
  wrist.ppo.lr=0.00035 wrist.ppo.final_lr=0.00009 wrist.reward.table=0.1 wrist.reward.slide_per_m=20
python -m research.refine_wrist --run "$base/workspace-gains" \
  --init "$base/workspace-tune/final.pt" wrist.seed=1950
dr_args=(--dr 1 wrist.bank_size=2048 wrist.ppo.gamma=0.985 wrist.reward.reach=0.045 \
  wrist.reward.grip=0.04 wrist.reward.lift=0.35 wrist.reward.success=8 \
  wrist.reward.table=0.08 wrist.reward.slide_per_m=16)
python -m research.train_wrist --run "$base/workspace-dr" \
  --init "$base/workspace-gains/final.pt" "${dr_args[@]}" wrist.seed=2274 \
  wrist.seconds=480 wrist.ppo.lr=0.00024 wrist.ppo.final_lr=0.00010
python -m research.train_wrist --run "$base/workspace-align-probe" \
  --init "$base/workspace-dr/step276.pt" "${dr_args[@]}" wrist.seed=3019 \
  wrist.alignment=true wrist.seconds=100 wrist.ppo.lr=0.00055 wrist.ppo.final_lr=0.00035
python -m research.train_wrist --run "$base/workspace-align" \
  --init "$base/workspace-align-probe/final.pt" --dr 1 wrist.alignment=true \
  wrist.seed=3499 wrist.bank_size=2048 wrist.seconds=720 wrist.ppo.lr=0.00042 \
  wrist.ppo.final_lr=0.00015 wrist.ppo.gamma=0.99 wrist.reward.reach=0.04 \
  wrist.reward.grip=0.08 wrist.reward.lift=0.18 wrist.reward.success=10 \
  wrist.reward.table=0.07 wrist.reward.slide_per_m=16 wrist.reward.narrow=0.35
WRIST_RUN="$base/workspace-align" python -m pytest -sv tests/env/review_wrist_recovery.py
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

The commands below repeat the close-start baseline. Omit `wrist.start=close`
to train on the workspace. Evaluation reads the saved reset configuration.

Run from the repository root in the existing Python 3.12 `mujoco_env`.
Use the isolated [Warp overlay](warp-bench.md#reproduce) for training and
evaluation. The overlay is already installed on the benchmark host.
Training refuses to overwrite an existing run. Choose a new name to
repeat the run. The saved run is `outputs/wrist/lift32`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/outputs/warp_bench/packages"
export WRIST_RUN=outputs/wrist/repeat
conda run --no-capture-output -n mujoco_env python -m pytest -v tests/env/review_wrist_geometry.py
conda run --no-capture-output -n mujoco_env python -u -m research.train_wrist --run "$WRIST_RUN" wrist.start=close
conda run --no-capture-output -n mujoco_env python -u -m research.eval_wrist --run "$WRIST_RUN"
conda run --no-capture-output -n mujoco_env python -u -m research.eval_wrist --run "$WRIST_RUN" wrist.shift_tick=1
conda run --no-capture-output -n mujoco_env python -u -m research.eval_wrist --run "$WRIST_RUN" wrist.shift_tick=1 wrist.shift_m=0.007
conda run --no-capture-output -n mujoco_env python -m pytest -sv tests/env/review_wrist_cpu.py
unset PYTHONPATH
conda run --no-capture-output -n mujoco_env python -m pytest -sv tests/env/review_wrist_cpu.py
MUJOCO_GL=egl conda run --no-capture-output -n mujoco_env python -m research.wrist_video --folder "$WRIST_RUN/eval1"
```

Hydra overrides follow the run directory, e.g. `wrist.seconds=60`.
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
