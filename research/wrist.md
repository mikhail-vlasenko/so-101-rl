# Historical wrist experiments

Selected evidence for [IMPROVEMENTS.md](../IMPROVEMENTS.md). The full
commands and one-off analysis programs are preserved at Git revision
`a023ced` in `training.md`, `research/` and `tests/env/`. Some experiments
predate the current motor calibration. For current commands see the
[training guide](../training.md).

## Frozen GRU exploration audit

Use the unassisted pre-demonstration `gru-ten/initial.pt` and the saved
302257 audit. This diagnostic enables MuJoCo Warp deterministic
reductions and contact ordering before graph capture. The starting poses
and dimensions match the older audit exactly. Recompute the mean-action
baseline in this mode since contact trajectories can change.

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

Each run continued the initial checkpoint and segmentation decoder
from the ten-second GRU study.
The four conditions differ only in adaptive spread and persistence within
each training seed. The comparison fixes episodes and optimizer updates,
so successful early termination can change the active step count.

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
state and is never reapplied during inference. The 1× controls and both wider settings used the same TorchRL environment.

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
