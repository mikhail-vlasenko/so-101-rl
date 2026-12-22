# What happens after the first successful drawer retrieval?

**Start with frozen lift features for episodic novelty.** On A100 the
[short transfer study](#independent-high-limit-checks) raised early drawer
retrieval from 54.2% with random features to 78.0% with frozen features.
On the desktop, the [longer comparison](#does-changing-the-search-representation-help-ppo)
also favored frozen features. A separate [actor replay test](#equal-experience-at-the-first-win)
helped all three seeds capitalize on their own first wins. In the
[paired A100 runs](#a100-results), both approaches worked independently.
Combining them delayed the 90% training threshold relative to frozen
novelty alone. First retrieval was easy throughout.

All comparisons use the existing 20-second drawer with one hidden sponge.
The actor sees wrist RGB and motor feedback. A segmentation loss trains both
CNNs, with separate sponge, jaw, tray and handle labels. A qualifying
retrieval requires 100 mm of travel and a subsequent unsupported opposing
grasp at 100 mm height for 0.4 seconds. The usual task has costs before
opening and dense rewards after it. First retrieval and first informative
reward are different events.

## Equal experience at the first win

The [local replay data](local_replay.csv) are three paired comparisons on the
RTX 4090, starting from the same desktop lift policy
`outputs/policies/lift-global32-drive-s31951/final.pt`. The [driver](../rare_wins.py)
collects batches from this frozen parent until a batch contains 1–3 wins.
There is no optimization during selection. Every method sees the same
selected batch, including failures, with identical initial GRU, decoder,
privileged critic and empty Adam state. Each then collects **50 fresh
batches of 256**. These runs match episode count. Wins truncate episodes,
so active steps differ slightly. The experiment conditions on finding a
win. It cannot measure discovery probability.

| Method | New wins by seed, out of 12,800 each | Held-out retrievals, out of 256 each | Still held at 20 s |
|---|---|---|---|
| Plain PPO | 11 / 33 / 69 | 0 / 0 / 0 | 0 / 0 / 0 |
| Slow PPO | 61 / 25 / 66 | 0 / 0 / 0 | 0 / 0 / 0 |
| Actor replay | 535 / 597 / 177 | 52 / 43 / 15 | 10 / 21 / 2 |
| Critic replay | 10 / 20 / 756 | 0 / 0 / 66 | 0 / 0 / 12 |

Seed order is 31951, 49201, 76853. The shared initial batches had 2, 3 and
1 wins respectively. The training draws include correlated noise at 1.7×
the inherited motor widths. The evaluation uses deterministic mean actions,
a common fresh seed 683017 and 40/80 solver limits. These are early
checkpoints. Prior [slower PPO runs](../visual_results.md) sometimes solved
the task later. No claim about final performance follows from this table.

After each PPO update, replay takes one extra Adam step on up to 16 of the
most recent 32 successful episodes. Reconstruct the GRU on full sequences,
mask padding and condition each raw action on its predecessor as in PPO.
Actor replay uses the positive part of the discounted return minus the
current value to weight log likelihood, detaching the standard deviation.
Critic replay fits the same Monte Carlo returns by squared error. The two
branches can acquire different experiences after the shared first batch.
Both use genuine wins only. No human examples, milestone labels, repeated
resets to winning states or novelty bonuses enter these runs. The extra
optimization step is a potential confound.

An earlier run on 49201 stopped in the critic branch after five
batches including the shared batch. Its actor had reached 76/256 from a one-win batch. We reran
all methods on a new shared batch and used only the complete comparison.
GPU simulations can diverge even on the same seed. The completed 31951
run used the four-branch driver at 166d1bd with contiguous GRU weights.
The other two used the five-branch implementation at 7bcba54.

## A modest increase in GAE decay time

On 49201 and 76853 we recomputed the first batch targets with λ = 0.97,
keeping γ = 0.99. Only the targets changed on that batch. Four seconds
before success, mean normalized advantage across eligible winners rose
from 0.94 to 1.53 and from 2.51 to 3.18. New wins fell from 33 to 12 and
from 69 to 25. Neither variant retrieved on evaluation. There are only
three and one initial winners in these two batches. Advantages include
all rewards and value predictions and do not isolate the terminal bonus.

## Is novelty distracted by color?

The [offline probe](../../tests/env/review_visual_bonus.py) trains one
desktop network for 30 updates with random-CNN episodic novelty. Freeze
the live network, its EMA (decay 0.9 per PPO rollout), the original lift
encoder and the random encoder. Score three fresh noisy parent batches
using every network. The two pre-GRU image vectors receive equal weight
after separate normalization. They share the random encoder's feature norm,
third-nearest prior frame rule and live rollout normalization. The learned
features carry supervision from pretraining and the mask loss.

| Encoder | Floor flash Δ | First sight of sponge | Pull | Matched stationary |
|---|---:|---:|---:|---:|
| Random | .03059 | .04112 | .02429 | .02075 |
| Frozen lift | .01830 | .04070 | .02388 | .02152 |
| Live | .02315 | .04128 | .02435 | .02133 |
| EMA | .02277 | .04098 | .02426 | .02133 |

[Raw bonus measurements](floor.csv) averaged equally over three batches.
Recolor all effective pixels fully occupied by the floor magenta for one
frame every 15 ticks. Measure the signed change in bonus on stationary
drawer ticks with over 10% floor coverage, rescoring the entire episode.
The flash is an artificial stress test. Ordinary backgrounds do not flicker
like this. Compare real pulls of at least 1 mm to movement under 0.1 mm
matched for scalar RGB change with replacement. These comparisons describe
sensitivity on fixed data. They cannot establish better exploration or
calibrated epistemic uncertainty.

## Thirty updates with no task reward

Each [desktop comparison](local_free.csv) uses the same lift parent and
three training seeds. Each method gets 23,040 episodes, in 30 synchronized
batches per seed. All episodes last 300 control ticks. The [driver](../free_exploration.py)
suppresses all extrinsic rewards including costs, never stops after a win,
hides every privileged critic channel and starts the value head at zero.
It still measures events from the simulator. The actor never receives the
diagnostic signals. All trained variants use LR 0.00008. Segmentation
remains a supervised perception prior except in the entropy-only isolation.
The final ten batches are 7,680 episodes per method.

| Learning signal | Retrievals by seed | Open, last ten | Saw sponge | Grasp | Table contact |
|---|---|---:|---:|---:|---:|
| Unchanged lift policy | 41 / 45 / 41 | 68.7% | 88.1% | 1.51% | 5.3% |
| Masks and entropy | 3 / 8 / 7 | 6.3% | 51.0% | 0.22% | 31.3% |
| + random episodic | 30 / 30 / 30 | 47.7% | 88.1% | 0.93% | 16.3% |
| + frozen lift episodic | 36 / 22 / 41 | 54.9% | 91.4% | 1.02% | 16.1% |
| + live episodic | 37 / 38 / 25 | 59.3% | 91.9% | 1.12% | 16.8% |
| + EMA episodic | 27 / 26 / 32 | 55.2% | 91.8% | 0.96% | 16.9% |
| + disagreement | 21 / 28 / 30 | 57.7% | 86.1% | 0.78% | 15.3% |
| Masks only | 6 / 3 / 2 | 6.3% | 50.6% | 0.16% | 29.9% |
| Entropy only | 42 / 50 / 43 | 68.2% | 88.0% | 1.41% | 5.9% |

Seed order is 31951, 49201, 76853. Plus rows include both masks and
entropy. Except for the opening column, all measurements cover the full
30 batches. Sponge visibility requires any visible sponge pixel. Table
contact counts episodes with any contact, including time after a win.
The CSV also records mean occupied 2 cm bins per batch across gripper xyz
and drawer travel. The masks-and-entropy control visits more bins than
the unchanged policy while retrieving far less often.

Zero task and intrinsic rewards with the initially zero value function give
exactly zero policy advantages here. In this setting, the mask gradient on
shared CNNs alone is sufficient to disrupt the transferred behavior. The
effect of masks during task training can be different. The unchanged parent
is an essential control. No curiosity method increased sampled retrievals
over it. An episodic kNN signal measures visual novelty, and the predictor
ensemble gives a disagreement proxy, with no calibration of epistemic
uncertainty. There are only three seeds and one lift parent.

## Does changing the search representation help PPO?

The [full desktop comparison](local_training.csv) uses the same lift parent as
the replay and floor probes. All runs start with a fresh optimizer, the
inherited privileged critic and 1.7× the learned global action widths.
Train to at least 9 million live transitions and stop at the next complete
batch boundary. One batch contains 256 starts. This matches samples to
within one batch. Policies that win quickly get more episodes and more
updates per sample. Report active steps separately from time because the
4090 also served other work. Each seed is a training replicate. GPU contact
ordering can vary. Only the replay study forks literally identical rollouts.

Use `recipe=drawer_visual` with `lift.total_steps=9000000`, the lift
checkpoint and one of `random`, `frozen`, `live`, `ema` for
`lift.drawer.curiosity.visual.encoder`. The latter three use the two
policy CNNs. Frozen starts from the transferred weights and stays fixed
for scoring. The actor CNNs themselves continue learning in every arm.
Only the representation used to allocate bonus changes. The default LR
decays from 0.00035 to 0.00008. Plain PPO sets
`lift.drawer.curiosity.method=none`. The no-mask variant additionally sets
`lift.hiwonder.segmentation_weight=0` during drawer training only.
Lift pretraining, the critic and actor observations remain unchanged.

[Primary audit](../transfer_audit.py) uses 256 new starts, seed 791473.
[Confirmation](confirmation.csv) uses another 512, seed 492793. Both
use mean actions, no curiosity and Newton/line search caps of 40/80.
Within each evaluation set, the initial joint and image fingerprints
match across policies. No drawer solver flags occurred on either set.

| Method | Retrieved /256 | Confirmed /512 | Held at 20 s /512 |
|---|---|---|---|
| Plain PPO | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Plain without masks | 256 / 0 / 0 | 512 / 0 / 0 | 378 / 0 / 0 |
| Random episodic | 1 / 0 / 0 | 1 / 0 / 0 | 0 / 0 / 0 |
| Frozen lift episodic | 254 / 162 / 255 | 507 / 372 / 512 | 13 / 99 / 241 |
| Live episodic | 255 / 35 / 0 | 511 / 69 / 0 | 67 / 11 / 0 |
| EMA episodic | 0 / 0 / 256 | 3 / 0 / 512 | 0 / 0 / 14 |

Training seeds are 31951, 49201, 76853. Frozen features were the only
choice with a majority of held-out successes on every seed. Retention
is much worse, with only 353/1,536 held at 20 seconds on confirmation.
Training stops on a 0.4-second hold. No retention fine-tuning was used.
Dropping the mask loss helped one seed dramatically and failed on two.
The comparison to random features also changes feature dimension,
architecture, pretraining and branch normalization. Comparisons among
the three policy-CNN methods isolate how the scoring weights are updated.

### Preserving lift

The parent solved 212/256 fully randomized lift starts and 1/256 drawers
on the primary set. On desktop seed 31951, adding a linearly decaying
penalty (`lift.drawer.parent_kl=0.1`) to plain PPO reduced final conditional
KL from 3.98 to 1.21 nats on the same recorded parent histories. It
preserved 86/256 lifts versus 2/256 for plain and 20/256 for slow PPO
(0.00008 to 0.00003). All three retrieved 0/256. These two extra controls
only ran on one full desktop seed. The three frozen-feature drawer policies
retained 21, 62 and 45 lifts. These lift runs use the original solver
settings and have some solver flags, reported in the CSV.

The shorter A100 comparison starts from cluster lift 30749996 and uses
50 task updates, LR 0.00035 to 0.000236. The [training logs summarized by
job](cluster_training.csv) show opening counts during batches 31–40
rising from 151, 308 and 142 out of 2,560 to 604, 552 and 507 with
the KL penalty. No constrained run retrieved in the standard mean-action
evaluation. Keeping the arm interacting longer was insufficient on its own.

## Reward-free exploration and transfer on A100

The cluster parent is the 30-minute global-spread lift GRU from
[30749996](https://wandb.ai/mvlasenko/robot-arm/runs/wrist-snellius-30749996).
It has the same role as the desktop checkpoint but different weights.
Hardware, simulator execution and parent training are confounded. Treat
the two studies separately. The three seeds in each comparison are
31951, 49201 and 76853.

Use the [same reward-free protocol](../free_exploration.py) for 30 updates,
then restore the original privileged critic, keep the actor and decoder,
start a fresh optimizer and switch off all bonuses. Run 50 task updates
at LR 0.00008 to 0.000059. The schedule approximates the first 50 updates
of the slow 9M schedule. The comparison fixes episodes. Successful
retrieval shortens them, so the task stage spans 3.16–3.84M live steps.
The unchanged control takes no optimizer steps during exploration. The
masks-and-entropy control learns with zero policy advantages.

| Exploration phase | Retrievals in 30 batches, by seed | All openings | First 10 batches, wins | Last 10 batches, wins | After PPO, /256 by seed | Held at 20 s, /256 by seed |
|---|---|---:|---:|---:|---|---|
| Unchanged lift | 43 / 50 / 62 | 13,559 | 40 | 48 | 1 / 6 / 0 | 1 / 4 / 0 |
| Masks and entropy | 2 / 11 / 5 | 2,768 | 17 | 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Random episodic | 86 / 90 / 54 | 8,605 | 56 | 91 | 138 / 123 / 160 | 126 / 114 / 136 |
| Frozen lift episodic | 188 / 248 / 171 | 11,252 | 89 | 311 | 196 / 203 / 193 | 180 / 191 / 166 |
| Live episodic | 136 / 151 / 177 | 11,265 | 79 | 221 | 201 / 174 / 180 | 163 / 150 / 161 |
| EMA episodic | 182 / 201 / 179 | 11,155 | 80 | 287 | 187 / 200 / 189 | 169 / 165 / 148 |
| Disagreement | 32 / 44 / 66 | 11,130 | 54 | 40 | 0 / 10 / 1 | 0 / 8 / 1 |

[Exploration measurements](cluster_free.csv) cover 7,680 episodes per seed.
Openings and ten-batch counts are summed over seeds. Each ten-batch
window contains 7,680 episodes across the three seeds. In the first
batch, before any PPO updates, frozen lift novelty and unchanged lift
each retrieved seven in total. Over 30 batches, frozen features gave
607 retrievals in 11,252 openings (5.39%) and unchanged lift gave 155 in
13,559 openings (1.14%). The conditional rates describe different states
and do not isolate a causal effect of opening. The frozen variant also
increased table contacts from 1,613 to 2,367 episodes.

[After PPO](cluster_training.csv), the three learned encoders outperformed
random features on each seed. The 16-win pooled gap between frozen and
EMA is too small to rank them confidently. The outcomes support more
frequent useful interactions without task feedback on this parent. They do
not establish faster discovery of a first reward. There are already wins
in the first batch. Disagreement did not outperform the unchanged parent.
The learner still has mask supervision. None of the episodic representations
is a calibrated estimate of uncertainty.

There is an important time-budget qualification. The longer
[unchanged-control run 30766959](https://wandb.ai/mvlasenko/robot-arm/runs/wrist-snellius-30766959)
continued with 9,018,228 task steps, reaching 90% over ten batches at
7,222,490. It scored 256/256 and held 175 at 20 seconds, with 63 solver
flags. A fresh 512-start high-limit audit (30769630) confirmed 511
retrievals, 393 held, zero solver flags and zero table contacts before
success. The initial high-limit audit attempt 30768067 failed to load a
Warp conditional kernel. The independent job used an isolated cache.
These are separate runs and there is no matched 9M cluster comparison.

### Independent high-limit checks

Use these results for comparing methods. The regular training evaluations
above have up to 91 solver flags per 256 starts. The [high-limit audit](cluster_audit.csv)
uses 512 fresh starts per policy, evaluation seed 791473 and 40/80 drawer
solver limits. All drawer flag counts were zero. Holding at the deadline
requires a qualifying 0.4-second interval ending at 20 seconds. Tables
count contact before the first win or timeout. All methods use the same
geometry and one lift parent. The independent units are the three training
seeds. The 1,536 decisions per row make the individual rates precise but
do not establish a reliable small difference between learning methods.

| Before task PPO | Retrieved /512 by seed | Mean | Held at 20 s /512 by seed | Table contacts /1,536 |
|---|---|---:|---|---:|
| Unchanged lift | 0 / 11 / 0 | 0.7% | 0 / 10 / 0 | 0 |
| Masks and entropy | 0 / 0 / 0 | 0% | 0 / 0 / 0 | 0 |
| Random episodic | 272 / 248 / 312 | 54.2% | 246 / 220 / 260 | 6 |
| Frozen lift episodic | 387 / 418 / 393 | 78.0% | 345 / 372 / 334 | 13 |
| Live episodic | 370 / 361 / 364 | 71.3% | 302 / 306 / 316 | 15 |
| EMA episodic | 374 / 413 / 372 | 75.5% | 326 / 360 / 294 | 19 |
| Disagreement | 0 / 31 / 0 | 2.0% | 0 / 28 / 0 | 0 |

Separately, [job 30769858](cluster_audit.csv) compared plain PPO and
the KL penalty on the same starts. The lift parent retrieved 313/512 on
the original randomized lift task. Plain PPO retained 2, 81 and 4 lifts
after 50 drawer updates. KL retained 167, 156 and 182. Conditional KL
on common histories fell from 1.50, 1.43 and 1.46 nats to 0.53, 0.59
and 0.56. Drawer retrievals were 0, 55 and 0 without the penalty and
2, 0 and 0 with it. Original-task evaluation used ordinary lift physics.
The evidence supports better lift retention, with no reliable benefit
for learning the new task.

## Run index and reproduction

[Every Slurm job, revision, seed, partition, state and GPU seconds](jobs.csv)
is listed separately. The study charged 19,459 seconds (5h24m19s) out of
40 GPU-hours. 33 jobs completed, one failed and 28 expired before allocation.
This includes startup and evaluation. It excludes the separate desktop work
and pretraining the two lift parents. All allocated jobs used full A100s.
The H100 queue never started these jobs. The short A100 screen replaced the
unavailable full cluster grid, leaving the full comparison on the desktop.
Do not pool the studies or attribute their differences to hardware.

Use the ledger procedure in [the controller guide](../../snellius/controller.md)
for any new jobs. After the revision argument to `snellius/train.sbatch`:

- `--free-screen 30749996 31951 frozen` uses revision 8685194. Replace
  `frozen` with `live`, `ema`, `random`, `disagreement`, `static` or `plain`.
  Here `static` leaves lift unchanged and `plain` updates masks and
  entropy alone. All seven then train plain slow PPO. The warmup logs
  live in `outputs/discovery/JOBID` and the task logs under
  `outputs/policies/snellius-JOBID`. The full-length control at 7bcba54
  uses `--free-exploration 30749996 31951 static`.
- `--drawer-visual-from 30749996 lift.drawer.curiosity.method=none lift.seed=31951 lift.updates=50 lift.ppo.final_lr=0.000236 lift.drawer.parent_kl=0.1`
  is the early KL experiment at 8685194. Use 0 for the matched control.
- `--fresh-cache --transfer-audit 30749996 791473 30769702 30769703`
  at 7bcba54 runs the independent audit on a list of job IDs.
  The source field in the audit CSV identifies each training job.
  For training and warmup summaries use [discovery_report.py](../discovery_report.py)
  with `train` and `free`, respectively, followed by the training job IDs.
  The `open40` field counts openings in batches 31–40, `end10` counts
  training wins over the final ten batches, and threshold steps are first
  crossings of the corresponding ten-batch rates. Blank crossings are misses.

Local runs use the overlay in [training.md](../../training.md). The common
parent directory is `outputs/policies/lift-global32-drive-s31951` in the
desktop checkout. For the shared-batch study pass its `final.pt` to
`python -m research.rare_wins --parent PATH --out FRESH_DIR --seed 31951`.
The four-branch version omits `lambda97`. Use the same arguments plus
`--variant frozen` with `python -m research.free_exploration` for the
reward-free study. Local full training used `python -m src.train` with the trainer from
51fda6c. Revision 8685194 changed only the Slurm wrapper while the last
seed was finishing. See
[the visual result guide](../visual_results.md) for parent setup.

## Replication and replay wave

[The 44-job manifest](wave.csv) records the inputs to revision
`0f315e016b6ea8fe43bd3ef463d11c76fce4f3c1`. All 42 drawer runs use
`--drawer-visual-from PARENT_JOB` with the listed overrides, the same
privileged critic setup, fresh mask decoder, default PPO schedule, and
a target of 9 million live transitions. Curiosity, when enabled, applies
throughout task training. No reward-free warmup or filtering for an
initial successful batch is used in this wave.

- **Factorial.** Parent A (30749996) with no novelty, frozen lift features
  or EMA features, each with and without success replay. The first two
  drawer seeds (48163, 60289) run on A100. The third (91411) runs on
  H100. Compare within seed because the last seed also changes hardware.
- **Masks.** Reuse the two A100 plain PPO runs from the factorial as
  controls for mask weights 0.03, 0.01, 0 and a linear ramp towards 0.12
  over the active-step schedule. All use parent A without curiosity or
  replay. The logged mask weight applies at the start of each update.
- **Generalization.** Train B (30770460) and C (30770461) independently
  for 30 minutes from scratch using the staged drive recipe with global
  action spread. Their eight children each depend on successful completion
  of the corresponding lift job. Compare the four no-bonus and frozen
  variants on the same two A100 drawer seeds across A, B and C. A is a
  historical parent, so differences can include trainer revision effects.

Only a physically successful hold qualifies for replay. The archive
retains 32 complete successful sequences. One extra actor update after
each PPO update samples up to 16 of them and weights actions by positive
Monte Carlo advantage. The returns include the same bonus as the critic
saw during collection. Until a win occurs, only PPO trains. Earlier wins
lead to more replay opportunities. This comparison does not fix extra
optimizer work across methods.

### A100 results

As of 23 December 2026, [Slurm and evaluation records](wave_results.csv)
cover 38 A100 allocations, totaling 15 h 59 min 22 s. Six H100 jobs for
seed 91411 were pending on priority. The new lift parents B and C scored
377 and 394 of 512 on the randomized lift evaluation (seed 918731).

All 36 drawer policies recorded a training retrieval by batch four
(at most 27.79 training seconds). Four plain PPO runs then lost the
behavior entirely. Even those four had 6–16 wins in the first ten batches.
The two successes for plain PPO both came from parent C.

| Method | A, out of 256 each | B | C | Median steps to 90% | Held at 20 s across evaluated trials |
|---|---:|---:|---:|---:|---:|
| Plain PPO | 0 / 0 | 0 / 0 | 256 / 256 | 4 of 6 missed | 234/1,536 |
| Actor replay | 255 / 249 | 254 / 252 | 254 / 255 | 6.35M | 522/1,536 |
| Frozen novelty | 256 / 256 | 256 / 255 | missing / 256 | 4.31M | 495/1,280 |
| Frozen + replay | 254 / 248 | 249 / 255 | 255 / 256 | 6.52M | 795/1,536 |

Scores use deterministic actions on the same 256 fixed-layout starts
(seed 7849, DR off), in training seed order 48163 / 60289. The threshold
uses a rolling ten-batch training average. Frozen novelty reached 90%
earlier than the combination in all six pairs, including the partial run.
Median training time to that threshold was 8.2 versus 14.1 minutes.
On C, even plain PPO reached 90% sooner than replay alone on both seeds.

On A, EMA scored 255 / 256 and retained 236 / 255, versus 229 / 234
retained with frozen novelty. Each won one seed on time to 90%.
EMA with replay scored 254 / 254 and retained 165 / 179. Changing mask
weight alone rescued one of eight runs (0.01 on seed 60289). Weight
0.03, no masks and a linear ramp all scored zero on both seeds.

Retrieval only requires a 0.4 s hold. The last column measures the
hold condition at the end of the full episode. Some learned policies
triggered solver limits frequently, up to 179/256 trials. Treat these
as standard evaluation scores pending independent high-limit checks.

Both timeouts used frozen novelty on C. Job 30770510 completed training
and evaluation, including a readable final metrics file. Job 30770504
stopped at 8,816,728 steps with 2,547/2,560 recent training wins and no
final evaluation. Blank fields denote unavailable measurements or missed
thresholds. The CSV extends the training report with Slurm state and
elapsed seconds, parent lift scores, the first winning batch and its end
time (`firstBatch`, `firstSec`), and time at `step90` (`sec90`).
The `first` field counts wins in batch one.

## Brick transfer and self-supervised visual novelty

The [ten jobs](brick.csv) use `--drawer-visual-from 30749996` with `lift.drawer.object=brick`,
9M active steps and paired seeds 48163 and 60289 on A100. Only the
object changes relative to the corresponding sponge baselines. The
workbench brick is a red 52 × 32 × 28 mm box weighing 18 g. Its shade
varies across resets. This changes contact mechanics as well as appearance.
All policies transfer the same lift GRU, use the privileged critic and
fresh segmentation decoder, and train without replay. Only the dedicated
exploration CNNs start from random weights.

Select `lift.drawer.curiosity.visual.encoder` for episodic kNN following
the [visual curiosity implementation](../../src/training/visual_curiosity.py).

| Encoder | Features used for the bonus |
|---|---|
| frozen | Copy of the two lift CNNs at initialization |
| ema | Moving average of the two policy CNNs |
| inverse | Separate CNN predicting the mean clipped command between views three ticks apart |
| contrastive | Separate CNN matching a frame to its exposure and color perturbation against other frames in the minibatch |
| combined | Both losses on the same separate CNN |

The three dedicated encoders use a 64-dimensional representation and
learn from a random quarter of valid three-tick windows. Each scores
the full rollout before learning. After fitting, update the scoring copy
once with EMA decay 0.9. The policy EMA uses the same decay. All methods
reward one-tick arrivals using the third nearest prior frame within
the episode. No target labels or simulator state enter the dedicated
encoders. The policy itself still receives segmentation supervision.
The dedicated architecture differs from the policy CNNs, so compare the
three dedicated variants directly to isolate the effect of the loss.

Compare first winning batch, steps to sustained 10% and 90% training
success, and held-out retrieval and end-of-episode holds separately.
Use the matching parent A sponge runs for the frozen and EMA comparisons.
