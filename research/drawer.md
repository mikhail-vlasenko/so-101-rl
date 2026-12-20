# Opening a drawer and retrieving the sponge

Experiments on 20 December 2026 with the [SO-101 drawer](../training.md#drawer-retrieval).
The recommended desktop checkpoint is
`outputs/policies/drawer-29min-retain2s-s76853/final.pt`. It opened
all 3,072 drawers and held the sponge at the deadline in 3,071 simulations.
It uses the original wrist RGB and motor feedback GRU. The policy controls the
entire sequence, including opening the drawer. No demonstrations, scripted
actions or privileged inputs to the actor were used.

## What counts as a retrieval

Start with the drawer closed and the sponge hidden. The pull bar is visible.
The arm pose and appearance vary, while the cabinet and sponge have fixed
initial poses. The drawer must travel at least 100 mm. Beginning on the next
control tick, an unsupported opposing-jaw grasp at or above 100 mm must
last 0.4 s continuously. The deadline is 20 s. Touching the handle is
diagnostic only. Contact with other tray parts can also pull it open.

[The audit](drawer_audit.py) runs the mean policy on fresh starts, checks
the initial joint and RGB fingerprint, and tests the hold at 150 Hz. It
continues after first success to measure the longest continuous hold and
whether the last 0.4 s still qualify. A retry can count. Times to success
are medians among successes. Training seconds exclude setup, evaluation
and any training of the parent. The budgets match time, so update and
active-step counts can differ. The independent units for comparing
methods are training seeds. Replaying a thousand starts per policy helps
measure that policy, but leaves considerable uncertainty across seeds.

## Desktop checkpoints

### Recommended fixed budget

The RTX 4090 trained the recommended policy for **28m55s after lift**.
The lift parent took a separate 30 minutes from scratch. I chose the
schedule after the early checkpoint experiment below and ran it from
lift using only the final weights of each stage. The first 836.92 s used
decaying milestones, with the learning rate following the first 14 minutes
of the regular schedule. The last 898.21 s removed the bonus, required a
two-second hold and used a lower learning rate.

I compared final policies on the same three sets of 1,024 held-out starts
(105631, 337117, 562041) with 40/80 solver limits. The median time uses
the original 0.4 s criterion. All three evaluation seeds had the same
median for a given policy.

| Policy | Retrieved | Held ≥2 s | Held at 20 s | Median |
|---|---:|---:|---:|---:|
| 29-minute schedule | 3,071 | 3,071 | 3,071 | 3.20 s |
| 24-minute branch | 3,070 | 3,069 | 3,068 | 3.53 s |
| 30 minutes of Dirichlet | 3,068 | 2,864 | 2,674 | 2.80 s |

The 29-minute policy opened all drawers. It touched the pull bar on
3,069 successes. Two successes used other contacts. No solver cap
or table strike occurred before first success. The separate standard
256-start replay used the saved two-second requirement and lower 10/20
limits. All 256 succeeded, with solver flags on 46 trials. A comparison
on seed 415787 at 40/80 gave 915/1,024 still held at the end of stage one
and 1,023 after stage two. The Dirichlet checkpoint
`drawer-global17x-dirichlet-s31951/final.pt` used the ordinary 0.4 s
training goal throughout, so its retention is a separate baseline.

I repeated the fixed schedule varying the first training seed while
keeping the lift parent and continuation seed 76853 fixed. Each policy
was tested on the same three sets above. In total 9,207/9,216 trials
met the original goal and also sustained a two-second hold. Of these,
9,204 were still held at the deadline. None had a solver flag or table
strike before first success. Each set of evaluation starts was
deliberately reused across policies.

| First seed | Drawer time | Opened | Retrieved | Held at 20 s |
|---|---:|---:|---:|---:|
| 31951 | 28m55s | 3,072 | 3,071 | 3,071 |
| 49201 | 28m52s | 3,066 | 3,065 | 3,064 |
| 76853 | 28m53s | 3,072 | 3,071 | 3,069 |

On the development set (415787), the three policies held 915, 265 and
328 at the end before continuation and 1,023, 1,021 and 1,023 afterward.
The continuation changes three things together, so this measures their
joint effect. The two additional local runs are
`drawer-29min-from49201-retain2s-s76853` and
`drawer-29min-from76853-retain2s-s76853`.

### Early checkpoint experiment

The 24m01s policy is `drawer-step119-retain2s-s76853/final.pt`. It uses
the first 543.59 seconds of a 30-minute decaying-milestone run, followed
by 897.41 seconds without bonuses. The continuation required two seconds
of holding, with a lower learning rate. I chose the early checkpoint
after comparing runs on seed 415787. The exploratory run continued past
that checkpoint. Only its first 119 updates contributed to the policy.
The segmentation decoder came from the original lift run, so no later
drawer training contributed through that path either.

On the selection set, this changed retrievals from 1,021 to 1,024 and
holds at 20 s from 726 to 1,024. Requiring two seconds from the first
update failed on this seed, with just one opening and zero retrievals.

After selection, three unused sets of 1,024 starts gave the following
results with 40 Newton iterations and 80 line-search iterations. Each
set had zero solver-limit flags and zero table contacts through first
success. The bar was touched on 3,039 of the 3,070 successes.

| Evaluation seed | Opened | Retrieved | Held ≥2 s | Held at 20 s | Median |
|---|---:|---:|---:|---:|---:|
| 105631 | 1,024 | 1,022 | 1,022 | 1,022 | 3.53 s |
| 337117 | 1,024 | 1,024 | 1,024 | 1,024 | 3.53 s |
| 562041 | 1,024 | 1,024 | 1,023 | 1,022 | 3.53 s |
| **Total** | **3,072** | **3,070** | **3,069** | **3,068** | **3.53 s** |

### Longer baseline

On the RTX 4090, a 30-minute lift run provided a separate global-spread
parent. A 30-minute drawer run used decaying milestones. An optional
15-minute continuation removed the bonus, required a two-second hold and
lowered the learning rate. Both rows use the original 0.4 s evaluation
criterion on the same 1,024 starts, seed 415787. Newton and line-search
limits were raised from 10/20 to 40/80.

| Drawer training | Opened | Retrieved | Held ≥2 s | Held at 20 s | Median |
|---|---:|---:|---:|---:|---:|
| 29m58s | 1,021 | 1,021 | 917 | 868 | 5.20 s |
| 44m55s | 1,024 | 1,020 | 1,020 | 1,020 | 3.53 s |

The continuation gained three starts and lost four. All successful trials
completed within ten seconds and neither row hit a solver limit or the
table before first success. The later policy touched the pull bar in 923
of its 1,020 successes. At the original solver limits the 30-minute run
had 4, 0 and 1,021 successes at initialization, 14m03s and the end. There
were 103 solver flags at the end, motivating the higher-limit replay.

On the same lift parent and at 40/80 limits, both delayed-only runs
(31951 and 49201) ended at 0/1,024. Decaying milestones gave 1,024
and 1,021. Seed 31951 reached 1,021 at 9m04s (`step119.pt` in
`drawer-global17x-counts-s31951`), while 49201 still had zero at
14 minutes. The perfect 30-minute score on 31951 hides a trade-off.
Only 525 remained held at the deadline.

### Camera, history and latency

The [feedback check](../tests/env/review_drawer_feedback.py) used 512 other
starts, seed 807931 and the higher limits. Freezing the image after three
control intervals eliminated retrievals. A single shared initial frame
also gave zero. For the last two columns, change one setting at a time
with live images and intact memory. Sensor settings can change which
starts pass rejection sampling.

| Minutes | Live | Frozen | Clear GRU every tick | Latency on | Sensor DR at 1 |
|---|---:|---:|---:|---:|---:|
| 24 | 510 | 0 | 0 | 504 | 512 |
| 29 | 512 | 0 | 0 | 482 | 512 |
| 30 | 511 | 0 | 68 | 512 | 510 |
| 45 | 511 | 0 | 160 | 511 | 510 |

The 24-minute branch outperformed the 29-minute policy with latency.
The longer baseline also handled latency well. These are
simulation tests. They leave cabinet placement, hidden-object variation,
combined perturbations and hardware transfer open.

## Reproduce the desktop runs

Use the [TorchRL environment](../training.md#torchrl-training) with the
local lift parent. Its training command appears below. In stage two use
the original lift decoder again. To evaluate the saved policy directly,
set `hold=outputs/policies/drawer-29min-retain2s-s76853` and skip training.

```bash
parent=outputs/policies/lift-global32-drive-s31951
drawer=outputs/policies/example-drawer-14min
hold=outputs/policies/example-drawer-29min
python -m src.train --run "$drawer" recipe=drawer lift.seconds=840 lift.seed=31951 \
  lift.init_checkpoint="$parent/final.pt" lift.init_decoder="$parent/segmentation.pt" \
  lift.ppo.adaptive_spread=false lift.ppo.init_spread_multiplier=1.7 \
  lift.ppo.final_lr=0.000224 lift.drawer.curiosity.method=counts \
  lift.drawer.experiment=global-counts-14min
python -m src.train --run "$hold" recipe=drawer lift.seconds=900 lift.seed=76853 \
  lift.hold_ticks=30 lift.ppo.adaptive_spread=false lift.ppo.lr=0.00008 \
  lift.ppo.final_lr=0.00002 lift.init_checkpoint="$drawer/final.pt" \
  lift.init_decoder="$parent/segmentation.pt" lift.drawer.experiment=retain2s-29min
python -m src.eval --run "$hold" --checkpoint final.pt --lift policy
python -m src.video --folder "$hold/eval_drawer_final_7849_dr0_lift_policy"
for seed in 105631 337117 562041; do
  python -m research.drawer_audit --seed "$seed" --worlds 1024 --solver-factor 4 \
    --out "outputs/verify-$seed" "$hold"
done
```

### Early checkpoint commands

To replay the selected policy locally or repeat its final training stage,
use the saved lift decoder and early policy. The three fresh test sets
above used the original task criterion. The video replay uses the stricter
two-second criterion saved by the continuation.

```bash
run=outputs/policies/drawer-step119-retain2s-s76853
python -m src.eval --run "$run" --checkpoint final.pt --lift policy
python -m src.video --folder "$run/eval_drawer_final_7849_dr0_lift_policy"
python -m src.train --run outputs/policies/repeat-retention recipe=drawer \
  lift.init_checkpoint=outputs/policies/drawer-global17x-counts-s31951/step119.pt \
  lift.init_decoder=outputs/policies/lift-global32-drive-s31951/segmentation.pt \
  lift.ppo.adaptive_spread=false lift.hold_ticks=30 lift.seed=76853 lift.seconds=900 \
  lift.drawer.experiment=early-retain2s lift.ppo.lr=0.00008 lift.ppo.final_lr=0.00002
```

### Longer baseline commands

Use the [TorchRL environment](../training.md#torchrl-training) and fresh output
paths. Time-based training can diverge even on the same GPU. To replay
existing weights, set the paths to the saved run folders above and skip
the three training commands. The longer runs are
`drawer-global17x-counts-s49201` and `drawer-retain2s-s76853` under
`outputs/policies`. The early branch above used seed 31951 in place
of 49201 for the drawer stage.

```bash
parent=outputs/policies/example-global-lift
drawer=outputs/policies/example-drawer
hold=outputs/policies/example-hold
python -m src.train --run "$parent" recipe=staged_drive lift.seconds=1800 \
  lift.seed=31951 lift.eval_seed=918731 lift.ppo.adaptive_spread=false
python -m src.train --run "$drawer" recipe=drawer lift.seconds=1800 \
  lift.seed=49201 lift.ppo.adaptive_spread=false lift.ppo.init_spread_multiplier=1.7 \
  lift.init_checkpoint="$parent/final.pt" lift.init_decoder="$parent/segmentation.pt" \
  lift.drawer.experiment=globalCounts lift.drawer.curiosity.method=counts
python -m src.train --run "$hold" recipe=drawer lift.seconds=900 \
  lift.seed=76853 lift.ppo.adaptive_spread=false lift.hold_ticks=30 \
  lift.init_checkpoint="$drawer/final.pt" lift.init_decoder="$drawer/segmentation.pt" \
  lift.drawer.experiment=retain2s lift.ppo.lr=0.00008 lift.ppo.final_lr=0.00002
python -m research.drawer_audit --seed 415787 --worlds 1024 --solver-factor 4 \
  --out outputs/drawer-comparison "$drawer" "$hold"
DRAWER_RUN="$hold" python -m pytest -sv tests/env/review_drawer_feedback.py
```

## What the exploration rewards measure

The [optional bonuses](../src/training/curiosity.py) use simulator labels during
training. Each rollout is scored before its observations update estimates.
The bonus enters advantage and value targets, with the same single critic.
Evaluation uses no bonuses. All runs start with fresh bonus estimators.

- **Fixed milestones** pay once per episode for each new tenth of drawer
  travel and each new tenth of grasped height progress after opening.
  Reversing and repeating a motion earns nothing extra.
- **Counts** multiply each milestone by `1/sqrt(1 + previous_visits/256)`.
  Both versions introduce intermediate task rewards. Visit decay is a
  coverage heuristic and does not establish an epistemic effect.
- **Ensemble** rewards disagreement between five predictors of motion
  and contact across three ticks, bootstrapped by episode.
- **Dirichlet** rewards posterior uncertainty about interaction class
  probabilities given a binned gripper offset, drawer travel and dominant
  command. Outcomes can remain noisy as uncertainty about their
  probabilities shrinks. Both estimates depend on the chosen features.

## Matched global-spread comparison

These policies share [lift parent 30749996](https://wandb.ai/mvlasenko/robot-arm/runs/wrist-snellius-30749996),
trained for 30 minutes. We multiplied its six learned standard deviations
by 1.7 once, kept ρ = 0.9 and used the default drawer learning rate.
The first rollout averaged about 0.32 across motors. The original task
reward, actor and success criterion were identical. Only the training
bonus changed within the table. The first plain run used an A100 and
the other runs used H100s.

Each checkpoint faced the same 1,024 starts, seed 638687. The lift
parent opened 225 drawers and completed two retrievals before PPO.
Columns use the last saved weights within each time budget, roughly
4, 9, 14 and 30 minutes. The counts at 30 minutes are in training seed
order 31951, 49201, 76853. The last column checks the end of the episode.

| Bonus | ≤5 min | ≤10 min | ≤15 min | 30 min | Final counts | Held at 20 s |
|---|---:|---:|---:|---:|---|---:|
| None | 0.5% | 57.8% | 66.4% | 66.6% | 1024 / 0 / 1022 | 47.5% |
| Ensemble | 44.0% | 66.4% | 66.6% | 66.7% | 1024 / 0 / 1024 | 65.1% |
| Dirichlet | 83.2% | 86.9% | 99.8% | 100% | 1024 / 1024 / 1024 | 88.9% |
| Fixed | 68.3% | 99.4% | 99.1% | 99.9% | 1024 / 1021 / 1024 | 96.7% |
| Counts | 86.6% | 99.1% | 99.8% | 99.9% | 1024 / 1023 / 1022 | 97.8% |
| Shuffled Dirichlet | 0.2% | 33.2% | 33.2% | 33.3% | 1024 / 0 / 0 | 26.2% |

The original delayed reward worked in two runs. For example, plain
[seed 76853](https://wandb.ai/mvlasenko/robot-arm/runs/wrist-snellius-30751196)
completed 1,024/1,024 on another seed (415787) at 14m04s with the higher
solver limits. Ensemble seed 49201 pinched the sponge in 1,002/1,024
trials and never retrieved it. Dirichlet reached all 3,072 retrievals
without an explicit progress bonus. Fixed and decaying progress rewards
reached high success sooner at the ten-minute check and held on longer.
The three-trial difference at 30 minutes is too small to rank them.

**Does it matter where the uncertainty reward lands?** I also permuted
the Dirichlet bonuses across valid samples within each training rollout.
On the standard 256 evaluation starts (seed 7849), the aligned versions
retrieved 256, 256 and 256. The shuffled versions retrieved 256, 0 and
0. The last policy opened all 256 drawers but never pinched the sponge.
The shuffle preserves that rollout's reward histogram. Later training
data can diverge. This supports an effect of credit assignment on this
parent, while leaving the relative contributions of state coverage,
action choice and posterior uncertainty unresolved.

At 10/20 solver limits even successful policies sometimes hit an
iteration cap. Replaying the four unshuffled bonus conditions at 40/80 preserved
each final retrieval count with zero solver flags. Standard and raised
limits can disagree on individual starts and retention.

### Initial spread and correlated noise

These controls use the same global lift weights and delayed reward
without bonuses. The 30-minute columns give retrievals out of 1,024.
Scaling preserves the relative widths learned by the six motors.
Resetting gives every motor the same standard deviation. PPO continues
learning these parameters after initialization in either case.

| Initial exploration | ρ | 31951 | 49201 | 76853 |
|---|---:|---:|---:|---:|
| Reset to 0.16 | 0.9 | 0 | 0 | 0 |
| Reset to 0.32 | 0.9 | 0 | 0 | 1,024 |
| Imported | 0.9 | 0 | 0 | 1,022 |
| Imported ×1.7 | 0.9 | 1,024 | 0 | 1,022 |
| Imported ×1.7 | 0 | 0 | 0 | 0 |

On this lift parent I would keep correlation and scale the learned
widths. A wider reset helped one of three seeds. Neither setting alone
made delayed-only training reliable. The 31951 scaled run used a
different GPU model, so the extra successful seed is suggestive.

## Matched adaptive-spread comparison

These 30-minute H100 runs shared [lift parent 30749995](https://wandb.ai/mvlasenko/robot-arm/runs/wrist-snellius-30749995),
an hour of continuation after 30 minutes on the adaptive GRU. Imported spreads were multiplied by
1.5 with ρ = 0.9 and learning rate 0.00008 → 0.00003. The audit used
1,024 identical starts per policy, seed 638687. Initially the parent
opened 563 drawers and completed 13 retrievals. The early column averages
the last checkpoints within 15 minutes (840–845 s). The seed columns are
final retrieval counts. The last column requires a grasp at the deadline.

| Bonus | Early | 31951 | 49201 | 76853 | Final mean | Held at 20 s |
|---|---:|---:|---:|---:|---:|---:|
| None | 18.4% | 748 | 0 | 839 | 51.7% | 25.4% |
| Ensemble | 19.7% | 579 | 814 | 651 | 66.5% | 25.6% |
| Dirichlet | 20.7% | 447 | 855 | 703 | 65.3% | 28.9% |
| Counts | 46.1% | 834 | 910 | 832 | 83.9% | 28.0% |
| Fixed | 58.9% | 930 | 870 | 825 | 85.4% | 29.9% |

Both uncertainty estimates rescued seed 49201 and underperformed plain
PPO on the other two. Shuffling ensemble bonuses across valid samples
gave 75/1,024 on 49201, versus 814 aligned, suggesting assignment
mattered on that seed. Removing table costs alone gave 0/256 on the
standard evaluation. Fixed progress rewards were competitive with decay.
With just three seeds and one bonus scale, there is no clear advantage
for an uncertainty estimator over ordinary progress shaping.

## What happened without a lift checkpoint

After 30 minutes from scratch the default σ = 0.32 and ρ = 0.9 failed
on both seeds tested. The global, narrow (σ = 0.16) and independent
(ρ = 0) variants also failed on 31951. All five opened zero drawers
on the standard 256 starts, seed 7849. On seed 31951 the fixed and
decaying bonuses each produced 256 openings, Dirichlet 250 and ensemble
six. **None produced a single pinch.** Getting the drawer open was only
the first obstacle. The desktop scratch run also gave zero retrievals,
as did a transfer from the earlier approach-B lift with reset σ = 0.32.

## Run index

Open `outputs/drawer-study/index.html` for the interactive comparison,
bonus examples, lift probes and isolation runs. Rebuild the page locally
with `python -m research.drawer_report` using the saved study files.

The Snellius ledger for this study closed with **30h11m01s** of the
32 GPU-hours used. This includes allocation, training and evaluation
time on 57 training jobs and 19 audit jobs, excluding queue waits.
The local `outputs/drawer-study` directory contains a per-job index
(`jobs.csv`), results (`runs.json`), desktop audit records and an
interactive comparison (`index.html`). Weights and generated evidence
stay outside Git.

IDs in each three-seed row follow 31951, 49201, 76853. The [Slurm
wrapper](../snellius/train.sbatch) stores configs, commands, training
history, evaluation and weights in `outputs/policies/snellius-JOBID`.
The audit jobs store one JSON per checkpoint with the start fingerprint
and packed binary outcomes. The first plain global job used an A100,
as did the first scratch baseline and scratch global pilot. All other
completed jobs used H100s.

| Global lift 30749996 | Training jobs | Curve | Raised limits |
|---|---|---|---|
| Plain ×1.7 | 30750989, 30751193, 30751196 | 30751977 | 30751525 (two seeds) |
| Plain ×1 | 30751667, 30751686, 30751674 | 30752600 | |
| Independent ×1.7 | 30751764, 30751798, 30751782 | 30752602 | |
| Reset σ = 0.16 | 30752234, 30752297, 30752299 | 30752605 | |
| Reset σ = 0.32 | 30752243, 30752298, 30752311 | 30752904 | |
| Ensemble | 30752069, 30752076, 30752180 | 30752424 | 30752428 |
| Shuffled Dirichlet | 30752512, 30752513, 30752514 | 30753268 | |
| Dirichlet | [30752070](https://wandb.ai/mvlasenko/robot-arm/runs/wrist-snellius-30752070), [30752171](https://wandb.ai/mvlasenko/robot-arm/runs/wrist-snellius-30752171), [30752203](https://wandb.ai/mvlasenko/robot-arm/runs/wrist-snellius-30752203) | 30752421 | 30752423 |
| Counts | [30751689](https://wandb.ai/mvlasenko/robot-arm/runs/wrist-snellius-30751689), [30751668](https://wandb.ai/mvlasenko/robot-arm/runs/wrist-snellius-30751668), [30751720](https://wandb.ai/mvlasenko/robot-arm/runs/wrist-snellius-30751720) | 30751911 | 30752058 |
| Fixed | 30751950, 30751851, 30751951 | 30752205 | 30752206 |

| Adaptive lift 30749995 | Training jobs |
|---|---|
| Plain | 30751339, 30751009, 30751531 |
| Ensemble | 30751341, 30751010, 30751536 |
| Dirichlet | 30751542, 30751526, 30751623 |
| Counts | 30751366, 30751012, 30751540 |
| Fixed | 30751593, 30751200, 30751599 |
| Audits | 30751822, 30751799, 30751823 |

- Adaptive pilots on 49201 included the default learning rate (30750996),
  shuffled ensemble (30751207) and disabled table costs (30751209).
  Cross-checks on seed 415787 used jobs 30751337 and 30751525.
- Scratch jobs were 30750980 and 30750993 (default), 30750984 (global),
  30752020 (narrow), 30752021 (independent), 30751896 (fixed), 30751912
  (counts), 30751915 (ensemble) and 30751924 (Dirichlet). Pending A100
  jobs 30750990 and 30750991 were cancelled before start and replaced
  on H100.
- Within this study, jobs through 30750996 used `7ee0257`, then through
  30751012 `fdc5665`, 30751209 `68b3f57`, 30751366 `453b449` and 30751799
  `4f38ee6`. Later jobs used `ea3bee4`. Jobs 30750993, 30750996, 30751009,
  30751010 and 30751012 predate the H100 logger fix. Their training
  histories remain on the cluster.
