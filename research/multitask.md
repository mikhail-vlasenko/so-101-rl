# Direct instructions · 21 December 2026

**One policy can reliably switch between six commands. An instruction it
never saw is a harder test.** On the same 480 starts, one network solved
all six commands on 464. When we trained separate networks on five commands
and asked for the sixth, the result depended on the missing combination.

## Simpler controls

Separate seed-241 policies trained from scratch establish the two component
skills. With one sponge and two identical trays, `direction` solved 1,145
of 1,152 trials, including all three commands on 377 of 384 starts
(14.5M active steps). With two objects, a single left tray and the object
readout, `selection` solved 1,896 of 1,920 trials, including all four
commands on 459 of 480 starts (18M steps). There were no wrong-object
lifts in that evaluation. Both used revision `89620c7`.

## Does the instruction change the action?

Every command gets the same evaluation starts, 240 with the sponge nearer
and 240 with the brick nearer. Each replay resets the GRU and physics.
The actor sees wrist RGB, motor state and six bits for verb, object and
direction. A placement must include a grasp over the tray, release, withdrawal
and six settled ticks. Raising the other object to 50 mm ends the trial.

| All six trained, seed 241 | Near target / 1,440 | Far target / 1,440 | All six / 480 | Wrong object / 2,880 |
|---|---:|---:|---:|---:|
| [Shared features and explicit subject bits](https://wandb.ai/mvlasenko/robot-arm/runs/wrist-local-objects-shared-241) | 1,397 | 1 | 0 | 1,438 |
| [Select object features after vision](https://wandb.ai/mvlasenko/robot-arm/runs/wrist-local-objects-readout-241) | 1,434 | 1,428 | 464 | 0 |

Both used the same goal-independent visual encoders. The historical
object readout produced a vector for each known object. The subject
selected one vector for the shared GRU, controller and geometry predictor.
Direction and verb stayed explicit. This changed parameter count and routing
together. One seed cannot isolate the effect of either change.

## Can familiar objects and destinations be recombined?

Train from scratch on both holds and three placements. The fourth placement
is absent from sampling, progress gates and checkpoint ancestry. The object
and side are each familiar. These trials test a new pairing within the
same scene distribution. They do not test novel objects, hidden goals or search.

| Omitted placement | Seed | Seen placements / 1,440 | Omitted / 480 | Sampled omitted / 480 | All six / 480 |
|---|---:|---:|---:|---:|---:|
| Brick left | 241 | 1,428 | 29 | 33 | 29 |
| Brick right | 107 | 1,429 | 409 | 392 | 396 |
| Brick right | 241 | 1,423 | 464 | 457 | 443 |
| Sponge left | 107 | 1,430 | 131 | 164 | 129 |
| Sponge left | 241 | 1,425 | 268 | 250 | 261 |
| Sponge right | 241 | 1,405 | 266 | 275 | 254 |

The fully trained object readout at seed 241 scored 478 and 479 on brick
left and right, 472 and 475 on sponge left and right. With the matching
instruction withheld, sponge results were similar across sides but brick
results differed by 435 wins. Only one seed covers all four omissions.
The 2,880 trials per policy reuse 480 starts under six commands.

## What failed?

[Separate replay counts](multitask_placements.csv) use the same seed and mean
actions. GPU contact trajectories vary slightly between replays. Compare
events within a row. These diagnostics never change the official scores.

- **Instruction following, seed 241.** Across four policies, each tested
  on its own omission, 1,904 of 1,920 trials carried the requested object
  at least halfway toward the requested tray. None crossed halfway toward
  the opposite tray in an unsupported grasp. This diagnostic tests direction,
  not successful release. On brick left only 98 of 480 ever got the entire
  brick above the destination while gripped, despite 478 crossing halfway.
- **Sponge left, seed 107.** Of 354 replay timeouts, 264 carried the center
  over the tray and left the whole sponge settled inside. The official rule
  also requires the entire footprint over the tray while still gripped.
  Another failure mode was holding on at the deadline in 83 timeouts.
- **Sponge left, seed 241.** Of 212 timeouts, 202 ended with the center inside
  and floor contact but a corner outside the usable tray. The center carry
  check recovered zero wins.
- **Disturbance.** A correct delivery can move the other object. For the
  brick-right omission at seed 241, 325 of 1,886 successful placements displaced
  the other object at least 30 mm horizontally, including 323 of 939 near-target
  wins. This fell to 43 of 1,838 at seed 107 and 4 of 1,905 for all commands
  trained at seed 241. Displacement is measured over active ticks and can be
  transient. It is separate from the wrong-object lift penalty.

## Reproduction

[The local counts](multitask.csv) include W&B links, trainer wall seconds,
actual active steps and solver-limit counts. No flagged trials were removed.
Use the historical revisions listed below to reproduce these two-encoder
runs. The [current recipes](../training.md#workbench-direct-instructions)
use one CNN. Run `python -m research.instructions RUN_DIR ...` to validate
the saved metrics.
For the comparison above use `recipe=combined` or `recipe=composition`,
`lift.total_steps=21100000`, the indicated `lift.seed` and
`lift.sort.holdout` for composition. The readout is enabled for every
composition run. Evaluate `final.pt` with seed 7849. The holdout runs
started from identical weights within each seed. The two architectures
use different weights. All runs used task pose variation alone with fixed
sensors and dynamics. Local GPU sharing makes throughput comparisons unreliable.

The readout and both sponge-left runs and brick-right 241 used `5971cc7`.
The shared baseline and brick-right 107 used `e46bc6a`, which exposes
support and release for replay without changing reward. The brick-left
and sponge-right runs used `89620c7` and `cda43af` with the same training
code. The replay audit is at `89620c7`.

## Snellius A100 check

[Completed job metrics, revisions, elapsed GPU seconds and run links](multitask_snellius.csv)
are separate from the local step-matched comparison. Seed 241, final
checkpoint, same starts. The three combined runs each used 48 minutes of
training time. Their numbers of active steps differ.

| Method | Active steps | Trials won / 2,880 | All six / 480 | Wrong object |
|---|---:|---:|---:|---:|
| Shared, both orders | 21.1M | 1,381 | 0 | 1,436 |
| Shared, fixed order then swaps | 25.8M | 2,099 | 194 | 702 |
| Object readout, both orders | 23.2M | 2,842 | 446 | 0 |

The fixed-order curriculum improved the baseline but still failed on
roughly half the sponge trials. With the object readout, all 38 misses
were timeouts. This repeats the local result on another GPU at the same
training seed. The shared one-tray control scored 955/1,920. A separate
shared model trained without brick right scored 153/480 on that pairing,
with only 63/480 under sampled actions.

### A100 holdouts checked on 23 December

With the same 48-minute budget, the object readout improved unseen brick
right from 153 to 372 wins. It still struggled on unseen sponge left.
Each row uses a separate seed-241 policy trained on five commands.
The lift and delivery counts refer to the omitted instruction only.

| Omitted placement | Seen placements / 1,440 | Lift / 480 | Delivery / 480 | Sampled delivery / 480 |
|---|---:|---:|---:|---:|
| [Brick right](https://wandb.ai/mvlasenko/robot-arm/runs/wrist-snellius-30770328) | 1,390 | 477 | 372 | 350 |
| [Sponge left](https://wandb.ai/mvlasenko/robot-arm/runs/wrist-snellius-30770329) | 1,413 | 469 | 50 | 46 |

The all-command A100 policy scored 479 and 467 on those same placements.
Both holdouts scored below their local seed-241 counterparts (464 and 268).
The A100 runs used a time limit and the local runs used a step limit, so
these comparisons cannot isolate the effect of GPU type.

## Single CNN on A100

The [twelve runs](one_cnn.csv) used revision `f75e9e7`, seed 241, evaluation
seed 7849 and one A100 each. The GRU received one complete goal vector every
tick along with 128 visual features and 24 motor values. Segmentation used
visible masks only during training. Counts below use final mean actions.
All trials are included, even those with solver warnings.

### Ten commands, 60 minutes

Each command had 480 starts. The curriculum removed unrelated loose objects
for the first 20% of training, then increased the share of full scenes to
100% by halfway. All evaluations used full scenes. The arm and object starts
were paired across commands. Each requested device started at its opposite
endpoint. The final column counts starts where the policy succeeded on every command
in separate episodes.

| Training | GRU layers | Masks | Object wins / 2,880 | Device wins / 1,920 | Overall | All ten / 480 |
|---|---:|---|---:|---:|---:|---:|
| Direct | 1 | No | 365 | 1,907 | 47.3% | 0 |
| Direct | 1 | Yes | 1,248 | 1,919 | 66.0% | 0 |
| Direct | 2 | No | 343 | 1,914 | 47.0% | 0 |
| Direct | 2 | Yes | 794 | 1,920 | 56.5% | 0 |
| Curriculum | 1 | No | 862 | 1,920 | 58.0% | 0 |
| Curriculum | 1 | Yes | 1,218 | 1,920 | 65.4% | 0 |
| Curriculum | 2 | No | 1,219 | 1,920 | 65.4% | 0 |
| Curriculum | 2 | Yes | 2,116 | 1,919 | 84.1% | 209 |

The [best run](https://wandb.ai/mvlasenko/robot-arm/runs/wrist-snellius-30822466)
solved 699/720 sponge trials with the sponge nearer the base and 1/720
with it farther away. Brick results were 707/720 near and 709/720 far.
Of 765 failures, 734 were wrong-object lifts, including 723 on sponge
commands. In the last two five-minute training windows, mean wrong-object
rates were 15.02% and 14.92% while overall success rose from 81.52% to
82.59%. The eight runs have one seed each. Depth helped most in the
curriculum with masks and hurt under direct training with masks.

### Six commands, 48 minutes

The [previous object readout](multitask_snellius.csv) and the new models
used the same training time and evaluation protocol. The actor, goal routing
and auxiliary supervision changed together. The ten-command scene also
changed tray positions and arm starts, so the two suites cannot isolate
the effect of task diversity.

| Policy | All trained / 2,880 | All six / 480 | Unseen brick right / 480 | Unseen sponge left / 480 |
|---|---:|---:|---:|---:|
| Previous readout | 2,842 | 446 | 372 | 50 |
| Single CNN, 1 layer | 2,802 | 419 | 121 | 54 |
| Single CNN, 2 layers | 2,666 | 321 | Unmeasured | Unmeasured |

Each holdout column uses a separate policy trained on five commands. The
new one-layer policy lifted the wrong object on 250 brick-right trials
and 241 sponge-left trials, compared with 1 and 2 respectively for the
previous readout. The new failures extended to familiar commands for the
same object. With brick right withheld, the policy solved zero of the
720 near-brick trials across hold, left and right. With sponge left
withheld, it solved zero of the 720 far-sponge trials.
