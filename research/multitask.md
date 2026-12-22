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

Both use the same goal-independent visual encoders. With
`lift.sort.object_readout=true`, a linear layer produces a vector for each
known object. The subject selects one vector. The shared GRU, controller
and geometry predictor use that vector, with no other subject input.
Direction and verb stay explicit. This changes parameter count and routing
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
Use [the recipe guide](../training.md#workbench-direct-instructions) and
`python -m research.instructions RUN_DIR ...` to validate the saved metrics.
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
