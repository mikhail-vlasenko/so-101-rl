# Dense language goals and completion on the wrist desk

27 December 2026 · [Eight interactive replays](language_followup/replay.html) · [Per-seed results](language_followup/seeds.csv) · [Run manifest](language_followup/runs.csv) · [Earlier contact study](transfer_rerun.md)

**Start 3D with four learned spatial queries, a frozen linear 24-D goal before the GRU and a direct goal connection to both heads. Keep completion advisory.** This actor delivered 2,089/2,560 withheld placements with zero wrong lifts on a simple instruction. Changing only the wording gave 1,029 deliveries and 352 wrong lifts. No dense architecture preserved zero wrong lifts across reserved phrasings. Practicing placement from an already loaded grip raised clean, confirmed handoffs from 0% to 14.0%.

These are local CPU corrective-imitation experiments on a kinematic desk. We trained 300 primary actors plus 20 exploratory handoff actors. Each treatment has five independent training seeds × four omissions. We used final weights after 16 × 100 updates with matched sampling streams. No held-out checkpoint selection, MuJoCo, hardware or remote compute.

## What scaling the sentence bank bought

[Sentence bank](language_followup/sentences.csv) · [Text probes](language_followup/probes.csv) · [Equal-budget wording comparison](language_followup/variety.csv)

Each fit omits one whole item–side pairing. The other 13 intents contribute 2, 24 or 240 examples each. The main bank contains 3,360 training and 896 test sentences. The four reserved sentence frames per family have four contexts and four word sets. One set uses unseen words such as *scrubber*, *cuboid* and *receptacle*. These are synthetic variations. The 896 sentences share substantial structure.

Exact offline accuracy requires the final verb, item, destination including none, and prerequisite flag. The raw row uses a diagnostic linear classifier on centered, normalized 384-D BGE-small-en-v1.5 features. The raw motor policy never sees that classifier. The learned linear and 64-hidden-unit MLP encoders combine attribute classification with matching pairwise cosine similarities to annotation overlap. Only a normalized 24-vector crosses into the dense motor policy.

| Offline reader | 26 sentences | 312 | 3,120 | Held pairing at 3,120 | Known aliases | Unseen words |
|---|---:|---:|---:|---:|---:|---:|
| Raw BGE + classifier | 40.4% | 69.4% | 69.4% | 88.9% | 79.0% | 33.9% |
| Linear | 33.3% | 58.3% | 58.9% | 74.8% | 66.3% | 30.7% |
| MLP | 41.9% | 67.3% | 71.7% | 65.5% | 84.7% | 33.2% |

Most gains came by 312 sentences. With 3,120, the MLP decoded the destination in 100% of the *scarlet/azure* slice of the red/blue bin requests. This was a language-only test because the physical trays look identical. The known alias column uses the foam/block set. The MLP still classified 20.7% of plain holds as placements and 0.2% of side placements as holds. All three readers missed “Can you get the sponge off the table for me?” in all 20 full-data fits each.

**More ways to ask helped more than padding the same requests.** In an exploratory offline control, 12 original and [48 additional action frames](../mini_workbench/followup/frames.txt) per family replaced 12 frames × five prefaces at the same budget. On 672 additional reserved sentences, MLP hold accuracy rose from 66.5% to 75.6% and overall accuracy from 76.7% to 77.7%. Linear hold accuracy rose from 49.4% to 65.9%. On the original sponge question the MLP went from 0 to 10 correct fits out of 20. Vocabulary changed too. All motor fits below use the original bank.

## What reached the tray

[Commands](language_followup/commands.csv) · [Word groups](language_followup/lexicon.csv) · [Near and far](language_followup/distance.csv) · [Architecture](../mini_workbench/followup/policy.py)

Both columns for the omitted pairing use the same 64 starts on each of layout seeds 19121 and 37609. Literal repeats “Put the sponge in the left tray” or its counterpart. Reserved distributes all 64 held-out phrasings for that intent over the starts. Each cell pools the four omissions and two banks within each seed. ± is the sample SD across five seeds. Other tasks use reserved wording. Per treatment there are 5,120 starts each for holds, touches and two-step requests, plus 7,680 familiar placements and 2,560 omitted placements. The two-step command requires touching the other object for two ticks before holding the named one centered for 15 ticks.

| Goal with four generic queries | Centered hold | Familiar placement | Touch | Two-step | Omitted literal | Omitted reserved | Wrong lifts, reserved |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raw BGE, policy learns projection | 59.5% | 77.9% | 81.4% | 0% | 54.9% | **46.2 ± 11.7%** | 448 |
| Linear, 26 | 11.7% | 23.4% | 37.1% | 3.2% | 70.9% | 7.9 ± 6.6% | 888 |
| Linear, 312 | 55.2% | 55.8% | 73.9% | 3.0% | 73.6% | 33.6 ± 10.4% | 175 |
| Linear, 3,120 | 45.1% | 65.4% | 75.3% | 0.7% | 72.1% | 35.9 ± 2.5% | 347 |
| Linear, lightly tuned | 45.0% | 62.1% | 75.6% | 1.9% | 73.3% | 34.9 ± 7.1% | 357 |
| MLP, 3,120 | 62.5% | 73.0% | 84.1% | 2.6% | 51.2% | 20.9 ± 11.9% | 436 |
| MLP, lightly tuned | 64.9% | 73.6% | 83.2% | 5.8% | 57.5% | 21.1 ± 10.3% | 431 |
| Linear reader → projected slots | <0.1% | 80.4% | 68.4% | 0% | 49.0% | 39.2 ± 14.6% | 387 |

Tuning used 3% of the motor learning rate. The linear gain from 312 to 3,120 sentences on the omitted pairing was just 2.3 ± 8.7 percentage points paired, with more wrong lifts. Even the strongest two-step result was 295/5,120. Dense goals let the actor distinguish the instructions, but learning the order remains difficult. The frozen linear policy completed the prerequisite in 1,145 starts and finished just 34.

**Two structured references matter.** With the original role-specific readout adapted to the ten-task study, the linear parser scored 42.9% on reserved omissions with 328 wrong lifts. The skip actor came within 2.7 points on average, with a paired SD of 18.7 points. Perfect final triples scored 53.5% with zero wrong lifts. Projecting the two-step request to its final triple gives the *same* input as a plain hold. The role-specific actor made zero successful holds even with perfect fields. This collision makes it a poor ceiling.

We therefore [replayed the previous 20 six-command RGB actors](language_followup/reference.csv) on these same starts. They delivered 88.1% with perfect fields and zero wrong lifts. Using the new linear reader gave 72.6% and 332 wrong lifts, and the MLP gave 57.1% and 510. Their perfect-field hold score was 100%. Their narrower task set, motor inputs and training targets differ. The dense study left a substantial gap to these six-command actors.

## Where to inject the goal

All rows below use the same frozen linear probe, moving 32² wrist frames with 16² decimation, coarsened motor feedback, a 64-unit GRU and matched segmentation and geometry losses. The CNN learns four anonymous maps. Queries mix those maps from the goal, proprioception and previous hidden state. Cross-attention instead reads the 8×8 grid. FiLM modulates the first visual layer. Every actor gets the goal before recurrence. Skip also feeds it to motor and completion heads. Full reads completion from state, visual summary, proprioception and goal.

| Fusion | Literal wins | Literal wrong | Reserved wins | Reserved wrong | Median fit |
|---|---:|---:|---:|---:|---:|
| Late concatenation | 20.0% | 42 | 6.0 ± 5.8% | 267 | 81 s |
| FiLM | 81.1% | 0 | 41.0 ± 7.0% | 406 | 85 s |
| Grid cross-attention | 56.1% | 15 | 24.3 ± 13.1% | 256 | 121 s |
| Queries | 72.1% | 2 | 35.9 ± 2.5% | 347 | 86 s |
| Queries + skip | **81.6%** | **0** | 40.2 ± 5.8% | 352 | 89 s |
| Queries + full | 74.0% | 0 | 35.3 ± 8.7% | 337 | 88 s |
| Queries + both | 69.6% | 0 | 35.2 ± 8.6% | 271 | 88 s |

Raw BGE led on reserved delivery with 448 wrong lifts and made 289 wrong lifts even on literal requests. Queries plus skip beat late fusion on all five seeds by 34.2 ± 1.2 points paired. FiLM's 0.8 ± 7.8 point lead over skip changed sign across seeds. Skip made fewer wrong lifts and handled the colored patches better. Skip scored 33.9% near and 46.5% far, with 188 and 164 wrong lifts respectively. On the skip actor, previously unseen words accounted for **286 of 352 wrong lifts** on only a quarter of starts. Delivery on that slice fell to 12.7%, versus 54.2% on known aliases. For the frozen MLP, unseen words accounted for 435 of 436 wrong lifts.

### Paired stress tests

[Interventions](language_followup/controls.csv) and [drop deadlines](language_followup/deadlines.csv) use 2,560 reserved omitted starts per treatment. Patches cover the same 4×4 region. The final column allows 40 ticks after an actual halfway slip by tick 40. Exposure depends on the actor reaching the trigger.

| Policy | Dark | Blank six ticks | Table patch | Sponge patch | Brick patch | Reject grasp | Shift tray | Halfway recovery |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Queries | 0.3% | 22.4% | 35.5% | 32.4% | 34.3% | 27.4% | 27.5% | 391/1,181 |
| Queries + skip | 0.4% | 29.3% | 41.1% | 37.1% | 34.0% | 31.9% | 32.3% | 428/1,255 |
| FiLM | 0.3% | 30.3% | 41.9% | 32.5% | 31.4% | 35.7% | 31.6% | 565/1,513 |

Skip recovered 1,002/1,878 early slips and 787/1,794 after 12 mm travel at equal time. On halfway-slip trials, only 235/2,560 starts succeeded by episode tick 40, including any starts without exposure. Changing only the actor's noun produced 2,277 wrong lifts and 9 true deliveries. Flipping only its side produced 1,934 opposite carries and zero deliveries. The physical judge always kept the original instruction.

## Can the controller declare success?

**Keep `p_done` diagnostic.** We trained the scalar head with binary cross-entropy against the current sustained condition before each action. Rollouts continued through success and failure. The first three consecutive readings above 0.90 triggered a simulated handoff only in evaluation. The [calibration bins](language_followup/calibration.csv) include observations 0–40 across 25,600 clean reserved episodes per treatment. FPR is per negative observation. Precision scores truth at the first signal. Coverage divides valid first signals by physical wins. ECE averages ten-bin absolute calibration error over seeds.

| Readout on queries | FPR | Brier | ECE | Signal precision | Coverage |
|---|---:|---:|---:|---:|---:|
| Hidden only | 7.62% | .0858 | 7.84% | 68.9% | 72.6% |
| Hidden + goal, motor skip too | 6.45% | .0797 | 6.64% | 67.4% | 61.7% |
| Full | 6.93% | .0853 | 7.41% | 67.0% | 62.7% |
| Full + motor skip | 7.45% | .0885 | 7.61% | 67.3% | 63.5% |

With skip, the highest bin averaged 97.6% confidence against 70.4% actual completion. Of 11,041 signals, 3,135 came before any success and 465 after success had already lapsed. In [overlapping negative phases](language_followup/phases.csv), skip fired during 0/13,778 ascents, 19/8,445 carries, 300/1,996 wrong grasps, 407/1,303 grounded rim overhangs, 0/8,117 falls and 1/6,125 settling exposures. Feeding a hold instead of the scored placement gave false signals while loaded in 959/1,940 exposed episodes. Feeding placement instead of hold gave 721/1,760 after release.

Physical stability depended on the task. The base queries lost 10/5,937 successful placements within eight ticks, with zero re-grasps. They lost 1,127/3,856 successful touches and grasped an object afterward in 705. The [replay](language_followup/replay.html) pairs a valid stop with a 5 mm overhang that produces the same stop tick.

### Chaining a hold and a placement

[Handoffs](language_followup/chaining.csv) preserve the grip, offset, hand, objects and previous action. Each prompt gets 40 ticks. Clean requires a valid first signal, delivery without losing the load, and eight stable ticks. Confirmed also requires a valid second signal. Every row starts from 2,560 hold requests.

| Linear queries | Valid switch | Dropped after switch | Delivered | Clean | Confirmed |
|---|---:|---:|---:|---:|---:|
| Reset memory | 1,083 | 1,082 | 470 | 0 | 0 |
| Keep memory | 1,083 | 303 | 234 | 211 | 86 |
| Rehearse loaded starts, reset | 1,015 | 406 | 583 | 537 | **359** |
| Rehearse loaded starts, keep | 1,015 | 236 | 476 | 476 | 255 |

Even switching at true hold completion and resetting memory lost the load in 1,210/1,211 baseline handoffs. The exploratory treatment started a quarter of placement examples already gripping the requested object at the same update budget. Confirmed reset chains rose from 0% to 14.0%, improving in all five seeds. A [third layout bank](language_followup/handoff.csv) gave 2/1,280 versus 166/1,280. Wording was reused. This intervention still left most chains unsuccessful and raised literal wrong lifts from 2 to 35.

## First Warp comparison

Compare the proposed query + skip actor with FiLM, raw BGE queries and the existing structured reference. First isolate selection on six commands with fixed sensors and dynamics. Match starts, training steps and supervision. Keep the scorer independent of language predictions. Record wrong lifts for literal and unfamiliar wording separately, then introduce loaded starts and test whether a second instruction can retain the grip. Log completion without terminating PPO. The proxy omits arm kinematics, compliant contact and real clutter.

[Reproduction commands and CSV definitions](../mini_workbench/followup/__init__.py) · [Offline BGE setup](transfer_report.md#reproduction-and-data) · [Earlier review](transfer_review.md). This run used the parent virtual environment, local BGE snapshot and CPU workers. Caches and weights stay under ignored outputs.
