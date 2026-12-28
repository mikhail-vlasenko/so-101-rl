# What to test before moving language control into 3D

[Watch four paired replays](transfer/replay.html) · [Study protocol](transfer_protocol.md) · [Independent review and drop replays](transfer_review.md) · [Training runs](transfer/runs.csv) · [Per-command counts](transfer/commands.csv) · [Previous language study](language_goal_report.md)

**27 December follow-up.** This report preserves the original measurements at
`5aa0287`. See the [corrected rerun and harder wrist study](transfer_rerun.md)
for current evidence after the tray and sweep fixes.

## Decision

**Carry the structured instruction interface and disturbance tests into simulation first.** Keep item and destination selection separate inside a single wrist policy. Freeze those motor weights before testing a text reader. The most useful results from this study are the cases where a high score was misleading.

- **Language.** With one item–tray pairing withheld at a time, structured instructions achieved 98.7% delivery on fresh seeds. Direct MiniLM achieved 14.4% and direct BGE 88.7%. A separately trained BGE reader reached 94.6% on two new placement phrasings and misread one hold phrasing for both objects on every seed. [See why the short hold test hid it.](#a-hold-can-be-scored-as-a-success-while-the-policy-is-trying-to-place)
- **Recovery.** A clean policy with 96.8% placement success recovered none of 2,560 forced drops. Rehearsing disturbances and predicting geometry raised recovery to 96.5% on the color task. [Fresh omission models](#final-combined-test-on-new-seeds-and-layouts) recovered 97.3% with novel wording when the object dropped early in the lift. In a [later replay](transfer_review.md#recovery-depends-on-both-the-clock-and-the-phase) with 40 ticks from each drop, they recovered 99.9% of early drops and 57.0% of halfway drops. Delaying both feedback streams by one tick cut clean success from 99.8% to 52.0%. [Training for latency](#timing-follow-up) helped at a cost to drop recovery.
- **Vision.** A controller with almost perfect clean performance failed every delivery of an item when a small patch matched its color. Showing hidden tray positions also broke otherwise successful policies. [Check visibility and distractors before scaling.](#what-changed-when-the-camera-moved)

[First 3D comparison](#recommended-first-3d-comparison) · [Reproduction](#reproduction-and-data)

This was a local CPU experiment. It tested the interface between language, perception and continuous control on a new kinematic desk. It did not run MuJoCo, use the robot, change the wrist training stack or demonstrate transfer of weights. In particular, the desk did **not** reproduce the magnitude of the historical 3D far-object failure. Use these tests to decide what to measure in 3D. The percentages below are specific to the proxy.

## How to read the evidence

- One motor policy emits all four controls for every command. The expert supplies training labels only. Each omission starts from scratch and excludes the command from demonstrations, corrections and progress checks. No evaluation uses the expert. Sparse reward adaptation is reported separately.
- The main grid contains 440 development fits (seeds 11–15), 160 confirmation fits (81–85) and 80 integration fits (201–205, including 20 timing follow-ups). Five seeds per cell. Layout seeds are 606, 9031 and 19121 respectively. The [protocol](transfer_protocol.md) records which comparisons followed earlier observations. It is a working record of selection decisions.
- Tables use percentages unless a count is indicated. The ± value is sample standard deviation across training seeds. For tests spanning four omissions or multiple phrasings, first pool equal-sized cells **within** seed. Models trained with the same seed in different conditions and repeated layouts do not create additional independent seeds. Five seeds can reveal instability but give imprecise estimates of its frequency.
- Clean motor tests pair 128 layouts across instructions. Half put each item nearer. The color assignment is balanced independently. “All” requires all commands to succeed on the same start. “First” requires success with at most one closure attempt. Stress tests use 64 layouts per task in development and 128 in confirmation. Text readouts, joint stress and adaptation use 64. Changing the batch size generates a different layout bank even with the same seed.
- The primary clean readout uses the final update, deterministic actions and the canonical training form. Timeouts and wrong-object terminals count against the original denominator. Finished trajectories stay fixed for batching. Losses ignore subsequent padding. Interrupted worker processes were rerun from the same seed. No final checkpoint was selected on test performance.

## Does the proxy reproduce the 3D evidence?

The [historical 3D evaluation](multitask.md#does-the-instruction-change-the-action) used 480 shared starts and one seed for the full comparison. Shared vision solved 1 of 1,440 far commands. Selecting object features after vision solved 1,428 of 1,440. Here the shared wrist controller already solved 90.2% of far commands. The proxy supplies identified sites, removes joint reachability constraints and uses corrective imitation. These differences make item selection easier.

| Six trained commands, development | Success | Far | Placements | All six |
|---|---:|---:|---:|---:|
| Exact sites, late fusion | 57.1 ± 23.7 | 53.7 | 35.8 | 6.2 |
| Exact sites, dual readout | 99.8 ± 0.2 | 99.8 | 99.8 | 99.1 |
| Noisy sites, dual | 54.2 ± 24.4 | 53.8 | 31.5 | 12.2 |
| Fixed overhead RGB, dual | 97.2 ± 2.1 | 95.6 | 95.7 | 83.8 |
| Moving RGB, late fusion | 92.1 ± 9.2 | 90.2 | 88.1 | 61.9 |
| Moving RGB, object readout | 99.9 ± 0.1 | 100.0 | 99.9 | 99.7 |
| Moving RGB, FiLM | 100.0 ± 0.0 | 100.0 | 100.0 | 100.0 |
| Moving RGB, single query | 80.0 ± 44.7 | 80.0 | 80.0 | 80.0 |
| Moving RGB, dual | 100.0 ± 0.0 | 100.0 | 100.0 | 100.0 |
| Moving RGB, exact roles only | 98.2 ± 0.9 | 99.0 | 97.4 | 90.3 |

The moving dual controller succeeded on the first attempt in 99.7% of trials. Its clean results leave little room to rank architectures. The single query lost an entire seed. Always inspect the five individual runs in [runs.csv](transfer/runs.csv). Noisy coordinates add independent 4 mm Gaussian errors per axis and drop each site independently with probability 0.15 per tick. Their effect differs sharply from camera occlusion.

### Withhold one placement at a time

| Condition | Sponge left | Sponge right | Brick left | Brick right | Mean |
|---|---:|---:|---:|---:|---:|
| [Historical 3D, seed 241](multitask.md#can-familiar-objects-and-destinations-be-recombined) | 55.8 | 55.4 | 6.0 | 96.7 | 53.5 |
| Exact sites, dual | 28.3 | 39.7 | 26.2 | 59.7 | 38.5 ± 21.5 |
| Moving RGB, late | 13.4 | 1.1 | 4.2 | 23.8 | 10.6 ± 11.6 |
| Moving RGB, dual | 99.2 | 98.4 | 86.2 | 99.2 | 95.8 ± 7.3 |
| Exact sites visible in crop, dual | 98.8 | 95.6 | 85.3 | 99.8 | 94.9 ± 7.1 |
| Moving RGB, dual, confirmation | 98.3 | 98.9 | 98.9 | 98.6 | 98.7 ± 1.1 |

The same direction was hardest on average in three development comparisons. The fresh wrist models erased that ordering. Historical brick left reached halfway in 478/480 replays but covered the tray with the whole footprint in only 98. A related failure occurs here with exact sites. Across omissions, 91.3% grasped, 85.2% reached halfway, 86.2% entered the requested tray with the center, 51.1% cleared it with the full footprint and 38.5% finished. These are separate “ever happened” events. The thresholds can be crossed in different orders.

The outcome on familiar commands was 99.8% for the exact-site dual omission models. High training-task performance therefore says little about whether an arm will release a novel combination correctly. The [per-command table](transfer/commands.csv) keeps the near/far split and separate wrong-lift, displacement, retry and direction counts.

## What changed when the camera moved?

### Swap the sensor while holding the policy fixed

| Training observation, dual, withheld placements | Test exact | Test exact in crop | Test wrist RGB |
|---|---:|---:|---:|
| Exact | 38.5 | 17.7 | 28.2 |
| Exact in crop | 5.4 | 94.9 | 95.6 |
| Wrist RGB | 5.4 | 95.2 | 95.8 |

The crop control uses the same RGB detector to decide which sites are usable, then substitutes exact coordinates for their measured centroids. Restoring every site at inference reduced grasp success of the RGB policies from 100% to 31.8%. The learner can use which slots are missing as an approach or carry cue. Replacing the sensor creates an input distribution shift. The intervention does not establish exactly what the network computes.

On fresh omission models, wrist RGB scored 98.7%, exact sites in the crop 97.8% and all sites 12.4%. The [selective intervention](transfer/visibility.csv) held the remaining coordinates exact and crop-gated. Reveal every item and success was 83.4 ± 15.3%. Reveal every **tray** instead and success was 12.3 ± 12.6%. On RGB, a 20% narrower field yielded 98.4% and a 20% wider one 93.8%. Training with an independently sampled, calibrated width between 75% and 125% per trajectory yielded 97.0% at nominal width, 97.5% narrow, 93.0% wide and only 16.2% when hidden trays were restored. Randomizing width alone did little to address the dependency.

### A small patch breaks the targeted color

For the fresh color controller with rehearsal and geometry supervision, a two-pixel horizontal camera shift left placement success at 99.9%, a warm color cast at 96.3% and smoothed commands at 76.4 ± 16.6%. An artificial 4 × 4 patch at a fixed camera location cut the overall score in half. [Paired patch counts](transfer/patch.csv) isolate color from the loss of pixels.

| Same patch location | Sponge deliveries / 1,280 | Brick deliveries / 1,280 |
|---|---:|---:|
| Table color | 1,279 | 1,280 |
| Sponge color | **0** | 1,280 |
| Brick color | 1,279 | **0** |

The detector averages all pixels of a class, including disconnected regions. The policy still grasped 1,021 sponges with the yellow patch and 959 bricks with the blue patch. This failure is specific to the front end and the artificial overlay. A 3D test should distinguish instance confusion from occlusion with the same physical prop in different colors. [Other optical and action perturbations](transfer/probes.csv) include the end-to-end image models.

### The camera front end matters

On the eight-command color task, a small trainable image encoder supervised only by actions achieved 50.0% overall and **zero** completed placements. Adding training-only patch segmentation raised placement success to 34.2 ± 24.7%. The calibrated, separately trained RGB front end with the same dual GRU achieved 96.5 ± 3.0%. The two pipelines also differ in resolution, geometry, confidence representation and pretraining. This is an estimate of how much the front end can matter. It does not isolate the effect of mask supervision or establish a bound on a larger 3D CNN.

## Which language representation transfers?

### Direct conditioning on the wrist

| Withheld placement, canonical wording | Familiar commands | Grasp | Halfway | Success |
|---|---:|---:|---:|---:|
| Development, direct MiniLM | 99.9 | 100.0 | 12.9 | 2.4 ± 5.0 |
| Development, direct BGE | 98.2 | 99.7 | 92.3 | 78.2 ± 9.1 |
| Development, MiniLM with supervised role heads | 99.4 | 100.0 | 1.0 | 0.0 ± 0.0 |
| Confirmation, direct MiniLM | 99.9 | 100.0 | 22.6 | 14.4 ± 6.9 |
| Confirmation, direct BGE | 99.9 | 100.0 | 95.2 | 88.7 ± 8.9 |
| Confirmation, exact roles only | 99.1 | 100.0 | 98.3 | 98.3 ± 3.4 |
| Confirmation, structured dual | 100.0 | 99.6 | 99.1 | 98.7 ± 1.1 |

The problem was often where to go after grasping. On the fresh MiniLM omissions 57.0% crossed halfway in the opposite direction. On the exact-state development desk direct MiniLM and BGE finished 0.0% and 8.0% of omissions respectively. Sensor type and instruction encoding interact. A good text embedding cannot fix a motor policy that fails after transport.

I also [replayed both direct readers](transfer/direct.csv) on the **same 64 layouts** used by the separate reader below. With unfamiliar phrasing on the missing command, MiniLM scored 39.5 ± 14.8% and BGE 76.3 ± 12.7%. Across all three wording forms MiniLM had 104 wrong-object lifts in 3,840 withheld trials. BGE had zero. BGE solved 99.7% of familiar placements with new wording but only 12.7% of familiar holds under the centered criterion described below.

### Freeze the motor weights and change only the reader

Use three soft predictions for verb, item and destination. Only the verb and the two role-weighted spatial observations enter the motor network. The same policy handles all tasks. Train a reader on the five allowed commands with five phrasings each. Add examples such as “Put the sponge in the striped tray” and “Put the ball in the left tray.” Supervise the verb and known field, ignoring the other field. Neither example discloses the missing pairing. One extra context contributes 20 sentences. Twelve contribute 240. No additional physical demonstrations enter this comparison.

| Reader, fresh seeds | Contexts | Correct canonical / 20 | Canonical success | Correct new / 40 | New wording success |
|---|---:|---:|---:|---:|---:|
| Pooled MiniLM | 12 | 10 | 46.5 ± 6.1 | 18 | 42.5 ± 14.7 |
| MiniLM token attention | 12 | 14 | 67.0 ± 12.0 | 16 | 31.6 ± 11.9 |
| Learned word GRU | 12 | 20 | 84.0 ± 9.5 | 15 | 36.1 ± 11.4 |
| Bag of words | 12 | 20 | 95.2 ± 5.4 | 37 | 84.5 ± 9.5 |
| BGE | 0 | 0 | 0.0 ± 0.0 | 0 | 0.0 ± 0.0 |
| BGE | 1 | 19 | 79.3 ± 10.3 | 23 | 43.1 ± 8.3 |
| BGE | 12 | 20 | 97.5 ± 3.7 | 40 | 94.6 ± 5.9 |

“Correct” means the argmax of every required field was right. Soft probabilities still influence motion. The 40 cases are four omissions × two templates × five seeds, with just eight distinct new sentences. Each drives 64 physical starts. Target-first wording scored 96.1 ± 6.7% and the polite request scored 93.2 ± 5.5%. In development, BGE with twelve contexts scored 99.3% on both the canonical instruction and a different held-out template. [All decoder comparisons](transfer/parse.csv) include the weaker readers and smaller context counts.

The [count-matched follow-up](transfer/retention.csv) changed the interpretation. Repeating just the first context twelve times brought unseen wording to 88.5 ± 10.7%, compared with 43.1% using it once and 94.6% using twelve different contexts. The extra training weight and batch composition explain much of the improvement. Evidence for the extra value of variety is weaker. Using discrete argmax fields with twelve contexts gave 97.5 ± 3.7%, matching the exact-field score on these starts. Familiar placement success stayed at 98.5% with the soft interface.

### A hold can be scored as a success while the policy is trying to place

The twelve-context BGE reader interpreted **every** “Can you get the {item} off the table for me?” request as a placement. The original desk awarded 2,496/2,560 holds because carrying the object toward a tray often took six ticks above the lift threshold.

The [current direct task](../src/workbench/sort.py) already guards against this. In a [separate replay](transfer/sustain.csv) I required [15 ticks inside the 55 mm center corridor](../conf/recipe/direction.yaml), mapping lateral motion to desk X. The same erroneous phrasing scored **45/2,560** (1.8 ± 0.7%). In 85.4% of trials the policy released the object. Exact fields still scored 99.4 ± 0.7%. The second reserved wording, “Keep the {item} suspended between your fingers,” reached 91.0 ± 16.1%. The stricter replay retains the proxy's height threshold and simplified grip. Earlier hold rates use the original short definition except where the centered criterion is specified.

The partial examples added 240 placement labels and zero hold labels. I masked their verb loss in a [follow-up using four new wording pairs](transfer/verbs.csv). With the original loss the reader parsed all the new holds correctly, yet soft fields gave only 88.6 ± 5.5% sustained holds. Masking raised sustained holds to 96.6 ± 3.5% while reducing omitted-placement success from 88.8 ± 6.7% to 74.3 ± 19.2%. This is a trade-off. Evaluate the verb and the motion separately, including near-identical instructions with different endings. The tested text readers are unsuitable for unrestricted commands.

### Can the reader bind two exchangeable roles?

“Put the red cube left of the blue ball” and its reverse share the same bag of words. The separate [text-only study](transfer/language.csv) uses four colors, three shapes, all 132 ordered pairs of different items and two directions. Hold out 18 of 66 unordered pairs in both orders, leaving 192 training and 72 held assignments. Every test requires both colors, both shapes and the direction. The paired score requires the two sentences in a swap to **both** be right.

| Fresh wording and withheld pair | 5 training forms | 13 training forms | Both orders, 13 forms | Color alias, 13 forms |
|---|---:|---:|---:|---:|
| Pooled MiniLM | 37.0 ± 1.0 | 44.0 ± 2.1 | 12.6 | 3.3 |
| MiniLM with paraphrase contrast | 35.7 ± 0.6 | 47.5 ± 3.5 | 16.1 | 1.9 |
| Pooled BGE | 32.3 ± 4.5 | 44.9 ± 4.8 | 17.4 | 5.0 |
| MiniLM token attention | 38.7 ± 1.7 | 59.0 ± 3.7 | 31.8 | 1.1 |
| Learned word GRU | 43.3 ± 9.9 | 71.2 ± 5.1 | 58.6 | 5.0 |

The contrastive model also sees twice as many supervised examples per update. [Matching that count](transfer_review.md#simulator-and-evidence-checks) showed no consistent advantage for contrast.

The same four new forms test both training banks on fresh seeds. Aliases replace color names on **familiar pairs** with scarlet, azure, emerald and golden. In development, exact fields scored 100%, opaque sentence IDs 0.4% and a bag of words 11.1% on the combined split. Neither lexical control got any swapped pair jointly correct. The learned GRU solved held pairs with familiar syntax perfectly. The success of BGE on two nouns and two named sides does not justify open-ended reference-object instructions.

## Does the arm remember a tray or find it again?

For the color task the physical tray sides swap. Clean episodes allow another look as the hand rises. To isolate memory, show two opposite color arrangements and clamp the subsequent approach, pause, jaw feedback and successful lift to the same history. Score the first carry command at 82 mm when neither tray can be seen. The signed horizontal command must exceed 0.1 in **both** worlds. This counterfactual tests readout under a forced history. A second test removes all tray detections after frame zero during an ordinary closed-loop rollout. Some initial crops already clip a tray.

| Structured controller, development | Clean placement | Both correct at 0 ticks | Both correct at 24 ticks | Tray hidden after first frame |
|---|---:|---:|---:|---:|
| Feedforward | 94.8 | 0 | 0 | 0 |
| Four-frame stack | 97.6 | 0 | 0 | 0 |
| GRU | 96.5 | 0 | 0 | 0 |
| GRU with explicit map | 78.2 | 100 | 100 | 28.7 |
| GRU with initial overview | 99.6 | 54.7 | 40.0 | 0 |
| GRU with overview then occlusion | 40.7 | 100 | 100 | 0 |
| Causal transformer | 98.3 | 80.0 | 43.1 | 0 |
| Transformer with initial overview | 99.3 | 100 | 100 | 0 |
| Transformer with overview then occlusion | 94.3 | 100 | 100 | 1 / 2,560 |

The overview intervention starts half the training trajectories high and centered. The occluded variant also removes subsequent tray detections in those trajectories. The [paired recall table](transfer/recall.csv) has 64 pairs per development seed per pause. Some seeds chose one direction in both worlds. A zero paired score does not imply zero single-trial accuracy. The plain transformer at 24 ticks varied by 52.3 percentage points across seeds.

**Correct direction can coexist with failed delivery.** Under [persistent tray occlusion](transfer/hidden.csv), the transformer trained with overview and occlusion traveled halfway correctly on 2,485/2,560 trials and finished **one**. Remembering only tray positions explicitly reached 31.8 ± 19.7%. Letting the expert begin lowering as soon as the full footprint fit, in place of its usual 10 mm centering target, took that to 32.7 ± 23.8%. These tests support keeping a final visual alignment check.

The fresh rehearsal-plus-geometry GRU scored all 640 paired decisions correctly even after a 24-tick pause. Yet persistent occlusion yielded 1,690/2,560 correct halfway movements and zero finished placements. The scripted recall trajectory and the free rollout create different histories. A passing probe alone cannot establish usable closed-loop memory.

Single-frame control deserves a recovery baseline. Without explicit rehearsal the feedforward policy recovered 725/1,280 drops, compared with 44 for the stack, zero for the GRU and 162 for the transformer on the same development starts. The next comparison tests whether recurrent control can recover after training coverage changes.

## Can a single policy recover?

The perturbations separate a displaced object from a missed closure, a lost grasp and a changed target. These require different corrective actions. Stress rows pair each intervention with an undisturbed rollout on identical starts. [Counts](transfer/stress.csv) include previously solved starts lost, new wins gained and the actual number affected. Score slip recovery only after a successful pickup triggers the intervention. A policy that never lifts cannot demonstrate recovery.

All rows below use the eight-command wrist MiniLM role controller on fresh seeds. The geometry loss predicts item and tray offsets and whether the requested item is held. “Gated” begins with clean demonstrations, then introduces disruptions on learner trajectories after 80% success on 32 separate training layouts per placement. The gate opened after 3–10 rounds. The schedule changes the exposure count as well as timing.

| Training | Clean placement | Miss | Slip | Moved tray | Blank | Delay |
|---|---:|---:|---:|---:|---:|---:|
| Clean | 96.8 | 55.4 | 0.0 ± 0.0 | 80.0 | 80.9 | 86.6 |
| Geometry | 99.6 | 74.5 | 10.0 ± 18.4 | 98.8 | 90.2 | 96.1 |
| Rehearse disruptions | 97.0 | 97.0 | 90.0 ± 5.8 | 84.8 | 94.8 | 99.6 |
| Rehearse + geometry | 100.0 | 100.0 | **96.5 ± 1.2** | 99.6 | 92.5 | 97.9 |
| Gated | 96.8 | 96.6 | 89.3 ± 4.5 | 83.0 | 88.2 | 78.8 |
| Gated + geometry | 99.8 | 98.9 | 96.4 ± 2.0 | 98.6 | 98.3 | 91.7 |
| Rehearse + geometry + explicit map | 83.9 | 82.9 | 81.5 ± 34.6 | 83.5 | 83.7 | 94.1 |

The plain GRU recovered 0/2,560 drops. Rehearsal alone recovered 2,305/2,560. Rehearsal with geometry recovered **2,471/2,560** and the gated counterpart 2,469/2,560. Only the geometry-only row missed a trigger (257 recoveries in 2,559 affected starts). Table entries divide by all 2,560 starts. The explicit map lost one seed. Between the two strongest schedules, the gate improved blank-frame performance and was less reliable with delayed feedback. Introducing disturbances immediately is the simpler pilot.

For the [edge-start test](transfer/search.csv), place the wrist at X = ±175 mm and Z = 14 mm, with neither item visible. The rehearsal-plus-geometry controller detected the requested item in every placement, 97.4% by tick six, and finished 99.8 ± 0.3%. No wrong lifts or bystander movements over the threshold occurred in these starts. Suppress all subsequent item detections and success falls to 0%. The plain controller also found every item and finished 94.7%. Moving toward the center is a strong prior here. These observations establish dependence on later detections and leave purposeful viewpoint planning unproven.

### Does recovery survive an omitted command and new wording?

[Joint stress](transfer/joint.csv) pairs the BGE reader with its own exact-role ceiling on the same motor weights and 64 layouts per command. This deliberately reuses the two reserved prompts. The exact-role control is identical across the two prompts.

| Confirmation, no rehearsal | Exact roles | BGE, 12 contexts |
|---|---:|---:|
| Clean | 97.5 ± 3.7 | 94.6 ± 5.9 |
| Shift camera by two pixels | 93.0 ± 9.7 | 89.3 ± 12.6 |
| Six blank frames during approach | 68.5 ± 11.4 | 66.1 ± 11.0 |
| One tick of delayed motor feedback | 91.8 ± 6.1 | 90.0 ± 6.6 |
| Move destination | 87.8 ± 5.9 | 83.2 ± 9.2 |
| Force a drop | 4.1 ± 9.1 | 4.1 ± 8.9 |

The reader lost 73 clean placements and gained none relative to exact fields in 2,560 paired rollouts. In the slip test all 2,560 drops triggered. The reader recovered 104. Substituting exact fields lost three and gained three. No wrong-object lifts occurred in these joint tests.

### Final combined test on new seeds and layouts

Train 60 new wrist role controllers across seeds 201–205, all four alternative omissions and three training treatments. Keep the same two previously tested BGE phrasings and train the decoder again per seed and omission. These are fresh physical tests with a fixed wording bank. [Per-run integration rows](transfer/joint.csv) use the prefix `integration-`.

| Missing placement | Clean, BGE | Slip, exact roles | Slip, BGE | Blank, BGE | Delay, BGE |
|---|---:|---:|---:|---:|---:|
| Clean training | 96.6 ± 4.4 | 0.5 ± 1.2 | 0.5 ± 1.2 | 64.6 | 95.4 ± 1.8 |
| Rehearse disruptions | 96.3 ± 4.0 | 76.4 ± 3.5 | 73.5 ± 4.7 | 69.0 | 81.1 ± 17.7 |
| Rehearse + geometry | **99.8 ± 0.3** | 97.3 ± 1.1 | **97.3 ± 1.2** | 90.9 | **77.4 ± 26.7** |

The combined treatment recovered **2,491/2,560 actual drops** with BGE. These drops occur early in the lift. [Later drops](transfer_review.md#recovery-depends-on-both-the-clock-and-the-phase) were harder even after equalizing recovery time. Every seed exceeded 96% after pooling its four omissions. Rehearsal alone recovered 1,882/2,560 and clean training recovered 14/2,559 actual drops. The combined policy also solved 2,555/2,560 clean requests, 99.8% under the camera offset and 99.5% after the tray moved. No wrong-object lifts occurred across these joint tests.

**One tick of motor delay remains a problem.** BGE scores with the combined treatment ranged from 36.1% to 100% across training seeds. The exact-role mean was also low at 77.1%. Keep this test independent of drop recovery. The integration comparison added geometry only in the presence of disturbances, so it cannot estimate a standalone geometry effect on the omitted commands.

### Timing follow-up

Use a separate random stream to delay motor feedback and camera observations independently with probability 0.5 per stream per episode. Keep the last command current. Delayed images carry their capture-time projection. Initialize the delay buffers from the first observation. Repeat the 20 combined-treatment fits with exactly the same training seeds and omissions. Test the same two BGE phrasings. This [follow-up](transfer/timing.csv) addresses a weakness found on those evaluation layouts. It is exploratory.

| Test on withheld placements | Original | Randomized one-tick delays |
|---|---:|---:|
| Clean | 99.8 ± 0.3 | 94.8 ± 11.1 |
| Motor lag only | 77.4 ± 26.7 | 94.0 ± 11.4 |
| Camera lag only | 85.1 ± 7.1 | 91.0 ± 17.3 |
| Both streams one tick late | 52.0 ± 18.1 | **89.9 ± 19.3** |
| Both streams two ticks late | 1 / 2,560 | 260 / 2,560 |
| Forced drop, current feedback | 97.3 ± 1.2 | **77.1 ± 11.2** |
| Smoothed commands | 60.8 ± 26.9 | 29.3 ± 10.0 |

One tick is about 67 ms here. The randomized model improved when both streams were late by that amount. At two ticks both treatments performed poorly and the original had two wrong-object lifts. The randomized model lost clean success in two seeds (125 fewer wins for seed 202 and four fewer for seed 204) and lost recovery in all five. These results argue for measuring end-to-end timing and control response before choosing the distribution for training. They do not establish a universal latency threshold. The 120 overlapping control rows reproduce the earlier clean, slip and motor-delay counts exactly.

### Sparse recovery after imitation

Each of five six-command structured dual parents was copied into four [adaptation conditions](transfer/adapt.csv). Only the four placements trained here. Force a slip, give one terminal reward for strict success, and update the whole actor for 80 batches of 96 episodes. Use fixed diagonal noise, three clipped policy-gradient passes per batch and a per-tick batch baseline on undiscounted returns. The correlated variant uses the conditional likelihood with the candidate actor's preceding residual. BN-RND scores current observed slots and motor state with coefficient 0.04. Multiply its bonus by the positive part of 1 minus twice the mean success over the previous five batches. No milestone rewards or critic were used.

| Fresh parents, update 80 | Post-slip | Clean placement | Individual post-slip scores |
|---|---:|---:|---|
| Independent noise | 20.0 ± 44.7 | 100.0 | 0, 0, 0, 100, 0 |
| Independent + gated BN-RND | 32.3 ± 41.0 | 98.5 | 26.6, 0, 35.2, 100, 0 |
| Correlated, ρ = 0.70 | 19.8 ± 44.2 | 100.0 | 0, 0, 0, 98.8, 0 |
| Correlated + gated BN-RND | 34.3 ± 41.1 | 79.5 | 46.9, 0, 25.8, 98.8, 0 |

On development parents, gated independent exploration had raised mean recovery from 39.6% to 70.1%. That result weakened on fresh parents. Gating with independent noise found a training win in all five seeds, compared with one without the bonus. Only seed 84 exceeded 80% deterministic recovery in any confirmation condition. All final test runs encountered all 256 scheduled drops. Each condition encountered at least 37,920 of 38,400 training drops. The bottleneck was converting a visit into reliable recovery. Correlated exploration with the bonus also lost clean performance. This small post-imitation study uses a different optimizer, observation and task from the [earlier sparse desk](mini_workbench.md). It does not overturn that result.

## Method and scope

- **Desk.** At 15 Hz the actor commands bounded changes in X, Y, Z and aperture for up to 40 ticks. Full scale is 30, 30 and 22 mm and 0.41 of full jaw travel per tick. The sponge footprint is 60 × 40 mm and the brick 72 × 32 mm. Each has fixed yaw sampled within ±0.53 rad. Near/far centers are nominally 96 mm apart. Position, yaw, tray offsets, wrist start, lighting and background patches vary.
- **Contact.** An empty closure can grip within 17 mm laterally and at most 12 mm high. The loaded jaw stalls at 0.42. A grasp retains its lateral offset. Lifting the wrong item to 50 mm terminates the episode. Moving a bystander by at least 30 mm is logged separately. A low sweep can displace a loose object. This desk omits arm links, joint limits, perspective, contact forces, rotation during transport, rolling and compliance.
- **Success.** Holds require six ticks at or above 78 mm unless marked sustained. Touch requires two ticks low with open jaws. Placement requires lifting to 78 mm, carrying the entire rotated footprint above the requested interior at or above 24 mm on the same grasp, releasing inside at or below 52 mm, withdrawing to at least 65 mm and maintaining six settled ticks. The desk models settling by height and containment. [3D placement](../src/tasks/placement.py) also has contact, clearance, linear and angular speed checks, and resets carry when the center leaves. Keep those checks in 3D.
- **RGB.** A 32 × 32 orthographic view shows two objects, two trays, fingers and clutter. The square half-width is 75 mm plus 1.16 times wrist height in mm. The fixed view covers 436 mm. A quantized two-layer 1 × 1 CNN learns pixel classes from 512 separately generated training images. At inference a lookup table implements that classifier. A calibrated projection estimates centroids, discarding components at a crop edge or with fewer than two pixels. The actor receives relative XY and visibility, plus hand XYZ, jaw and previous command. The fixed slots and side split provide substantial prior knowledge. The separate joint pixel model uses 16 × 16 decimation, learned patch scores and a soft spatial average. Only training losses see mask labels.
- **Motion.** The late model concatenates all sites. Object-only pools the two object slots. Dual pools items and trays separately with language weights. FiLM scales and shifts sites. The single query includes motor feedback. The roles model passes the verb and selected positions without a sentence residual. The default recurrent core is a 64-unit GRU. Explicit memory stores last reported positions in desk coordinates, updates relative positions from wrist motion and multiplies confidence by 0.95 per unseen tick. Single-frame, four-frame stack and one-block, four-head causal attention are separate controls.
- **Training.** Use 768 perturbed demonstrations and 15 batches of 384 learner trajectories with expert corrections. On each learner tick the chance of using the expert action falls from 0.37 in the first learner round to zero by round six. Run 16 rounds of 100 AdamW steps with 48 sequences each, one demonstration minibatch in four after the initial round. Minimize live-tick action error. Optional losses supervise relative item and tray positions plus grip, pixel labels or instruction fields. No state labels, scripted phases or test-time fitting enter a wrist rollout. The teacher uses simulator state for corrections. This supplies far more information than sparse reinforcement learning.
- **Perturbations.** In rehearsal, half the episodes are assigned one of four equally likely events. At test, shift the item 44 mm on tick four, reject the first otherwise valid grasp, force a drop above 60 mm with a 22 mm lateral kick, or shift the requested tray 44 mm after lifting. Training uses 27 mm shifts and 13.5 mm kicks. Sensor checks blank the first six frames or frames 5–10 (zero-based), or delay arm position and jaw by one tick. The camera projection still uses the current hand pose. The inertia check smooths commands with weight 0.55 on the new action. These disturbances are synthetic.
- **Text.** Frozen MiniLM uses normalized mean pooling and BGE uses the normalized first token. The token variant learns four attention pools. Sentence examples and pinned model revisions live in [phrases.py](../mini_workbench/transfer/phrases.py) and [commands.py](../mini_workbench/transfer/commands.py). The word models use trainable lexical embeddings. Their vocabulary is indexed across the prompt bank, so words exclusive to held-out prompts have untrained vectors. The decoder has 10% dropout. The contrastive control pulls two phrasings of the same assignment together. All forms are synthetic English. No human instruction distribution was tested.

## Recommended first 3D comparison

Start in simulation with the [six-command study](../conf/recipe/combined.yaml) and its [four omission variants](../conf/recipe/composition.yaml). The question is whether the new interface improves held-out **delivery** while preserving existing instruction following.

1. **Establish a reference.** Start with the [current shared CNN](../src/policy/model.py#L104), direct instructions, 15-tick centered hold, wrong-object cutoff and contact-based placement. Pair each start across commands, across mean and sampled actions and across variants. Use the same 480 evaluation starts with balanced near/far order. Match active training steps, randomization exposure and checkpoint ancestry. Include seeds 241 and 107 for continuity and at least three additional seeds.
2. **Separate language from control.** Compare the shared CNN with the [historical object readout](multitask.md#six-commands-48-minutes), then add a destination readout. Keep supervision matched and retain a single continuous actor. Break out wrong lifts by requested object and distance. Start with exact instruction fields. Feed learned visual features to the actor and keep pose, contact and progress truth in the critic, auxiliaries and offline scorer. Exclude each withheld pairing from every training source, including gates and teacher or parent policies. After training, freeze the motor weights and test the text reader on identical starts. Change only actor inputs and keep the scored goal fixed. Include noun swaps, target-first wording, hold versus place minimal pairs, color aliases and independent human paraphrases.
3. **Test the recovery treatment.** Compare matched training with and without forced missed grasps, drops and movement of the requested object or tray. Use relative position and grip prediction as a separate factor. Vary drop phase from first lift through transport. Measure first attempts, regrasp and delivery both by episode deadline and within a fixed time after each actual disturbance. Keep independent and correlated exploration as separate trials if testing reward adaptation. The proxy does not establish that expert-corrected rehearsal transfers to PPO.
4. **Test timing and vision before scaling.** Measure capture-to-command latency and motor feedback age separately. Use an observation buffer for paired one- and two-tick delays because [Sort](../src/workbench/sort.py#L94) rejects the general latency settings. Evaluate the cost of latency training on drop recovery. Compare uninterrupted wrist RGB with a shifted lens, blank intervals, hand occlusion, a same-color distractor and delayed feedback. For color commands, include tray swaps with matched histories and prevent a second look on a subset. Report first movement, reacquisition, wrong lift, collateral movement, carry direction, whole-footprint clearance, release, withdrawal and settled success. Record each omission and training seed. A correct direction followed by poor clearance calls for an investigation of transport and contact. A wrong direction before reaching the rim calls for checking the reader and visual readout first.

Advance a candidate only if the paired comparison preserves familiar commands and improves the weak omissions and recoveries without increasing wrong-object lifts or collateral motion. Treat all of these as simulation experiments. The testbed provides no evidence for unrestricted language or policy execution on hardware.

## Reproduction and data

For the original study, run from the root of revision `5aa0287`. The current launcher writes the corrected comparison to `research/transfer_fixed/`. I used Python 3.12.16, CPU Torch 2.16.0+cu132, NumPy 2.5.5 and Pillow. Only the offline encoding steps require Transformers 4.57.3. Use those steps with internet access to fetch the pinned revisions, or append `--local` to each when the two model directories exist at `outputs/minilm/` and `outputs/transfer/bge/`. My local setup used the parent checkout's virtual environment and added `outputs/encoder` to `PYTHONPATH` only for those three steps.

```bash
python -m mini_workbench.transfer.phrases
python -m mini_workbench.transfer.parse --cache
python -m mini_workbench.transfer.verbs --cache
python -m mini_workbench.transfer --workers 6
python -m pytest -q tests/mini_workbench
```

The 680 motor training runs are separate from 90 text-only fits, repeated caption decoder fits and 30 short reward adaptation runs. The [launcher](../mini_workbench/transfer/__main__.py) runs the blocks, evaluates the saved actors and rebuilds the checked-in counts and replay. Add `--resume` only within the same revision and cache. Raw checkpoints and feature caches stay in ignored `outputs/transfer/`. For a smaller run use `python -m mini_workbench.transfer.camera`, then `python -m mini_workbench.transfer.runs ladder --workers 4` and `python -m mini_workbench.transfer.checks ladder --workers 4`. The structured ladder needs no language downloads.

- [runs.csv](transfer/runs.csv) has one row per trained motor network. Use `run` to join [commands.csv](transfer/commands.csv), [stress.csv](transfer/stress.csv), [recall.csv](transfer/recall.csv), [hidden.csv](transfer/hidden.csv), [probes.csv](transfer/probes.csv), [visibility.csv](transfer/visibility.csv), [search.csv](transfer/search.csv), [retention.csv](transfer/retention.csv), [sustain.csv](transfer/sustain.csv), [verbs.csv](transfer/verbs.csv) and [joint.csv](transfer/joint.csv). Divide counts by `n` or the named denominator. In runs, divide `joint` by `layouts`. The `start` field gives the first disruption round, with −1 for none. `held_n=0` means no omission test. Exclude tray movement on non-placement commands from recovery estimates. See the [simulator audit](transfer_review.md#simulator-and-evidence-checks) for this and the grasp-distance defect. Most tables store raw counts to support reanalysis.
- [parse.csv](transfer/parse.csv) links by `parent`. The reader labels in [retention.csv](transfer/retention.csv) are repeated per layout for comparison with physical wins. In [verbs.csv](transfer/verbs.csv) divide the language counts by `commands`. Form indices belong to each module's wording bank. [language.csv](transfer/language.csv) is text only, with denominator `n/2` for `both_orders`.
- [adapt.csv](transfer/adapt.csv) groups by seed, bonus and correlation. The parents are `ladder-02` and `confirm-00`. The update-zero rows are the unchanged parents. `first_win=0` means no training win yet. `triggered` is cumulative training exposure, while `affected` is the number of test drops at that checkpoint.
