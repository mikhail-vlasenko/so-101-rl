# Can the arm do what it understood?

27 December 2026 · [Execution comparison](#main-comparison) · [Practice](#how-much-motor-practice-helps) · [24 physical goals](#what-counts-as-a-different-task) · [Requests](everyday/requests.csv) · [Reproduction](../mini_workbench/everyday/__init__.py)

> These results and the linked CSVs use the training and stress tests at `e6f4c88`. The current everyday workflow removes injected disturbances and visual clutter and writes separate outputs. See the [clean capacity and completion study](language_capacity_report.md) for the follow-up.

**On fresh scenes the new controller completed 79.6% of requests the reader decoded correctly, up from 69.1% at the same training budget.** For omitted tray placements the reader was already perfect. Execution rose from 40.5% to 73.8% with zero wrong lifts. The largest gain came from holding the item above a specified tray without releasing it, up from 16.4% to 74.3% on missing combinations.

**Keep the small reader and start 3D testing with the combined controller plus focus.** It separates what the wrist should look for from the movement it should reuse. Retain the unreflected motion comparison because mirroring a Cartesian desk need not work on an articulated arm. Keep completion advisory. Gripping low, adapting to shifted trays and choosing which of two named objects to move still need work.

We trained 280 new policies and rescored 20 earlier policies on a local CPU. These are simulated physical outcomes from the kinematic 2.5D desk. We did not run MuJoCo, control the SO-101 or collect human commands. The study measures generalization to omitted combinations of familiar actions, objects and sides. It does not establish execution of an entirely new action without demonstrations.

## Fresh execution check

[Paired outcomes](everyday/execution/confirm.csv) · [Seed totals](everyday/execution/seeds.csv) · [Controller code](../mini_workbench/everyday/execution.py)

Both actors use the exact same reader, 4,800 updates, 32×32 wrist observations and motor feedback. The new actor reuses a movement across different objects and mirrored directions. A separate weighted average of familiar training vectors guides visual attention. Neither the intended task ID nor a predicted class is passed to the actor. Each percentage below counts success by tick 40 across five seeds. “Omitted” means that object and side were excluded together from all three directional actions.

| Fresh ordinary requests | Extended Queries + skip | Combined + focus | Focus still successful at tick 40 |
|---|---:|---:|---:|
| All 61,440 starts | 68.3 ± 5.0 | **79.2 ± 1.5** | 76.1 |
| Reader correct, 60,704 starts | 69.1 ± 5.1 | **79.6 ± 1.5** | 76.5 |
| Place in tray, practiced | 87.2 | 89.2 | 89.2 |
| Place in tray, omitted | 40.5 ± 13.0 | **73.8 ± 12.3** | 73.8 |
| Suspend above tray, practiced | 77.8 | 82.7 | 76.0 |
| Suspend above tray, omitted | 16.4 ± 11.6 | **74.3 ± 15.9** | 68.6 |
| Put beside other object, practiced | 48.6 | 64.2 | 64.2 |
| Put beside other object, omitted | 5.3 ± 4.6 | **44.0 ± 8.0** | 44.0 |
| Hold up | 94.9 | 99.2 | 99.1 |
| Hover | 97.1 | 100.0 | 100.0 |
| Touch | 100.0 | 100.0 | 99.8 |
| Grip on table | 42.7 | 46.5 | **22.6** |
| Lift and put back | 70.5 | 82.0 | 82.0 |
| Bring to front | 62.8 | 71.8 | 71.8 |

- **The gain survived pairing.** Among correctly decoded trials, focus won 11,607 starts the baseline missed and lost 5,257 the baseline won. Across all starts it improved every seed. On 2,560 omitted placement trials it gained 1,036 deliveries and lost 184, a paired improvement of 33.3 ± 16.7 percentage points. The smallest seed gain was 5.9 points.
- **Most of the placement improvement came after pickup.** Correct lifts rose from 98.4% to 100%, full tray containment from 52.7% to 83.6%, and valid release from 42.7% to 75.3%. The arm reached the destination more often and was more likely to release within bounds.
- **Wrong lifts fell from 731 to 70.** All 70 remaining errors occurred on omitted relative placements, all on requests the diagnostic classifier misread. Even when it read those requests correctly, physical success was only 44.5%. With the same combined actor and ordinary smoothing, there were 784 wrong lifts on that slice. Changing retrieval for visual attention matters.
- **Grip stability regressed.** Only 22.6% of low grips still satisfied the task at tick 40 versus 24.5% for extended. In 53.5% of requests the arm lifted past the low-grip limit before succeeding. A temporary hold can overstate useful control.

## What could fail in 3D

[Paired contrasts](everyday/execution/pairs.csv) · [Interventions](everyday/execution/stress.csv) · [Forced drops](everyday/execution/slip.csv)

1. **Position dependence.** Shifting both trays 35 mm right on the fresh banks reduced omitted placement from 73.8% to 66.8% and suspended carry from 74.3% to **34.9%**. A controller can use the image for pickup and still rely on the familiar tray location during transport. The arm’s asymmetric reach, camera projection and joint limits also make exact reflection questionable. Test the symmetry in calibrated Cartesian observations and targets before applying it to an arm.
2. **Confusing the requested ending.** On the main paired banks, requiring success at tick 40 for both commands from the same start raised carry versus deposit from 49.5% to 65.5%, left versus right placement from 57.3% to 73.9%, and both relative sides from 12.8% to 43.7%. Grip versus lift fell from 23.0% to 21.8%. Every hover versus touch pair passed with focus.
3. **Misleading pixels and recovery.** On the main omitted tray trials, feeding the wrong object request while keeping the original judge gave zero deliveries and 2,560 wrong lifts. Flipping only the requested side left 1.5% success. Continuous darkness left 1.8%, six black frames 71.5%, a table-colored patch 75.1%, a sponge-colored patch 63.8% and a brick-colored patch 66.2%. Rejecting the first grasp gave 74.4%, and shifting the target tray at lift gave 63.2%. After forced halfway slips only 6.6% of all starts finished by tick 40 versus 8.2% for extended. Allowing 40 ticks from actual slip recovered 1,144/2,188 exposed trials versus 218/1,444. Exposure differs because more focus trials reached halfway.
4. **Completion is still advisory.** The first three consecutive readings above 0.90 were physically valid in 32,717/34,921 fresh focus signals (93.7%), covering 67.3% of physical wins. For omitted suspended carries only 228 of 1,901 wins received a valid signal. On omitted placements 266 of 1,914 signals were invalid. Automatic chaining would risk both early handoffs and long waits.

## Reusing movements across objects and directions

[Controller](../mini_workbench/everyday/execution.py) · [Training runs](everyday/execution/runs.csv) · [Matched rollouts](everyday/execution/commands.csv) · [Fresh confirmation](everyday/execution/confirm.csv) · [Per-seed counts](everyday/execution/seeds.csv)

We froze the exact BGE-small readers from extended, kept 4,800 motor updates, used the same 21 supported tasks per fit and trained 60 more actors from scratch. All received only the dense 24-vector, wrist RGB, quantized hand and jaw feedback and the previous command. We changed how the actor uses that vector. The usual four learned spatial queries, GRU and direct goal connections remain.

| Actor | What guides attention | Which examples should share a motor goal? |
|---|---|---|
| Extended | Original vector | Original vector for every request |
| Motion | Original vector | Same action and side across objects |
| Frame | Direction-independent projection | Same action and object across sides |
| Combined | Original vector | Same action across both objects and both sides |

A 24→64→24 network learns each grouping before motor training. We fit cosine similarity to one for matching pairs and zero otherwise, weighting matches ninefold. We freeze this projection after 320 updates. The labels define similarity during training. There is no decoded task ID or ground-truth side at runtime.

Frame and combined learn a signed lateral coordinate by ridge regression on the supported vectors. A score below −0.5 triggers a horizontal reflection of the sampled wrist image, hand X and previous lateral command. The actor therefore practices both directions in one frame. We reverse the output's lateral sign and restore geometry and segmentation supervision to camera coordinates. This is an explicit symmetry assumption and a binary frame decision. It does not add a single demonstration of an omitted request.

We also tested inference changes with the same final weights. **Smooth** uses continuous attention over all 420 supported motor vectors, with weights proportional to exp(32 × cosine similarity). **Metric** uses the motion weights with similarity learned directly from the original vector by ridge regression on the fraction of action and side attributes shared with each example. **Focus** uses combined with smoothing, then applies a second continuous retrieval to the visual queries using similarities trained on shared action and object. Direction still comes from the original vector. No additional motor updates or test examples enter these memories. The approach depends on supervision for which movements should be equivalent. It can still select a very specific familiar example.

These are exploratory comparisons. We added combined after seeing the separate approaches, then tested the two learned similarities after inspecting preliminary results. We report all final weights. For a separate execution check we froze the designs and used two new 64-scene banks (617831 and 895003), paired by request and scene. We additionally moved **both trays 35 mm right** from the first frame in matching tray trials. This changes the relation to the arm's center while preserving the relative tray order. The sentence frames, training seeds and omissions remain shared. The independent scorer continues through tick 40. Reader accuracy and physical success refer to the exact same utterance in each trial. Filtering by the diagnostic reader prediction happens after rollout.

### Main comparison

All policies below use the same wide small free reader, with fixed offline accuracy of 98.8% over ordinary requests. Numbers are physical success rates. Each “writers” placement is for an omitted combination. “At 40” checks all 24 goals at the deadline.

| Actor and retrieval | All | At 40 | Omitted tray delivery | Wrong lifts on those trials | Writers, delivery |
|---|---:|---:|---:|---:|---:|
| Extended baseline | 68.4 ± 5.0 | 65.7 | 42.5 ± 13.4 | 8 | 24.8 |
| Motion | 62.0 ± 4.2 | 59.2 | 19.9 ± 13.5 | 3 | 11.1 |
| Motion + smooth | 67.6 ± 5.0 | 64.3 | 48.2 ± 24.3 | 7 | 34.7 |
| Motion + metric | 70.3 ± 5.0 | 66.7 | 59.0 ± 24.9 | 10 | 54.2 |
| Frame | 62.2 ± 1.7 | 59.6 | 17.7 ± 18.2 | 230 | 18.7 |
| Frame + smooth | 65.8 ± 2.4 | 63.4 | 21.1 ± 17.7 | 748 | 18.1 |
| Combined | 70.8 ± 1.2 | 68.0 | 43.9 ± 10.3 | 0 | 39.7 |
| Combined + smooth | 76.4 ± 1.7 | 73.2 | 59.4 ± 17.5 | 0 | 54.2 |
| **Combined + focus** | **79.1 ± 1.4** | **75.9** | **74.1 ± 13.2** | **0** | **66.0** |

**It matters which signal reaches attention.** Removing direction everywhere made some actors lift the other object. Smoothing that representation amplified the errors. Keeping the original vector for the visual queries avoided wrong lifts on omitted tray trials for combined. Reusing familiar movement vectors then helped the arm finish. With those same motor weights, changing only the queries to favor requests with the same action and object added 375 deliveries in 2,560 omitted placements. Focus had 0 wrong lifts on the 620 selected writer placement trials too.

The best wide actor remains below the narrower historical actor’s 79.4% on ordinary omitted placements. Its 66.0% on the selected writers is close to the historical 62.7% given the seed variability. The historical actor cannot perform the full comparison across nine actions.

## Which bottleneck changed?

[Timing and scope](everyday/runs.csv) · [Offline predictions](everyday/language.csv) · [Physical trials](everyday/commands.csv) · [Goal substitutions](everyday/analogy.csv)

**Simple vocabulary is enough for the tray task.** Both sizes of the free reader were perfect on the 160 ordinary omitted-placement classifications across the 20 wide fits. A fit contributes eight distinct phrasings. The actors often missed even with the literal request. The table shows percentages for placements. “Known” uses the three practiced combinations. All other columns refer to the fourth combination. “Writers” uses 620 trials from 62 separately written placement requests. The two synthetic sentence banks differ in size and content.

| Training | Read exact | Known | Omitted, ordinary | Literal | Writers | Wrong lifts, ordinary / 2,560 |
|---|---:|---:|---:|---:|---:|---:|
| Historical skip | — | 92.5 | 79.4 ± 6.4 | 81.1 | 62.7 | 32 |
| Core small free | 100 | 72.6 | 11.6 ± 8.1 | 13.0 | 9.8 | 39 |
| Core small anchor | 91.2 | 77.4 | 19.5 ± 13.0 | 18.0 | 19.5 | 236 |
| Core base free | 100 | 75.6 | 16.7 ± 14.6 | 16.1 | 15.6 | 7 |
| Core base anchor | 78.8 | 82.7 | 31.0 ± 31.2 | 29.4 | 31.6 | 433 |
| Wide small free | 100 | 67.1 | 18.0 ± 10.7 | 17.9 | 13.1 | 1 |
| Wide small anchor | 99.4 | 60.9 | 18.9 ± 12.0 | 18.6 | 13.7 | 0 |
| Wide base free | 100 | 69.9 | 7.7 ± 7.7 | 9.7 | 4.7 | 3 |
| Wide base anchor | 100 | 64.3 | 22.3 ± 10.4 | 24.7 | 14.8 | 0 |
| Rotate small free | 98.8 | 67.3 | 19.1 ± 11.5 | 23.2 | 14.2 | 0 |
| Rotate base free | 100 | 71.6 | 16.0 ± 8.2 | 18.0 | 13.2 | 0 |
| Extended small free | 100 | 87.9 | 42.5 ± 13.4 | 48.8 | 24.8 | 8 |

- **Rotating the missing combinations changed the error.** With the small reader, 714 starts traveled at least halfway in the wrong direction under linked omissions. That fell to five with rotated omissions. Yet the arm only released the requested object on about 30% of rotated trials. Learning the side in other actions did little for the final deposit.
- **Composing the correct goal helped little on the main comparison.** As a privileged diagnostic, replace the omitted request with the normalized sum of two adjacent trained directions minus the opposite corner, using normalized mean projections for each supported task. For sponge-left use sponge-right plus brick-left minus brick-right. This gave 17.2% versus 18.0% for wide small free, and 43.9% versus 42.5% at triple practice. For wide base anchor, supplying the ideal target itself gave 18.0% versus 22.3%. These tests require knowing the intended command. They do not establish an upper bound.
- **Two nouns in the same sentence still cause trouble.** On omitted relative placements, wide small free identified the moved object in 71.2% of ordinary requests. Wide base free scored 13.1%. Both decoded the action and side perfectly. On the selected writers across all shared tasks the larger model scored 89.8% versus 86.3%. The best choice depends on the request distribution. The execution comparisons use BGE-small throughout.

## How much motor practice helps

[Matched replay counters](everyday/progress.csv) · [Paired requests](everyday/pairs.csv)

Comparing the same wide small free reader at 1,600 and 4,800 updates, mean success across the 24 tasks rose from **43.7 ± 3.6% to 68.4 ± 5.0%**. The gains on omitted tray placements were +24.5 ± 11.8 percentage points and positive in every seed. Practice mattered much more for some action endings than for others.

| Action on ordinary requests | 1,600 updates | 4,800 updates | Still true at tick 40, 4,800 updates |
|---|---:|---:|---:|
| Hold | 93.3 | 94.9 | 94.4 |
| Touch | 98.9 | 100.0 | 99.9 |
| Hover | 95.5 | 97.1 | 97.1 |
| Grip without lifting | 10.8 | 42.9 | 24.3 |
| Return | 3.9 | 70.4 | 70.4 |
| Front edge | 22.5 | 62.7 | 62.7 |
| Place, practiced / omitted | 67.1 / 18.0 | 87.9 / 42.5 | 87.9 / 42.5 |
| Suspend over tray, practiced / omitted | 57.9 / 4.7 | 78.3 / 17.1 | 70.7 / 14.1 |
| Beside, practiced / omitted | 0.7 / 0.0 | 47.3 / 5.1 | 47.2 / 5.1 |

Even at triple practice the arm grasped the requested object on 99.6% of low-grip requests but raised it past the limit before success on 56.6%. For returns, the main change was opening the jaw after the lift. Release rose from 8.0% to 79.6%. On omitted tray placements the arm lifted the requested item in 98.3% of trials, reached full containment in 53.9%, made an accepted release in 44.0% and finished in 42.5%. Each event counts once per trial and retries can contribute. Increasing the size of the sentence encoder alone cannot fix a missed withdrawal or an unstable grip.

## What counts as a different task

[Requests](everyday/requests.csv) · [Task rules](../mini_workbench/everyday/task.py) · [Teacher checks](everyday/teacher.csv)

Both the sponge and the brick can be the target of every action. Three actions also take a side. That gives **24 physical requests across nine actions**. The first three rows are the eight single goals from the previous desk. The remaining six rows add 16 goals. All use the same two objects, neutral trays and hand-relative RGB crop. There are no markers for the virtual destinations.

| Example | Physical success |
|---|---|
| Lift the sponge. | Keep it at least 78 mm high within the central ±55 mm lateral band for 15 ticks. |
| Put the brick in the left tray. | Lift, carry the full footprint inside, release low, settle and withdraw. |
| Tap the brick. | Open hand within 16 mm of its center and at most 9 mm high for two ticks. Closing through the grasp threshold fails. |
| Hover over the sponge. | Open hand 38–62 mm above it for six ticks, within 16 mm of center. Contact with either item fails. |
| Grip the brick on the table. | Keep a loaded grip at or below 12 mm for six ticks. Raising a held item above 15 mm fails. Horizontal drift is unconstrained. |
| Hold the sponge over the right tray. | Maintain the full footprint inside at height ≥78 mm for six ticks. Releasing the target fails. |
| Lift the brick and put it back. | Deposit within 16 mm of its starting point. Leaving it untouched earns nothing. |
| Bring the sponge to the front edge. | Deposit near the middle of the front edge, within 28 mm laterally and 8 mm in depth of the target. |
| Put the brick to the left of the sponge. | Deposit 96 mm to its left within 15 mm per axis. Moving the reference over 8 mm fails. |

Each deposit requires a lift, transport into the target, release at ≤52 mm, then six ticks resting in bounds with the hand at least 65 mm high. We used the desk's discrete contact model. A privileged teacher completed all 6,144 clean trials on 256 additional scenes, so every outcome is reachable. That check says nothing about observability from the wrist. The fixed front destination permits a coordinate shortcut. The adjacent placement has a moving reference across scenes, but only one possible other object. “Put it back” is a single familiar request with several motor phases. No test of arbitrary instruction sequences is implied.

## Experimental design

[Training runs](everyday/runs.csv) · [Per-seed counts](everyday/seeds.csv) · [Commands](everyday/commands.csv) · [Language](everyday/language.csv) · [Reproduction and fields](../mini_workbench/everyday/__init__.py)

- **English.** We authored 32 frames per action and expanded them across objects and sides. Training uses 14 short, five conversational and one simple contrast per supported task. Test uses eight ordinary frames, three conversational and one contrast. The literal check uses the first candidate training frame for an omitted task. All 768 expanded sentences are distinct after normalization. Frames can be close paraphrases. Every primary request uses an explicit object name. This is a synthetic benchmark.
- **Independent wording.** We also used 133 requests from the earlier six test writers on the eight shared tasks. We filtered for explicit nouns, a side and container on placements, 4–14 words, no reserved aliases, no tagged shorthand, negations, corrections, verbose or figurative constructions, and no normalized overlap with the 768. This is a selected slice of previously examined synthetic data. It does not measure new human speakers or the six new actions.
- **Omissions.** Five training seeds (201–205) each omit sponge-left, sponge-right, brick-left and brick-right in separate fits. Core trains seven tasks. Wide trains 21 and removes the same object-side binding for tray placement, suspended carry and relative placement. Rotate leaves the tray omission unchanged but drops the other object on that side for carry and the opposite side for that object for relative placement. This makes the absent placement binding available in both other actions while preserving the number of tasks.
- **Readers.** Freeze BGE-small or BGE-base English v1.5. Center the normalized CLS vectors using training data and learn a normalized linear projection to 24 dimensions. Free uses cross-entropy on valid combinations of action, item and side plus a loss matching pairwise attribute overlap. Omitted classes remain possible negatives. Anchor adds a cosine loss toward a normalized sum of orthogonal action, signed item and signed direction vectors, with zero side for neutral requests. Fit each reader for 320 updates, then freeze it. Only the continuous vector enters Queries + skip. The classifier is solely a diagnostic at test time.
- **Practice.** The standard comparison crosses two task sets, two embedders and two losses for 160 actors. Each gets 16 rounds of 100 corrective imitation updates, matching the earlier training recipe. Wide gets about a third as many samples per task. We added two exploratory controls after seeing early weak results. Rotate tests both free readers (40 actors). Extended repeats wide small free with 48 rounds (20 actors), stretching the learning-rate schedule and keeping the initial demonstration pool fixed. This matches expected update exposure per task to core, with more on-policy collections. No test-based checkpoint selection.
- **Reference.** We reran 20 frozen BGE-small skip actors from the [earlier study](language_followup_report.md) on identical starts. They trained on a different task mix, including two chains, and 240 candidate expressions per task. Four of the 64 ordinary shared texts occur in their training bank, all taps. No ordinary placement or selected speaker text overlaps. This comparison changes multiple factors.
- **Scoring.** Two fresh banks (52391, 92723) supply 128 starts per task per fit, paired across instructions and treatments. Each ordinary frame gets eight starts per bank, each secondary frame gets 16. Each selected speaker text gets one start per bank per eligible fit. We count physical success by tick 40 independently of policy outputs, and separately at tick 40 after continued motion. We pool counts over omissions and banks within seed, then report percentages across five seeds with sample SD where shown. Each wide treatment has 61,440 ordinary rollouts, including 2,560 omitted tray placements. The same layouts recur across seeds. Variability describes fitting, with no estimate of population uncertainty over speakers or scenes.

**Integrity checks.** We caught a side-indexing error during the first anchor fits, discarded those weights and scores, then retrained the affected variants. We rebuilt all 220 initial reader fits and checked exact weight agreement. The core goal-substitution diagnostic initially included two out-of-scope goals. We reran all 80 core diagnostics with only the omitted placement and verified its counts were unchanged. We checked the new actor variants against saved scores, replayed both practice budgets, verified complete paired grids and ran 291 workbench tests. The local project virtual environment supplied the dependencies because Conda was unavailable.
