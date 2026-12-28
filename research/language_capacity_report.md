# How much do capacity, practice and a second Done check buy us?

28 December 2026 · [Interactive network and replay](mini_workbench_explainer.html#architecture) · [Learning curves](#had-training-plateaued) · [Done](#can-we-trust-the-first-done-signal) · [Protocol](#what-changed-in-training) · [Reproduction](../mini_workbench/everyday/__init__.py)

**The controller benefited from more capacity.** On the clean 2.5D desk, widening the controller and vision network raised success from 68.8% to 75.8% at equal practice. The larger model still completed only 18.5% of requests for combinations excluded from training. This study uses dense language conditioning throughout, with no left/right mirroring, label-based action routing or nearest-example lookup.

**For this desk I would budget about 6,400 updates and record Done alongside an independent success check.** Five runs showed little sustained gain after that point. A verifier reduced false stops by 83% on fresh scenes, but it also missed many successes. The results support testing a wider controller and recording the first Done signal in 3D. They do not establish a training budget for PPO or justify automatic task transitions on hardware.

## Did removing disturbances help?

We rescored the [20 previous actors](everyday_capacity/prior.csv) on exactly the same clean starts as the new small actors. Physical success moved from 68.4 ± 5.0% to 68.8 ± 1.7%, a paired change of +0.5 ± 5.4 percentage points using unrounded counts. Correct first stops per start rose from 46.2% to 51.7%. Omitted success fell from 20.8% to 14.6% (−6.1 ± 7.9 points). The comparison changes the training conditions together. It gives little evidence of a large average gain from removing disturbances and cannot isolate the effect of any one augmentation.

## Which part of the network mattered?

[Training times](everyday_capacity/runs.csv) · [Per seed](everyday_capacity/seeds.csv) · [Per task](everyday_capacity/commands.csv) · [Paired requests](everyday_capacity/pairs.csv)

The first two columns identify controller width and visual query count. All rows use the same 16×16 pixel samples. Win means the judge saw success at least once. End means success persisted or recurred at the deadline. The last six columns use the 4,800-update weights. Rates are percentages.

| Width | Queries | Parameters | Win at 1,600 | Win at 4,800 | End | Practiced | Omitted | Valid stop / start | Wrong lifts |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 4 | 50,962 | 35.0 | 68.8 ± 1.7 | 65.0 | 76.6 | 14.6 | 51.7 | 644 |
| 128 | 4 | 180,914 | 43.6 | 72.7 ± 3.6 | 69.5 | 80.3 | 19.1 | 60.5 | 729 |
| 64 | 8 | 57,238 | 36.7 | 66.3 ± 4.6 | 62.5 | 73.8 | 14.2 | 51.5 | 729 |
| 128 | 8 | 191,414 | 45.1 | 75.8 ± 3.7 | 72.5 | 84.0 | 18.5 | 63.2 | 993 |

Widening the controller improved all five seeds at each vision width. Widening vision alone gave −2.5 ± 5.7 points with the smaller controller and +3.1 ± 5.4 with the larger one. This leaves the effect of pixel resolution open. The largest model gained +7.0 ± 4.6 points over the smallest, with individual gains of 12.9, 6.2, 9.9, 0.9 and 5.0 points. Episodes with wrong lifts rose from 644 to 993 per 61,440 starts.

- For a low grip, success rose from 50.3% to 76.0% and success at the deadline rose from 29.5% to 56.1%.
- Placement beside the other object rose from 49.0% to 68.3% on practiced combinations. Omitted combinations barely changed, from 2.7% to 2.8%.
- On omitted tray placements the smallest and largest models achieved 32.8% and 36.6%. Suspended carry rose from 8.5% to 16.1%. Across all omissions the gain was +3.8 ± 6.1 points. The 128-unit controller with four queries was competitive here.

**Wall time per policy.** On one local CPU thread the small model took 54 seconds at 1,600 updates or 2 minutes 46 seconds at 4,800 in isolated runs with cached embeddings. Scoring added roughly seven seconds. In the parallel sweep of 80 fits, median training times at 4,800 updates were 250, 380, 322 and 457 seconds in table order. Those timings include contention with other workers. Each fit covers one seed and one omission choice.

## Had training plateaued?

**The five runs were still learning at 4,800 updates. Returns diminished around 6,400.** The largest jump near the cutoff was 66.5% to 75.1% from 4,400 to 4,800. Every run improved in that interval. At 9,600 the net change from 4,800 was +2.4 ± 5.2 points, with gains in three of five runs. The improvement came from familiar requests. Omitted success fell by 3.2 ± 2.8 points.

![Learning curves across five clean desk runs](everyday_capacity/learning_curve.png)

| Updates | Physical win | Practiced | Omitted | Valid stop / start | False stop / start | Stop precision |
|---:|---:|---:|---:|---:|---:|---:|
| 1,600 | 43.5 | 49.4 | 2.1 | 34.6 | 13.5 | 72.0 |
| 4,400 | 66.5 | 74.3 | 11.7 | 57.2 | 9.8 | 85.4 |
| 4,800 | 75.1 | 84.0 | 12.7 | 62.1 | 8.4 | 88.1 |
| 6,400 | 78.4 | 87.6 | 14.2 | 71.9 | 11.3 | 86.4 |
| 8,000 | 77.9 | 87.0 | 13.9 | 71.4 | 12.3 | 85.3 |
| 9,600 | 77.5 | 87.2 | 9.5 | 73.5 | 13.9 | 84.1 |

The original completion head signaled more often with additional practice. At 4,800 it made 9,546 correct stops and 1,285 false stops. At 9,600 those counts were 11,289 and 2,141 on the same 15,360 starts. The improvement in valid stops comes with a substantial cost in false signals.

[Curves](everyday_capacity/curves.csv) use the 128-unit, eight-query policy and one omission per seed, cycling 2, 3, 4, 5, 2. The smaller subset happened to have particularly weak omitted results. Compare each point with its own 4,800 baseline. We replayed the exact first 48 rounds and continued the same AdamW state, dynamic corrections and demo pool with the final learning rate of 0.000125. Counts matched the capacity study at both overlapping checkpoints. We retained 15 measurements per run. This tests low-rate continuation, leaving longer annealing schedules and restarts untested.

## Can we trust the first Done signal?

**Use the verifier for logging first.** On the 61,440 fresh ordinary starts, requiring both the actor and a risk-sensitive verifier to agree cut false signals from 5,416 to 930. Of the remaining 930, 507 came from the three omitted combinations per fit, just one eighth of starts. Even high overall precision can hide a systematic error on a new request.

[First-stop results](everyday_capacity/completion/decision.csv) use the same frozen large actors at 4,800 updates, with two new scene banks. A stop requires three consecutive frames above 0.90. Valid, false and timeout rates divide by **all starts** and sum to 100% before rounding. Precision divides by **signals issued**. Treating timeout as failure, the valid column is the actual success rate when only Done can end an episode successfully.

| Stop rule | Valid / start | False / start | Timeout | Precision | Practiced precision | Omitted precision |
|---|---:|---:|---:|---:|---:|---:|
| Original actor | 63.6 ± 4.9 | 8.82 | 27.54 | 87.8 | 91.4 | 35.7 |
| Extra MLP | 56.6 ± 6.8 | 3.55 | 39.81 | 94.1 | 97.3 | 36.3 |
| Risk-sensitive MLP | 47.9 ± 5.9 | 1.67 | 50.43 | 96.6 | 98.5 | 45.0 |
| Actor and risk MLP (veto) | 47.2 ± 5.1 | 1.51 | 51.31 | 96.9 | 98.5 | 46.2 |

The risk objective accounts for most of the change. The veto caught another 96 errors. Simply tightening the original actor's rule using the strict validation target reached comparable ordinary precision (97.0%) at just 35.1% valid stops per start. The veto recovered 12.1 points at similar precision. With the cautious validation target the veto instead reached 60.4% valid stops, 4.98% false stops and 92.4% precision. Validation targets did not reliably carry over.

**Task matters.** On practiced hold requests the veto stopped correctly on 91.5% of starts at 98.6% precision. On practiced suspended carries, the physical win rate was 85.3%, the actor stopped correctly on 50.8% of starts and the veto on just 18.0%. On omitted carries veto precision was 22.7%. On omitted beside requests all 40 veto signals were wrong. A stricter rule cannot fix poor execution or missing evidence about the target.

**Wording matters too.** Across 5,320 starts with separately written synthetic instructions for eight tasks, actor precision was 82.4% and veto precision 91.3%. False stops fell from 763 to 267 (14.34% to 5.02% of starts). Valid stops fell from 67.0% to 52.4% and timeouts rose from 18.68% to 42.54%. Omitted veto precision was 44.3%. These tests also change the task mix.

Two simpler ideas had limited value.

- On the first fresh banks the actor achieved 63.6% valid stops and 88.0% precision. The MLP and additional GRU reached 58.7% and 58.8% valid stops, both at 93.7% precision. Requiring all three to agree reached 55.2% at 95.0% precision. The second recurrent model added little.
- Screening unusual language vectors rejected 0.9% of ordinary requests and just 0.6% of omissions. On the speaker test it rejected 24.2% of requests and raised veto precision to 92.8%, with only 40.0% valid stops per start. Familiar words can still describe an unpracticed combination.

The [streaming detector](../mini_workbench/everyday/decision.py) consumes one frame at a time. We checked its decisions against offline scoring on 3,072 starts for the extra MLP and veto. It is specific to each simulated actor. The study sends no hardware commands and measures neither 3D transfer nor what happens to the object after the arm actually stops.

## What changed in training

All experiments here use the same 24 requests as the [everyday desk](language_everyday_report.md#what-counts-as-a-different-task). The arm starts near home with open jaws. Object positions, yaw, tray positions and small home variations remain randomized. Lighting is fixed, clutter is gone, and actions get no noise. There are no object jumps, artificial grasp failures, slips, tray shifts, prompt swaps or image corruptions. The success judge and 40-action limit at 15 Hz are unchanged. The observation still has two distinctively colored objects and neutral trays.

The comparison uses the ordinary BGE-small free reader and Queries + skip. Only the normalized 24-vector crosses the language boundary. There is no reflection, slot routing or retrieval. Each actor sees 21 tasks. For example, withholding sponge-left excludes it from tray placement, suspended carry and relative placement. We pair all four omissions within seeds 201–205. These tests concern unseen combinations of practiced movements.

The actor samples every other pixel on both axes of a 32×32 wrist frame. The vision change raises the patch network's hidden width from 16 to 32 and doubles both learned feature maps and queries. The image summary grows from 12 to 24 features. Both settings keep four auxiliary segmentation classes. The controller change doubles GRU and fusion-output width from 64 to 128, fusion and action MLP width from 96 to 192, and completion MLP width from 48 to 96. It changes several layers together.

Each fit uses 48 rounds of 100 updates. The four widths share identical reader weights, starts, prompts, sampling streams and learning rates within a fold. They collect their own on-policy corrections. The 1,600-update checkpoint is inside this schedule. A standalone 16-round fit anneals earlier. We score final weights without selecting checkpoints. The independent judge continues regardless of a signal. We assess a stopping policy using the first signal's current physical truth, so later recovery cannot repair an early mistake.

Two scene banks (617831 and 895003) each give 64 starts per task per fit. That yields 61,440 episodes per configuration per checkpoint, with 2,560 per omitted action family. We pool counts across both banks and four omissions within each seed, then summarize across five seeds. ± denotes sample standard deviation across seeds. Repeated scenes and prompts preclude treating each start as an independent estimate of real-world performance.

## What the completion experiments measure

[First probes](everyday_capacity/completion/stops.csv) · [First-stop objective](everyday_capacity/completion/decision.csv) · [Abstention](everyday_capacity/completion/support.csv) · [Streaming monitor](../mini_workbench/everyday/decision.py)

Each 128-unit, eight-query actor is frozen at 4,800 updates. We selected this size after inspecting early capacity results. Completion fits see only supported tasks. They use the actor's hidden state, measured motor feedback, previous command, predicted geometry, original completion logit, dense goal and pooled soft segmentation predictions. The independent judge supplies labels. The monitor has no access to true pose, grip, task ID or the future. Everything runs on the local CPU.

- **First probes.** A two-hidden-layer MLP and an alternative with a 64-unit GRU each get 600 updates with 48 trajectories per batch. Each fit draws from 4,032 clean rollouts. We compare their scores with the original actor, the minimum of the two probes, and the minimum of all three. Validation uses the four conversational and contrast frames on two separate banks. The matched evaluation is checked against the capacity trial counts. Another pair of fresh banks (944879, 971009) supports the exploratory comparisons.
- **Decision study.** Both MLPs here use 5,376 rollouts, half with ordinary training expressions and half with one new conversational and one contrast frame. Both fit current truth with cross-entropy. For the risk head, the last 300 updates also optimize the expected value of the first signal. A valid first stop earns one, an invalid stop costs twelve, and silence scores zero. A soft stop probability centered at 0.90 is weighted by the probability of no previous stop. We subtract 0.35 times this expected value from the loss. The veto score is the lower of the actor and risk scores. No actions change.
- **Evaluation.** Calibration uses the other two conversational frames on unseen layouts. The decision study reserves banks 865407 and 940563 for final evaluation on ordinary instructions and the 133 synthetic speaker examples from the earlier study. Speakers cover only the eight original tasks, each scored once per bank per fit. These are separate authors, with no human data. The task mix differs from the 24-task test. Comparisons across these two studies also change the calibration and evaluation banks.
- **Selection.** Fixed means three consecutive scores strictly above 0.90. The cautious and strict settings search 12 thresholds and four streak lengths using validation only. They maximize valid stops subject to 95% precision and at most 3% invalid stops per start, or 99% and 1%, respectively. A fit with no qualifying rule remains silent. These are validation targets. We retain all test outcomes including timeouts.
- **Abstention.** The separate optional filter measures how unusual the input direction is under the training vectors' regularized second moment. The cutoff is its 95th percentile on supported calibration prompts. It only suppresses automatic stops. Rejected requests still count in the denominator. This is an exploratory diagnostic on the same final banks.

Reproduction commands and detector inputs are in the [module documentation](../mini_workbench/everyday/__init__.py). The earlier disturbed training and stress tests are archived at `e6f4c88`. Repeated measurements of the same checkpoint use identical starts. Separate training seeds capture optimization variability, not uncertainty about camera calibration or physical transfer.
