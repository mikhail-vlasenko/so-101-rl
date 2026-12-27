# What survives the transfer study review

27 December 2026 · Reviewed revision `4d9185f` · [Study](transfer_report.md) · [Paired counts](transfer/deadlines.csv) · [Replay code](transfer_review.py)

The [follow-up](transfer_rerun.md) measures the effect of the two simulator fixes and tests the shortcuts identified here. This review describes the original implementation.

**Take the evaluation design into 3D. Treat the policy ranking as an open question.** Three independent reviews examined the wrist implementation, shortcuts and evidence integrity. The most important findings are the near absence of wrong-object lifts in the proxy and the dependence of recovery on the drop phase and time budget. All new tests here used local CPU models. No 3D policy was trained or deployed.

## The proxy rarely tests the failure that dominated 3D

In the [historical six-command comparison](multitask.md#six-commands-48-minutes), the single CNN lifted the wrong item in **250/480** withheld brick-right and **241/480** withheld sponge-left trials. The previous object readout had 1 and 2 respectively. Several training and model choices changed together.

The [canonical proxy evaluations](transfer/commands.csv) contain **27 wrong lifts and 41 bystander displacements of at least 30 mm in 567,040 trials**. Those trials repeat layouts across models and commands. Both counts are zero across 57,600 episodes in the `confirm` block and 46,080 in `integration`. New wording can still induce wrong lifts, including 104/3,840 in [direct MiniLM](transfer/direct.csv).

The [camera](../mini_workbench/transfer/camera.py#L145) gives the integration controller ordered object and destination slots. It uses exact hand pose and absolute desk X to separate identical trays. For exact fields, the [roles controller](../mini_workbench/transfer/actor.py#L126) passes the verb and selected positions and visibility to the motor network. There is no separate input telling the controller which shape it is grasping. Both items use the same grasp radius and jaw stall despite different footprints. A controller can reuse the same grip for both objects. The review found no direct withheld-command ID reaching this actor. The [earlier covered-item test](language_goal_report.md#what-replicated) also depends on supplied membership features.

### Implications for the wrist comparison

- The [current policy](../src/policy/model.py#L104) concatenates a shared visual representation and state, including [instruction bits](../src/policy/instruction.py#L16). The historical object readout is a separate treatment. Compare shared vision, object selection and then object plus destination selection on identical starts with matched supervision, active steps and checkpoint ancestry. Score wrong lifts first, including familiar commands for the withheld item. [Near/far labels](../src/evaluation/sort.py#L67) refer to the sponge. Reverse them for requested-brick distance.
- [Sort.instruct](../src/workbench/sort.py#L184) changes both the scored object and the actor's instructions. Feeding a parser prediction through it would let the parser redefine success. Fix the requested goal in the scorer and vary only the actor's input. Deliberately flip the noun or side and verify the scorer still penalizes the wrong delivery.
- The [Sort constructor](../src/workbench/sort.py#L94) rejects ordinary latency and dynamics randomization. Direct tasks also disable color swaps. Paired lag tests require buffering observations separately. Moving a tray requires moving its scoring geometry too. Preserve object-specific contact, clearance, withdrawal and centered holds.

## Recovery depends on both the clock and the phase

The [standard drop](../mini_workbench/transfer/desk.py#L203) fires on the first correct grasp at or above 60 mm, closes the empty jaw to zero and kicks the item 22 mm along X. The [expert](../mini_workbench/transfer/teacher.py#L27) starts carrying at 77 mm. This is usually an early lift with a conspicuous motor cue.

The table uses the frozen rehearsal plus geometry actors and the two BGE phrasings of the omitted placement. The first column counts successes by episode tick 40 across **all** starts. The last two allow 40 ticks **from the drop**, counting only trials that triggered by episode tick 40. The fresh bank changes layouts and kick signs, keeping the same networks.

| Change to original test | Episode deadline, original bank | Equal recovery time, original bank | Equal recovery time, fresh bank |
|---|---:|---:|---:|
| None | 2,491/2,560 (97.3%) | 2,557/2,560 (99.9%) | 2,555/2,560 (99.8%) |
| Report loaded jaw for one observation | 1,055/2,560 (41.2%) | 2,553/2,560 (99.7%) | 2,548/2,560 (99.5%) |
| Wait for 12 mm lateral displacement | 39/2,560 (1.5%) | 2,285/2,560 (89.3%) | 2,305/2,560 (90.0%) |
| Wait for halfway to the tray | 1/2,560 (0.04%) | 1,457/2,556 (57.0%) | 1,441/2,558 (56.3%) |

Changing only the first post-drop aperture reading from 0 to 0.42 leaves the physical event and camera unchanged at onset. The controller often needs more time when it misses that signal. Later drops remain harder even with equal time. Halfway recovery ranged from 53.1% to 60.9% over the five seeds on the original bank. Phase also changes pose, visibility and object position, so these results cannot isolate one cause.

**Rehearsal still helps.** With the original early drop and a 40-tick episode, clean training, rehearsal and rehearsal plus geometry scored 14, 1,882 and 2,491 wins out of 2,560 respectively. With a 64-tick episode they scored 1,668, 2,415 and 2,557. By tick 40 the clean policies had already regrasped the item in 1,721 trials. Failure to finish on time can mask a successful retry.

### Reproduction

At revision `5aa0287`, run `python -m research.transfer_review` after the [integration study](transfer_report.md#reproduction-and-data). It reuses all 60 frozen integration actors, refits the same BGE readers from cached embeddings, checks all 120 original slip rows against [joint.csv](transfer/joint.csv) for wins and exposures, and writes [deadlines.csv](transfer/deadlines.csv). These are exploratory tests. The five training seeds 201–205 are the independent units. Each treatment has four omissions × two forms × 64 starts per seed. Layout seeds are 19121 and 37609. Join by `run` to [runs.csv](transfer/runs.csv).

The delayed triggers inspect progress before the action, then retain the usual height and grip checks. Travel uses absolute X displacement from the start. Halfway uses the desk's latched directed progress flag. Onset ticks are one-based. For each row, divide `win40` and `win64` by `n`. Divide the other counts by `affected` for conditional rates. These include regrasp by tick 40, delivery by episode ticks 40 or 64, and delivery within 28 or 40 ticks after onset. Divide `sum_onset` by `affected` for mean onset.

## Simulator and evidence checks

- **Invalid tray interventions.** [Desk.step](../mini_workbench/transfer/desk.py#L150) moves a tray when a held item reaches lift height even for a hold with no destination. The missing target maps to the left tray. Exclude the `tray` × `other` cells in [stress.csv](transfer/stress.csv) from recovery claims. They contain 43,197 interventions and 43,192 apparent recoveries. Placement-only totals exclude them. Training uses the same code, so the indirect effect is unknown.
- **Stale grasp distance.** [The low sweep](../mini_workbench/transfer/desk.py#L158) moves objects and uses their pre-shove distances to choose and accept a grasp. A closing sweep from (−30, 0, 5) to (0, 0, 5) mm with the item at (16, 0) pushes it to (35.5, 0) and still grasps it despite the 17 mm threshold. Both bugs reproduced on minimal inputs. Their effect on learned behavior remains unmeasured.
- **Count integrity.** Replaying all 680 final actors reproduced the archived joint successes and every counter in all 8,860 command × range rows. This verifies frozen inference. It cannot certify training provenance. [Resume](../mini_workbench/transfer/runs.py#L242) trusts file presence and [archival validation](../mini_workbench/transfer/archive.py#L74) skips missing recipe fields. Locally 660 runs predate the timing field. In [stress summaries](../mini_workbench/transfer/checks.py#L25), `affected` measures physical interventions only. Use `n` for blank frames and sensor delay. Equal training seeds also do not guarantee identical minibatches because [optional head initialization](../mini_workbench/transfer/actor.py#L121) advances the random stream used for [sampling](../mini_workbench/transfer/learn.py#L143).
- **Timing concentration.** In [timing.csv](transfer/timing.csv), clean success declined for seeds 202 (509 to 384 out of 512) and 204 (512 to 508). The seed 202 brick-right omission alone accounts for 104 of 129 net losses. An independent replay on three additional layout banks reproduced the failure even with exact fields, from 192/192 to 55/192.
- **Contrastive supervision.** [The contrastive condition](../mini_workbench/transfer/roles.py#L90) doubles supervised examples per update from 80 to 160. An independent control retained both examples and set only the contrastive coefficient to zero. On held pairs with new syntax, its correct counts out of 288 for seeds 81–85 were 120, 131, 144, 134, 125 with 13 training forms and 104, 105, 113, 103, 107 with five. Adding contrast changed success from 45.4% to 47.5% with 13 forms and from 36.9% to 35.7% with five. There is no consistent advantage across these banks.

[Open investigations and fixes](../TODO.md#mini-workbench-exploration) · [3D experiments](../TODO.md#workbench)
