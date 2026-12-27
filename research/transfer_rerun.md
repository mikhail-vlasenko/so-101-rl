# Wrist transfer after fixing contact and removing visual shortcuts

27 December 2026 · [Original study](transfer_report.md) · [Independent review](transfer_review.md) · [Protocol](transfer_protocol.md#post-review-rerun-and-contact-study)

**For the first 3D comparison, test learned item and destination queries against a shared visual representation.** With calibrated positions and assigned slots removed, separate queries delivered 2,256 of 2,560 withheld placements. Concatenating the image features with the same instruction fields delivered 633. The latter controller lifted the wrong item 173 times. The separate-query controller had zero wrong lifts on these starts. This recreates an important failure mode from the [historical wrist experiments](multitask.md#six-commands-48-minutes), although its frequency and distribution differ.

[Corrected replay](transfer_fixed/replay.html) · [All 680 reruns](transfer_fixed/runs.csv) · [120 harder comparisons](transfer_contact/runs.csv) · [Per-command results](transfer_contact/commands.csv) · [Interventions](transfer_contact/controls.csv)

## What the policies can do without assigned landmarks

Layout seed 19121. Each row covers 20 separately trained actors, one per training seed and omitted pairing. Exact fields test 5,120 centered holds, 7,680 familiar placements and 2,560 withheld placements per row. BGE uses two synthetic phrasings on 64 layouts each for the withheld pairing. The ± value is the sample standard deviation across five training seeds after pooling omissions within seed. Wrong lifts are for exact withheld commands.

| Training | Holds | Familiar placements | Withheld, exact | Withheld, BGE | Wrong lifts | Median seconds per fit |
|---|---:|---:|---:|---:|---:|---:|
| Fixed grip, original roles | 99.6% | 100.0% | 100.0 ± 0.0% | 99.8% | 0 | 34.1 |
| Variable grip, landmarks, original roles | 99.8% | 99.9% | 95.7 ± 3.6% | 94.8% | 0 | 33.8 |
| Variable grip, landmarks, concatenation | 100.0% | 100.0% | 14.1 ± 12.4% | 13.2% | 23 | 34.8 |
| Variable grip, RGB, concatenation | 99.9% | 92.4% | 24.7 ± 15.2% | 22.9% | 173 | 64.1 |
| Variable grip, RGB, queries | 100.0% | 94.3% | **88.1 ± 7.6%** | **87.1%** | **0** | 64.2 |
| Same RGB queries without rehearsal | 99.8% | 94.7% | 84.1 ± 3.4% | 79.8% | 0 | 63.9 |

On the second bank (37609) the corresponding RGB query and concatenation scores were 89.4% and 24.0% with 0 and 186 wrong lifts. The same networks and wording were used in both banks. RGB with queries took **1.88×** the median fixed-control training time at the same update budget. Times include collecting data and saving the actor, exclude evaluation and reflect concurrent local CPU load. Both RGB treatments used the same encoder architecture and the same losses for masks and geometry. The queries and instruction encoding changed together. Matching seeds does not guarantee identical minibatches across architectures.

**The remaining errors concentrate near the tray.** On the first bank, RGB queries grasped the correct item in all 2,560 withheld trials. They crossed halfway in the requested direction in 2,552 and carried the entire object footprint inside the rim in 2,415. Of those, 159 still failed the final placement checks. Brick-right delivery was weakest at 500/640. No bystander moved 30 mm on these trials. The simpler RGB controller made 128 of its 173 wrong lifts on brick-left. Its near/far wrong lifts split 95/78. This proxy still cannot predict which 3D object order or pairing will fail.

## Does disturbance training still help?

[Paired drops](transfer_contact/deadlines.csv) use withheld BGE requests on the first bank. The episode column uses all 2,560 starts. Conditional columns allow 40 ticks after each actual drop, restricted to drops by episode tick 40. In particular, actors that rarely reach halfway encounter fewer halfway drops.

| Training | Halfway drop, by episode tick 40 | Early, 40 ticks after | After 12 mm, 40 ticks after | Halfway, 40 ticks after |
|---|---:|---:|---:|---:|
| Fixed grip, original roles | 14/2,560 | 99.8% | 88.8% | 1,419/2,558 (55.5%) |
| Variable grip, landmarks, original roles | 601/2,560 | 96.5% | 94.0% | 1,562/2,498 (62.5%) |
| Variable grip, RGB, queries | 374/2,560 | 86.4% | 86.2% | **1,689/2,529 (66.8%)** |
| Same RGB queries without rehearsal | 14/2,560 | 35.1% | 38.2% | 950/2,534 (37.5%) |

On the second bank, halfway recovery with equal time reached 69.0% with rehearsal versus 38.0% without. The two RGB query recipes differ only in whether the learner rehearses disturbances. Early recovery on the original desk is a poor estimate of general slip recovery. Even the stronger RGB treatment finished just 14.6% of halfway trials by the original deadline.

## Does it follow the camera and the instruction?

These [paired tests](transfer_contact/controls.csv) use 1,280 withheld starts per condition on the second layout bank. Every test uses exact fields and the variable-grip desk. The original controller is also tested under the harder physics in this table.

| Policy | Clean | Dark throughout | Reject first grasp | Move tray | Shift lens 2 px | Both streams one tick late |
|---|---:|---:|---:|---:|---:|---:|
| Fixed-grip training, calibrated landmarks | 92.7% | 0.0% | 82.0% | 91.8% | 90.6% | 51.1% |
| Variable-grip training, calibrated landmarks | 96.3% | 0.0% | 80.4% | 84.8% | 75.3% | 22.0% |
| RGB queries without rehearsal | 85.5% | 1.8% | 63.9% | 42.0% | 70.5% | 49.2% |
| RGB queries with rehearsal | 88.6% | 2.3% | 87.7% | 57.3% | 81.6% | 36.3% |

Rehearsal helped on a missed grasp and a moved tray but hurt under joint lag. The shifted tray moved 44 mm after lift in 1,277/1,280 rehearsed RGB trials. That policy still earned 29 wins with no images and lifted a wrong object 33 times. The regular layout and motor feedback leave room for position priors. These experiments test robustness to specific interventions and do not exclude every shortcut.

Changing only the noun at the actor input produced 1,280 wrong lifts out of 1,280 for the rehearsed RGB controller. Flipping only the destination produced 1,211 opposite-direction carries. Keeping the original scored command rejected every delivery in both cases. A reader mistake can propagate directly into the action. Keep the scorer independent of the reader in 3D.

## Isolating the simulator fixes

The [desk](../mini_workbench/transfer/desk.py) now moves a requested tray only for a placement. After a low sweep it recomputes both the closest object and its distance before accepting a grasp. [Regression tests](../tests/mini_workbench/test_transfer.py) reproduced both failures on the previous version.

- In the [original stress table](transfer/stress.csv) the 280 non-placement tray rows reported 43,197 interventions and 43,192 recoveries. The [corrected rows](transfer_fixed/stress.csv) have zero of each. Every one of those rows matches its corresponding clean win count.
- Replaying the 680 original frozen actors on the corrected desk changed only [two of 8,860 canonical command and range rows](transfer_fixed/frozen_changes.csv). For near sponge-left, camera-01-12 went from zero to two deliveries out of 64. For near sponge-right, camera-02-11 grasped 37 instead of 41 and still delivered none.
- Rerunning all 680 training jobs from scratch changed at least one command and range win count for 128 actors. The [clean total](transfer_fixed/commands.csv) moved from 510,078 to 511,165 wins in 567,040 episodes. These totals include repeated layouts and many different experiments. They check sensitivity to the fixes. They are unsuitable for estimating an average treatment effect.

| Color placements, 2,560 starts per row | Original clean | Corrected clean | Original early drop | Corrected early drop |
|---|---:|---:|---:|---:|
| Plain MiniLM GRU | 96.8% | 96.8% | 0.0% | 0.0% |
| Rehearsal | 97.0% | 96.8% | 90.0% | 91.1% |
| Rehearsal and geometry | 100.0% | 100.0% | 96.5% | 97.8% |
| Gated rehearsal | 96.8% | 92.7% | 89.3% | 84.6% |
| Rehearsal, geometry and explicit map | 83.9% | 98.6% | 81.5% | 93.7% |

The same confirmation seeds and layouts were used throughout. The drop column scores delivery by tick 40, counting every start. The apparent clean disadvantage of the explicit map shrank considerably. Rehearsal still helped on this early-drop test.

On the [BGE integration tests](transfer_fixed/joint.csv), the full treatment scored 2,556/2,560 clean deliveries and 2,463/2,560 early-drop deliveries (previously 2,555 and 2,491). Its [halfway recovery](transfer_fixed/deadlines.csv) with 40 ticks after onset was 1,419/2,558 (55.5%). [Training on randomized delay](transfer_fixed/timing.csv) raised joint one-tick success from 51.9% to 82.7% and reduced clean delivery from 99.8% to 90.8%. In [sparse adaptation](transfer_fixed/adapt.csv), the independent exploration bonus lifted mean drop recovery from 19.6% to 25.5% across five confirmation seeds. This is below the earlier 32.3% with the bonus.

## Harder contact and vision

The [second experiment](transfer_contact.py) retrained six treatments on each of four omissions and five seeds. Every fit started from scratch and used 16 rounds of 100 updates. The fixed control kept the original study design with only the simulator bugs fixed.

- **Contact.** Both objects have the same geometry as before. Width and yaw now determine closure, retention aperture and release. The gripper closes along the desk Y axis. The object's half-width along the center line is its short half-extent divided by the cosine of yaw. The two inner finger edges define the loaded aperture. The capture radius is 75% of this half-width capped at 17 mm. These are kinematic approximations. They omit dynamics, friction and compliance.
- **Recovery.** One third of scheduled training slips use the original 60 mm height trigger. The rest also require a uniformly sampled 10–60% of directed travel. Dropping removes contact without forcing the jaw shut. The subsequent motor command determines closure. Motor feedback rounds position to 4 mm and aperture to 5% of travel. Holds require 15 centered ticks within 55 mm in training and evaluation.
- **Training.** On development seed 11, several image pilots reached the tray and hovered. The [teacher](../mini_workbench/transfer/teacher.py) now reduces desired height continuously near the tray and keeps correcting lateral alignment during descent. It opens only once the footprint fits and height is at most 40 mm. The actor receives no such rules at inference. Placement scoring is unchanged. All harder treatments share this teacher. Comparison with the original control combines several changes.
- **Vision.** The [RGB encoder](../mini_workbench/transfer/pixels.py) takes decimated wrist pixels. Four learned image maps summarize positions and strength with a center-weighted window in image coordinates. No map is assigned a specific item, tray or side. The controller has no analytic camera projection. A training-only mask head shares the encoder and gives both identical trays a single class. The [actor](../mini_workbench/transfer/actor.py) either takes all four summaries together or learns separate item and destination queries over all four. The latter also receives the verb, object and gated destination fields. This comparison changes the instruction pathway too. Landmark controls retain the original calibrated, ordered slots.
- **Evaluation.** We used training seeds 201–205, withheld each pairing in turn and pooled the four omissions within seed. Both layout banks appeared in the review. The same two reserved forms drive the BGE reader. Results are paired follow-ups with synthetic wording. No hardware, MuJoCo or remote training was involved.

## Text-only control

The [matched MiniLM comparison](transfer_fixed/language.csv) now trains on exactly the same two phrasings of each assignment per update with and without the contrastive loss. For held-out pairs in new syntax, adding the loss changed 36.9% to 35.7% with five training forms and 45.4% to 47.5% with thirteen. Both-order success with thirteen forms moved from 16.8% to 16.1%. The contrastive term showed no consistent advantage. All 450 original text rows reproduced. The extra 75 rows record the paired control.

## Reproduction

Use the [cached features](transfer_report.md#reproduction-and-data) and run from the worktree root.

```bash
python -m mini_workbench.transfer --workers 8
python -m research.transfer_review
python -m research.transfer_contact --workers 2
python -m pytest -q tests/mini_workbench
```

The first command trains the original 680 recipes on corrected physics and reruns the downstream audits and adaptation studies. The second scores phase and time from exposure on those weights. The last study trains the 120 additional actors and evaluates its own controls. For this investigation, the main physical rerun used the isolated bug-fix revision `85b3da8`. The extra text control and the harder comparison ran separately with the same frozen features. An interrupted batch resumed with completed fits preserved. Initial study data remain in [the original archive](transfer/runs.csv). The two-row frozen comparison additionally requires the `5aa0287` actors. Evaluate each with `audit.evaluate` on its original layout seed and 128 starts per command. Compare `runs.counts` with the archived command and range counters.

Join each study by `run`. [Fixed recipes](transfer_fixed/runs.csv) use the original report's conventions. [Contact fits](transfer_contact/runs.csv) include training time in seconds and joint clean wins under each training desk's own hold rule. Use [per-command counts](transfer_contact/commands.csv) for comparisons with matched centered holds. The two banks use 128 starts per exact command and 64 per BGE form. The [drop rows](transfer_contact/deadlines.csv) follow the [review's denominators](transfer_review.md#reproduction). The [interventions](transfer_contact/controls.csv) use 64 starts per omitted command on layout seed 37609 with exact fields, and apply the harder desk to every policy including the original control.
