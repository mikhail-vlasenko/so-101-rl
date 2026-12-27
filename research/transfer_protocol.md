# Local transfer study protocol

Written before training on the new desk. The [earlier language study](language_goal_report.md) used setpoints and exact object features. The [historical 3D comparisons](multitask.md) supply two qualitative checks.

- Does a goal-dependent visual readout improve far-object performance relative to shared features?
- Withhold each of the four placements in turn. Do the same pairings fail? Separate wrong selection, wrong travel direction and failure to clear the rim or release. A failure to match the historical ordering limits claims of predictive validity.

The core task family has two holds and four placements. Independently vary which object is nearer. For memory, vary which side contains a named tray independently of the instruction. Pair opposite initial views followed by identical observations, motion and aperture. Include open-finger touch as a contrasting grip task in the broader family.

## Freeze before tuning

- Development training seeds 11–15, layout seed 606. Use development starts only to tune the controller, choose compute budgets and select candidates. Compare identical final update budgets within a table. Report treatment of early terminations.
- Confirmation training seeds 81–85, layout seed 9031, and the final wording bank are reserved until the corresponding designs are fixed. Balance near/far orders within each evaluation. Use one result per independently trained network for dispersion. Compare interventions with the same initial conditions.
- Main metrics are strict success and correct first attempt. Include both all-command success and individual commands. Score full footprint during carry, release, withdrawal and six settled ticks. Report wrong lifts, collateral motion, recoveries and the number of affected trials. For paired memory require both directions correct.
- The language probe holds out role assignments as well as wording. Use a parsed-instruction ceiling, a string-ID control, a learned lexical baseline and frozen language features. Use the same labels and splits. Keep the representation probe separate from closed-loop execution.
- Train for throughput with an analytic demonstrator and on-policy corrections, then test the degree to which results survive reward-based optimization. The actor must be one learned policy, with no teacher, predefined action phases or task-specific controllers at evaluation. Keep privileged labels out of the RGB actor. Budget and throughput determine which comparisons advance to full replication.
- Stress tests include displacement, failed closure, dropped object, blank images, delayed feedback, moved targets and missing initial views. Use held-out disturbance magnitudes where possible. No real arm, MuJoCo changes or remote compute.

## Confirmation selection

After the development study on exact coordinates and the first RGB ablations, reserve the following primary comparisons for the five fresh seeds and layout seed above.

- On moving RGB, compare structured dual attention and a role-only bottleneck for each withheld direction. Include pooled MiniLM dual attention as a direct-language baseline. Freeze the roles controller and fit alternative text decoders only on allowed examples. Score canonical prompts and the two reserved forms separately.
- For dropped objects, compare sparse updates from each independently trained six-command dual-attention parent with and without success-gated BN-RND. Cross those settings with independent and correlated exploration. Use the same final-update comparison in every cell, including clean performance and the frequency of encountering a drop.
- Use the development memory and recovery tests to select a separate comparison for the colored-tray task before examining those fresh models. Distinguish development from confirmation throughout.

### Additional controls selected during development

Direct BGE on the moving camera transferred much better than direct MiniLM in development. Add BGE with the same omission splits to the fresh comparison. This is a follow-up to the original selection. Before examining confirmation sensor swaps, split the exact-coordinate intervention by restoring only object or only tray positions. Test a ±20% change of the calibrated field width. Compare to training with randomized width on the same structured commands. Score on the withheld placement without changing weights. The selective interventions are diagnostic and use simulator state.

For color memory, compare causal attention over history with the GRU, including the same initial overview and occlusion interventions. Reserve the colored-task confirmation until the development disturbance results are available.

### Colored command confirmation

Select the MiniLM roles GRU on the eight-command wrist task. Repeat the full 2 × 2 comparison of disturbance rehearsal and auxiliary state prediction. Add mastery-gated rehearsal in both auxiliary conditions (begin with clean demonstrations, start perturbing learner rollouts after 80% placement success on 32 separate training layouts). Repeat the explicit map with both treatments. Use the fresh training and layout seeds above. Report all final policies, including any run that never reaches the training gate. Test an initially missing object with the gripper displaced to either edge, and a paired control suppressing all subsequent object detections. Measure effects on acquisition and completed placements. Keep this separate from the commanded pause test and from the removal of tray observations after the first frame.

### Joint stress test

Finally evaluate the twelve-context BGE reader and its corresponding exact-role motor ceiling on the two reserved prompts, each omitted placement, and each of five fresh seeds. Cross the language change with a camera shift, missing frames, one tick of proprioceptive delay, a moved tray and a slip, separately. Pair positions and perturbation signs exactly. This follow-up checks whether a result survives the joint task. It reuses confirmation parents and layouts.

### Post-confirmation analysis

After seeing the strong result for twelve BGE contexts, check for a trade-off on familiar holds and placements. Use the identical optimizer, batch size and number of partial labels, repeating just the first context twelve times as a count control. Compare soft probabilities and argmax roles using the same fitted decoder. These are exploratory comparisons on the same five parents per omission.

### Final integration test

The joint test found almost no recovery after drops even with exact roles. Before training the integration group, fix seeds 201–205, layout seed 19121 and all four omissions. Compare three equal-budget role policies on the wrist camera with clean demonstrations, with disturbances, and with disturbances plus auxiliary prediction. Fit the same twelve-context BGE reader. Use the same two reserved sentences from confirmation to isolate the effects of the motor training change. These are new weights and physical layouts, with previously evaluated prompts. Primary outcomes are clean and post-slip success with soft BGE roles and with exact roles on the identical starts. Include the other four joint stresses. Report per-seed dispersion and all failures.

### Hold scoring audit

The post-confirmation check exposed high hold success despite incorrect verb predictions. Preserve the original six-tick results and re-evaluate the identical weights with the direct-task criterion of 15 centered ticks, mapping the tray axis to desk X. Also log whether the reader predicted placement, lifted the requested item and released it. These measurements were added after observing the disagreement.

### Verb imbalance follow-up

The twelve partial contexts add 240 placement labels and no holds. Before evaluating four fresh hold/placement wording pairs per command, compare unchanged BGE training with suppressing only the verb labels on the partial examples. Use the same seeds, updates, nouns, side words, omissions and soft motor interface. Keep the 15-tick centered criterion. Report both all-fields accuracy and executed success. The extra templates probe a response to the earlier failure, not independent training seeds.

### Color control

After a sponge-colored 4 × 4 patch reduced performance to about half, pair it with identically located table-colored and brick-colored patches for the seven colored-task confirmation conditions. Break down failures by requested item. This is a diagnostic of the frozen detector.

### Matched direct language baseline

Re-evaluate the fresh direct MiniLM and BGE omission actors on the text reader's 64 starts, including both reserved wording forms. Compare the familiar holds under the same centered 15-tick rule. This is a post-selection analysis on existing weights.

### Timing follow-up

After seeing the penalty under delayed motor feedback in the integrated controller, repeat its 20 fits with independently randomized one-tick camera and motor delays, each enabled on half the trajectories in expectation. Fix delays for each trajectory, keep the previous commanded action current and use a separate random stream. Pair with the existing integrated treatment by seed, omission, layout, text, budget and model. Evaluate current feedback, motor only, camera only, both, two ticks on both streams, drops and command smoothing. No new prompts or seeds. Report lost capabilities as well as gains.

## Post-review rerun and contact study

On 27 December 2026, rerun the 680 motor fits and downstream physical
evaluations at `85b3da8` with the tray and sweep fixes alone. Retain the old
results at `5aa0287`. Re-evaluate the original frozen actors to separate
changes in scoring from changes after training.

The harder study uses development seed 11, layout 606 and sponge-left held
out for screening. Test calibrated landmark controls against learned wrist
features for two readouts. Keep 16 rounds × 100 updates, fixed actor width,
expert action labels during training and the usual omission split.
Use variable-width contact, coarsened motor feedback, centered holds and
continuous descent supervision. Vary drop phases when rehearsing disturbances.
The RGB encoder may use auxiliary masks with one shared tray class. No
calibrated coordinate conversion or assigned object and tray slots enter this actor.
Keep a clean-training RGB comparison and the original fixed-contact treatment.

Use all four omissions, seeds 201–205 and layout seeds 19121 and 37609.
These seeds and phrasings appeared in the review, so this is a paired
follow-up. Report familiar delivery, centered holds, withheld delivery,
wrong lifts, collateral motion and drop exposure. Use both the absolute
deadline and 40 ticks from onset. Report costs across the same training
budget. Compare the two RGB readouts and the matched landmark controls
even if one fails. Report median training time relative to the fixed-grip
reference and check whether the slowdown approaches 10×.
