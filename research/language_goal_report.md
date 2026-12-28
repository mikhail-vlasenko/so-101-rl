# When “pick it up” also means “open the lid”

26 December 2026 · Local Mini-Workbench · [Brief](language_goal_brief.md) · [Per-run measurements](language_runs.csv) · [Evaluation counts](language_eval.csv)

**Take frozen language conditioning into a wrist-camera simulation study. Keep it off the real arm for now.** On five fresh training seeds, one flat continuous policy with a frozen MiniLM input and a learned object readout solved every held-out object-to-tray placement in familiar wording. It solved **98.4 ± 3.5%** of paired retrievals where the same command required different actions depending on the lid. The original readout scored **0%** on those pairs.

There are two reasons for caution. The new readout uses an accurate estimate of which items are covered. Swapping the cover labels of two objects cut blocked retrieval to **52.6 ± 1.9%**. And a fluent instruction could produce the wrong grip even when the hand reached the correct place. On a wholly unseen two-step task, novel phrasings yielded just **35.0 ± 11.3%** success.

## What replicated

The two rows of policies below used gated training, concatenation and 15% embedding dropout. After examining the original five seeds, I added a second use of the same attention weights, called **preview** below. I trained both versions again from scratch on seeds 71–75. These are the confirmation results, on the same fixed evaluation suite. Numbers are percentages, mean ± sample SD across training seeds. A displayed 100.0 can include rounding.

| Frozen evaluation | Original | With preview |
|---|---:|---:|
| L0 · familiar tasks and language | 100.0 ± 0.1 | 100.0 ± 0.0 |
| L1 · new phrasing, familiar tasks | 86.0 ± 1.3 | 90.6 ± 0.9 |
| L1 stress · unfamiliar color names | 35.7 ± 9.8 | 24.7 ± 12.3 |
| L2 · withheld object → tray | 100.0 ± 0.1 | 100.0 ± 0.0 |
| L2 plus new phrasing | 98.7 ± 1.5 | 99.3 ± 1.3 |
| L3 · retrieve a different item from the closed case | 94.3 ± 4.4 | 100.0 ± 0.0 |
| L3 · open and touch, entire task withheld | 75.4 ± 4.2 | 69.5 ± 24.6 |
| L3 · retrieve with new phrasing | 57.5 ± 8.5 | 99.97 ± 0.06 |
| L3 · open and touch with new phrasing | 44.1 ± 8.4 | 35.0 ± 11.3 |
| Plain pickup, both open and closed starts correct | 0.0 ± 0.0 | 98.4 ± 3.5 |
| Plain touch, both open and closed starts correct | 0.0 ± 0.0 | 100.0 ± 0.0 |

**The distinction that mattered was whether the sentence named the obstacle.** “Get the blue sponge out of the case” can trigger a latch press from words alone. “Pick up the blue sponge” requires checking whether *that sponge* is covered. The original model saw the lid state and site memberships. Its grip head only received text, global lid state and holding state, so it could never distinguish two otherwise identical closed scenes demanding opposite jaw signs. On plain, blocked pickups it aimed straight at the sponge in 99.0% of trials and never made the required first contact.

Preview first uses the policy's own spatial attention with the lid treated as open. It sums the probability on items inside the case, multiplies by the closed bit and substitutes this scalar for the global closed bit in a second pass. Both the spatial and jaw outputs now see an estimate of whether the attended item is blocked. Gradients flow through both passes. There are no extra parameters, discrete decisions, separate skill policies or ground-truth target IDs. The added computation and the explicit assumption that cover membership matters are real costs. This is a designed physical relation. It gives no evidence that the network can infer arbitrary prerequisites.

## What the desk tests

[Language and splits](../mini_workbench/language_goals.py) · [Scene and scoring](../mini_workbench/language_desk.py) · [Policy and training](../mini_workbench/language_train.py) · [Experiment and probes](../mini_workbench/language_study.py)

- Four items form the cross product of two colors and two shapes. Each requested item has a same-color and a same-shape distractor. Colors come from red, blue, green and yellow. Shapes are cube, ball and sponge. Three trays carry a star, heart or moon. Every scene shuffles landmark order and positions on eight of nine jittered grid sites. This separates “star” from any fixed motion or table side.
- Two item sites share a transparent cover. A latch press exposes both. The compartments can be separated in the plane and membership is an observed feature. Half the ordinary pick, touch and placement starts have a closed case elsewhere with the target accessible. An open case can contain the target. The policy has to localize from exact categorical features and coordinates. There are no pixels, occlusions, camera motion, joint dynamics, travel limits or collision checks.
- A move commands continuous absolute planar coordinates and a signed jaw value in [−1, 1]. One move reaches any site. Endpoints must be within 0.15 of the correct center with strictly positive grip to grasp or negative grip to touch, press or release. A wrong contact or miss ends the trial. On successful first contact the scene updates, removing the grasped object or opening the lid. Placement requires a correct pickup followed by release at the right tray. Retrieval ends at grasp. There is no carrying distance, recovery or settling criterion.
- The atomic families are touch, pick, open and drop an already held item. The joint phase adds pick-and-place and open-and-grasp. Open-and-touch (CSV verb `access`) never trains. These are short trials with dense contact rewards, designed to isolate grounding from exploration. Scores are specific to this easier desk and cannot be compared directly to [the prior sparse transfer study](mini_workbench.md).

### Split discipline

There are 88 physical goals. Training uses 28 atomic goals, 24 placements and six covered retrievals. Each has four phrasings, giving **232 unique training sentences**. The offline bank contains 612 distinct strings including tests. It uses [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) with attention-mask mean pooling and unit normalization. The 384-dimensional encoder is frozen throughout. Only the selected training rows reach the optimizer. The policy never receives a goal photograph, a task index or a desired-state mask.

| Probe | What changes |
|---|---|
| L0 | All 58 training goals and all four familiar forms on fresh layouts |
| L1 | Two disjoint templates per family, e.g. “Take hold of the red cube.” The separate color probe substitutes scarlet, azure, emerald or golden in the first familiar form on four item-bearing families. |
| L2 | Withhold one tray for each of 12 color–shape pairs using (color index + shape index) modulo 3. All three trays and all items remain represented. |
| L3 retrieval | Withhold the six odd color-plus-shape sums from all covered retrieval training. Each item still occurs in accessible tasks. |
| L3 touch | Withhold every closed-case touch, all 12 items. This tests a new verb sequence and new sentence templates together. |
| L3 implicit | Reuse the four **seen** atomic requests for pick or touch in those same blocked scenes. Zero-shot here refers to the required behavior. Pair each with its identical open scene. |

For L2 and L3 the main score averages two outcome prompts and two explicit prompts equally. The `new` rows cross these task omissions with two further templates. Each goal gets 64 independent layouts reused across phrasings, policies and seeds. L0 and L1 are equal-weight means across the six families per seed. The color probe averages four. The experiment uses deterministic final policies in evaluation mode with zero gradient updates. Evaluation layouts and templates are fixed, so seed SD measures training instability only. No test examples select a checkpoint. The follow-up design was informed by the original test results, and the fresh seeds check replication on those same splits.

## Training and efficiency

The original grid crossed two fusion methods, flat versus gated sampling, and three dropout probabilities. Five independently initialized policies per cell used seeds 41–45. A matched random-vector control adds five runs. Three extra conditions tested the implicit failure on the same seeds, followed by ten fresh-seed confirmation runs. **90 runs**, 35,478,320 sampled moves and 3,767,040 primary evaluation trials, excluding the extra counterfactual replays. The repeated layouts make those trials correlated.

1. The actor projects the dropped-out sentence to 32 normalized channels. A 64-unit context combines these with holding and lid information. A shared scorer either concatenates context with each site representation (18,306 parameters total) or applies learned FiLM scale and shift (19,362). Softmax weights average site coordinates. A continuous jaw head shares the context. Even the concatenation baseline has spatial attention.
2. Training uses 600 AdamW updates at 0.003, gradient norm capped at 2 and 256 layouts per update. A score-function policy gradient compares opposite Gaussian perturbations around the same action mean, with standard deviations 0.105, 0.105 and 0.3. Each move earns 0.25 for contact minus squared position error and 0.2 times squared jaw error. The first move also gets 0.5 times sampled completion of the second. Only correct first contacts generate continuations. Both signs can share the same successor. Dense rewards contain privileged target information unavailable to the actor.
3. Gated runs sample the four atomic families uniformly until their mean deterministic success reaches 80%. A training-only probe checks every 25 updates with four layouts per goal and wording. Joint sampling then keeps 50% atomic requests and gives 25% each to placement and retrieval. Flat runs start with that mixture. Unlocking uses only the atomic mean. The 90% efficiency threshold uses the equal-weight six-family mean.
4. Equal updates give the same number of first-move samples. More first successes can generate more second moves. The table includes thousands of sampled moves to the first 90% probe. The curve column averages all 24 six-family probes. Wall time depends on local worker contention and was excluded.

### Initial grid

Seeds 41–45. Each entry after the setting is mean ± SD. The last two columns use the two distinct L3 tests. The random control assigns an independent fixed unit vector to each exact string, sharing its vector bank across seeds. It has the same FiLM architecture as the matching zero-dropout flat MiniLM row.

| Fusion | Schedule | Drop | Updates to 90% | k moves to 90% | Curve % | L0 % | L1 % | L2 % | Retrieve % | Open + touch % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Concat | Flat | 0% | 155 ± 21 | 99.1 ± 14.8 | 86.5 ± 0.9 | 99.6 ± 0.8 | 83.3 ± 5.1 | 98.5 ± 3.3 | 71.6 ± 30.1 | 45.9 ± 22.0 |
| Concat | Flat | 15% | 170 ± 45 | 109.1 ± 29.4 | 86.2 ± 3.9 | 100.0 ± 0.0 | 83.9 ± 1.4 | 99.9 ± 0.2 | 87.8 ± 9.2 | 53.9 ± 27.9 |
| Concat | Flat | 35% | 170 ± 41 | 108.2 ± 27.0 | 85.7 ± 3.5 | 100.0 ± 0.0 | 85.1 ± 1.4 | 100.0 ± 0.0 | 91.3 ± 7.0 | 23.9 ± 7.0 |
| Concat | Gated | 0% | 150 ± 18 | 85.5 ± 10.7 | 88.7 ± 1.5 | 99.3 ± 1.6 | 84.2 ± 1.9 | 98.1 ± 3.2 | 97.9 ± 3.1 | 55.5 ± 19.4 |
| Concat | Gated | 15% | 155 ± 11 | 87.3 ± 5.7 | 88.6 ± 1.3 | 99.9 ± 0.1 | 87.3 ± 1.0 | 99.7 ± 0.7 | 98.0 ± 2.3 | 66.2 ± 13.7 |
| Concat | Gated | 35% | 150 ± 18 | 83.7 ± 9.3 | 88.4 ± 1.5 | 100.0 ± 0.1 | 85.3 ± 1.2 | 99.8 ± 0.4 | 99.2 ± 0.8 | 28.5 ± 10.7 |
| FiLM | Flat | 0% | 115 ± 14 | 71.9 ± 8.9 | 90.5 ± 1.1 | 100.0 ± 0.0 | 85.8 ± 2.2 | 100.0 ± 0.0 | 76.3 ± 20.1 | 44.7 ± 14.0 |
| FiLM | Flat | 15% | 110 ± 14 | 68.4 ± 8.8 | 90.3 ± 1.4 | 100.0 ± 0.0 | 87.2 ± 1.0 | 100.0 ± 0.0 | 86.1 ± 10.4 | 66.2 ± 19.4 |
| FiLM | Flat | 35% | 115 ± 14 | 71.4 ± 8.9 | 90.0 ± 1.0 | 99.8 ± 0.4 | 85.1 ± 2.4 | 99.6 ± 0.9 | 82.4 ± 21.8 | 22.5 ± 2.3 |
| FiLM | Gated | 0% | 125 ± 0 | 71.5 ± 0.1 | 91.2 ± 0.9 | 100.0 ± 0.0 | 85.9 ± 1.1 | 99.9 ± 0.1 | 96.0 ± 4.6 | 37.9 ± 18.1 |
| FiLM | Gated | 15% | 120 ± 11 | 67.9 ± 7.5 | 91.0 ± 1.1 | 99.7 ± 0.6 | 86.9 ± 2.6 | 97.1 ± 6.5 | 97.5 ± 1.6 | 55.0 ± 30.3 |
| FiLM | Gated | 35% | 130 ± 11 | 73.8 ± 5.7 | 90.7 ± 1.4 | 100.0 ± 0.0 | 85.1 ± 1.0 | 99.9 ± 0.3 | 98.5 ± 2.8 | 27.7 ± 8.4 |
| Random | Flat | 0% | 190 ± 14 | 119.7 ± 8.8 | 84.6 ± 0.6 | 99.8 ± 0.2 | 5.4 ± 3.4 | 1.7 ± 1.6 | 0.5 ± 0.4 | 0.3 ± 0.7 |

**Curriculum helped retrieval most consistently.** Across the three dropout rates, gating improved retrieval by 14.8 points for concatenation and 15.7 for FiLM. Each improved in 13 of 15 paired seed–dropout comparisons. These reuse the same five seed labels. The corresponding mean differences on open-and-touch were +8.9 and −4.3 points. Concatenation saved 20.0k sampled moves to 90% on average. FiLM was already faster and gating cost 0.5k moves on average. At 15% dropout the gates opened at updates 100 ± 18 and 75 ± 0 respectively.

**Regularization traded off different skills.** The 15% setting gave competitive lexical and two-step results across the grid. Moving gated concatenation to 35% improved retrieval slightly, but explicit open-and-touch collapsed from 67.2% to 6.1%. The 35% policy pressed the latch on every explicit trial, then closed on the correct item in 84.8% of all trials when it should have touched with open fingers. I used gated concatenation at 15% for the follow-up because it balanced retrieval and the unseen sequence in the first grid. The selection was exploratory.

**Language structure mattered.** FiLM with random sentence IDs learned its training vocabulary but failed on new strings. With MiniLM the matching model went from 1.7% to 100% on L2. Changing only the tray name on a common layout and requiring all three correct placements yielded 1.5 ± 1.1% versus 100 ± 0% across 768 layouts per seed. This rules out simply repeating the same destination. The control does not isolate pretraining from lexical overlap. A model trained on word fragments could also exploit the repeated object and destination names.

## Separating words from the physical prerequisite

The first grid left almost all plain, blocked instructions unsolved. I crossed preview with a change to the training captions. In the **generic** condition, half of training retrieval examples in expectation use the matching atomic pick request, keeping the same scene and score. All six held-out retrieval identities and every closed-case touch remain excluded. The same 232 training strings suffice.

| Seeds 41–45 | L0 | L1 | L3 retrieve | L3 open + touch | Paired plain pickup | Paired plain touch |
|---|---:|---:|---:|---:|---:|---:|
| Original | 99.9 ± 0.1 | 87.3 ± 1.0 | 98.0 ± 2.3 | 66.2 ± 13.7 | 0 | 0 |
| Generic | 94.7 ± 0.5 | 86.9 ± 1.5 | 77.8 ± 17.6 | 57.7 ± 2.9 | 20.1 ± 18.2 | 5.9 ± 11.9 |
| Preview | 100 ± 0 | 90.3 ± 1.5 | 100 ± 0 | 94.8 ± 3.3 | 100 ± 0 | 100 ± 0 |
| Both | 100.0 ± 0.1 | 88.6 ± 2.2 | 100 ± 0 | 94.9 ± 8.3 | 99.9 ± 0.2 | 99.8 ± 0.5 |

**Retention.** With the original readout, generic captions forced conflicting grip labels for the same text and global lid state. Peak-to-final atomic probe loss rose from approximately zero to 5.8 ± 3.3 points. The preview variants retained the atomic mean to within 0.1 points on average. The regular grid's largest cell-average loss was 0.8 points. This measures end-of-training loss and can miss temporary dips between probes.

**What did not replicate.** Preview's 94.8% open-and-touch result fell to 69.5% on seeds 71–75. For explicit instructions, fresh-seed success ranged from 8.3% to 100%. Reporting only the original five would badly overstate reliability.

### Where the sequence breaks

Fresh seeds with preview. Each row gives a percentage of all starts, including failures before the second move. “Wrong site” includes landings in empty space. “Wrong jaw” requires reaching the correct site. For each row the last three columns sum to first-contact success before rounding.

| L3 wording | Latch pressed | Wrong site after press | Wrong jaw after press | Complete |
|---|---:|---:|---:|---:|
| Retrieve, outcome | 100 | 0 | 0 | 100 |
| Retrieve, explicit | 100 | 0 | 0 | 100 |
| Retrieve, plain atomic | 98.4 | 0 | 0 | 98.4 |
| Touch, outcome | 100 | 2.7 | 15.8 | 81.4 ± 12.4 |
| Touch, explicit | 100 | 0 | 42.5 | 57.5 ± 41.1 |
| Touch, new wording | 100 | 0 | 65.0 | 35.0 ± 11.3 |
| Touch, plain atomic | 100 | 0 | 0 | 100 |

“Open the case and touch the red cube” resembles training requests that always ended in a grasp. The observed errors are consistent with that association. Explicit decomposition gave no dependable advantage. On L1 alone the preview policy scored 50% on touch and 100% on pick, drop, place and retrieve. Open scored 93.8%. Every L1 touch failure had the right location and the wrong grip. Unseen color terms were an additional weakness even in familiar syntax. The small template set and some ambiguous synonyms limit inference about unrestricted human instructions.

**Sensitivity to perception.** Swapping one uniformly sampled covered item's membership with one uncovered item's preserves the number of covered items. The true goal and physical latch stay fixed. This corrupts two of four labels and changes whether the requested item appears blocked about half the time. Closed plain pickup fell from 98.4% to 52.6%, and closed plain touch from 100% to 51.7%. This deliberate stress test gives no estimate of actual camera error. It demonstrates dependence on reliable object-to-container assignment.

### Embedding diagnostics

The training-only PCA uses centered, unit-normalized vectors. For each training placement I compared its first prompt with the first held-out paraphrase and with the same sentence naming the other trained tray. Projection means the learned 32-dimensional output before state fusion, with dropout off. Values below use seeds 71–75.

| Representation | Same task, new wording cosine | Same wording, different tray cosine | Variance in first two PCs |
|---|---:|---:|---:|
| Frozen MiniLM | 0.889 | 0.747 | 28.9% |
| Projected, original | 0.961 ± 0.008 | 0.750 ± 0.032 | 44.0 ± 3.9% |
| Projected, preview | 0.977 ± 0.006 | 0.752 ± 0.036 | 41.5 ± 1.9% |

The projection brought equivalent placements closer while preserving a gap for tray changes. Two axes miss most of the variance. This placement result cannot establish verb understanding, as the jaw errors illustrate.

## Decision for the SO-101

Carry forward the **frozen sentence input, small learned projection, atomic rehearsal and paired scene tests**. Start with controlled language and a single recurrent wrist policy in simulation. Test a soft object readout over visual features and memory, with containment or accessibility estimated from observations. Keep simulator identities and containment truth confined to training labels and audits. The privileged preview result is a useful upper reference for that experiment. The experiment here compared neither pixels nor real dynamics.

Require the same request to work with the object free, behind a barrier, and temporarily outside the camera view. Also require different requests to produce the correct grip on the same scene. Measure premature closure, wrong-object movement and unnecessary opening alongside success. Keep unrestricted language off hardware while grip polarity and unseen attributes remain unreliable. [Concrete follow-ups](../TODO.md#mini-workbench-exploration) stay in the project backlog. This study stopped at frozen evaluation. It did not measure sparse adaptation, curiosity bonuses or hardware execution.

## Reproduce and audit

Run from this revision using the local workbench environment. The measured installation used Python 3.12.16, Torch 2.16.0+cu132 on CPU and NumPy 2.5.5 for training. Only the cache step needs Transformers. The original cache used the local snapshot of MiniLM revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` and Transformers 4.57.3. The module can also download that revision directly. Its ignored cache is validated against the prompt bank, revision, shape and vector norms.

```bash
uv pip install --python .venv/bin/python --target outputs/encoder 'transformers==4.57.3'
PYTHONPATH=outputs/encoder .venv/bin/python -m mini_workbench.language_goals
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m mini_workbench.language_study --workers 6
OMP_NUM_THREADS=1 .venv/bin/python -m pytest -q tests/mini_workbench
```

In the dedicated worktree use `../../.venv/bin/python` for the main checkout's interpreter. For an existing model snapshot add `--local outputs/minilm` to the cache command. To compare results without rewriting the tracked CSVs, pass `--out outputs/recheck` to the study command.

- [language_runs.csv](language_runs.csv) has one row per model. The first seven fields identify the run in both files. `unlock=0` means flat sampling. `step90` is in optimizer updates. `moves90` counts all sampled action signs through that probe. `mean_joint`, `peak_atomic`, `final_atomic`, `final_joint` and `all_trays` are fractions.
- [language_eval.csv](language_eval.csv) contains 27 rows per run. Divide counts by `n` within each row. `first` includes the jaw criterion. `direct` counts first endpoints near the final target before its prerequisite, irrespective of jaw sign. `wrong_site` and `wrong_jaw` partition failed final attempts. Only implicit rows include `paired` and `swapped`. Group by level, verb **and** style to distinguish novel wording on familiar versus withheld goals. Average within each seed before computing cross-seed dispersion.
- [Tests](../tests/mini_workbench/test_language.py) check the split, cache, shuffled scene transitions, failed shortcuts, grip sign, gradients, permutation invariance, cover corruption and frozen evaluation. The earlier workbench environment and its tests are unchanged.
