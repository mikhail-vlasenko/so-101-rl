# Can a dense language goal survive unfamiliar English?

27 December 2026 · [Corpus and exclusions](#what-went-into-the-corpus) · [Offline comparisons](#embedders-order-and-objectives) · [Physical results](#physical-verification) · [Reproduction and CSV definitions](../mini_workbench/dataset/__init__.py) · [Simpler requests and 24 physical goals](language_everyday_report.md)

**Richer English helped holds much more than unseen placements.** On the same 4,310 new placement starts, delivery was 25.8% for the original actor, 30.1% for the best of three retrained actors and 36.8% for the best exploratory adapter. Replacing every request with the correct literal sentence gave 81.5% with zero wrong lifts. None of the retrains beat the original 40.2% on the separate historical reserved benchmark.

**Keep the literal skip actor as a reference and test a rewrite-or-clarify front end before adopting a new motor policy.** The most revealing failure was a reader with 89.6% omitted-pair accuracy whose actor delivered only 12.0%. The motor behavior exposes errors that offline decoding can hide.

This was a local, synthetic 2.5D wrist study. We collected 10,832 utterances from 32 independent writers, compared four frozen embedders and ran 600 primary and scaling probe fits plus follow-up controls. We trained 60 wrist actors. All embedding, probe training and control runs used local CPU resources. We used no MuJoCo, real arm or human participants.

## What went into the corpus

[Original speaker files](../mini_workbench/dataset/corpus/) · [Provenance and exclusions](language_dataset/authors.csv) · [Intent and flag counts](language_dataset/distribution.csv) · [Diversity](language_dataset/diversity.csv)

Each writer started with `openssl rand -hex 32` and described how its seed shaped a speaker. The harness allowed three concurrent writers, so we ran 32 independent sessions in waves. Two early writers independently picked camera work. We then gave each writer a different broad setting while leaving voice and wording to the writer. No writer saw the other shards. We requested GPT-6.3 Astra for 16, GPT-6.2 Sol for 15 and GPT-6 Luna for one. We changed the lighter assignment to Sol after Luna mirrored both halves of the task and sometimes reversed the requested side after a correction. We excluded that shard’s 162 second-half utterances and corrected some first-half style tags.

There are 24 training, two development and six dedicated test speakers. Writers shared scene semantics and the labeling format. Test writers got separate settings and reserved vocabulary. The common scene names were available to everyone. The files contain directly authored sentences, including deliberately near-identical contrast pairs. We also requested unrelated phrasings for the same intents. The seeds and persona notes document how the voices were prompted. The committed text is the reproducible source.

The ten desk commands are joined by eight language-only intents. These add retrieving either object from a closed drawer, putting one beside the other, asking for a tray without specifying which one, and touching both objects in either order. The primary object is the one held, moved or tapped. In a double touch it is the first one tapped. The author supplies the intent through a row group and marks indirectness, negation, corrections, shorthand, verbosity and figurative language per sentence. The builder expands the intent into a canonical rewrite, nine binary plan attributes and an explicit twin link where both members survived. Style labels are subjective. The action attributes encode intended plans, including steps after asking for clarification. We spot-checked object and side mentions and reviewed flagged corrections. The labels have no independent human adjudication.

| Split | Writers | Authored | Kept | Intact pairs | Negation | Corrections | Terse or typo |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train | 24 | 8,112 | 7,419 | 1,922 | 1,724 | 1,109 | 1,492 |
| Development | 2 | 680 | 632 | 160 | 144 | 77 | 107 |
| Test | 6 | 2,040 | 2,035 | 532 | 443 | 306 | 397 |

The new training bank has 1,664 normalized words and 5,955 distinct patterns under simple object, tray and side replacement. The historical training bank before omission has 115 words and 960 patterns in 3,360 sentences. The most common pattern occurs five and fourteen times respectively. Pattern counts are a proxy and may still group or separate closely related constructions.

### Isolation and counting

We prioritized test over development over training. We normalized Unicode, case, apostrophes, punctuation and spacing, rejected normalized duplicates, removed overlaps with the historical bank and excluded repeated patterns across splits after replacing common item, tray and direction terms. A further check found ten test requests close to training examples, including an extra “please.” We stopped the first fits and rebuilt all splits and fits with an exclusion at token-trigram Jaccard ≥0.80 across splits and against the old bank. This removed 19 more candidates. The final splits share zero normalized strings and zero patterns under the specified replacements. For 2,034 test requests with trigrams, the mean maximum similarity to training is .211 and none reach .80. This cannot rule out all shared constructions.

We excluded *scrubber, scourer, cuboid, parallelepiped, receptacle, catchpan, leftmost* and *rightmost* and specified plurals from training and development. Of the 2,035 test requests, 712 use at least one reserved word. The noun slice uses the first four. This tests words unseen in the supervised study. The pretrained models may know them. Novel vocabulary was deliberately concentrated in test and does not represent expected traffic.

Each fold withholds one entire positive item–side mapping, leaving 7,007–7,040 training requests. Its commands never enter probe training, teacher targets, threshold fitting or imitation. We keep negated and corrected mentions. Speakers can also ask for the same item with no side specified. The other half of an excluded pair cannot act as a link to it. The held-out canonical sentence enters retrieval as a candidate only at evaluation. This is a closed set of 18 intentions, with synthetic English and only two objects. The data do not establish generalization to actual people, new primitives or unknown objects.

## How the comparisons work

[Development ranking](language_dataset/development.csv) · [Per-fit test metrics](language_dataset/offline.csv) · [Five-seed counts](language_dataset/offline_seeds.csv) · [Reader definitions](../mini_workbench/dataset/models.py)

All new readers output a normalized **24-D continuous vector**. We used CLS pooling for BGE-small-en-v1.5 and BGE-base-en-v1.5, and masked mean pooling for all-MiniLM-L6-v2 and E5-base-v2. We added the query prefix for E5. Fusion concatenates the four normalized embeddings and normalizes again. The motor policy gets a single precomputed vector scaled by three, just as in the original actor. Only the dense goal crosses the language boundary. The decoder and its confidence are discarded.

Each fit has 320 minibatches of 128. Half the draws come from intact contrast pairs and the rest are uniform. A diagnostic decoder scores the nine action families and two primary objects independently. Their sum gives a score for each of 18 requests. The default loss adds a pairwise cosine target based on shared attributes to cross-entropy. We varied one or more of the following.

- **Residual MLP** adds a LayerNorm and 128-unit GELU branch to the direct linear projection, with input noise, dropout and weight decay. Token attention adds four learned pools over frozen contextual BGE-small tokens. Position adds opposite early and late preferences to two pairs of heads.
- **Rich** adds physical and style supervision to the default loss. **Contrast** uses supervised contrastive learning with same-intent positives. **Geometry** preserves centered input cosine similarities. **Distill** targets the matching historical reader’s embedding of the canonical instruction. Its original probe had the same placement withheld. **Joint** uses cross-entropy with all four additions.
- **Matched** teaches a distinction only when both alternatives are observed. When sponge-left is withheld, brick-left teaches the direction while leaving the item unconstrained. Sponge-right teaches the item while leaving the side unconstrained. Brick-right teaches both. This limits the incentive to infer an object just from a direction. It uses the known design of this omission experiment.

Accuracy requires the exact intent. Retrieval takes the closest canonical vector by cosine. Pair accuracy requires both members correct. Pair ranking compares the total cosine of the correct assignment with the swapped one, counting ties as misses. Pair slices include both members if either qualifies. We report ten-bin expected calibration error before and after fitting a scalar temperature on supported development requests. The historical reader is scored among its ten possible desk requests using the joint score of the four fields. Its classification problem is easier.

We used seeds 201–205, four omissions per seed. Tables pool counts within seed, then average the five rates. ± is sample SD across seeds. Calibration errors average the fit-level values. Counts pool repetitions. Shared prompts and layouts are repeated measures. We used training writers for exploratory pilots, including one held aside to check word order. Final selection equally weights development accuracy on supported placements and all supported motor commands. We locked motor selection before seeing test scores. We label later exploratory controls separately.

## What the writing changed

[Equal-budget replacement](language_dataset/replacement.csv) uses the original BGE-small features, reader architectures, 320 updates and **3,120** examples. We replaced just the 240 sentences for each of nine supported desk intents and retained the four original color intents. Accuracy here requires all four historical fields independently correct. This stricter metric differs from ranking among legal requests below.

| Probe and wording | New desk English | Indirect holds | Negation | Requested noun alias | Omitted placement | Old reserved omission |
|---|---:|---:|---:|---:|---:|---:|
| Linear, old | 52.4% | 35.8% | 52.5% | 35.9% | 53.8% | 74.8% |
| Linear, replaced | **66.4%** | **71.1%** | 67.2% | 37.6% | 49.6% | 72.9% |
| MLP, old | 56.0% | 53.6% | 56.8% | 35.2% | 38.7% | 65.5% |
| MLP, replaced | **67.3%** | **72.5%** | 66.2% | 36.8% | 36.3% | 54.9% |

The writing change improved overall desk accuracy in all five seeds for both probes. For the linear probe the paired gain was 14.0 ± 3.3 percentage points overall and 35.2 ± 6.5 on indirect holds. The gain on unfamiliar nouns was only 1.7 ± 9.7 points. The omitted-pair score fell 4.2 ± 3.9 points. More varied requests taught the style of asking much better than they taught the missing combination.

### How many writers helped?

Using the new BGE-small linear reader on all 18 intents, nested speaker groups varied by seed. The 24-writer row uses every eligible example. The remaining eight writers were reserved throughout.

| Writers | Exact | Canonical retrieval | Both twins correct | Unseen nouns | Omitted pair |
|---|---:|---:|---:|---:|---:|
| 1 | 45.4 ± 5.1% | 37.2% | 27.3% | 23.1% | 35.7% |
| 4 | 59.9 ± 2.6% | 55.8% | 42.4% | 29.3% | 43.9% |
| 16 | 63.7 ± 0.9% | 60.8% | 47.0% | 33.3% | 48.2% |
| 24 | 64.7 ± 0.3% | 61.7% | 47.8% | 35.0% | 48.9% |
| 24, capped at 3,120 | 65.0 ± 2.3% | 61.3% | 46.4% | 39.2% | 46.6% |

The largest change came from one to four speakers. Beyond 16 the paired full-set gain was 0.9 ± 1.0 points. With 12 writers and 135 examples per supported intent, Astra gave 62.4 ± 1.0%, the lighter set of 11 Sol plus one Luna gave 61.7 ± 1.0%, and six from each tier gave 63.4 ± 1.7%. The mixed set beat the light set in three seeds, by 1.7 ± 2.2 points on average. Writing domains, seed, exclusions and model all vary. These measurements cannot establish that one writer model is intrinsically better.

## Embedders, order and objectives

The four-backbone fusion runs once per instruction and is considerably heavier than any single encoder. The lightweight part is the 24-D interface. All rows here include all 18 intents. “Both” requires both predictions correct on an explicit contrast pair.

| Reader | Exact | Retrieval | Both | Unseen nouns | Omitted | Touch then hold | Two touches in order |
|---|---:|---:|---:|---:|---:|---:|---:|
| MiniLM linear | 61.5% | 55.8% | 39.2% | 41.2% | 17.9% | 36.9% | 40.2% |
| BGE-small linear | 64.7% | 61.7% | 47.8% | 35.0% | 48.9% | 39.5% | 42.2% |
| BGE-base linear | 75.8% | 74.4% | 61.7% | **64.7%** | 64.7% | 41.1% | 46.3% |
| E5-base-v2 linear | 72.5% | 71.2% | 56.0% | 54.8% | 62.6% | 43.4% | 40.0% |
| Fusion linear | 71.6% | 69.4% | 54.6% | 47.2% | 60.2% | 49.1% | 43.7% |
| Fusion residual | 74.0% | 73.2% | 56.9% | 55.1% | 51.0% | 52.4% | 43.8% |
| + attention | 74.4% | 73.4% | 56.8% | 51.8% | 60.8% | 60.1% | 41.8% |
| + position | 76.6% | 75.2% | 60.2% | 51.8% | 60.5% | 63.1% | 57.9% |
| Position + geometry | 77.5% | 73.4% | 61.7% | 51.8% | 66.5% | 65.0% | **62.5%** |
| Position + contrast | 77.8% | 77.3% | 61.6% | 56.8% | 65.8% | 62.9% | 53.8% |
| Position + joint | 76.9% | **78.7%** | 60.5% | 52.9% | 56.4% | **68.1%** | 52.0% |
| Attention + distill | 73.9% | 77.0% | 56.5% | 51.4% | 40.3% | 65.6% | 37.6% |
| Position + matched | **77.8%** | 76.1% | **62.6%** | 55.1% | **89.6%** | 62.1% | 59.0% |

**BGE-base helped most with unfamiliar nouns in the primary grid.** BGE-base beat BGE-small on that slice by 29.7 ± 2.2 points paired. A residual branch on BGE-small alone gave 37.5% there. Position preferences improved ordered double touches by 16.1 ± 5.8 points over ordinary attention, in every seed. Even the strongest ordered-touch result left over a third incorrect.

**The loss mattered differently by task.** On the fusion residual model, exact accuracy was 74.5% with plain cross-entropy, 74.0% with the default similarity term, 74.1% with rich labels added to that default, 75.4% with contrast, 74.4% with geometry and 73.8% with distillation. Distillation raised retrieval to 75.5% but omitted-pair accuracy fell to 27.0%. On the position model the joint objective improved touch-then-hold accuracy from 63.1% to 68.1% but lowered omitted-pair accuracy in every seed.

The two development leaders were position + joint and attention + distill. On supported development placements they scored 97.6% and 98.1%. Their respective 56.4% and 40.3% on test omissions show the danger in choosing based on familiar combinations. We carried both into the motor test along with the preselected position + matched control.

### Where aggregate accuracy misleads

For position + matched, the following are results on the held-out speakers. “Rank” scores a two-way assignment with both targets supplied. A model can rank them correctly while choosing the wrong intent from all 18. ECE is shown before and after development temperature scaling.

| Slice | Exact | Retrieval | Both | Rank | ECE, raw → scaled |
|---|---:|---:|---:|---:|---:|
| All | 77.8% | 76.1% | 62.6% | 88.5% | 5.6 → 9.4% |
| Unseen nouns | 55.1% | 54.3% | 28.2% | 80.9% | 20.9 → 25.8% |
| Indirect holds | 83.9% | 84.7% | 72.7% | 92.6% | 6.6 → 8.3% |
| Negation | 76.8% | 74.8% | 64.9% | 91.8% | 7.1 → 10.5% |
| Self-correction | 69.2% | 66.6% | 47.4% | 75.9% | 10.9 → 14.6% |
| Omitted | 89.6% | 87.4% | 79.6% | 96.4% | 8.9 → 5.9% |
| Beyond the single-step desk | 72.0% | 68.2% | 53.4% | 83.9% | 8.6 → 12.7% |
| Touch then hold | 62.1% | 51.3% | 41.8% | 79.4% | 15.0 → 20.2% |
| Ordered double touch | 59.0% | 53.1% | 34.2% | 67.6% | 14.6 → 19.1% |

The drawer, relational and missing-side scores were 85.9%, 72.3% and 80.5%. Only the original ten commands were executed physically. The high calibration errors on unfamiliar nouns make a confidence-only routing rule unreliable.

### Does the matched loss just move the mistakes?

[Crossed omission audit](language_dataset/bias.csv) · [Exploratory comparisons](language_dataset/partial.csv)

**Sometimes.** The same sentence is withheld in one fold, familiar with the same destination in another, familiar with the same item in a third, and shares neither in the fourth. This lets us detect a shortcut that favors whichever combination was missing. Suppose the model never saw sponge-left. When asked for the *brick* on the left, how often does it predict sponge-left?

The last two columns focus on unseen object names. The first of those asks for the missing combination. The second asks for the other object on the same side. High recall and low confusion are both needed.

| Reader | All placements | Omitted | Omitted, new noun | False prediction of omitted, same side, new noun |
|---|---:|---:|---:|---:|
| Position, default | 82.2% | 60.5% | 32.8% | 3.6% |
| Position, matched | 85.4% | **89.6%** | **87.4%** | 47.5% |
| Position, plain cross-entropy | 83.2% | 62.9% | 35.6% | 4.3% |
| Position, partial | 85.1% | 76.1% | 59.3% | 17.9% |
| BGE-base linear, plain cross-entropy | 83.9% | 64.7% | 47.6% | 3.2% |
| BGE-base linear, matched | **87.4%** | 85.1% | 81.5% | 12.8% |
| BGE-base linear, partial | 86.5% | 77.8% | 68.9% | 7.8% |

After seeing the primary scores we ran five exploratory controls on the same splits, including plain cross-entropy and a 75% matched, 25% ordinary loss. The BGE-base matched reader kept much more of the same-side distinction. Its 87.4 ± 0.2% is a useful hypothesis for replication on new speakers. It did not participate in motor model selection.

## Physical verification

[Training runs](language_dataset/motor_runs.csv) · [Physical results by command](language_dataset/motor.csv) · [Per-seed results](language_dataset/motor_seeds.csv) · [Individual requests](language_dataset/prompts.csv)

We trained three complete sets of Queries + skip actors using the same initializations, scene streams, corrective imitation, auxiliary losses and 16 × 100 updates as the original. Only the frozen text inputs changed. All actors see wrist RGB, motor feedback and one 24-D goal direction. The physical scorer evaluates the original request through 40 actions, with a wrong lift disqualifying the episode. A hold requires a centered lifted object for 15 ticks. A placement requires release with full footprint clearance, settling and withdrawal. Completion estimates never end the rollout.

Every one of the 1,174 supported test sentences runs once per layout bank for every actor. Layouts repeat after 64 starts per task. We compare the 431 withheld placement sentences across two banks and five seeds, giving 4,310 starts. The unseen-noun subset contains 1,440 starts. The [historical study](language_followup_report.md#where-to-inject-the-goal) used 2,560 reserved omission starts, 640 with unseen words. We reproduced those counts and matched all original skip command, stress and halfway-slip rows in the shared protocol. A full retrain of seed 201 with sponge-left withheld reproduced the original skip weights exactly.

### The same interface produced different outcomes

The first two new rows were selected on development. The third tests the missing-pair shortcut. Each cell gives **delivery percentage / wrong-lift count**. “Old novel” is the old unseen-word quarter. “New nouns” requires a reserved object name in a new test request. All columns with paired numbers concern withheld placements.

| Queries + skip | Literal / 2,560 | Old reserved / 2,560 | Old novel / 640 | New speakers / 4,310 | New nouns / 1,440 |
|---|---:|---:|---:|---:|---:|
| Historical linear | **81.6 / 0** | **40.2 / 352** | **12.7 / 286** | 25.8 ± 6.1 / 1,137 | 8.3 / 662 |
| Position + joint | 60.7 / 14 | 36.4 / 469 | 9.4 / 360 | **30.1 ± 10.5 / 1,079** | 9.0 / 889 |
| Attention + distill | 47.0 / 0 | 24.9 / 531 | 4.1 / 438 | 20.3 ± 13.6 / 1,142 | 5.4 / 968 |
| Position + matched | 24.0 / 0 | 17.2 / 306 | 6.1 / 272 | 12.0 ± 6.3 / 871 | 7.9 / 723 |

Position + joint gained **4.2 ± 6.9 points** on new withheld placements, improving in four seeds. It delivered 182 more and made 58 fewer wrong lifts. On new nouns it made **227 more wrong lifts** for only nine additional deliveries. On the old reserved bank the paired difference was −3.8 ± 10.3 points. All three retrained actors lost literal delivery in all five seeds.

| New test requests | Familiar placement | Centered hold | Indirect hold | Touch | Touch then hold |
|---|---:|---:|---:|---:|---:|
| Starts | 12,930 | 10,520 | 5,200 | 10,560 | 8,640 |
| Historical linear | 44.0% | 46.8% | 41.5% | 66.1% | 0.8% |
| Position + joint | 71.8% | 79.1% | **80.9%** | 83.9% | 4.6% |
| Attention + distill | 69.9% | 77.0% | 79.2% | 82.7% | 3.3% |
| Position + matched | **73.2%** | 77.0% | 77.8% | 82.3% | 3.8% |

On familiar placements position + joint gained 27.8 ± 2.8 points and cut wrong lifts from 1,812 to 776. On indirect holds it gained 39.4 ± 6.2 points, with 545 wrong lifts versus 978. Each gain appeared in every seed. Touch then hold still succeeded in only 401/8,640 starts despite 68.1% offline decoding.

### Did the actor use what the probe knew?

[Decoder versus action](language_dataset/diagnosis.csv) partitions the same new omitted starts after rollout. Position + joint delivered 1,163/2,430 when decoded correctly and 133/1,880 when misread. The corresponding wrong-lift counts were 124 and 955. The matched reader decoded 3,862/4,310 correctly, yet even **within those correct decodes** the arm delivered just 510 and made 689 wrong lifts. It carried toward the opposite side on 1,443 of all 4,310 starts, versus 274 for the historical actor.

For example, test writer a29 asked *“No brick please, just put the sponge in the right tray.”* All five matched probes decoded it correctly. Across both banks the corresponding actors made nine wrong lifts in ten starts and zero deliveries. Its [left-side twin](language_dataset/prompts.csv) had eight correct decodes out of ten and ten wrong lifts. These examples illustrate a failure mode. The decoder sees the same vector as the motor network but its choice never controls the arm.

Confidence did not resolve this. Among the 2,816 omitted starts where the matched decoder gave at least 90% confidence after development calibration, 2,738 were decoded correctly, but only 451 were delivered. The arm made 290 wrong lifts. This distinction matters for any plan to use a text classifier as a safety check.

### Can a reader replace the old one without retraining the arm?

The two direct swaps target the earlier linear probe’s coordinate system and leave every motor weight frozen. The [affine adapters](language_dataset/alignment.csv) instead fit a 24-to-24 ridge map on supported training sentences and their historical canonical directions, followed by normalization. There is no class lookup at inference. The BGE-base adapters are exploratory follow-ups to the error audit.

The [perfect-rewrite reference](language_dataset/oracle.csv) sends the correct literal sentence to the old skip actor on exactly the same layout as each new request. This gave **3,514/4,310 placements (81.5 ± 11.5%) and zero wrong lifts**. On the 1,440 unfamiliar-noun requests alone it gave 1,188 placements (82.5%). It assumes perfect knowledge of the request and is a reference for what fixing language could buy this actor. No real front end was used.

| Reader on frozen actor | New placement | Wrong / 4,310 | Unseen noun delivery | Wrong / 1,440 | Old reserved | Literal | Indirect hold |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 25.8% | 1,137 | 8.3% | 662 | 40.2% | 81.6% | 41.5% |
| Direct distill | 33.3% | 1,135 | 9.1% | 967 | 36.3% | 62.7% | 81.0% |
| Direct position + joint | 33.9% | 1,126 | 7.3% | 911 | 29.7% | 62.4% | 80.3% |
| Adapt position + joint | 34.6% | 1,271 | 6.6% | 1,031 | 34.1% | 66.2% | 81.7% |
| Adapt position + matched | 36.8% | 983 | 11.0% | 798 | 33.6% | 73.1% | 79.0% |
| Adapt BGE-base linear | 29.2% | 1,041 | 8.8% | 742 | 29.0% | 45.1% | 77.4% |
| Adapt BGE-base matched | 30.0% | 891 | 10.0% | 636 | 32.0% | 51.5% | 77.1% |

Direct distillation raised indirect holds by 39.6 ± 4.8 points in paired runs. On *“Can you get the sponge off the table for me?”* the original actor made 47/2,560 holds and the direct replacement made 2,556, both with zero wrong lifts. These are repeated physical tests of **one** sentence. Across 5,200 indirect holds the direct swap made 400 wrong lifts, down from 978.

BGE-base matched reduced wrong lifts on the old reserved benchmark from 352 to 203 at a cost of 210 deliveries. It still made 636 wrong lifts on the new 1,440 unseen-noun placements. Correct decoding in the probe’s coordinate system is insufficient evidence that the actor will use the direction correctly.

### Paired controls and completion

[Stress trials](language_dataset/stress.csv) and [slip recovery](language_dataset/slip.csv) use the original reserved omitted requests. Every condition has 2,560 starts, except the final recovery denominator which counts actual halfway slips by tick 40. Patches occupy the same 4×4 region. The last column allows 40 ticks after the slip.

| Actor | Dark | Six blank ticks | Table patch | Sponge patch | Brick patch | Reject grip | Shift tray | Recovered |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 0.4% | 29.3% | 41.1% | 37.1% | 34.0% | 31.9% | 32.3% | 428/1,255 |
| Position + joint | 0.4% | 24.6% | 37.3% | 33.4% | 33.9% | 28.5% | 27.6% | 349/1,187 |
| Attention + distill | 0.2% | 15.2% | 25.5% | 23.6% | 22.2% | 18.3% | 19.9% | 236/1,101 |
| Position + matched | 0.4% | 9.8% | 17.3% | 15.4% | 18.1% | 10.1% | 10.7% | 126/411 |

Changing only the noun given to position + joint produced 2,530 wrong lifts. Flipping its side produced 2,351 opposite carries and zero wins. The judge always retained the original request. These controls show dependence on both text and vision. Slip exposure differs substantially by policy.

The rule requiring three consecutive `p_done` readings above 0.90 gave 39.1% mean first-signal precision and 67.8% coverage on **new withheld placements only**. Position + joint gave 38.2% and 60.1%. The separate rim verifier from the [completion study](language_followup_report.md#what-improved-p_done) was not attached. Better language scores alone do not justify automatic termination.

## What this says about a 4090 front end

**We did not establish a hardware requirement.** No 4090 or large-model rewrite was tested. A small learned reader made a large difference for indirect holds. Unfamiliar nouns, corrections, missing destinations and paired role or order changes remain poor candidates for unattended execution. Even a perfectly decoded intent can be used incorrectly by the controller.

The strongest next comparison is a local front end that can rewrite or ask for clarification, measured against the same frozen literal actor and the perfect-rewrite reference. Use independently collected human requests. Require a noun-swap control on the same side, allow abstention and count wrong lifts per original request alongside accepted deliveries. Compare the larger model to the BGE-base reader at matched acceptance rates. This would separate the value of extra language capacity from the value of simply declining difficult inputs. Separately test whether the motor network can follow canonical requests across held-out combinations before expanding the vocabulary again.

[Reproduction commands and data dictionary](../mini_workbench/dataset/__init__.py) · [Original reader and motor protocol](language_followup_report.md) · [Per-writer provenance](language_dataset/authors.csv). Runs used the parent Python environment and pinned local model snapshots on CPU. The expanded JSONL, vectors and checkpoints stay in ignored outputs. The compact writer sources and all reported counts are versioned.
