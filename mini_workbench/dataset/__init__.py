"""Local English goal study. Run from the repository root.

The compact source of record is corpus/aNN.txt. The first two lines contain
the author's OpenSSL nonce and a description of the speaker. Each remaining
line gives a group, two flag sets and two utterances separated by pipes.
A-I correspond to successive pairs in data.NAMES. The first nine lines in
each group are explicit contrast pairs. Groups J and K contrast holding
with touching the same object. A dash marks no style flags. Flags are

    i  pragmatic or indirect        n  negation or prohibition
    c  self-correction               t  typo, shorthand or terse slang
    v  long or multi-clause          m  figurative language

Use data.dataset() or the cleaned commands.jsonl for analysis. The raw
sources include quarantined rows. Every JSON record includes the author's
intent code expanded to a canonical rewrite, plan attributes, flags and a
surviving twin link. These style judgments are synthetic and subjective.

Prerequisites are the followup.bank and followup.probe caches plus the
20 original skip checkpoints from followup.train. See mini_workbench.followup.
Only embed needs Transformers in the new study. Run with OMP_NUM_THREADS=1
and OPENBLAS_NUM_THREADS=1. Add --local to embed for the pinned snapshots
at the paths in embed.BACKBONES. Use a fresh outputs/dataset on a new corpus
or revision. Cached embeddings are validated against source text.

    python -m mini_workbench.dataset.data
    python -m mini_workbench.dataset.diversity
    python -m mini_workbench.dataset.embed
    python -m mini_workbench.dataset.offline
    python -m mini_workbench.dataset.replacement
    python -m mini_workbench.dataset.bias
    python -m mini_workbench.dataset.align
    python -m mini_workbench.dataset.oracle
    python -m mini_workbench.dataset.motor
    python -m mini_workbench.dataset.score
    python -m mini_workbench.dataset.summary

Compact results live in research/language_dataset. The summary command
needs only the CSVs. The omitted IDs 2 through 5 are sponge-left,
sponge-right, brick-left and brick-right. A fit excludes the corresponding
positive intent, including twins and training targets. Negative mentions
and corrected instructions may still refer to that side.

CSV interpretation
------------------
authors records the requested model, nonce, persona, unique counts and
exclusions. distribution counts retained flags by intent. diversity counts
normalized template proxies. development records validation selection and
temperature. offline scores the test set. correct means exact classification,
retrieved means closest canonical vector by cosine. pairs includes a twin
when at least one member belongs to the slice. both requires both predictions
correct. rank requires a strict cosine advantage for the true assignment
over swapping the two canonical targets. ECE uses ten equal-width bins before
and after temperature scaling. Legacy classification is constrained to ten
desk intents. Every new reader has eighteen alternatives.

motor_runs records final fits. motor compares all held-out speakers on
supported tasks with literal and reserved benchmarks. novel uses only the
original unseen-word quarter. off_table repeats a single specific hold.
prompts breaks down the new holds and withheld placements by text, with
the number of starts, correct decodes, delivered or held, and wrong lifts.
Motor fields count starts, physical wins, wrong lifts, opposite carries,
grasp and lift events, prerequisite completion, first done signals and
their validity, early stops, losses and re-grasps. See followup.evaluate.
stress uses the original paired reserved scenes. slip uses the halfway
clock in transfer.drops. diagnosis stratifies held-out speaker placements
after rollout by exact decoding or confidence of at least 0.9. exact counts
correct offline predictions in each group. swap_* replaces only the reader
on historical skip weights. No policy gets a decoded class or confidence.

replacement measures strict old four-field accuracy at fixed corpus size.
bias audits predictions of the missing item-side combination. partial
contains post-hoc offline controls on the same splits. alignment uses a
continuous affine map with frozen old skip actors and the motor schema.

offline_seeds and motor_seeds pool counts, including repeated evaluations
of shared test sentences, within each training seed. Calibration and NLL
are simple means across the four omissions. Some subsets overlap.
"""
