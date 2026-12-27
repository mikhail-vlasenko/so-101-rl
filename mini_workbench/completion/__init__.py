"""Offline completion checks on the variable-grip wrist desk.

Prerequisites are the followup.bank and followup.probe caches and the final
loaded and skip actors from followup.train. See mini_workbench.followup for
the original commands. Keep OMP_NUM_THREADS=1 and OPENBLAS_NUM_THREADS=1.
Only text needs Transformers. Omit --local to fetch the pinned BGE revision
instead of reading outputs/transfer/bge. The camera step trains the shared
pixel classifier if outputs/transfer/pixel_lookup.npy is missing.

    python -m mini_workbench.transfer.camera
    python -m mini_workbench.completion.text --local
    python -m mini_workbench.completion.rim
    python -m mini_workbench.completion.collect --workers 7
    python -m mini_workbench.completion.models --workers 7
    python -m mini_workbench.completion.guard
    python -m mini_workbench.completion.audit --workers 6
    python -m mini_workbench.completion.chain --workers 6
    python -m mini_workbench.completion.transfer
    python -m mini_workbench.completion.boundary
    python -m mini_workbench.completion.summary

Weights and rollout caches use about 4 GiB in outputs/completion. Only
summary needs just the published tables. All tables live in research/completion.
Join run to the loaded actor in research/language_followup/runs.csv. Each
fit omits one item-side request throughout training and validation.

Tables
------
* rim measures static containment. Both images in a pair must be classified
  correctly at 0.5 for both to count. rank requires a strictly higher score
  inside. identical_rgb compares the full view stack before segmentation.
* thresholds records the rule and counts on 432 development starts per fit.
  Threshold 1 means abstain. Fixed always uses the original 0.9 for 3 ticks.
  Cautious and strict use empirical budgets, with no statistical guarantee.
* commands and controls score each episode at the first signal. win counts
  any success in 40 actions, valid requires success at that signal. early
  includes signals on never-successful starts. within4 counts valid signals
  at most four ticks after first success. lag sums valid delays. exposed
  counts actual physical interventions. invalid_exposed counts invalid
  signals anywhere in these episodes, including before the intervention.
* calibration counts individual frames including tick zero. fp uses >0.9,
  top uses >=0.9, top_score sums probabilities. Each row reports its own
  Brier score and ten-bin ECE. Agreement scores use the minimum each tick.
* pairs uses teacher actions on the omitted placement. inside counts valid
  decisions, early_inside counts invalid ones, outside counts all signals on
  the failed twin. correct_pair requires valid inside and silence outside.
* chains uses real switches on each verifier's own signal. held counts first
  wins, sent counts switches and valid counts correct switches. dropped,
  delivery and clean require valid. second includes signals following invalid
  switches. approved requires both signals valid, invalid_chain is the rest.
  confirmed also requires clean delivery and eight ticks of stability.
* transfer repeats fixed rules on new layouts. actor identifies the motor
  policy. literal substitutes a canonical prompt only at the verifier.
* boundary replays the two motor policies at four offsets on another bank.
  starts counts all attempts and exposed counts actual releases perturbed.
  n keeps matched motor feedback with a win only inside. Other outcomes
  follow pairs. Each offset measures clearance at the chosen edge.
* seeds pools both banks and four omissions within seed, with one row per
  model, rule and seed. abstain counts fits with no eligible development rule.
"""
