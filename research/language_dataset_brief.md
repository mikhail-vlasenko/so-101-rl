# Research Brief: High-Diversity LLM-Generated Language Dataset & Dense Goal Bottleneck

**Scope:** Purely local offline NLP + dense goal-vector study, followed by a clean motor-policy verification on the existing 2.5D wrist desk (`mini_workbench/followup/`). **Do not touch MuJoCo / SO-101 yet.**
**Workspace:** Start in a dedicated git worktree branched off `lang-goals` so you inherit the `Queries + skip` wrist desk and baseline probes without modifying `master` or `lang-goals`:
`git worktree add -b lang-data .worktrees/lang-data lang-goals`

---

## 1. Why This Follow-Up Exists

In `research/language_followup_report.md`, the `Queries + skip` wrist-RGB actor with a frozen 24-D dense goal vector scored **`81.6%` delivery with `0` wrong lifts** on literal commands—proving the dense continuous vector interface works well for control—but dropped to **`40.2%` (`352` wrong lifts)** on reserved phrasings and **`12.7%`** on unseen nouns (`scrubber`, `cuboid`, `receptacle`).

Two bottlenecks caused that gap, and **both can be solved offline without the robot**:
1. **Low true linguistic diversity:** The previous 3,120-sentence bank was just a combinatorial expansion of **12 templates × 5 wrappers × 4 noun swaps** (`mini_workbench/followup/bank.py`).
2. **Naive probe training:** `mini_workbench/followup/probe.py` trained an unregularized `Linear(384 → 64 → 24)` MLP on tiny `BGE-small-en-v1.5` (33M) with plain 4-column cross-entropy + pairwise MSE, which overfit those 4 training nouns and warped unseen-synonym geometry worse than a plain linear layer (`20.9%` vs. `35.9%`).

**Core research question:**
> If we use **32 diverse LLM subagents** to generate a genuinely rich, messy, multi-speaker dataset with **rich semantic labels & hard minimal pairs**, and explore **better offline encoders and training objectives**, how close can a lightweight frozen dense bottleneck `z ∈ R^d` get to the **`81.6%` / `0` wrong-lift** literal ceiling on messy, unseen human English?

---

## 2. Dataset Generation: 32 Diverse Subagents Without Mode Collapse

Spend tokens generously to build a gold-standard, genuinely human-like robot-command dataset (target **≥6,000–10,000+ unique training sentences** plus a strictly isolated **≥1,000-sentence held-out test set** authored by **separate dedicated test subagents** who share zero templates, personas, or vocabulary lists with training writers):

1. **Spawn 32 subagents in parallel** to author independent shards of the dataset.
2. **Prevent LLM mode collapse with cryptographic entropy:**
   - Every subagent must start by running `openssl rand -hex 32` (or `openssl rand -base64 48`) to obtain a unique random seed string.
   - Instruct each subagent to derive its speaker persona, vocabulary, phrasing quirks, verbosity, politeness, idioms, sentence structure, and domain metaphors **directly inspired by / anchored to that random string**—no canned templates or repetitive wrapper expansion!
   - Mix **model tiers** across the 32 subagents where your harness supports selecting models (e.g., spawn a mix of **weaker/smaller models** alongside **stronger models**, logging the generating model and random seed per shard) to further break single-model stylistic homogeneity.
3. **Cover hard real-world phenomena (and think of more on your own!):**
   - Indirect/pragmatic requests (*"Can you get the sponge off the table for me?"*, *"I need the yellow thing out of the way"*), negation/prohibitions (*"touch it, don't pick it up"*, *"no tray this time"*), typos/casual slang/terse commands (*"sponge -> left"*), verbose multi-clause instructions, unseen object/container/color/spatial synonyms, **tasks beyond `(verb, item, destination)`** (e.g., retrieving from a closed drawer/cover, 2-step ordered instructions, relational placement), and **deliberate hard minimal pairs** (nearly identical wording with opposite intent: hold vs. place vs. touch, swapped objects/sides).
4. **Exploit big-LLM intelligence for *richer labels* (not just 4 discrete integers!):**
   - Have subagents emit richer annotations alongside each sentence—for example:
     - **Canonical intent rewrite** (e.g., messy sentence → clean canonical command) for **canonical-embedding distillation**,
     - **Explicit hard-negative / minimal-pair twins** for contrastive training,
     - **Rich continuous/multi-label physical attributes** (requires grasp? requires release? sustained hold? obstacle/container prerequisite? prohibited action? ordered sub-steps? ambiguity/underspecification?),
     - Any other high-leverage semantic supervision you design that helps compress messy English into a clean control-relevant vector `z`.
5. **Strict leakage & deduplication audit:** Normalize/deduplicate globally, verify zero string overlap, and split **by subagent/speaker AND by held-out lexical synonyms AND by held-out intent pairings** (e.g., withholding one `(item, side)` pairing just like `mini_workbench/followup/`).

---

## 3. Offline Encoder, Architecture & Training-Method Exploration

Iterate rapidly offline (seconds/minutes per fit on CPU) across three axes—don't stop at the first thing that works:

1. **Frozen text embedder diversity:** Compare `BGE-small-en-v1.5` against at least 1–2 stronger frozen embedders (e.g., `BGE-base` / `BGE-large` / `E5` / `GTE` / `MiniLM`, or multi-embedder fusion—remember the embedder runs **once per user prompt**, not per control tick!).
2. **Dense bottleneck architectures (fix the MLP overfitting failure!):**
   - Linear baseline (`Linear(D → d)`),
   - **Residual & strongly regularized MLP** (`Linear(D → d) + Dropout(MLP(D → h → d))` with LayerNorm, weight decay, and **input embedding Gaussian noise / dropout** so nonlinear refinement can't shred unseen-synonym neighborhoods),
   - **Token-level attention pooling** over frozen token embeddings (especially important for word order, negation, and 2-step sequencing where mean pooling smears order!),
   - Optional lightweight **LoRA / top-layer fine-tuning** vs. frozen embedder + probe.
3. **Training objectives (go beyond plain CE + pairwise MSE):**
   - **Supervised Contrastive / InfoNCE with hard minimal-pair negatives** (pulling messy paraphrases of the same intent together while pushing minimal-pair opposites—hold vs. place, swapped roles—apart),
   - **Canonical-target distillation** (`MSE / cosine(z(messy), stopgrad(z(canonical)))`—directly collapsing messy human phrasing onto the canonical embedding where the motor policy already gets `0` wrong lifts!),
   - **Rich multi-attribute auxiliary heads** (trained jointly on the subagent-generated physical/pragmatic labels, then **discarded at the motor boundary** so only dense `z ∈ R^d` crosses to the robot),
   - **Neighborhood/geometry-preserving regularization** so unseen words stay anchored near their pretrained synonyms.

---

## 4. Evaluation & Motor-Policy Verification

1. **Offline benchmark (multi-seed, primary):**
   - Report accuracy, top-1 retrieval, minimal-pair separation, and calibration broken down by: **unseen speakers**, **unseen synonyms/aliases**, **indirect/pragmatic holds**, **negations**, **held-out `(item, side)` combinations**, and **non-slot / 2-step commands**.
   - Include a **dataset-diversity scaling curve** (e.g., `1 vs. 4 vs. 16 vs. 32` subagents' shards, plus comparing weaker-model vs. stronger-model vs. mixed-model shards, and comparing against the old template-padded `3,120` bank!).
2. **End-to-end motor verification (decisive check on `mini_workbench/followup/`):**
   - Plug the **top 2–3 winning offline dense encoders** into the existing `Queries + skip` wrist-RGB policy (`mini_workbench/followup/policy.py`, 5 seeds × 4 omissions) **without changing the motor architecture**.
   - Measure directly whether **messy/reserved withheld placement delivery** climbs toward the `81.6%` literal ceiling and **wrong lifts** drop dramatically (especially on unseen nouns and indirect holds like *"Can you get the sponge off the table for me?"*).

---

## 5. Deliverables

1. Clean dataset builder + offline training/evaluation code under `mini_workbench/` (with passing `pytest` tests and reproducible dataset/dedup audit script; store large generated caches/JSONLs in ignored `outputs/`, compact summary CSVs under `research/`).
2. Comprehensive, evidence-backed report at `research/language_dataset_report.md` (with clear scaling/ablation comparisons and honest failure modes) ready to forward back to the main thread—answering whether a rich 32-subagent dataset + better offline bottleneck closes the messy-English gap on its own, or where a 4090 LLM front-end still remains necessary.
