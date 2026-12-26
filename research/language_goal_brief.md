# Research Brief: Language-Embedding Goal Conditioning for Zero-Shot Manipulation

**Scope:** Local `mini_workbench/` testbed on this M4 Pro VM (12 ARM64 CPU cores, ~1.45M env steps/sec in NumPy). **Do not port to MuJoCo / SO-101 yet**—all findings here inform a later transfer to the real 3D wrist-camera SO-101 arm.
**Workspace:** Another session is actively working in the main checkout, so **start in a dedicated git worktree** (e.g., `git worktree add -b lang-goals .worktrees/lang-goals HEAD`).

---

## 1. Context & Goal

We have completed a 390-run exploration & goal-representation study in `mini_workbench/` (see `research/mini_workbench.md`, `research/mini_workbench_explainer.html`, and `research/mini_workbench_goal_reps_v1.csv`):

- **Curiosity is settled for now:** **Success-Gated BN-RND** (`BN-RND * clip(1 - rolling_sr / 0.50, 0, 1)`) reliably solves sparse flat-continuous transfer (`10/10 = 1.00`, 0 collapses).
- **Goal-photo conditioning doesn't fit our real robot:** Contrastive HILP (`φ(g) − φ(s)`) accelerated transfer `4.4×` over one-hot, **but** requires a solved-scene goal observation `g`—impractical under wrist-camera partial observability and awkward to stage/photoshop on a real desk.
- **Terminal-only sparse masks backfired:** Conditioning only on `block_in_tray = 1` (`goal_substate`) created a myopic reflex (flying straight to the empty tray when a prerequisite was unmet).

This workstream isolates **task encoding for zero-shot generalization**:
> Can **frozen pretrained language embeddings** (`π(a | obs, embed(text))`) inside **one flat continuous network** (no discrete skill routers, no frozen sub-policies) generalize **zero-shot** across unseen phrasings, unseen `(verb, object, target/attribute)` combinations, and natural **1–2 step** manipulation goals (e.g., *"get the block from the drawer"*)?

*(We do **not** need long artificial 4-step puzzle chains here—focus on realistic 1–2 step manipulation and compositional object/attribute/target generalization that actually maps onto a 3D SO-101 desk.)*

---

## 2. Existing Codebase & Local Environment

- **Environment & setup freedom:** `mini_workbench/env.py` (`MiniWorkbenchEnv`, `OBS_DIM = 31`, `ACT_DIM = 3`, `randomize_layout=True`) is just a fast starting point. **Feel completely free to modify, extend, or build a new fast vectorized env and training setup** (new objects, colors/attributes, containers, zones, obs structure, reward/curriculum mechanics)—we don't care about preserving its current internals as long as it stays fast, clean, and genuinely tests zero-shot language generalization well. (If you touch existing modules, keep existing `tests/mini_workbench/` passing, or keep the new env cleanly separated.)
- **Training & curiosity utilities:** `mini_workbench/flat_transfer.py` (`AR(1) ρ = 0.70`, KL-adaptive LR, `Gated BN-RND`), `mini_workbench/goal_transfer.py`, `mini_workbench/metrics.py`.
- **Local Python env:** `.venv/` (`torch`, `numpy`, `pytest`, `matplotlib`, `playwright`). Note: `transformers` / `sentence-transformers` are **not yet installed**; install a small frozen text encoder (e.g., `all-MiniLM-L6-v2` or CLIP text) or compare encoders, and **precompute/cache text embeddings** so parallel RL workers incur zero encoder overhead.

---

## 3. Training Structure: Curriculum Multi-Task Training & Diversity

Rather than the old curiosity-focused Stage 1 → Stage 2 RL split, structure this as **Curriculum Multi-Task Training → Zero-Shot Evaluation**:

1. **Curriculum progression (ablate vs. flat joint training):**
   - Start with **atomic primitives** so the policy grounds basic verbs, objects, attributes, and spatial targets into the language space cleanly before adding harder tasks.
   - Progressively unlock/mix in **natural 2-step & conditional goals** (e.g., *"get the block from the drawer"*, *"put object X away in the drawer"*, *"unlock and open the drawer"*)—keeping atomic skills in the mix to prevent forgetting.
   - Directly compare **success-gated curriculum vs. flat joint training** on both training efficiency and held-out zero-shot accuracy.
2. **Design genuine diversity on your own (think for full 3D SO-101 transfer):**
   - A 384-D text encoder trained on only 8 fixed strings will degenerate into 8 memorized IDs. **Treat these directions as a starting point, not a ceiling**—invent additional task, object, spatial, linguistic, and training-time diversity yourself, always asking **what generalizes to a real 3D wrist-camera robot arm**:
     - *Compositional task space:* randomized layouts, multiple interactable objects/attributes/destinations so held-out `(verb, object, target)` pairs genuinely test recombination, plus natural 2-step preconditions and optional hindsight captioning (HER-Lang).
     - *Linguistic diversity:* strict **train vs. held-out paraphrase splits**, plus contrasting **outcome-level prompts** (*"get the block from the drawer"*) vs. **explicit 2-step prompts** (*"open the drawer and pick up the block"*) to check for myopic-attractor failure modes.
     - *Architecture & regularization:* compare conditioning mechanisms (e.g., concat vs. FiLM/attention, low-rank projection, embedding dropout/noise, encoder choices) and tune systematically.
3. **Seed rigor:** Vary **training seeds** (not just eval seeds) across ≥3–5 independent runs on key comparisons so zero-shot variance is measured honestly.

---

## 4. Evaluation Protocol: Zero-Shot Generalization Ladder (+ Optional Adaptation)

Evaluate the frozen trained policy (**0 gradient updates**) across a clean generalization ladder:

- **L0 · In-distribution:** seen tasks, seen phrasings (sanity check).
- **L1 · Lexical zero-shot:** seen tasks with **held-out paraphrases** (unseen wording/syntax).
- **L2 · Recombinatorial zero-shot:** **held-out combinations** of seen primitives, objects, attributes, or targets (e.g., unseen object→destination pairs, unseen parameter settings).
- **L3 · Natural 2-step zero-shot:** **held-out 2-step / precondition tasks** (e.g., *"get the block from the closed drawer"*, comparing outcome-level vs. explicit step prompts, plus per-milestone diagnostics and myopic-attractor checks).
- **Optional secondary check (sparse adaptation):** Only where L2/L3 zero-shot falls short of 100%, check whether `Gated BN-RND` sparse RL fine-tunes the language policy faster than an opaque `onehot` control.
- **Representation diagnostics:** Cosine similarity / PCA of frozen vs. projected embeddings and clear failure-mode analysis (paraphrase brittleness, instruction neglect, myopic attractors, forgetting under curriculum).

---

## 5. Deliverables

1. **Code & tests:** Clean module(s) under `mini_workbench/` + passing pytest suite under `tests/mini_workbench/`.
2. **Compact data artifacts:** Per-seed summary CSV(s) under `research/`.
3. **Comprehensive report:** `research/language_goal_report.md` (plus an optional graph-first HTML/SVG explainer, visually verified if HTML) ready to be forwarded back to the main thread—covering:
   - Experimental plan, curriculum design, and the diversity / 3D-transferability choices you invented,
   - Zero-shot results across L0–L3 (with multi-seed variance),
   - Curriculum vs. flat joint training and architecture/regularization ablations,
   - Failure-mode analysis,
   - Concrete, honest recommendation on whether and how to bring language embeddings onto the full 3D wrist-camera SO-101 arm.
