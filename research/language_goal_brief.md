# Research Brief: Language-Embedding Goal Conditioning for Zero-Shot & Sparse-Transfer Manipulation

**Scope:** Local `mini_workbench/` testbed on this M4 Pro VM (12 ARM64 CPU cores, ~1.45M env steps/sec in NumPy). **Do not port to MuJoCo / SO-101 yet**—all findings here inform a later transfer to the real wrist-camera SO-101 arm.

---

## 1. Context & Why Language Embeddings

We have completed a 390-run exploration & goal-representation study in `mini_workbench/` (see `research/mini_workbench.md`, `research/mini_workbench_explainer.html`, and `research/mini_workbench_goal_reps_v1.csv`). Three findings anchor this handoff:

1. **Curiosity is largely solved for this regime:** **Success-Gated BN-RND** (`BN-RND * clip(1 - rolling_sr / 0.50, 0, 1)`) and **Slow-Fit Decaying RND** (`update_proportion = 0.0625`) both solve **10/10 = 1.00** (0 collapses) on flat end-to-end continuous 3-step and 4-step chains with terminal-only sparse rewards. Raw-RND Go-Explore state resets failed (`0/5` on 4-step) due to distractor archive pollution.
2. **Goal-photo methods don't fit our real robot:** Self-supervised **Contrastive HILP** (`φ(g) − φ(s)`) cut 4-step sparse transfer **4.4×** over opaque one-hot (`164k` vs. `721k` steps to ≥80%), **but** requires a solved-scene goal snapshot `g`—impractical on a wrist-only camera (partial observability hides distant switches/drawers) and awkward to author ("photoshopping/staging the real table").
3. **Terminal-only sparse masks backfire:** Conditioning only on `block_in_tray = 1` (`goal_substate`) scored #1 in Stage 1 (`96.8%`) yet finished **last** in Stage 2 (`881k`, slower than opaque `onehot`, and `3/5` on 3-step) because it triggered a myopic Stage 1 attractor (empty gripper flying straight to the tray).

**Research question for this workstream:**
> Can **frozen pretrained language embeddings** (`π(a | obs, embed(text))`) inside **one flat continuous network** (no discrete skill routers, no frozen low-level sub-policies, no hand-crafted milestones) enable genuine **zero-shot generalization** to unseen phrasings and unseen multi-step tasks—and accelerate **Stage 2 sparse-reward transfer** with `Gated BN-RND`—while remaining fully compatible with a future wrist-camera SO-101 policy?

---

## 2. Existing Codebase & Baselines to Build On

- **Environment:** `mini_workbench/env.py` (`MiniWorkbenchEnv`, `OBS_DIM = 31`, `ACT_DIM = 3`, supports `randomize_layout=True`, 8 atomic skills + 4 unseen 2–5 step sparse chains).
- **Flat transfer & curiosity:** `mini_workbench/flat_transfer.py` (`AR(1) ρ = 0.70`, KL-adaptive LR, `Gated BN-RND`, detached-`log_std` SIL).
- **Goal-representation harness:** `mini_workbench/goal_transfer.py` (Stage 1 + Stage 2 multi-seed benchmark, zero-shot tail diagnostic) and `tests/mini_workbench/test_goal_transfer.py`.
- **Local Python env:** `.venv/` (`torch`, `numpy`, `pytest`, `matplotlib`, `playwright`). Note: `transformers` / `sentence-transformers` are **not yet installed**; install a small frozen text encoder (e.g., `all-MiniLM-L6-v2` or CLIP text) or compare encoders, and **precompute/cache text embeddings** so parallel RL workers incur zero text-encoder overhead.
- **Reference Stage 2 baselines (fixed layout, `Gated BN-RND`, 5 seeds, median steps to 1st win / ≥80% eval):**
  - `onehot` (opaque zero-init slot 8): 3-step `130k / 401k` · 4-step `250k / 721k` (`10/10 = 1.00`)
  - `goal_substate` (terminal-only mask): 3-step `453k / 803k` (`3/5`) · 4-step `408k / 881k` (`5/5`)
  - `goal_contrastive` (HILP upper-bound ref): 3-step `3k / 82k` · 4-step `24k / 164k` (`10/10 = 1.00`)

---

## 3. Core Design Challenge: Sufficient Diversity (Don't Just Memorize 8 Points!)

A frozen 384-D text encoder over only 8 fixed atomic task strings will degenerate into 8 memorized orthogonal IDs and fail zero-shot. **Plan and build genuine diversity across four axes:**

1. **Task & behavioral diversity in Stage 1 (avoiding the 8-point trap):**
   - Expand Stage 1 beyond the 8 rigid fixed-layout tasks where helpful—e.g., `randomize_layout=True`, richer parameterized atomic goals (slider left/mid/right, switch/button ON vs. OFF, move block to multiple named zones/corners/tray/drawer), AND/OR **short 2-step compositional training tasks** (holding out unseen 2-, 3-, and 4-step combinations for strict zero-shot evaluation!).
   - Explicitly investigate **hindsight relabeling / hindsight captioning (HER-Lang)**: automatically describing what an episode actually achieved in text (e.g., *"opened drawer"*, *"flipped switch A and opened drawer"*) so the policy learns grounded compositional language rather than fixed scripts.
2. **Linguistic & prompt-granularity diversity:**
   - Maintain strict **train vs. held-out paraphrase splits** (synonyms, varied syntax, concise vs. verbose phrasings) to test true semantic grounding vs. string memorization.
   - Explicitly contrast **prompt granularity** on unseen multi-step tasks:
     - **Terminal-only prompt:** e.g., *"put the block in the tray"* (tests whether language avoids or repeats `goal_substate`'s myopic attractor!).
     - **Compositional prompt:** e.g., *"flip switch A, open the drawer, pick up the block, and put it in the tray"* (natural for language—unlike multi-hot, it stays cleanly inside the text-embedding manifold!).
     - **Abstract / goal-level vs. step-by-step prompts** and **paraphrased unseen chains**.
3. **Architecture & regularization diversity (tune cleanly, stay bitter-lesson-pilled):**
   - Compare conditioning mechanisms: simple concat (`[obs, proj(e)]`) vs. **FiLM modulation** (`γ(e) * h + β(e)`) vs. residual/attention conditioning, with **embedding dropout / Gaussian noise / low-rank bottleneck** to prevent overfitting to training sentences.
   - Compare at least 2 distinct frozen embedding families (or embedding + learned projection vs. bag-of-concepts/compositional control) if practical.
4. **Statistical & seed rigor:**
   - Run **≥5 Stage 2 seeds** per condition—and test **multiple Stage 1 seeds** (not just one shared Stage 1 checkpoint) so conclusions reflect pretraining variance too.

---

## 4. Required Experiments, Diagnostics & Acceptance Criteria

Evaluate every candidate along **three clean axes** (keep Discovery, Credit Assignment, and Retention separated using `mini_workbench/metrics.py`):

1. **Zero-shot evaluation (0 Stage 2 gradient steps):**
   - Seen atomic skills under **held-out paraphrases** (lexical generalization).
   - **Held-out atomic parameter combos** (e.g., unseen target state/object combinations).
   - **Unseen 2-, 3-, and 4-step compositional tasks** under both **terminal-only** and **compositional** prompts—report full completion rate **plus** per-milestone diagnostics (`ever_unlocked`, `ever_opened`, `ever_picked`, and myopic-attractor distance checks like `dist_tray` at `t = 0`).
2. **Stage 2 sparse-reward transfer (`Gated BN-RND`, terminal reward only):**
   - Compare best language-conditioned variants (both terminal-only and compositional prompts) directly against `onehot` (and `goal_contrastive` reference) on 3-step `unlock_open_flip` and 4-step `unlock_open_pick_place` (plus randomized-layout transfer if Stage 1 trains randomized!).
   - Report Discovery (`Disc.`, `Med. 1st Win`), Credit Assignment (`Conv. ≥80%`, `Med. Steps→80%`, `Med. ΔSteps→80%`), and Retention (`Peak`, `Final`, `Collapses`).
3. **Representation diagnostics & failure analysis:**
   - Inspect cosine similarity / PCA of the frozen and projected task embeddings (do compositional prompts sit where expected relative to atomic skills?).
   - Clearly document **what broke** (e.g., myopic attractors, prompt-length sensitivity, instruction neglect, paraphrase collapse) and what fixes actually moved the needle.

---

## 5. Deliverables & Standards

Follow `AGENTS.md` conventions (fail fast, single source of truth, no `**kwargs`/`getattr` magic, generated runs/caches/PNGs in ignored `outputs/`, preserve untracked `SO101_WEEK_2026-12-24.md`, verify `pytest` before committing):

1. **Code & tests:** Clean module(s) under `mini_workbench/` (reusing `env.py`, `curiosity.py`, `metrics.py`, `flat_transfer.py`) + unit/smoke tests under `tests/mini_workbench/` (all passing).
2. **Compact data artifacts:** Per-seed summary CSV(s) under `research/` (matching `research/mini_workbench_goal_reps_v1.csv`).
3. **Comprehensive report:** `research/language_goal_report.md` (and optional graph-first HTML/SVG explainer, visually verified via headless Chromium if HTML) structured for direct forwarding back to the main research thread—covering:
   - Experimental design & diversity choices made,
   - Zero-shot results (paraphrases, unseen combos, unseen multi-step chains),
   - Multi-seed Stage 2 sparse-transfer curves & bottleneck breakdown vs. `onehot` / `HILP`,
   - Ablations & hyperparameter/regularization takeaways,
   - Concrete, honest recommendation on whether and how to bring language embeddings onto the wrist-camera SO-101 arm.
