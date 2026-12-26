# Research Brief: Language-Embedding Goal Conditioning for Zero-Shot & Sparse-Transfer Manipulation

**Scope:** Local `mini_workbench/` testbed on this M4 Pro VM (12 ARM64 CPU cores, ~1.45M env steps/sec in NumPy). **Do not port to MuJoCo / SO-101 yet**—all findings here inform a later transfer to the real 3D wrist-camera SO-101 arm.
**Workspace:** Another session is actively working in the main checkout, so **start in a dedicated git worktree** (e.g., `git worktree add -b lang-goals .worktrees/lang-goals HEAD`).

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

## 3. Core Design Challenge: Sufficient Diversity (Think Beyond 8 Points)

A frozen 384-D text encoder over only 8 fixed atomic task strings will degenerate into 8 memorized orthogonal IDs and fail zero-shot. **Treat the axes below as a starting point, not an exhaustive recipe**—actively design additional task, environment, linguistic, and training-time sources of diversity on your own, always asking **what will transfer cleanly to a full 3D wrist-camera manipulation setup (SO-101)** rather than relying on 2D toy shortcuts:

1. **Task & environment diversity in Stage 1:** Expand beyond the 8 rigid atomic skills (e.g., randomized layouts, parameterized/multi-goal tasks, held-out compositional splits, hindsight captioning / HER-Lang, or richer multi-object interactions you invent) so language actually spans a broad behavioral space with realistic 3D analogues.
2. **Linguistic & prompt-granularity diversity:** Maintain strict **train vs. held-out paraphrase splits**, and contrast **terminal-only prompts** (e.g., *"put the block in the tray"*—testing whether language avoids or repeats `goal_substate`'s myopic attractor) against **compositional prompts** (e.g., *"unlock switch A, open the drawer, pick up the block, and place it in the tray"*), plus any other natural prompting schemes worth testing.
3. **Architecture & regularization diversity (stay bitter-lesson-pilled):** Explore conditioning designs (e.g., concat vs. FiLM/attention, low-rank projection, embedding dropout/noise, encoder comparisons) and tune them systematically.
4. **Statistical & seed rigor:** Run **≥5 Stage 2 seeds** per condition and vary **Stage 1 pretraining seeds** too so results reflect pretraining variance, not just Stage 2 rollouts.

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

## 5. Deliverables

1. **Code & tests:** Clean module(s) under `mini_workbench/` (reusing `env.py`, `curiosity.py`, `metrics.py`, `flat_transfer.py`) + passing pytest suite under `tests/mini_workbench/`.
2. **Compact data artifacts:** Per-seed summary CSV(s) under `research/` (matching `research/mini_workbench_goal_reps_v1.csv`).
3. **Comprehensive report:** `research/language_goal_report.md` (plus an optional graph-first HTML/SVG explainer, visually verified if HTML) structured to be forwarded directly back to the main research thread—covering:
   - Experimental plan and the diversity / 3D-transferability choices you made,
   - Zero-shot results (paraphrases, unseen combos, unseen multi-step chains),
   - Multi-seed Stage 2 sparse-transfer curves & bottleneck breakdown vs. `onehot` / `HILP`,
   - Ablations, failure modes, and tuning takeaways,
   - Concrete, honest recommendation on whether and how to bring language embeddings onto the full 3D wrist-camera SO-101 arm.
