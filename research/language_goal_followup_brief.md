# Follow-Up Brief: Dense Language Bottleneck, `p_done` Head, and Goal Injection on the Wrist Desk

**Context:** Continuation of your work on the `lang-goals` worktree (`transfer_report.md`, `transfer_review.md`, `transfer_rerun.md`, `replay.html`). Your spatial-query RGB result (`88.1%` / `0` wrong lifts vs. `24.7%` / `173` wrong lifts for concat), simulator audit, and disturbance/hold diagnostics were super valuable. Stay local on the 2.5D wrist desk (no MuJoCo yet).

This follow-up addresses four direct pushbacks from reviewing those results:

---

## 1. Scale Up Language Training Diversity (**≥3,000 Training Sentences**)

Your 2.5D transfer desk only trained on **25–30 sentences** (`5–6 commands × 5 templates`), and even the first desk used only 232—far too few for a 384-D encoder, which explains why phrases like *"Can you get the sponge off the table for me?"* and color aliases broke.

- Build a **large, diverse offline sentence bank**: **≥3,000 unique training sentences** (and **≥500 strictly held-out test sentences**) spanning varied syntax, conversational/indirect requests, synonyms/aliases (e.g., *scarlet/azure/crimson/foam/block/bin/basket*), negative/near-miss contrasts (hold vs. place vs. touch), and tasks beyond simple placements (e.g., retrieving an item from a closed drawer/cover or relational targets).
- Run a **data-scaling ablation** (e.g., **30 vs. 300 vs. 3,000** training sentences) so we see where lexical/verb/alias generalization actually kicks in.

---

## 2. Offline-Trained Dense Bottleneck Probe Over Frozen Text Embedder (No Rigid Slots!)

**Pushback on structured `(verb, item, destination)` slots:** A hard-coded slot ontology is brittle and un-bitter-lesson-y—it doesn't cleanly cover tasks like *"get the sponge out of the drawer"*, source disambiguation (*"the sponge in the drawer"* vs. *"on the table"*), or new primitives (*"close the drawer"*, *"flip the switch"*) without hand-expanding slots every time.

- Instead, train a **linear probe or small MLP completely offline (zero robot interaction!)** over a frozen text embedder (e.g., BGE / MiniLM) to compress the 384-D vector into a **compact, dense continuous task vector `z ∈ R^d`** (e.g., `d = 16–32`, normalized/regularized) that preserves *what matters for control* while throwing away surface phrasing noise.
- Explore clean, general ways to train this offline bottleneck on the 3,000+ sentences—for example, paraphrase alignment / supervised contrastive / metric learning / multi-attribute auxiliary heads whose **pre-head dense representation `z`** is what gets handed to the robot (discarding discrete slot heads at the motor boundary!).
- **Direct comparison:**
  1. Raw frozen 384-D embedding,
  2. Offline-trained **linear** vs. **small-MLP** dense bottleneck `z ∈ R^d` (frozen vs. lightly fine-tuned with the policy),
  3. Your existing structured `(verb, item, destination)` slots as an **upper/lower reference only**—and include at least one task that **doesn't** fit `(verb, item, destination)` cleanly (such as covered/drawer retrieval or a 2-step chained command) to make the accuracy-vs-generality trade-off concrete.

---

## 3. Supervised Auxiliary `p_done` Completion Head

Currently the policy has no way to signal *"I'm done"*—sim episodes terminate externally via `_check_success()` or timeout. On a real robot with no simulator judge, an arm without a completion signal either hovers forever, drifts into re-grasping what it just placed, or cannot cleanly chain sequential prompts (*"open the drawer"* → wait for `done` → *"put the sponge in the left tray"*).

- Add a scalar **`p_done ∈ [0, 1]` auxiliary head** trained via **supervised BCE directly against true simulator completion / sustained-goal ticks** (do **not** let `p_done` terminate RL/rollout episodes early during training, so the policy can never game termination).
- Audit `p_done` rigorously on real-robot criteria:
  - **False-positive rate & calibration** (does it fire early during lift, mid-carry, wrong-object grasp, rim overhang, or un-settled drop?).
  - **Hold vs. place consistency** (does `p_done` stay `0` when holding on a placement prompt, or when dropping on a hold prompt?).
  - **Post-completion stability & prompt chaining:** let episodes continue past completion (or trigger a **second prompt** once `p_done > τ` for `k` consecutive ticks) and measure whether the controller cleanly hands off without re-grasping or losing the object.

---

## 4. Systematic Ablation: *Where* and *How* the Dense Goal Vector `z` Enters the Policy

Your previous `queries` breakthrough used hardcoded discrete `item` and `tray` query branches. Now that the goal is a **dense task vector `z ∈ R^d`** (no discrete slot IDs!) feeding a **moving 32×32 wrist-RGB recurrent policy**, systematically test **where and how `z` should be injected**:

1. **Vision / spatial readout fusion (can dense `z` match your `0 wrong lifts` spatial-query result without hardcoded roles?):**
   - Late concatenation after spatial pooling,
   - **CNN FiLM modulation** (`γ(z), β(z)` on visual conv layers so perception filters by task early),
   - **Dense-`z` multi-head spatial queries** (`K` learned query heads generated dynamically from `(z, proprio, h_t)` attending over unassigned CNN feature maps—zero hardcoded `item`/`tray` assignment!),
   - **Cross-attention** between `z` (or `K` learned projections of `z`) and the CNN spatial grid.
2. **Temporal / memory fusion:** injecting `z` **before** the GRU vs. **both before and after** the GRU (skip-connection into the motor head + `p_done` head so long recoveries/occlusions never wash the instruction out of recurrent state).
3. **`p_done` readout inputs:** compare reading `p_done` from `h_t` alone vs. `(h_t, visual summary, proprio, z)`.

---

## 5. Evaluation & Deliverables

Keep the same high scientific bar you set in `transfer_review.md` and `transfer_rerun.md` (multi-seed, independent scorer, paired wrong-lift / centered-hold / slip-recovery / dark-frame / patch-distractor controls, no test-set checkpoint selection):

1. Clean code + passing pytest coverage on the `lang-goals` worktree.
2. Compact per-run / per-probe CSVs under `research/`.
3. Concise, evidence-backed follow-up report (`research/language_followup_report.md` + updated replay cases in HTML showing `p_done` over time and dense-`z` spatial queries in action) answering:
   - How much did **3,000+ sentences + offline linear/MLP dense bottleneck** close the gap to structured slots (including on aliases, hold-vs-place, and drawer/non-slot tasks)?
   - Which **goal-injection architecture** best recovers `0 wrong lifts` from wrist RGB using only dense `z`?
   - How reliable is the **`p_done` head** (false positives, calibration, and 2-prompt chaining)?
   - Clear recommendation for the first 3D MuJoCo Warp architecture.
