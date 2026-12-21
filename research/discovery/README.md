# What happens after the first successful drawer retrieval?

All comparisons use the existing 20-second drawer with one hidden sponge.
The actor sees wrist RGB and motor feedback. A segmentation loss trains both
CNNs, with separate sponge, jaw, tray and handle labels. A qualifying
retrieval requires 100 mm of travel and a subsequent unsupported opposing
grasp at 100 mm height for 0.4 seconds. The usual task has costs before
opening and dense rewards after it. First retrieval and first informative
reward are different events.

## Equal experience at the first win

The [local replay data](local_replay.csv) are three paired comparisons on the
RTX 4090, starting from the same desktop lift policy
`outputs/policies/lift-global32-drive-s31951/final.pt`. The [driver](../rare_wins.py)
collects batches from this frozen parent until a batch contains 1–3 wins.
There is no optimization during selection. Every method sees the same
selected batch, including failures, with identical initial GRU, decoder,
privileged critic and empty Adam state. Each then collects **50 fresh
batches of 256**. These runs match episode count. Wins truncate episodes,
so active steps differ slightly. The experiment conditions on finding a
win. It cannot measure discovery probability.

| Method | New wins by seed, out of 12,800 each | Held-out retrievals, out of 256 each | Still held at 20 s |
|---|---|---|---|
| Plain PPO | 11 / 33 / 69 | 0 / 0 / 0 | 0 / 0 / 0 |
| Slow PPO | 61 / 25 / 66 | 0 / 0 / 0 | 0 / 0 / 0 |
| Actor replay | 535 / 597 / 177 | 52 / 43 / 15 | 10 / 21 / 2 |
| Critic replay | 10 / 20 / 756 | 0 / 0 / 66 | 0 / 0 / 12 |

Seed order is 31951, 49201, 76853. The shared initial batches had 2, 3 and
1 wins respectively. The training draws include correlated noise at 1.7×
the inherited motor widths. The evaluation uses deterministic mean actions,
a common fresh seed 683017 and 40/80 solver limits. These are early
checkpoints. Prior [slower PPO runs](../visual_results.md) sometimes solved
the task later. No claim about final performance follows from this table.

After each PPO update, replay takes one extra Adam step on up to 16 of the
most recent 32 successful episodes. Reconstruct the GRU on full sequences,
mask padding and condition each raw action on its predecessor as in PPO.
Actor replay uses the positive part of the discounted return minus the
current value to weight log likelihood, detaching the standard deviation.
Critic replay fits the same Monte Carlo returns by squared error. The two
branches can acquire different experiences after the shared first batch.
Both use genuine wins only. No human examples, milestone labels, repeated
resets to winning states or novelty bonuses enter these runs. The extra
optimization step is a potential confound.

An earlier run on 49201 stopped in the critic branch after five
batches including the shared batch. Its actor had reached 76/256 from a one-win batch. We reran
all methods on a new shared batch and used only the complete comparison.
GPU simulations can diverge even on the same seed. The completed 31951
run used the four-branch driver at 166d1bd with contiguous GRU weights.
The two other runs used the five-branch implementation at 7bcba54.

## A modest increase in GAE decay time

On 49201 and 76853 we recomputed the first batch targets with λ = 0.97,
keeping γ = 0.99. Only the targets changed on that batch. Four seconds
before success, mean normalized advantage across eligible winners rose
from 0.94 to 1.53 and from 2.51 to 3.18. New wins fell from 33 to 12 and
from 69 to 25. Neither variant retrieved on evaluation. There are only
three and one initial winners in these two batches. Advantages include
all rewards and value predictions and do not isolate the terminal bonus.

## Is novelty distracted by color?

The [offline probe](../../tests/env/review_visual_bonus.py) trains one
desktop network for 30 updates with random-CNN episodic novelty. Freeze
the live network, its EMA (decay 0.9 per PPO rollout), the original lift
encoder and the random encoder. Score three fresh noisy parent batches
using every network. The two pre-GRU image vectors receive equal weight
after separate normalization. They share the random encoder's feature norm,
third-nearest prior frame rule and live rollout normalization. The learned
features carry supervision from pretraining and the mask loss.

| Encoder | Floor flash Δ | First sight of sponge | Pull | Matched stationary |
|---|---:|---:|---:|---:|
| Random | .03059 | .04112 | .02429 | .02075 |
| Frozen lift | .01830 | .04070 | .02388 | .02152 |
| Live | .02315 | .04128 | .02435 | .02133 |
| EMA | .02277 | .04098 | .02426 | .02133 |

[Raw bonus measurements](floor.csv) averaged equally over three batches.
Recolor all effective pixels fully occupied by the floor magenta for one
frame every 15 ticks. Measure the signed change in bonus on stationary
drawer ticks with over 10% floor coverage, rescoring the entire episode.
The flash is an artificial stress test. Ordinary backgrounds do not flicker
like this. Compare real pulls of at least 1 mm to movement under 0.1 mm
matched for scalar RGB change with replacement. These comparisons describe
sensitivity on fixed data. They cannot establish better exploration or
calibrated epistemic uncertainty.
