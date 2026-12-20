# Can the wrist camera tell PPO what is worth exploring?

The drawer starts closed, the sponge is hidden, and the arm starts in
a collision-free pose with a view of the handle. The geometry is fixed.
This is the [original delayed task](../training.md#drawer-retrieval).
Before the tray travels 100 mm, only time, effort and table costs apply
to the external reward. The standard reaching, grasping and lifting
rewards become available on the following tick. Success requires an
unsupported 100 mm lift for 0.4 seconds within 20 seconds.

The [training results and reproduction guide](visual_results.md) compare
sensor-only training with additional mask supervision and a privileged critic.

## Information boundary

In [the curious recipe](../conf/recipe/curious.yaml) the bonus receives
32 × 32 wrist RGB, clipped commands and the live prefix mask. Its models
start fresh, separately from the actor. No location, contact flag, mask,
event class, drawer travel, object identity, milestones, teacher actions
or reward enter these models. The mask only excludes padding. The critic
uses motor feedback and the detached GRU state. We disable segmentation
and geometry losses. A transferred lift critic is replaced.

Lift transfer still supplies a manipulation prior. Lift pretraining used
task rewards, privileged values and auxiliary supervision on a tabletop.
The drawer experiments test how exploration works given that starting
point. They do not establish discovery of the entire task from scratch.
The environment determines successful starts, termination and the external
reward. Physical labels in our analyses are diagnostics only.

## Which ideas were subsequently used?

The selection criterion was actual implementation or evaluation in a
later project. Benchmark results elsewhere cannot establish transfer to
a moving wrist camera. These are [local adaptations](../src/training/visual_curiosity.py).

| Bonus | What the local learner measures | Evidence of subsequent use |
|---|---|---|
| [RND](https://arxiv.org/abs/1810.12894) | Error predicting a fixed random network's features from the arriving frame | [URLB](https://arxiv.org/abs/2110.15191) evaluated RND, disagreement and ICM in continuous control including pixel tasks. |
| [Disagreement](https://proceedings.mlr.press/v97/pathak19a.html) | Variance across five bootstrapped predictors of visual feature change given the start image and three commands | [Plan2Explore](https://proceedings.mlr.press/v119/sekar20a.html) used latent disagreement in visual control. [URLB code](https://github.com/rll-research/url_benchmark) includes a separate implementation. |
| [ICM](https://arxiv.org/abs/1705.05363) | Error forecasting three-tick feature change. An inverse model learns the features by estimating the mean motor command from two images. | [RLeXplore](https://arxiv.org/abs/2405.19548) compared ICM, RND, RE3 and RIDE among other methods. |
| [RE3](https://arxiv.org/abs/2102.09430) inspired episodic novelty | Log of one plus the distance to the third nearest earlier image in the same episode, using a frozen random encoder | [RLeXplore implementations](https://github.com/RLE-Foundation/RLeXplore). Our memory resets with the episode. |
| [RIDE](https://arxiv.org/abs/2002.12292) inspired impact | Inverse-dynamics feature displacement times within-episode novelty | [RLeXplore](https://arxiv.org/abs/2405.19548). We replace exact state counts with neighbor distances. |
| [NovelD](https://proceedings.neurips.cc/paper/2021/file/d428d070622e0f4363fceae11f4a3576-Paper.pdf) inspired novelty difference | Positive change in RND error times within-episode novelty | [Henaff et al.](https://proceedings.mlr.press/v202/henaff23a/henaff23a.pdf) evaluated multiplicative combinations with feature-based episodic bonuses. |

All methods score the whole rollout before fitting. For each raw signal
we subtract the live rollout mean, divide by the standard deviation,
keep positive values and scale by 0.05, capped at 0.15 before weighting.
The scale compares transitions within a rollout. A drop in raw surprise
can coexist with a similar total bonus. We log the raw mean as
`visual_signal` and the mean bonus sum per episode as `bonus`. The logged
task return and evaluation exclude bonuses. The ensemble estimates
disagreement. Other signals measure novelty, change or prediction error
and can also respond to nuisance variation.

## Does visual novelty detect drawer movement?

The [diagnostic](../tests/env/review_visual_bonus.py) replays one fixed
batch from the unmodified desktop lift actor with correlated exploration,
seed 825721. Across 256 episodes there were 12,536 ticks moving the tray
out at least 1 mm and 209 first sponge sightings after the warmup ticks.
For each pull tick, we matched a tick with less than 0.1 mm of drawer
motion by nearest mean absolute RGB change, with replacement. Average RGB
change was 0.05146 in both groups. The event labels never enter fitting.
The table shows mean **normalized bonuses per tick** on the eleventh
presentation, after ten updates on the same recorded batch.

| Method | Pull | Matched camera change | First sponge sighting | All eligible ticks |
|---|---:|---:|---:|---:|
| RND | 0.0260 | 0.0137 | 0.0227 | 0.0195 |
| Disagreement | 0.0233 | 0.0126 | 0.0199 | 0.0177 |
| ICM | 0.0119 | 0.0179 | 0.0425 | 0.0158 |
| Episodic | 0.0249 | 0.0186 | 0.0414 | 0.0212 |
| Impact | 0.0141 | 0.0221 | 0.0494 | 0.0191 |
| Novelty difference | 0.0131 | 0.0102 | 0.0243 | 0.0114 |

Raw RND error fell from 1.903 to 0.025 and raw ensemble variance from
0.00687 to 0.000136. The inverse features moved during fitting, so their
error need not fall on this probe. Matching one scalar does not control
for all visual changes. Repeated presentation tests learning of the
recorded batch, not a learned preference to return to a particular scene.
