# SO-101 wrist policy — implementation brief

Historical design brief. See [training.md](training.md) for current workflows.

**First experiment** — Train a policy in GPU simulation to lift the existing sponge using one moving wrist camera and joint feedback. Can it correct a reach from fresh images? Can we iterate fast enough on one A100?

The long-term goal is one controllable policy for everyday tabletop tasks such as picking up selected objects and placing them in selected bins. The SO-101 is our hardware. Prefer methods that generalize to other arms.

## Decisions already made

- **One wrist RGB camera.** Keep the target and fingertips visible together through the final approach. As the object fills more pixels, the policy should be able to correct imperfect motion without precise world-space localization. A side camera is optional for recording or evaluation. The policy must work with it disconnected.
- **Simulation-only training.** Reserve hardware for limited calibration and frozen evaluation. Reuse the arm configuration. Skip further stereo diagnosis and mechanical characterization.
- **Learn the policy from scratch with RL.** No foundation policy or language encoder. A pretrained visual component is fine. Prefer to start without demonstrations.
- **GPU physics and rendering.** Aim for informative experiments in about 30 minutes on one A100. Budget roughly 4 × A100 for 8 hours for a final run. These are planning targets. The first run needn’t solve the task.

## Where the existing project fits

Start in `~/so-101-rl` and read `AGENTS.md`. Keep CPU MuJoCo as a behavioral reference. Everything below is a proposed starting point. Change implementation details when the code or measurements justify it.

| Area | Suggested approach |
|---|---|
| Robot | Reuse the fitted `so101/so101.xml` and `so101/scene_lift.xml`. The sponge is called `cube`. Attach the camera to the fixed gripper body. |
| Control | Keep six bounded joint deltas at 15 Hz, including the jaw. Preserve the limits and servo response in `src/control/units.py`, `src/control/servo_target.py`, `src/control/servo_profile.py` and `ArmLoop` in `real/rollout/rollout_common.py`. |
| Perception | Replace arm tags, stereo triangulation, point-cloud features (BPS) and the derived 3D object vector. Keep exact poses and contacts available to the critic, rewards and evaluation only. |
| Training | The Stable-Baselines3 subprocess setup steps CPU environments. Build a batched GPU path for physics, images, rewards and resets. Reuse configuration, logging and tests where practical. |

## First experiment

1. **Port one lift.** Try MuJoCo Warp first to preserve the model investment. Check representative motion and grasp retention against CPU MuJoCo. Inspect wrist renders through closure. Genesis and ManiSkill 3 are alternatives if compatibility or throughput disappoints.
2. **Train a simple baseline.** Start with single-frame RGB, a small spatial CNN, joint state, previous action and an MLP trained with asymmetric PPO. Consider the last limited motor target. Leave resolution, network sizes and PPO implementation open.
3. **Vary the approach.** Randomize sponge position and starting pose. Mix in valid near-grasp resets if exploration stalls. These require no expert action labels. Introduce variation in appearance, camera pose, latency, actuation and contact so transfer doesn’t depend on replicating the room.
4. **Score sustained lifts.** Require the sponge to stay grasped and clear of the table. Track first-attempt success, sliding and drops. The existing height threshold can count a fleeting lift. See the counterexamples in `tests/env/test_review_regressions.py` at revision `a023ced`.

**Test for visual correction.** On matched held-out starts, shift the simulated sponge sideways mid-reach before contact. Compare live video with the last pre-shift image frozen, keeping joint feedback live. Repeat both conditions without the shift. Look for a larger live-video advantage on shifted trials and visible corrections toward the new location.

**Report** reproducible train and evaluation commands, wrist-view rollouts, success versus wall time, and end-to-end transitions per second including rendering, resets and PPO updates. Separate startup cost and flag anything untested.

## Longer term

- **Commands.** Add placement, then object and bin selection using numeric IDs or one-hot fields. Two objects and two bins were illustrative. Replace the exact goal displacement and ring height in `src/pickplace_env.py` with deployable observations. Score release, withdrawal and stable placement separately.
- **Memory.** Let the wrist survey the scene or look again. We specifically want to explore a causal transformer over visual, joint and action history. Compare with a saved overview or GRU. Swap bin locations while keeping the final view identical to test recall.
- **Fallbacks.** For visual transfer, consider predicted masks or auxiliary geometry supervision using synthetic labels. For persistent exploration problems, consider simulated waypoint demonstrations or a privileged teacher. Neither is required for the first lift.
