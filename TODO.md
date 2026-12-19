# TODO

## Wrist-only lift

- Isolate remaining jaw-mesh contact and initial sponge-floor differences
  on matched CPU and Warp states. Check whether these change grasp retention
  across harder approaches and sponge orientations.
- Compare workspace-only training with a curriculum mixing close starts
  and workspace starts. Track first-attempt lifts and table sliding.
- Train recovery directly on uninterrupted episodes. Compare it with the
  encoder-triggered reopening rule at both 48 and 300 ticks, including
  final retention and failures that push the sponge out of view.
- Include mid-reach shifts during training and compare live, frozen and
  constant frames on held-out shifts in both directions.
- Inspect the highest-force table strikes and peak penetration on missed
  grasps. Test whether slowing the last few centimeters reduces these peaks
  without increasing table sliding, then replay the setpoints on CPU.
- Test wrist policies that generalize to unseen tables without matching
  the real surface in simulation. Compare RGB with randomized backgrounds,
  sponge and jaw segmentation masks alone, and masks plus fingertip height
  from measured joint angles. Hold out table colors, patterns, lighting and
  partial 20 mm board coverage. Measure clearance error, sustained lifts,
  table strikes and peak force. Repeat with predicted masks and their
  measured latency to check the gap from perfect simulator masks.
- Verify fingertip and sponge visibility through closure across the wider
  starts. Select a physically mountable camera pose and field of view.
- Resolve the two legacy lift regressions in tests/env/test_review_regressions.py
  for continuous retention and repeated height credit after dropping.
- Compare learning curves for 16- and 32-channel encoders with native 32²
  and averaged 64² inputs at 4,096 worlds and minibatches of 6,144. Track
  held-out lift success per hour and per step against the 1,024-world
  reference across multiple seeds.
- Calibrate the wrist mount and encoder noise ranges. Evaluate lighting
  direction, actuation and contact variation before hardware evaluation.

## Before frozen hardware evaluation

- Check close focus, distortion, mounting clearance and cable travel. Record
  camera timestamps, frame gaps, encoder ages and command arrival times on
  the target setup. Fit the wrist timing model and check for burst losses.
- Verify temperature, overload protection and torque limits on each servo,
  check supply headroom and test the stop procedure before powered rollouts.
  Start clear of fixtures and table edges.
- Implement a frozen wrist rollout on ArmLoop with synchronized RGB and
  encoder inputs. Verify the observation and recovery logic against saved
  trials in dry-run mode before registering it in the real-arm panel.

## After wrist lift

- Add commanded placement with deployable goal observations. Score release,
  withdrawal and settling and resolve the placement regression in
  tests/env/test_review_regressions.py.
- Add object and bin selection. Compare saved overviews, recurrent memory and
  causal attention with bin swaps that leave the final wrist view unchanged.

## Perception explainer

- Review pacing with a new viewer and revise unclear beats within the duration
  limit. Decide whether to include a synchronized real camera and cloud insert.
