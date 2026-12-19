# TODO

## Wrist-only lift

- Isolate remaining jaw-mesh contact and initial sponge-floor differences
  on matched CPU and Warp states. Check whether these change grasp retention
  across harder approaches and sponge orientations.
- Widen arm and sponge offsets along the grasp axis. Include mid-reach
  shifts during training and compare matched live, frozen and constant
  frames on held-out shifts in both directions. Score first-attempt lifts
  and sliding separately.
- Penalize or limit jaw-table contact and sponge penetration. Recheck
  repeated lifts on CPU under the same servo setpoints.
- Verify fingertip and sponge visibility through closure across the wider
  starts. Select a physically mountable camera pose and field of view.
- Resolve the two legacy lift regressions in tests/env/test_review_regressions.py
  for continuous retention and repeated height credit after dropping.
- Measure end-to-end throughput and learning curves on one A100.
- Test robustness to appearance, mount, latency, actuation and contact
  variation before choosing a frozen checkpoint for hardware evaluation.

## Before frozen hardware evaluation

- Check close focus, distortion, mounting clearance and cable travel. Calibrate
  the wrist view and verify frame age and encoder timing against simulation.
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
