# Hidden gravity switch · Milestone 5

Freeze this protocol and the controller before the 128 paired starts at seed 85393041. The project’s [previous camera checkpoint](../results/spectrum/av/model.json) stays fixed. Development used separate starts including seeds 215 and 948. A pilot showed that a single impact could trigger a false reversal, motivating the single-frame residual check. A 1.5 N·m probe was chosen in development.

**Primary test.** Reverse the field after swing-up and restore it later in the same run. Require at least 90% of all starts to identify the new field, recall the original setting and finish the post-return challenge. Require more paired holds than the frozen controller at the same probe schedule. Report every loss relative to the unchanged-gravity control. Measure speed separately from success.

## What the policy sees

A [controller](gravity_model.py) receives 64×64 RGB images, stereo packets, a regular 50 Hz clock and its own commands. No switch time, field, physical state or event flag. Ordinary gravity is the original calibration. The candidate family allows an unknown signed scale of the pose-dependent acceleration, and competing changes of motor strength and viscous drag. Only the gravity parameter adapts for control. This is identification within a supplied family. Negative-gravity demonstrations are excluded from fitting. Freeze all design choices before the scored runs.

## Schedule

- Each [simulation](gravity_check.py) starts hanging down at rest with independent joint offsets uniform within ±.003 rad. Images have independent angular jitter with standard deviation .0003 rad. No camera outages. The same random draws apply in every arm.
- Swing up for 160 ticks. At a uniformly random tick 220–279, the first frame affected by the intervention arrives. Normal gravity returns at an independently drawn tick 430–489. Both changes occur after the previous command was chosen. No resets.
- The primary field changes from +9.81 to −9.81 and back in m/s² with positive down. Diagnostic trials use a continuous scale drawn uniformly from [−.84, −.45] or [.43, .63]. Other controls instead leave gravity normal and change nothing, deliver a single silent .08 N s tip strike, reduce motor strength to 68%, or multiply both drag coefficients by 2.1.
- One random audible shove at tick 548–570 tests retained control. Use the [blackout study](AV-PROTOCOL.md) elbow and tip impulse ranges and the same knock generator. Balance sites and directions. The rest of the audio is silence. The controller has no label for an impact.
- On every arm stop at the first speed over 25 rad/s in either joint or link, tilt over .35 rad in either link at ticks 160–700, or tilt over .08 rad at 651–700. Include violating frames. Keep every start in the denominator.

## Measurements

Count the first affected observation as 20 ms. Report first change of sign and first run of five consecutive estimates within .15 of the true multiplier, timed through the fifth observation. An identified run also has to be in tolerance on the last frame before return. Require five consecutive ticks using exactly the original calibration after return, before the shove, and its use on the last pre-shove observation. Retention additionally requires finishing the hold and using that calibration throughout the last second. A match after a failure never counts. Report missing events separately from latency quantiles.

Compare the adaptive and frozen controllers with identical scheduled probes (one alternating tap every 12 ticks during hold, before clipping and quantization), both without probes, and an informed controller given the actual multiplier after each transition. Identical taps do not imply identical torque expenditure. Include a no-change test for both probing controllers. For alternative causes, report the label winning more than half the last 50 affected frames, including abstentions and early failures, and count spurious gravity updates.

The replay displays the first paired start for full reversal, unchanged gravity and weaker reversal, regardless of outcome. Reproduce from the repository root with `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python binary/gravity_score.py`.
