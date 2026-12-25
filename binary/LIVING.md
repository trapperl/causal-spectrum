# 059 · One pendulum, one start, four attempts

[Milestone 5 · Try the shared double-pendulum and lamp controller](BRIDGE.md) · [Cross-environment transfer results](../results/spectrum/bridge/report.md)

[Previous results](FREE-RESULTS.md) · [Estimator](LIVING-FIT.md) · [Braking](LIVING-BRAKE.md) · [Planner](FREE-PLAN.md) · [Experiment](living_control.py) · [Movie decoder](living_record.py)

Can the learner acquire the observations it needs from its own motor and sensors, revise its equation after an attempt and recover when the mechanism changes? In 057 and 058 the simulator reset the pendulum to arbitrary poses for identification. Here the only assigned state is hanging at rest at time zero. Every subsequent sample follows a motor command, even after a fall.

## Physical and information boundaries

A shoulder motor has 41 torque choices from −5 to 5 N·m. The elbow is free. Each body uses the same distribution of tip load and joint friction as 057. Rods start at 0.4 and 0.3 m. Each 20 ms transition uses the [nonlinear simulator](pend_discover.py) and a velocity-first update. At a hidden event time, two lengths can change instantly. Positions in angular coordinates and angular rates carry through unchanged. This is a switch between two simulated dynamics models. The event is not a physical model of telescoping rods or conservation of momentum during a resize.

The learner observes angles and rates with noise and the applied torque. Identification and the alarm use standard deviations of 0.0001 rad and 0.001 rad/s. Swing feedback and braking have separate sensor noise with 20 times the standard deviation. The simulator knows the true parameters. Its acceleration function is never passed to the controller. Each block checks every step of the selected trajectory against the motor command and plant, including the transition at every phase boundary.

The exploration schedule, excitation policy, braking law, equation vocabulary, goal, planning algorithm and update rule are supplied. The learner fits a nonlinear law from measurements, computes a swing and a feedback policy, and decides whether to switch to a recent fit using its prediction errors. Four opportunities are scheduled in advance. No success labels enter the next fit. Time here is simulated motion. Fitting and optimization occur between steps and do not count against that clock.

## Sequence per body

| Attempt | End time | Information available |
|---|---:|---|
| 1 | 27.44 s | Collect 512 consecutive transitions from hanging. Fit the first equation, brake and try the computed swing. |
| 2 | 88.64 s | Brake, explore for 1,600 more steps and refit on all 3,572 past transitions, including the first attempt. Brake and use the revised plan. |
| 3 | 105.84 s | Brake and repeat the second controller. A hidden intervention can occur in the launch. Compare actual and predicted changes in angular rate. |
| 4 | 167.04 s | Brake, gather 1,600 new transitions, fit on just this window and brake again. Switch to that new plan only if an alarm occurred in attempt 3. |

Every braking phase lasts 600 steps. It dissipates motion with quantized feedback. No state is snapped to the bottom or top. Each attempt has a 160-step swing and a 100-step hold. No trajectory from earlier studies is provided. A single harmonic initial guess and a local trajectory optimizer are supplied. Multiple fits on one pendulum use the same optimizer seed.

**Changed and unchanged bodies.** Each block contains four independent systems. On one, each link becomes independently 15–30% longer. On another, both become independently 15–30% shorter. The other two do not change. Assignments and event times are randomized. The new dynamics take effect at a uniformly chosen step from 25 through 115 of the third launch. Neither the assignment nor the step is passed to the estimator, prediction test or controller.

**Alarm.** For each transition, predict the rate increment from the fitted equation, the observed starting state and the actual command. Mark an error when either component differs from the observed increment by more than 0.045 rad/s. Signal on the fourth marked increment in the last eight transitions. The first crossing time is calculated from the recorded prefix. The decision is used between attempts, never to rescue the current swing. Attempt 2 provides a separate false alarm check. The protocol specifies when to check and collect data. It does not test surprise changes at arbitrary times throughout the entire run.

**Comparison policies.** On attempt 2 separately evaluate the old plan from the identical current state and noise. On attempt 4 compare keeping the old plan, always adopting the recent fit, and the alarm rule. All policies have the same new observation window. These scoring branches do not feed hypothetical observations back to the learner. Only the selected trajectory advances to the next phase or the recording. Improvements after changing a body must be measured against the matched frozen comparator.

## Criteria fixed before the scored run

Use 16 independent blocks of four bodies. There are 64 continuous trajectories and 256 attempts. The 32 changed bodies and 32 unchanged bodies each contribute two observations per block to their comparison. Treat the 16 paired block differences as the independent units. A gain exceeding two paired standard errors supports a comparison. An equally large loss is adverse. Otherwise the comparison is inconclusive. This is exploratory with no correction for multiple testing.

- **Learning.** Require at least 70% settling on attempt 2 and improvement over the first plan evaluated from that same launch state. Separately report the two actual trials and the number that ever settled by each checkpoint. Compare the first and revised equation on independent forecast queries.
- **Detection.** Require at least 80% detection on changed bodies and at most 10% false alarms on unchanged bodies. A first alarm at or before the intervention counts as early and cannot count as detection. Prompt requires detection within 12 steps of the change. Include false alarms on attempt 2.
- **Recovery.** Require at least 50% settling among changed bodies on attempt 4 and gains over frozen both there and across all bodies. A separate advantage over always refitting requires a gain on the final comparison. Report longer, shorter, unchanged, rescues and losses. Count the complete sequence settled on attempt 2, failed during the change, then settled on attempt 4 among all changed bodies.
- **Failures remain visible.** An attempt needs both absolute tilts within 0.35 radians from handoff through the end, and within 0.08 radians throughout the final 50 readings. Exceeding 25 rad/s in either measured rate or their sum in absolute value disqualifies that attempt. The controller switches to damping at an observed overspeed or a missed hold. The evaluator scores true state and reports speed violations separately during exploration, braking and launch attempts. This is a diagnostic, not a safety guarantee.
- **Other metrics.** Entry requires reaching handoff within the speed and tilt bounds. Balance omits only the final tight tolerance. Ready measures both link tilts within 0.03 rad of down and all three rate magnitudes below 0.2 at release. Forecast requires both joint acceleration channels within 10% relative RMS error on 128 independent noiseless inputs per body. These queries occur after control and never supply training observations. Plan feasibility uses [057's residual test](FREE-PLAN.md). Rescues and losses are fractions of all paired systems.

## Movie and verification

The movie follows the **first changed body by index in block zero**, selected independently of outcomes. Include all attempts, the intervention and any alarm. The [recording](living_record.py) decodes the scored model's actual wrapped angles (rounded to 0.0001 rad), full discrete torque history, geometry, phase boundaries and results. It does not regenerate motion by rerunning a controller. [The MP4 renderer](living_film.py) and [the dependency-free AVI renderer](living_avi.py) use the same frame schedule. Launches and holds run at real simulated speed. Exploration and braking advance at 6× and 8×. Result frames pause briefly. No audio or simulated camera footage is used.

[Runner](living_experiment.py) · [CPU fixture](living-results/cpu.json) · [Review](study_review.py)

Scored seed 13,900,000 plus 100 times the zero-based block number. Timing and smoke use offsets −100 and −200. Pilot timing and scoring use −600, −500 and −400. Development seeds use 12,000,000 through 12,299,999. A block has 16 attempts, with six simulated launch/hold policies per body including comparisons. The CPU fits equations and optimizes trajectories. CUDA ranks discrete motor commands in the scored configuration. One GPU job runs at a time, with automatic block checkpoints, partial results, a 25-minute progress watchdog, a 2 GiB CUDA allocator cap and a 90-minute cutoff.

Use light verification. Validate smoke integer costs, identity, model and fixture digests, every score total and paired statistic. Replay only block zero on the host and only preselected block 9 in the independent review. Require exact fixtures and discrete fields, tolerance 0.00001 per exported float and at most one percentage point per sampled score. Keep any discrepancy visible. No earlier study is rerun.

To recreate the movie from the returned model in the existing environment, choose unused output paths under runs.

~~~sh
python binary/living_record.py --model results/059-living-pendulum/model.json --out runs/film059.json
python binary/living_film.py --check
python binary/living_film.py --tape runs/film059.json --out runs/film059.mp4 --fps 50
~~~

Without Pillow or ffmpeg, the following command renders a Motion PNG video using NumPy and the Python standard library.

~~~sh
python binary/living_avi.py --tape runs/film059.json --out runs/film059.avi
~~~
