# Milestone 5 · Can a model transfer control experience between machines?

A reversal during a swing can cause a fall. Swapping a button with its neighbor can waste a two-press goal. Test whether the same learned predictor can anticipate these errors on a machine where it has never seen a fault. Also test whether adding the other machine's practice helps when local examples already exist. Keep the existing two-link and lamp tasks as calibration and regression references.

## What is shared

The two adapters predict how a command and its alternative would affect the observed state. A single action selector minimizes expected loss under a predicted reversal probability. After acting, classify which predicted response was closer to the new observation. A tie is unknown. Train one suffix-count table on these inferred responses, using up to eight past symbols and two votes of smoothing from each shorter context. Never use true reversal labels for fitting. Keep the last eight observations live and reset this context on a task switch. Counts and local dynamics stay fixed during scoring.

The two alternatives, loss functions, actuator pairing and clean calibration are supplied. Torque changes sign, or A swaps with B and C with D. Four simulated fault patterns are 1111, 1010101, 110011 and 1001001, with four, four, four and three reversals respectively. First onset is uniformly at index 4 through 28. A burst is followed by 15 through 37 normal commands, uniformly. The model receives no burst pattern or phase. This is a designed common mechanism. Test transfer of fault timing, not transfer of gravity or Boolean wiring.

## Fixed comparisons

Use 16 blocks indexed 0 through 15, four per pattern in the given order cyclically. Freeze before fresh scoring. Development used 800–803 for practice and 3901–3904 for evaluation. We compared squared and absolute torque error, with and without a nonzero probing constraint, at three burst spacings. Use absolute error with all 41 commands. Calibration seed 4021 is fixed, as are the nominal mechanism and its fitted dynamics. Use seed 9142000 + index for lamp wiring and practice, 9351000 + index for evaluation. Split random streams for practice, shuffling, target disturbances, sensor noise, timing and goals. Publish the first checkpoint regardless of its score.

Each device supplies 128 calibration actions under intermittent faults and an independent second 128 for the larger local control. The double pendulum uses random reset probes. Lamps use random states and nonreserved switches. No test sessions enter those histories. Compare nine policies with identical calibrated dynamics and action sets.

- Assume normal, repeat the last clear response, use the other device's marginal rate or train on its time-shuffled evidence.
- Learn from the other device only (128), local device only (128), pooled (128 + 128, the default), or local with twice the practice (256).
- Give a comparator only the current reversal as a ceiling on information about the actuator. It still has to plan and infer dynamics.

The primary cross-device comparison is other-only vs shuffled other on matched timing in each direction. Check the marginal-rate, persistence and no-fault baselines too. The added value of sharing is pooled vs local. Compare pooled vs twice-local to control for total practice. Include a shifted pattern (next of the four cyclically), clean controls and doubled inter-burst gaps. All policies see the same exogenous inputs per session. Do not select a table by test performance.

## Scoring

- Per block and condition run 32 independent 260-step swing-ups from hanging, with a paired velocity perturbation at tick 80. Use 057's noisy sensors and learned nonlinear equation fitted from 2,048 training and 256 selection probes. Reaching the top is insufficient. Both absolute tilts must stay within 0.35 rad from step 160 through 260, within 0.08 for the last 50, with no absolute shoulder, relative elbow or absolute second-link rate above 25 rad/s. Freeze failed states for batched scoring.
- Per block and condition run 32 sessions of 32 attainable two-press lamp goals each. Fit the 010 Walsh model with 128 observations per button. Reserve four entire switch settings. Uniformly draw an eligible start and setting then a valid ordered witness pair. Exclude goals achievable at the start or after one press. Keep the setting fixed. Replan after a press, score the exact four bits after the second. No witness reaches the controller.
- Measure Brier loss against simulator reversals on separate 512-action matched tapes with fixed actions. Report raw successes, paired session wins and losses, and standard errors across the 16 block differences. Treat the results as descriptive within these four patterns and one physical mechanism. Replay both environments from saved observations and after reload. Report losses on mismatched timing.
