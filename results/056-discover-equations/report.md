# 056 · Discover equations from a broader vocabulary

**Yes. Every planned check passed.** Given accurate sensors and a much broader set of possible terms, the learner found an equation for every one of 1,024 pendulums that predicted speeds beyond its training range to within 0.1%.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| Does it predict acceleration? | Within 0.1%, sparse over no denominator | +100.00 ± 0.00 | Supported |
|  | Within 0.1%, sparse over 20× noise | +93.95 ± 0.59 | Supported |
| Does it isolate the effect of speed? | Within 0.1%, sparse over no denominator | +100.00 ± 0.00 | Supported |
|  | Within 0.1%, sparse over 20× noise | +93.07 ± 0.73 | Supported |
| Does it predict several steps? | Within 0.002 rad, sparse over no denominator | +99.91 ± 0.02 | Supported |
|  | Within 0.002 rad, sparse over 20× noise | +41.85 ± 0.41 | Supported |
| Did it find the right terms? | At least 90% | 1,022 of 1,024 (99.80%) | Met |
| Did it find the denominator? | At least 95% | 1,024 of 1,024 (100%) | Met |
| Does dropping terms help? (separate test) | Acceleration within 0.01%, sparse over dense | +75.59 ± 1.40 | Supported |
|  | Speed within 0.01%, sparse over dense | +74.12 ± 1.42 | Supported |
|  | 12 steps within 0.0002 rad, sparse over dense | +56.81 ± 0.54 | Supported |
|  | Exact terms, sparse over dense | +99.80 ± 0.13 | Supported |

Differences are percentage points, ± one paired standard error over 16 blocks. Supported means better by more than two standard errors, adverse means worse by more than two.

[Summary](summary.json) · [Smoke](smoke.json) · [Example model](model.json) · [Request](../../requests/056-discover-equations.md) · [Design](../../binary/FREE-FIT.md)

## What to notice

- **Dropping unneeded terms paid off only at the tightest limits.** Sparse and dense both passed at 0.1%. At 0.01%, sparse passed 75.59% and dense none.
- **Precision depends on the sensors.** With 20 times the noise, only 6.05% reached 0.1%. It still picked the right terms in 99.71%, so the noise mostly affected the numbers.
- **The shared denominator was essential again.** Without it, no system passed any one-step test.
- **Rod length made no difference.** Every system passed at 0.1% with both standard and changed rods. Each had its own fit.

## The test

The learner sees 2,048 noisy one-step experiments per pendulum, plus 256 for choosing. It searches 87 possible terms for each joint, built from combinations of the two angles, and 13 possible denominators. In 051 it had 30 terms.

Half the pendulums have standard rods, a quarter shorter and a quarter longer. Tests use speeds of 10 to 15 rad/s, above the training limit of 10. Dense keeps every term. No denominator also keeps every term.

## Scores

| | Sparse | Dense | No denominator | 20× noise |
|---|---:|---:|---:|---:|
| Full acceleration, 0.1% | 100% | 100% | 0% | 6.05% |
| Same, standard rods | 100% | 100% | 0% | 5.27% |
| Same, other rod lengths | 100% | 100% | 0% | 6.84% |
| Effect of speed, 0.1% | 100% | 100% | 0% | 6.93% |
| Effect of the motor, 0.1% | 100% | 100% | 0% | 17.87% |
| Effect of gravity, 0.1% | 100% | 99.61% | 0% | 2.25% |
| 12-step forecast, 0.002 rad | 100% | 99.98% | 0.09% | 58.15% |
| Full acceleration, 0.01% | 75.59% | 0% | 0% | 0% |
| Effect of speed, 0.01% | 74.12% | 0% | 0% | 0% |
| 12-step forecast, 0.0002 rad | 90.09% | 33.28% | 0% | 1.48% |
| Exact terms | 99.80% | 0% | 0% | 99.71% |
| Right denominator | 100% | 100% | 0% | 94.53% |


## All 36 paired comparisons

Percentage points, ± one standard error. ▼ marks a result significantly worse for the first-named method, ~ marks inconclusive.

| | Sparse − Dense | Sparse − No denominator | Sparse − 20× noise |
|---|---:|---:|---:|
| Full acceleration, 0.1% | +0.00 ± 0.00 ~ | +100.00 ± 0.00 | +93.95 ± 0.59 |
| Same, standard rods | +0.00 ± 0.00 ~ | +100.00 ± 0.00 | +94.73 ± 0.84 |
| Same, other rod lengths | +0.00 ± 0.00 ~ | +100.00 ± 0.00 | +93.16 ± 0.96 |
| Effect of speed, 0.1% | +0.00 ± 0.00 ~ | +100.00 ± 0.00 | +93.07 ± 0.73 |
| Effect of the motor, 0.1% | +0.00 ± 0.00 ~ | +100.00 ± 0.00 | +82.13 ± 1.10 |
| Effect of gravity, 0.1% | +0.39 ± 0.23 ~ | +100.00 ± 0.00 | +97.75 ± 0.40 |
| 12-step forecast, 0.002 rad | +0.02 ± 0.01 ~ | +99.91 ± 0.02 | +41.85 ± 0.41 |
| Full acceleration, 0.01% | +75.59 ± 1.40 | +75.59 ± 1.40 | +75.59 ± 1.40 |
| Effect of speed, 0.01% | +74.12 ± 1.42 | +74.12 ± 1.42 | +74.12 ± 1.42 |
| 12-step forecast, 0.0002 rad | +56.81 ± 0.54 | +90.09 ± 0.34 | +88.61 ± 0.32 |
| Exact terms | +99.80 ± 0.13 | +99.80 ± 0.13 | +0.10 ± 0.17 ~ |
| Right denominator | +0.00 ± 0.00 ~ | +100.00 ± 0.00 | +5.47 ± 0.86 |

## Run

| | |
|---|---|
| Status | complete, 16 of 16 blocks, 1,024 tasks |
| Reviewed code | `7ed01f4d68e6256d460dbd976a3af827c3f3e265` |
| Tests | All 27 passed, none skipped, including CUDA. Run once and shared by studies 054–058 at this revision |
| CPU and CUDA smoke comparison | 10,576 integer costs identical, reference digest matched |
| Checks after the run | Totals, rates and paired statistics recomputed for all 16 blocks |
| CPU replay | **Block zero only, as requested.** All 48 scores were identical and the saved model was reproduced exactly. Block 3 is left for the separate reviewer |
| Time | 18.6 s from the start of smoke, 25 s estimated for the full stage |
| Compute, all blocks | 14.38 s wall, 14.39 s CPU |
| Simulation, fitting and scoring, CPU | 14.12 s |
| Ranking candidates, CUDA, including transfers | 0.14 s |
| Shared parity fixture | 0.13 s |
| Peak memory | 26 MiB CUDA reserved, 848 MiB host |

The replay used the same machine and libraries.

## Limits

- The search still included the true form of the equation. People supplied the repeating angles, the mirror symmetry, one shared denominator and at most squared speeds.
- The sensors were 20 times more accurate than those used for control, and experiments could start from any position.
- The longest forecast was 12 steps, or 0.24 seconds.
- No correction was made for multiple comparisons.
