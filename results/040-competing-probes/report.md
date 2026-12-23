# 040 · Choosing a probe for one of two joints

**Yes. Every planned check passed.** Choosing a push aimed at the specific question identified the right arm 95.65% of the time, against 90.62% for the most informative push overall. In 034, with one joint, aiming made no measurable difference.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| Does aiming the probe help? | Right arm, direction over total | +5.03 ± 0.42 | Supported |
|  | Right arm, direction over motion | +6.35 ± 0.45 | Supported |
|  | Right arm, direction over random | +21.48 ± 1.05 | Supported |
|  | Right arm, direction over blind | +44.29 ± 1.38 | Supported |
| Does it improve forecasts? (separate test) | Direction over midpoint | +13.90 ± 0.20 | Supported |

Differences are percentage points, ± one paired standard error over 16 blocks. Supported means better by more than two standard errors, adverse means worse by more than two.

[Summary](summary.json) · [Smoke](smoke.json) · [Example model](model.json) · [Request](../../requests/040-competing-probes.md) · [Design](../../binary/TRIO-ARM.md)

## What to notice

- **The gain came from the shoulder.** Aiming beat total by 9.77 points there. For the elbow the two could not be told apart, and motion was slightly better than aiming, −0.49 ± 0.24.
- **The starting pose mattered.** From a bent elbow, aiming gained 9.86 points over total. From a right angle there was no clear difference.
- **The two questions usually wanted different pushes.** Their rankings reversed in 1,685 of 2,048 tests (82.28%).

## The test

The learner faces two possible arms that differ only in drag at one joint. It knows which joint is in question, not which arm it has. It applies one of 64 pushes with equal torque and length, reads the noisy end state once, and picks the closer arm. Half the tests start with the elbow at a right angle and half with it bent further.

Total picks the push most informative about both joints together. Motion picks the largest movement. Midpoint averages the two forecasts, and blind always picks the first arm.

## Scores

| | Direction | Total | Motion | Random | Blind | Midpoint |
|---|---:|---:|---:|---:|---:|---:|
| All tests | 95.65% | 90.62% | 89.31% | 74.17% | 51.37% |  |
| Shoulder drag differs | 92.38% | 82.62% | 79.20% | 65.43% | 50.29% |  |
| Elbow drag differs | 98.93% | 98.63% | 99.41% | 82.91% | 52.44% |  |
| Bent start | 94.53% | 84.67% | 81.93% | 73.73% | 50.10% |  |
| Right-angle start | 96.78% | 96.58% | 96.68% | 74.61% | 52.64% |  |
| Forecast within 0.025 rad | 99.30% | 97.68% | 97.38% | 91.96% | 80.29% | 85.39% |

Ranking reversals: 1,685 of 2,048.


## All 25 paired comparisons

Percentage points, ± one standard error. ▼ marks a result significantly worse for the first-named method, ~ marks inconclusive.

| | Direction − Total | Direction − Motion | Direction − Random | Direction − Blind | Direction − Midpoint |
|---|---:|---:|---:|---:|---:|
| All tests | +5.03 ± 0.42 | +6.35 ± 0.45 | +21.48 ± 1.05 | +44.29 ± 1.38 |  |
| Shoulder drag differs | +9.77 ± 0.85 | +13.18 ± 0.82 | +26.95 ± 1.62 | +42.09 ± 1.64 |  |
| Elbow drag differs | +0.29 ± 0.29 ~ | −0.49 ± 0.24 ▼ | +16.02 ± 1.35 | +46.48 ± 1.42 |  |
| Bent start | +9.86 ± 0.82 | +12.60 ± 0.87 | +20.80 ± 1.53 | +44.43 ± 1.88 |  |
| Right-angle start | +0.20 ± 0.13 ~ | +0.10 ± 0.10 ~ | +22.17 ± 1.03 | +44.14 ± 1.70 |  |
| Forecast within 0.025 rad | +1.62 ± 0.19 | +1.92 ± 0.22 | +7.34 ± 0.49 | +19.01 ± 0.68 | +13.90 ± 0.20 |

## Run

| | |
|---|---|
| Status | complete, 16 of 16 blocks, 2,048 tasks |
| Reviewed code | `88c6212ce97470f43b618191bca68f571a614ad8` |
| Tests | All 29 passed, none skipped, including CUDA. Run once and shared by studies 035–044 at this revision |
| CPU and CUDA smoke comparison | 10,128 integer costs identical, reference digest matched |
| Checks after the run | Totals, rates and paired statistics recomputed for all 16 blocks |
| CPU replay | **Block zero only, as requested.** All 32 scores were identical and the saved model was reproduced exactly. Block 11 is left for the separate reviewer |
| Time | 3.7 s from the start of smoke, 9 s estimated for the full stage |
| Compute, all blocks | 0.67 s wall, 0.66 s CPU |
| Simulation, fitting and scoring, CPU | 0.52 s |
| Ranking candidates, CUDA, including transfers | 0.03 s |
| Shared parity fixture | 0.12 s |
| Peak memory | 24 MiB CUDA reserved, 804 MiB host |

The replay used the same machine and libraries.

## Limits

- The bent pose was added after development showed little difference from the right angle, so the pose comparison is exploratory.
- The learner was told which joint to test.
- No correction was made for multiple comparisons.
