# 035 · Recovering decay from shifted motion

**It passed the required tests, but a known formula did much better.** The learner recovered the decay rate, the shape and the future motion together in 75.59% of systems. The determinant formula derived from 030 managed 99.12%.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| Does the search recover decay? | All three correct, learned over assuming nothing decays | +75.59 ± 1.06 | Supported |
|  | All three correct, learned over leaving out the xy term | +74.27 ± 0.97 | Supported |
| Does it beat the known formula? (separate test) | All three correct, learned over determinant | −23.54 ± 1.08 | **Adverse** |

Differences are percentage points, ± one paired standard error over 16 blocks. Supported means better by more than two standard errors, adverse means worse by more than two.

[Summary](summary.json) · [Smoke](smoke.json) · [Example model](model.json) · [Request](../../requests/035-shifted-decay.md) · [Design](../../binary/TRIO-MATH.md)

## What to notice

- **The decay rate was the weak part.** The learner got the shape right every time but the rate only 79.64% of the time.
- **Knowing the structure helped.** The determinant method fits the motion first, then computes the law from it. It got the rate right in 2,047 of 2,048 systems.
- **Both simpler searches almost always failed**, so the xy term and a free decay rate were both needed.

## The test

Each system spirals toward a hidden center at an unknown rate. The learner sees 80 noisy before-and-after pairs, plus 80 more for choosing. It looks for a quadratic that shrinks by the same factor every step. The result is tested on 16 new paths over 24 steps.

Constant assumes nothing decays. Determinant fits the motion directly and applies the formula from 030, which was supplied to it.

## Scores

| | Learned | Constant | No cross term | Determinant |
|---|---:|---:|---:|---:|
| All three | 75.59% | 0% | 1.32% | 99.12% |
| Predicts new paths | 88.23% | 0% | 2.59% | 99.12% |
| Rate within 0.005 | 79.64% | 0% | 3.37% | 99.95% |
| Right shape | 100% | 85.74% | 15.53% | 100% |

**First system of block zero:** x² + 0.703xy + 0.643y² + 0.258x − 0.364y shrinks by a factor of 0.934 per step, apart from a constant.

## All 12 paired comparisons

Percentage points, ± one standard error. ▼ marks a result significantly worse for the first-named method, ~ marks inconclusive.

| | Learned − Constant | Learned − No cross term | Learned − Determinant |
|---|---:|---:|---:|
| All three | +75.59 ± 1.06 | +74.27 ± 0.97 | −23.54 ± 1.08 ▼ |
| Predicts new paths | +88.23 ± 0.68 | +85.64 ± 0.60 | −10.89 ± 0.73 ▼ |
| Rate within 0.005 | +79.64 ± 1.02 | +76.27 ± 0.89 | −20.31 ± 1.03 ▼ |
| Right shape | +14.26 ± 0.67 | +84.47 ± 0.62 | +0.00 ± 0.00 ~ |

## Run

| | |
|---|---|
| Status | complete, 16 of 16 blocks, 2,048 tasks |
| Reviewed code | `88c6212ce97470f43b618191bca68f571a614ad8` |
| Tests | All 29 passed, none skipped, including CUDA. Run once and shared by studies 035–044 at this revision |
| CPU and CUDA smoke comparison | 13,552 integer costs identical, reference digest matched |
| Checks after the run | Totals, rates and paired statistics recomputed for all 16 blocks |
| CPU replay | **Block zero only, as requested.** All 16 scores were identical and the saved model was reproduced exactly. Block 6 is left for the separate reviewer |
| Time | 4.3 s from the start of smoke, 10 s estimated for the full stage |
| Compute, all blocks | 1.24 s wall, 1.23 s CPU |
| Simulation, fitting and scoring, CPU | 1.01 s |
| Ranking candidates, CUDA, including transfers | 0.10 s |
| Shared parity fixture | 0.12 s |
| Peak memory | 24 MiB CUDA reserved, 837 MiB host |

The replay used the same machine and libraries.

## Limits

- The motion was linear around its center, and people supplied the five building blocks and the list of possible rates.
- These are numerical checks, not proofs.
- No correction was made for multiple comparisons.
