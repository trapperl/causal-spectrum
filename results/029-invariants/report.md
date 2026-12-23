# 029 · Can it discover quantities that stay constant?

**Yes. Every planned check passed.** The learner found a conserved quantity in 96.78% of systems and rejected all 2,048 damped twins, where nothing is conserved.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| Does it find it and reject the twin? | Joint score, selected over circle | +74.41 ± 0.17 | Supported |
|  | Joint score, selected over axis-aligned | +50.05 ± 0.13 | Supported |
| Is the shape right? | At least 90% | 1,982 of 2,048 (96.78%) | Met |
| Does it reject damped systems? | At least 95% | 2,048 of 2,048 (100%) | Met |
| Is it compact on rotations? | At least 80% | 922 of 1,024 (90.04%) | Met |

Differences are percentage points, ± one paired standard error over 16 blocks. Supported means better by more than two standard errors, adverse means worse by more than two.

[Summary](summary.json) · [Smoke](smoke.json) · [Example model](model.json) · [Request](../../requests/029-invariants.md) · [Design](../../binary/BATCH-MATH.md)

## What to notice

- **Selecting a simpler form barely improved accuracy.** Always using the full quadratic scored 96.39% on the joint test, only 0.39 points lower. The gain from selection is a shorter formula.
- **Rejection did not separate the methods.** Every form rejected every damped system, so this part of the test was easy.
- **A fixed axis-aligned form was better on rotations**, −3.42 ± 0.88 for the selected form on the compact score. It could not handle the other half of the systems.

## The test

Half the systems are kick–drift oscillators and half are rotations. Each has a damped twin that shrinks toward its fixed point by 5% per step. The learner watches noisy paths and looks for the combination of x², xy, y², x and y that changes least along each path. It chooses among six forms on fresh paths and declines if the best still drifts. Accepted quantities are checked on new 48-step paths.

## Scores

| | Selected | Circle | Axis-aligned | Full quadratic |
|---|---:|---:|---:|---:|
| Stays constant on new paths | 96.78% | 22.36% | 46.73% | 96.39% |
| Right shape recovered | 96.78% | 22.36% | 46.73% | 96.39% |
| Damped system rejected | 100% | 100% | 100% | 100% |
| Constant found and twin rejected | 96.78% | 22.36% | 46.73% | 96.39% |
| Compact form, rotations only | 90.04% | 44.73% | 93.46% | 0% |

**Found in the first system of block zero:** 0.280x² + y² − 0.562x + 0.999y stays constant.

## All 15 paired comparisons

Percentage points, ± one standard error. ▼ marks a result significantly worse for the first-named method, ~ marks inconclusive.

| | Selected − Circle | Selected − Axis-aligned | Selected − Full quadratic |
|---|---:|---:|---:|
| Stays constant on new paths | +74.41 ± 0.17 | +50.05 ± 0.13 | +0.39 ± 0.12 |
| Right shape recovered | +74.41 ± 0.17 | +50.05 ± 0.13 | +0.39 ± 0.12 |
| Damped system rejected | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ |
| Constant found and twin rejected | +74.41 ± 0.17 | +50.05 ± 0.13 | +0.39 ± 0.12 |
| Compact form, rotations only | +45.31 ± 1.04 | −3.42 ± 0.88 ▼ | +90.04 ± 1.08 |

## Run

| | |
|---|---|
| Status | complete, 16 of 16 blocks, 2,048 tasks |
| Reviewed code | `a72a3a4a6eeab89e770906f501736038e8255194` |
| Tests | All 41 passed, none skipped, including CUDA. Run once and shared by studies 027–034 at this revision |
| CPU and CUDA smoke comparison | 10,192 integer costs identical, reference digest matched |
| CPU replay after the run | **All 16 blocks matched.** Every score was identical and the saved model was reproduced exactly |
| Time | 3.6 s from the start of smoke, 9 s estimated for the full stage |
| Compute, all blocks | 0.46 s wall, 0.45 s CPU |
| Simulation, fitting and scoring, CPU | 0.28 s |
| Ranking candidates, CUDA, including transfers | 0.03 s |
| Shared parity fixture | 0.14 s |
| Peak memory | 24 MiB CUDA reserved, 798 MiB host |

The replay used the same machine and libraries.

## Limits

- Only quadratic quantities were possible, and people chose the five building blocks and the cutoff.
- A numerical check on sampled paths is not a proof. That is what 030 tests.
- No correction was made for multiple comparisons.
