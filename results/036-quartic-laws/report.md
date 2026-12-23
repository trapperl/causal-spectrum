# 036 · Quartic laws in nonlinear coordinates

**Yes. Every planned check passed.** The learner found an exact quartic law for all 2,048 systems, and every one was proved.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| Can it find exact laws? | Exact proofs, at least 80% | 2,048 of 2,048 (100%) | Met |
| Is the full search needed? | Proved and edit rejected, quartic over small search | +67.63 ± 1.11 | Supported |
|  | Proved and edit rejected, quartic over quadratic | +100.00 ± 0.00 | Supported |
| Does the checker catch a wrong rate? | Every proved law fails when its rate is edited | 2,048 of 2,048 | Met |

Differences are percentage points, ± one paired standard error over 16 blocks. Supported means better by more than two standard errors, adverse means worse by more than two.

[Summary](summary.json) · [Smoke](smoke.json) · [Example model](model.json) · [Request](../../requests/036-quartic-laws.md) · [Design](../../binary/TRIO-MATH.md)

## What to notice

- **The wider search mattered.** Trying only 8 whole-number scales instead of 64 proved 32.37%, even though it always had the right rate.
- **Quadratics never worked.** The hidden change of coordinates bends the law, so a quadratic is too simple here by design.
- **A perfect score means this test is now too easy.** Fitting noise was very small, and the final choice used noiseless data.

## The test

Simple linear motion is hidden behind a curved change of coordinates. The learner sees only the curved version and searches 12 terms up to fourth degree. It proposes whole-number coefficients, which are then frozen and checked with exact arithmetic against the true motion rule. The checker also tries the same law with a slightly wrong rate, which should fail.

## Scores

| | Quartic | Small search | Quadratic |
|---|---:|---:|---:|
| Proved exactly | 100% | 32.37% | 0% |
| Right decay rate | 100% | 100% | 4.64% |
| Edited rate rejected | 100% | 100% | 100% |
| Proved and edit rejected | 100% | 32.37% | 0% |

**First law of block zero, proved**

P(x, y) = 6x² − xy + 5y² − x³ + 10x²y + 5x⁴, which shrinks by exactly 5/6 per step.

Every proposal is in the summary. Each row lists the rate numerator over 144, 12 quartic coefficients, 12 small-search coefficients, then the quadratic rate and its three coefficients. All rows were checked by two separate exact methods, interpolation and coefficient expansion.

## All 8 paired comparisons

Percentage points, ± one standard error. ▼ marks a result significantly worse for the first-named method, ~ marks inconclusive.

| | Quartic − Small search | Quartic − Quadratic |
|---|---:|---:|
| Proved exactly | +67.63 ± 1.11 | +100.00 ± 0.00 |
| Right decay rate | +0.00 ± 0.00 ~ | +95.36 ± 0.32 |
| Edited rate rejected | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ |
| Proved and edit rejected | +67.63 ± 1.11 | +100.00 ± 0.00 |

## Run

| | |
|---|---|
| Status | complete, 16 of 16 blocks, 2,048 tasks |
| Reviewed code | `88c6212ce97470f43b618191bca68f571a614ad8` |
| Tests | All 29 passed, none skipped, including CUDA. Run once and shared by studies 035–044 at this revision |
| CPU and CUDA smoke comparison | 13,296 integer costs identical, reference digest matched |
| Checks after the run | Totals, rates and paired statistics recomputed for all 16 blocks. All 2,048 rows of the proof ledger also passed both exact checks |
| CPU replay | **Block zero only, as requested.** All 12 scores were identical and the saved model was reproduced exactly. Block 13 is left for the separate reviewer |
| Time | 5.2 s from the start of smoke, 11 s estimated for the full stage |
| Compute, all blocks | 1.90 s wall, 1.90 s CPU |
| Simulation, fitting and scoring, CPU | 1.70 s |
| Ranking candidates, CUDA, including transfers | 0.09 s |
| Shared parity fixture | 0.12 s |
| Peak memory | 24 MiB CUDA reserved, 817 MiB host |

The replay used the same machine and libraries.

## Limits

- The family of systems is finite and some repeat, so 2,048 is not the number of different laws.
- A proof covers the stated motion rule. No new mathematics is claimed.
- No correction was made for multiple comparisons.
