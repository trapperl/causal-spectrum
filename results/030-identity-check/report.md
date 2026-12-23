# 030 · Can it propose and certify polynomial identities?

**Yes. Every planned check passed.** The learner's proposed formula was proved exactly in 99.46% of systems, and the exact checker rejected every altered version.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| Can it find provable identities? | Exact proofs, at least 80% | 2,037 of 2,048 (99.46%) | Met |
| Does a wider search help? | Proofs, 128 proposals over 16 | +42.92 ± 0.76 | Supported |
| Does the checker catch mistakes? | Every altered motion rejected | 2,048 of 2,048 (100%) | Met |
|  | Every altered formula rejected | 2,048 of 2,048 (100%) | Met |
| Is proof better than sampling? | All three correct, exact over numerical | +99.46 ± 0.21 | Supported |

Differences are percentage points, ± one paired standard error over 16 blocks. Supported means better by more than two standard errors, adverse means worse by more than two.

[Summary](summary.json) · [Smoke](smoke.json) · [Example model](model.json) · [Request](../../requests/030-identity-check.md) · [Design](../../binary/BATCH-MATH.md)

## What to notice

- **The numerical check missed nearly every small change.** It rejected only 11 of 2,048 altered motions and 11 of 2,048 altered formulas. The changes were deliberately made smaller than its tolerance, so this shows what a tolerance can hide, not that all numerical checks are this weak.
- **On unaltered systems the two checks agreed in total.** Both accepted 2,037.
- **11 proposals could not be proved.** The checker reported them as failures.

## The test

The learner watches almost noise-free paths, estimates a quadratic, and scales it by 1 to 128 to propose whole-number coefficients. The best proposal is then frozen. Only after that does the checker receive the exact motion rule. It expands the difference before and after one step using whole-number arithmetic, and accepts only if all six coefficients are zero.

## Scores

| | 128 proposals | 16 proposals |
|---|---:|---:|
| Proved exactly | 99.46% | 56.54% |
| Passed the numerical check | 99.46% | 56.54% |

| | Exact check | Numerical check |
|---|---:|---:|
| Altered motion rejected | 100% | 0.54% |
| Altered formula rejected | 100% | 0.54% |
| Original accepted, both changes rejected | 99.46% | 0% |

**First proposal of block zero, proved**

- Motion: x′ = x + y − 1/2, then y′ = −(3/2)x − (1/2)y + 9/4
- Constant: −6x² − 6xy − 4y² + 15x + 10y
- Exact residue: 0, 0, 0, 0, 0, 0

I also recomputed this certificate from the published file.

## All 5 paired comparisons

Percentage points, ± one standard error. ▼ marks a result significantly worse for the first-named method, ~ marks inconclusive.

| | Search 128 − Search 16 | Exact − Numerical |
|---|---:|---:|
| Proved | +42.92 ± 0.76 |  |
| Passed numerical check | +42.92 ± 0.76 |  |
| Altered motion rejected |  | +99.46 ± 0.21 |
| Altered formula rejected |  | +99.46 ± 0.21 |
| All three correct |  | +99.46 ± 0.21 |

## Run

| | |
|---|---|
| Status | complete, 16 of 16 blocks, 2,048 tasks |
| Reviewed code | `a72a3a4a6eeab89e770906f501736038e8255194` |
| Tests | All 41 passed, none skipped, including CUDA. Run once and shared by studies 027–034 at this revision |
| CPU and CUDA smoke comparison | 12,048 integer costs identical, reference digest matched |
| CPU replay after the run | **All 16 blocks matched.** Every score was identical and the saved model was reproduced exactly |
| Time | 3.5 s from the start of smoke, 9 s estimated for the full stage |
| Compute, all blocks | 0.47 s wall, 0.46 s CPU |
| Simulation, fitting and scoring, CPU | 0.28 s |
| Ranking candidates, CUDA, including transfers | 0.07 s |
| Shared parity fixture | 0.12 s |
| Peak memory | 24 MiB CUDA reserved, 834 MiB host |

The replay used the same machine and libraries.

## Limits

- A proof covers the stated motion rule. It does not show that the observations identify that rule uniquely.
- These identities are not claimed to be new mathematics.
- No correction was made for multiple comparisons.
