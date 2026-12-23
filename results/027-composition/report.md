# 027 · Can it learn a rule for combining residuals?

**Yes. Every planned check passed.** The learner found exactly the right terms in 90.48% of coupled systems, and its rule carried over to unseen components in 98.19%.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| Does the rule transfer? | Coupled systems, sparse over addition | +79.83 ± 0.63 | Supported |
|  | Sparse over one extra term | +42.87 ± 1.14 | Supported |
| Does it find the right terms? | Exact terms on coupled systems, at least 80% | 1,853 of 2,048 (90.48%) | Met |
| Does it stay simple when it should? | Exact terms on additive systems, at least 90% | 1,938 of 2,048 (94.63%) | Met |

Differences are percentage points, ± one paired standard error over 16 blocks. Supported means better by more than two standard errors, adverse means worse by more than two.

[Summary](summary.json) · [Smoke](smoke.json) · [Example model](model.json) · [Request](../../requests/027-composition.md) · [Design](../../binary/BATCH-MATH.md)

## What to notice

- **Dense prediction was a strong rival.** Fitting all 12 terms passed 93.02% of transfer tests, 5.18 points behind sparse. It never identifies which terms matter.
- **It sometimes adds a term that isn't there.** This happened in 110 of 2,048 additive systems, although every one still passed the accuracy test.
- **The wrong set of terms did not always spoil the prediction.** 158 more coupled systems passed the transfer test than had exactly the right terms.

## The test

Each system combines two responses, u and v. A coupled system adds two mixed terms, such as u²v, to a weighted sum. Its additive twin has only the weighted sum. The learner trains on four pairs, chooses among 56 possible rules using three more, and is tested on five new ones. Fitting data are noisy, test answers are not.

## Scores

| | Sparse | Addition | One extra term | All 12 terms |
|---|---:|---:|---:|---:|
| Coupled: whole test within 0.025 | 98.19% | 18.36% | 55.32% | 93.02% |
| Coupled: single readings within 0.025 | 98.84% | 58.48% | 82.48% | 95.82% |
| Coupled: exact terms found | 90.48% | 0% | 0% | 0% |
| Additive: whole test within 0.025 | 100% | 100% | 100% | 98.63% |
| Additive: exact terms found | 94.63% | 100% | 94.87% | 0% |

**Learned rule, first system of block zero:** 0.316u + 0.397v + 0.455u⁴v − 0.408u³v²

## All 15 paired comparisons

Percentage points, ± one standard error. ▼ marks a result significantly worse for the first-named method, ~ marks inconclusive.

| | Sparse − Addition | Sparse − One extra term | Sparse − All 12 terms |
|---|---:|---:|---:|
| Coupled: whole test within 0.025 | +79.83 ± 0.63 | +42.87 ± 1.14 | +5.18 ± 0.69 |
| Coupled: single readings within 0.025 | +40.36 ± 0.38 | +16.36 ± 0.33 | +3.02 ± 0.12 |
| Coupled: exact terms found | +90.48 ± 0.74 | +90.48 ± 0.74 | +90.48 ± 0.74 |
| Additive: whole test within 0.025 | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ | +1.37 ± 0.29 |
| Additive: exact terms found | −5.37 ± 0.57 ▼ | −0.24 ± 0.12 ▼ | +94.63 ± 0.57 |

## Run

| | |
|---|---|
| Status | complete, 16 of 16 blocks, 2,048 tasks |
| Reviewed code | `a72a3a4a6eeab89e770906f501736038e8255194` |
| Tests | All 41 passed, none skipped, including CUDA. Run once and shared by studies 027–034 at this revision |
| CPU and CUDA smoke comparison | 11,792 integer costs identical, reference digest matched |
| CPU replay after the run | **All 16 blocks matched.** Every score was identical and the saved model was reproduced exactly |
| Time | 3.9 s from the start of smoke, 9 s estimated for the full stage |
| Compute, all blocks | 0.75 s wall, 0.75 s CPU |
| Simulation, fitting and scoring, CPU | 0.58 s |
| Ranking candidates, CUDA, including transfers | 0.05 s |
| Shared parity fixture | 0.12 s |
| Peak memory | 24 MiB CUDA reserved, 803 MiB host |

The replay used the same machine and libraries.

## Limits

- People supplied the 12 possible terms and the limit of two extras.
- The learner received u and v directly rather than having to discover them.
- No correction was made for multiple comparisons.
