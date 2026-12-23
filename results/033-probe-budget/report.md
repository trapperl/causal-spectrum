# 033 · Which arm needs an extra probe?

**It knew which arms to test again, but the extra tests cost more than they earned.** With the same number of extra trials, choosing them adaptively beat choosing at random. At the price set before the run, never asking for an extra trial scored better still.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| Does it spend trials on the right arms? | Goals, adaptive over random | +3.66 ± 0.32 | Supported |
|  | Utility, adaptive over random | +3.05 ± 0.26 | Supported |
| Is it the best policy at this price? | Utility, adaptive over always | +7.85 ± 0.12 | Supported |
|  | Utility, adaptive over never | −1.78 ± 0.56 | **Adverse** |
|  | Utility, adaptive over repeat | +3.26 ± 0.42 | Supported |

Differences are percentage points, ± one paired standard error over 16 blocks. Supported means better by more than two standard errors, adverse means worse by more than two.

[Summary](summary.json) · [Smoke](smoke.json) · [Example model](model.json) · [Request](../../requests/033-probe-budget.md) · [Design](../../binary/BATCH-ARM.md)

## What to notice

- **The choice of arm was good.** It asked for another trial on 93.65% of changed arms and 8.30% of returning ones, without being told which was which.
- **Half the trials gave nearly all the benefit.** Adaptive reached 93.75% of goals using extra trials on 50.98% of arms. Always asking reached 94.14%.
- **The price decides the winner.** An extra trial was charged at 20% of a successful goal. From these totals, adaptive would break even with never asking at about 16%, so a cheaper trial would favor it. That figure is my calculation from the published rates, not a planned test.
- **A different test beats the same test again.** On the same arms, a fuller trial reached 3.91 points more goals than repeating the brief one.
- **Large misses were too rare to compare.** Only never asking had any, 3 in 2,048.

## The test

The setup matches 032, with new arms. After a brief trial, the adaptive policy asks for a full trial only when no memory fits well. Random uses exactly as many full trials per block, on randomly chosen arms. Repeat uses the same arms as adaptive but runs the brief trial again.

Utility gives five points for a goal and one for skipping the extra trial, divided by six.

## Scores

| | Adaptive | Always | Never | Random | Repeat |
|---|---:|---:|---:|---:|---:|
| All: goal reached | 93.75% | 94.14% | 85.69% | 90.09% | 89.84% |
| All: precise stop | 72.90% | 74.27% | 58.64% | 66.80% | 63.62% |
| All: slow enough at the end | 98.29% | 98.19% | 95.61% | 97.02% | 97.27% |
| All: forecast within 0.025 rad | 99.05% | 100% | 86.29% | 93.32% | 90.66% |
| All: large miss | 0% | 0% | 0.15% | 0% | 0% |
| All: extra trial used | 50.98% | 100% | 0% | 50.98% | 50.98% |
| All: utility | 86.30% | 78.45% | 88.08% | 83.24% | 83.04% |
| Returning: goal reached | 92.48% | 92.38% | 90.92% | 91.89% | 92.48% |
| Returning: forecast within 0.025 rad | 100% | 100% | 97.45% | 99.06% | 99.96% |
| Returning: large miss | 0% | 0% | 0.10% | 0% | 0% |
| Returning: extra trial used | 8.30% | 100% | 0% | 49.71% | 8.30% |
| Returning: utility | 92.35% | 76.99% | 92.43% | 84.96% | 92.35% |
| Changed: goal reached | 95.02% | 95.90% | 80.47% | 88.28% | 87.21% |
| Changed: forecast within 0.025 rad | 98.11% | 100% | 75.14% | 87.57% | 81.37% |
| Changed: large miss | 0% | 0% | 0.20% | 0% | 0% |
| Changed: extra trial used | 93.65% | 100% | 0% | 52.25% | 93.65% |
| Changed: utility | 80.24% | 79.92% | 83.72% | 81.53% | 73.73% |

Random matches the adaptive budget across a whole block, not within returning or changed arms, so those two splits compare different numbers of extra trials.

**First arm of block zero, as used by the adaptive policy**

- angular acceleration = 10.002 × torque − 27.872 × sin(angle) − 2.659 × angular speed

## All 68 paired comparisons

Percentage points, ± one standard error. ▼ marks a result significantly worse for the first-named method, ~ marks inconclusive. For large misses and extra trials, lower is better.

| | Adaptive − Always | Adaptive − Never | Adaptive − Random | Adaptive − Repeat |
|---|---:|---:|---:|---:|
| All: goal reached | −0.39 ± 0.16 ▼ | +8.06 ± 0.69 | +3.66 ± 0.32 | +3.91 ± 0.50 |
| All: precise stop | −1.37 ± 0.31 ▼ | +14.26 ± 0.79 | +6.10 ± 0.50 | +9.28 ± 0.69 |
| All: slow enough at the end | +0.10 ± 0.07 ~ | +2.69 ± 0.45 | +1.27 ± 0.30 | +1.03 ± 0.31 |
| All: forecast within 0.025 rad | −0.95 ± 0.13 ▼ | +12.76 ± 0.36 | +5.74 ± 0.23 | +8.39 ± 0.30 |
| All: large miss | +0.00 ± 0.00 ~ | −0.15 ± 0.08 ~ | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ |
| All: extra trial used | −49.02 ± 0.42 | +50.98 ± 0.42 ▼ | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ |
| All: utility | +7.85 ± 0.12 | −1.78 ± 0.56 ▼ | +3.05 ± 0.26 | +3.26 ± 0.42 |
| Returning: goal reached | +0.10 ± 0.10 ~ | +1.56 ± 0.32 | +0.59 ± 0.24 | +0.00 ± 0.00 ~ |
| Returning: forecast within 0.025 rad | +0.00 ± 0.00 ~ | +2.55 ± 0.14 | +0.94 ± 0.18 | +0.04 ± 0.04 ~ |
| Returning: large miss | +0.00 ± 0.00 ~ | −0.10 ± 0.10 ~ | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ |
| Returning: extra trial used | −91.70 ± 0.62 | +8.30 ± 0.62 ▼ | −41.41 ± 1.12 | +0.00 ± 0.00 ~ |
| Returning: utility | +15.36 ± 0.12 | −0.08 ± 0.28 ~ | +7.39 ± 0.24 | +0.00 ± 0.00 ~ |
| Changed: goal reached | −0.88 ± 0.32 ▼ | +14.55 ± 1.16 | +6.74 ± 0.57 | +7.81 ± 1.01 |
| Changed: forecast within 0.025 rad | −1.89 ± 0.26 ▼ | +22.97 ± 0.66 | +10.53 ± 0.44 | +16.74 ± 0.60 |
| Changed: large miss | +0.00 ± 0.00 ~ | −0.20 ± 0.13 ~ | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ |
| Changed: extra trial used | −6.35 ± 0.66 | +93.65 ± 0.66 ▼ | +41.41 ± 1.12 ▼ | +0.00 ± 0.00 ~ |
| Changed: utility | +0.33 ± 0.24 ~ | −3.48 ± 0.95 ▼ | −1.29 ± 0.46 ▼ | +6.51 ± 0.84 |

## Run

| | |
|---|---|
| Status | complete, 16 of 16 blocks, 2,048 tasks |
| Reviewed code | `a72a3a4a6eeab89e770906f501736038e8255194` |
| Tests | All 41 passed, none skipped, including CUDA. Run once and shared by studies 027–034 at this revision |
| CPU and CUDA smoke comparison | 60,000 integer costs identical, reference digest matched |
| CPU replay after the run | **All 16 blocks matched.** Every score was identical and the saved model was reproduced exactly |
| Time | 4.9 s from the start of smoke, 11 s estimated for the full stage |
| Compute, all blocks | 1.76 s wall, 1.76 s CPU |
| Simulation, fitting and scoring, CPU | 1.55 s |
| Ranking candidates, CUDA, including transfers | 0.09 s |
| Shared parity fixture | 0.12 s |
| Peak memory | 24 MiB CUDA reserved, 785 MiB host |

The replay used the same machine and libraries.

## Limits

- The charge is per request. It ignores time, energy and wear, and a full trial is longer than a repeated brief one.
- Results depend on half the arms being changed. A different mix would shift the best policy.
- No correction was made for multiple comparisons.
