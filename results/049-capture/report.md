# 049 · Learn to capture upright

**Yes. Every planned check passed, but fitting the equations worked better.** Choosing a learned motion model from a library captured 47.95% of swing-ups, against 40.87% with an average model. Fitting the known equations reached 59.28%.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| Does the learned library help? | Held upright for 0.4 s, library over nominal | +7.08 ± 0.99 | Supported |
|  | Held upright for 0.4 s, library over swapped | +12.79 ± 1.07 | Supported |
| How does it compare with using physics? (separate test) | Held upright for 0.4 s, library over equation fit | −11.33 ± 0.97 | **Adverse** |
|  | Held upright for 0.4 s, library over true values | −10.35 ± 0.95 | **Adverse** |

Differences are percentage points, ± one paired standard error over 16 blocks. Supported means better by more than two standard errors, adverse means worse by more than two.

[Summary](summary.json) · [Smoke](smoke.json) · [Example model](model.json) · [Request](../../requests/049-capture.md) · [Design](../../binary/PEND-SWING.md)

## What to notice

- **Swing-up is hard even with perfect knowledge.** With the true values, 58.30% were captured. Those failures cannot be blamed on a poorly learned model.
- **The library also reduced overspeed**, from 25.73% with the average model to 15.28%.
- **Captures nearly always lasted.** 970 of 982 library captures went on to settle.

## The test

Each trial starts hanging straight down and at rest. One motor at the shoulder has 2.8 seconds to bring both rods upright, then 2 more seconds to hold them. The motor limit is the same as in 044. All versions follow or replay one swing-up path, computed beforehand for an average pendulum.

The library holds 16 other pendulums. For each, the learner measured how small changes in position, speed and motor command affect the next moment along the path. It never sees the equations or their masses. A short, noisy trial on the new pendulum picks the closest match.

Swapped uses the match chosen for a different pendulum. Equation fit is given the equations and estimates three numbers.

## Scores

| | Library | Nominal | Swapped | Equation fit | True values |
|---|---:|---:|---:|---:|---:|
| Passed near upright | 54.59% | 50.15% | 45.41% | 63.23% | 62.65% |
| Upright at handoff | 49.66% | 43.55% | 38.28% | 59.28% | 58.30% |
| Held for 0.4 s | 47.95% | 40.87% | 35.16% | 59.28% | 58.30% |
| Held for 2 s | 47.90% | 40.67% | 34.57% | 59.28% | 58.30% |
| Settled | 47.36% | 39.55% | 33.40% | 59.28% | 58.30% |
| Overspeed | 15.28% | 25.73% | 21.39% | 16.31% | 14.65% |


## All 24 paired comparisons

Percentage points, ± one standard error. ▼ marks a result significantly worse for the first-named method, ~ marks inconclusive. For overspeed, lower is better.

| | Library − Nominal | Library − Swapped | Library − Equation fit | Library − True values |
|---|---:|---:|---:|---:|
| Passed near upright | +4.44 ± 0.71 | +9.18 ± 0.93 | −8.64 ± 0.82 ▼ | −8.06 ± 0.73 ▼ |
| Upright at handoff | +6.10 ± 0.94 | +11.38 ± 0.99 | −9.62 ± 1.00 ▼ | −8.64 ± 0.99 ▼ |
| Held for 0.4 s | +7.08 ± 0.99 | +12.79 ± 1.07 | −11.33 ± 0.97 ▼ | −10.35 ± 0.95 ▼ |
| Held for 2 s | +7.23 ± 1.04 | +13.33 ± 1.11 | −11.38 ± 1.00 ▼ | −10.40 ± 0.97 ▼ |
| Settled | +7.81 ± 0.92 | +13.96 ± 1.02 | −11.91 ± 1.03 ▼ | −10.94 ± 1.00 ▼ |
| Overspeed | −10.45 ± 1.01 | −6.10 ± 0.85 | −1.03 ± 0.95 ~ | +0.63 ± 1.08 ~ |

## Run

| | |
|---|---|
| Status | complete, 16 of 16 blocks, 2,048 tasks |
| Reviewed code | `6b44941cd1f7e2f139a2bb8b5760bb17c45bf71b` |
| Tests | All 25 passed, none skipped, including CUDA. Run once and shared by studies 045–053 at this revision |
| CPU and CUDA smoke comparison | 797,456 integer costs identical, reference digest matched |
| Checks after the run | Totals, rates and paired statistics recomputed for all 16 blocks |
| CPU replay | **Block zero only, as requested.** All 30 scores were identical and the saved model was reproduced exactly. Block 14 is left for the separate reviewer |
| Time | 7.5 s from the start of smoke, 13 s estimated for the full stage |
| Compute, all blocks | 3.99 s wall, 3.98 s CPU |
| Simulation, fitting and scoring, CPU | 2.38 s |
| Ranking candidates, CUDA, including transfers | 1.49 s |
| Shared parity fixture | 0.12 s |
| Peak memory | 24 MiB CUDA reserved, 805 MiB host |

The replay used the same machine and libraries.

## Limits

- The library was measured with exact, noiseless resets, including in positions that would be hard to set up on a real machine.
- The swing-up path was supplied and computed with known physics.
- With only 16 entries, the best match can still be quite different.
- No correction was made for multiple comparisons.
