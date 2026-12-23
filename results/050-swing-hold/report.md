# 050 · Stabilize after a disturbed swing-up

**Yes. Every planned check passed.** The learned library swung up and settled 46.19% of trials, including 44.04% of those pushed halfway up. An average model managed 36.87% overall. Fitting the known equations was better than both.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| Does the library help overall? | Settled, library over nominal | +9.33 ± 1.08 | Supported |
|  | Settled, library over open launch | +46.14 ± 1.17 | Supported |
|  | Settled, library over no hold | +46.19 ± 1.17 | Supported |
| Does it help after a push? | Settled after a push, library over nominal | +7.23 ± 1.26 | Supported |
| How does it compare with using physics? (reported) | Settled, library over equation fit | −11.62 ± 0.95 | **Adverse** |
|  | Settled, library over true values | −10.79 ± 0.85 | **Adverse** |

Differences are percentage points, ± one paired standard error over 16 blocks. Supported means better by more than two standard errors, adverse means worse by more than two.

[Summary](summary.json) · [Smoke](smoke.json) · [Example model](model.json) · [Request](../../requests/050-swing-hold.md) · [Design](../../binary/PEND-SWING.md)

## What to notice

- **Both stages are needed.** Without feedback during the launch, 1 trial of 2,048 settled. Without control after arrival, none did.
- **A push cost the library about four points**, 48.34% without one and 44.04% with one.
- **Physics still wins.** Fitting the equations settled 57.81%, and the true values 56.98%.
- **Arrival is the bottleneck.** 946 of the library's 978 arrivals settled.

## The test

Each trial starts hanging straight down and at rest. One motor at the shoulder has 2.8 seconds to bring both rods upright, then 2 more seconds to hold them. The motor limit is the same as in 044. All versions follow or replay one swing-up path, computed beforehand for an average pendulum.

Half the trials get a surprise push at both joints halfway through the swing. Library picks a learned motion model as in 049. Open launch replays the commands, then uses the library's balance control. No hold turns the motor off after arrival.

## Scores

| | Library | Nominal | Open launch | No hold | Equation fit | True values |
|---|---:|---:|---:|---:|---:|---:|
| Passed near upright | 53.91% | 49.37% | 46.14% | 53.91% | 61.52% | 61.33% |
| Upright at handoff | 47.75% | 41.06% | 0.15% | 47.75% | 57.86% | 57.03% |
| Held for 0.4 s | 46.63% | 38.04% | 0.05% | 19.09% | 57.81% | 56.98% |
| Held for 2 s | 46.53% | 37.89% | 0.05% | 0% | 57.81% | 56.98% |
| Settled | 46.19% | 36.87% | 0.05% | 0% | 57.81% | 56.98% |
| Overspeed | 14.94% | 24.80% | 6.84% | 14.94% | 17.72% | 15.28% |
| Not pushed: settled | 48.34% | 36.91% | 0.10% | 0% | 59.28% | 58.30% |
| Pushed: settled | 44.04% | 36.82% | 0% | 0% | 56.35% | 55.66% |
| Pushed: upright at handoff | 45.51% | 40.82% | 0.10% | 45.51% | 56.45% | 55.76% |


## All 45 paired comparisons

Percentage points, ± one standard error. ▼ marks a result significantly worse for the first-named method, ~ marks inconclusive. For overspeed, lower is better.

| | Library − Nominal | Library − Open launch | Library − No hold | Library − Equation fit | Library − True values |
|---|---:|---:|---:|---:|---:|
| Passed near upright | +4.54 ± 0.88 | +7.76 ± 0.81 | +0.00 ± 0.00 ~ | −7.62 ± 0.73 ▼ | −7.42 ± 0.75 ▼ |
| Upright at handoff | +6.69 ± 1.10 | +47.61 ± 1.19 | +0.00 ± 0.00 ~ | −10.11 ± 0.89 ▼ | −9.28 ± 0.83 ▼ |
| Held for 0.4 s | +8.59 ± 1.05 | +46.58 ± 1.18 | +27.54 ± 1.12 | −11.18 ± 0.95 ▼ | −10.35 ± 0.87 ▼ |
| Held for 2 s | +8.64 ± 1.06 | +46.48 ± 1.17 | +46.53 ± 1.17 | −11.28 ± 0.94 ▼ | −10.45 ± 0.85 ▼ |
| Settled | +9.33 ± 1.08 | +46.14 ± 1.17 | +46.19 ± 1.17 | −11.62 ± 0.95 ▼ | −10.79 ± 0.85 ▼ |
| Overspeed | −9.86 ± 1.13 | +8.11 ± 0.92 ▼ | +0.00 ± 0.00 ~ | −2.78 ± 1.16 | −0.34 ± 1.33 ~ |
| Not pushed: settled | +11.43 ± 1.56 | +48.24 ± 1.63 | +48.34 ± 1.64 | −10.94 ± 1.38 ▼ | −9.96 ± 1.28 ▼ |
| Pushed: settled | +7.23 ± 1.26 | +44.04 ± 1.27 | +44.04 ± 1.27 | −12.30 ± 1.22 ▼ | −11.62 ± 1.10 ▼ |
| Pushed: upright at handoff | +4.69 ± 1.11 | +45.41 ± 1.49 | +0.00 ± 0.00 ~ | −10.94 ± 0.96 ▼ | −10.25 ± 0.75 ▼ |

## Run

| | |
|---|---|
| Status | complete, 16 of 16 blocks, 2,048 tasks |
| Reviewed code | `6b44941cd1f7e2f139a2bb8b5760bb17c45bf71b` |
| Tests | All 25 passed, none skipped, including CUDA. Run once and shared by studies 045–053 at this revision |
| CPU and CUDA smoke comparison | 705,616 integer costs identical, reference digest matched |
| Checks after the run | Totals, rates and paired statistics recomputed for all 16 blocks |
| CPU replay | **Block zero only, as requested.** All 54 scores were identical and the saved model was reproduced exactly. Block 6 is left for the separate reviewer |
| Time | 7.7 s from the start of smoke, 14 s estimated for the full stage |
| Compute, all blocks | 4.12 s wall, 4.12 s CPU |
| Simulation, fitting and scoring, CPU | 2.44 s |
| Ranking candidates, CUDA, including transfers | 1.56 s |
| Shared parity fixture | 0.12 s |
| Peak memory | 24 MiB CUDA reserved, 805 MiB host |

The replay used the same machine and libraries.

## Limits

- The swing-up path was supplied and computed with known physics.
- The library was measured with exact resets that a real machine may not allow.
- More than half of all trials still failed.
- No correction was made for multiple comparisons.
