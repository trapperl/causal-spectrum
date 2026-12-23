# 028 · Can it identify a simulated joint and steer it?

**Yes. Every planned check passed.** After one trial the fitted arm reached 95.61% of goals, essentially the same as a planner given the true values.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| Does fitting this arm help? | Goals, fitted over nominal | +61.96 ± 1.33 | Supported |
|  | Goals, fitted over swapped | +69.34 ± 0.90 | Supported |
|  | Forecasts, fitted over nominal | +67.06 ± 1.01 | Supported |
|  | Forecasts, fitted over swapped | +72.03 ± 0.86 | Supported |
| Does drag matter? | Goals, fitted over no drag | +32.67 ± 0.80 | Supported |

Differences are percentage points, ± one paired standard error over 16 blocks. Supported means better by more than two standard errors, adverse means worse by more than two.

[Summary](summary.json) · [Smoke](smoke.json) · [Example model](model.json) · [Request](../../requests/028-joint-dynamics.md) · [Design](../../binary/BATCH-ARM.md)

## What to notice

- **Better identification has little left to add here.** The planner with true values reached 95.65% of goals, so the remaining misses come mostly from the planner's limited torque choices and scoring rule, not the fitted model. On precise stops the true values were slightly better, −0.34 ± 0.14 for the fitted arm.
- **Forecasts hit the ceiling.** All 32,768 were within 0.025 rad, so this test cannot show finer differences.
- **No large misses.** The fitted arm had none in 2,048. The nominal arm missed badly in 14.01%, and using another arm's model in 23.14%.

## The test

Each arm has its own payload and drag. The learner sees one noisy 32-step trial and fits three numbers for torque response, gravity and drag. It then picks one of 625 four-pulse torque plans and runs it once, without correction. A goal needs an angle error of at most 0.04 rad and a final speed of at most 0.35 rad/s.

Nominal assumes an average arm, no drag sets the fitted drag to zero, and swapped uses a model fitted to a different arm.

## Scores

| | Fitted | Nominal | No drag | Swapped | True values |
|---|---:|---:|---:|---:|---:|
| Goal reached | 95.61% | 33.64% | 62.94% | 26.27% | 95.65% |
| Precise stop | 79.83% | 13.77% | 29.15% | 11.62% | 80.18% |
| Slow enough at the end | 98.97% | 91.36% | 88.87% | 89.26% | 98.97% |
| Forecast within 0.025 rad | 100% | 32.94% | 52.51% | 27.97% | 100% |
| Large miss | 0% | 14.01% | 1.22% | 23.14% | 0% |

**First arm of block zero**

- Fitted: angular acceleration = 4.793 × torque − 23.484 × sin(angle) − 0.623 × angular speed
- True: angular acceleration = 4.782 × torque − 23.529 × sin(angle) − 0.630 × angular speed

## All 20 paired comparisons

Percentage points, ± one standard error. ▼ marks a result significantly worse for the first-named method, ~ marks inconclusive. For large misses, lower is better.

| | Fitted − Nominal | Fitted − No drag | Fitted − Swapped | Fitted − True values |
|---|---:|---:|---:|---:|
| Goal reached | +61.96 ± 1.33 | +32.67 ± 0.80 | +69.34 ± 0.90 | −0.05 ± 0.05 ~ |
| Precise stop | +66.06 ± 1.05 | +50.68 ± 1.41 | +68.21 ± 1.25 | −0.34 ± 0.14 ▼ |
| Slow enough at the end | +7.62 ± 0.61 | +10.11 ± 0.61 | +9.72 ± 0.59 | +0.00 ± 0.12 ~ |
| Forecast within 0.025 rad | +67.06 ± 1.01 | +47.49 ± 0.59 | +72.03 ± 0.86 | +0.00 ± 0.00 ~ |
| Large miss | −14.01 ± 0.75 | −1.22 ± 0.20 | −23.14 ± 0.96 | +0.00 ± 0.00 ~ |

## Run

| | |
|---|---|
| Status | complete, 16 of 16 blocks, 2,048 tasks |
| Reviewed code | `a72a3a4a6eeab89e770906f501736038e8255194` |
| Tests | All 41 passed, none skipped, including CUDA. Run once and shared by studies 027–034 at this revision |
| CPU and CUDA smoke comparison | 60,000 integer costs identical, reference digest matched |
| CPU replay after the run | **All 16 blocks matched.** Every score was identical and the saved model was reproduced exactly |
| Time | 4.9 s from the start of smoke, 11 s estimated for the full stage |
| Compute, all blocks | 1.69 s wall, 1.69 s CPU |
| Simulation, fitting and scoring, CPU | 1.49 s |
| Ranking candidates, CUDA, including transfers | 0.08 s |
| Shared parity fixture | 0.12 s |
| Peak memory | 24 MiB CUDA reserved, 786 MiB host |

The replay used the same machine and libraries.

## Limits

- The form of the equation was supplied. Only its three numbers were learned.
- This is a one-joint simulation with accurate sensors, the same integrator for plant and planner, and no contact, delay or backlash.
- No correction was made for multiple comparisons.
