# 038 · Learning the dynamics of a two-joint arm

**Yes. Every planned check passed.** After one trial the fitted arm reached 84.77% of goals, against 17.77% for an average arm.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| Does fitting help it stop on target? | Goals, fitted over nominal | +66.99 ± 1.20 | Supported |
|  | Goals, fitted over no coupling | +84.42 ± 0.88 | Supported |
|  | Goals, fitted over swapped | +72.90 ± 1.33 | Supported |
| Does fitting help it forecast? | Forecasts, fitted over nominal | +58.21 ± 0.71 | Supported |
|  | Forecasts, fitted over no coupling | +85.56 ± 0.34 | Supported |
|  | Forecasts, fitted over swapped | +66.67 ± 0.54 | Supported |

Differences are percentage points, ± one paired standard error over 16 blocks. Supported means better by more than two standard errors, adverse means worse by more than two.

[Summary](summary.json) · [Smoke](smoke.json) · [Example model](model.json) · [Request](../../requests/038-coupled-arm.md) · [Design](../../binary/TRIO-ARM.md)

## What to notice

- **The joints must be modeled together.** Planning as if they did not affect each other reached 7 of 2,048 goals.
- **Precision still has room to improve.** The fitted arm stopped precisely 58.64% of the time, and the true values 87.01%. Unlike in 028, the learned numbers are now a real limit.
- **Large misses were slightly rarer than with the true values**, 1.32% against 1.76%. The planner picks by predicted squared error, so better numbers do not guarantee fewer large misses.

## The test

A simulated two-joint arm moves flat on a table. The learner sees one noisy 48-step trial and fits the payload and the drag at each joint. It then compares nine plans, picks one, and runs it without correction. Both joints must end within 0.04 rad of the target and nearly at rest.

No coupling uses the fitted numbers but ignores how each joint pushes the other. Swapped uses a different arm's fit.

## Scores

| | Fitted | Nominal | No coupling | Swapped | True values |
|---|---:|---:|---:|---:|---:|
| Goal reached | 84.77% | 17.77% | 0.34% | 11.87% | 90.33% |
| Precise stop | 58.64% | 3.71% | 0% | 3.08% | 87.01% |
| Forecast within 0.025 rad | 92.46% | 34.25% | 6.90% | 25.79% | 100% |
| Large miss | 1.32% | 17.09% | 67.72% | 31.49% | 1.76% |

**First arm of block zero, fitted:** payload 0.719 kg, shoulder drag 0.395 and elbow drag 0.098 N·m·s/rad.

## All 16 paired comparisons

Percentage points, ± one standard error. ▼ marks a result significantly worse for the first-named method, ~ marks inconclusive. For large misses, lower is better.

| | Fitted − Nominal | Fitted − No coupling | Fitted − Swapped | Fitted − True values |
|---|---:|---:|---:|---:|
| Goal reached | +66.99 ± 1.20 | +84.42 ± 0.88 | +72.90 ± 1.33 | −5.57 ± 0.62 ▼ |
| Precise stop | +54.93 ± 1.34 | +58.64 ± 1.11 | +55.57 ± 1.18 | −28.37 ± 0.93 ▼ |
| Forecast within 0.025 rad | +58.21 ± 0.71 | +85.56 ± 0.34 | +66.67 ± 0.54 | −7.54 ± 0.21 ▼ |
| Large miss | −15.77 ± 0.98 | −66.41 ± 1.17 | −30.18 ± 1.09 | −0.44 ± 0.16 |

## Run

| | |
|---|---|
| Status | complete, 16 of 16 blocks, 2,048 tasks |
| Reviewed code | `88c6212ce97470f43b618191bca68f571a614ad8` |
| Tests | All 29 passed, none skipped, including CUDA. Run once and shared by studies 035–044 at this revision |
| CPU and CUDA smoke comparison | 10,720 integer costs identical, reference digest matched |
| Checks after the run | Totals, rates and paired statistics recomputed for all 16 blocks |
| CPU replay | **Block zero only, as requested.** All 20 scores were identical and the saved model was reproduced exactly. Block 12 is left for the separate reviewer |
| Time | 3.8 s from the start of smoke, 9 s estimated for the full stage |
| Compute, all blocks | 0.80 s wall, 0.79 s CPU |
| Simulation, fitting and scoring, CPU | 0.63 s |
| Ranking candidates, CUDA, including transfers | 0.04 s |
| Shared parity fixture | 0.12 s |
| Peak memory | 24 MiB CUDA reserved, 788 MiB host |

The replay used the same machine and libraries.

## Limits

- The arm's geometry and equations were supplied. Only three numbers were learned.
- There is no contact, motor delay or gravity in this test.
- No correction was made for multiple comparisons.
