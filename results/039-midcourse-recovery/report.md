# 039 · Recovering after a midcourse disturbance

**Yes. Every planned check passed.** After a sudden push, looking once and replanning reached 67.58% of goals. Carrying on with the old plan reached none.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| Does replanning recover from a push? | Goals after a push, replan over open | +67.58 ± 1.43 | Supported |
|  | Goals after a push, replan over stale | +67.58 ± 1.43 | Supported |
|  | Goals after a push, replan over nominal | +36.62 ± 1.52 | Supported |
|  | Goals after a push, replan over no coupling | +61.91 ± 1.49 | Supported |
| Does it avoid large misses? | Large misses after a push, replan against open | −58.79 ± 1.32 | Supported |
| Does it hurt when nothing happens? (reported, not required) | Goals without a push, replan over open | −1.56 ± 0.99 | Inconclusive |
|  | Large misses without a push, replan against open | +1.27 ± 0.52 | **Adverse** |

Differences are percentage points, ± one paired standard error over 16 blocks. Supported means better by more than two standard errors, adverse means worse by more than two.

[Summary](summary.json) · [Smoke](smoke.json) · [Example model](model.json) · [Request](../../requests/039-midcourse-recovery.md) · [Design](../../binary/TRIO-ARM.md)

## What to notice

- **Replanning has a small cost when nothing went wrong.** Large misses rose from 0.88% to 2.15% on undisturbed arms. The change in goals there was inconclusive.
- **The new measurement did the work.** Replanning from a reading taken just before the push also reached no goals on pushed arms.
- **The right model still matters.** Replanning with an average arm reached 30.96%, and ignoring coupling 5.66%.

## The test

Every version starts with the same plan for a two-joint arm. Halfway through, half the arms get a sudden velocity change at both joints. Replan takes one noisy reading and chooses among nine new plans for the remaining 16 steps. It is not told whether a push happened.

Open keeps the original plan. Stale replans from a reading taken just before the push. Nominal and no coupling replan with worse models.

## Scores

| | Replan | Open | No coupling | Nominal | Stale |
|---|---:|---:|---:|---:|---:|
| Pushed: goal reached | 67.58% | 0% | 5.66% | 30.96% | 0% |
| Pushed: large miss | 4.88% | 63.67% | 54.88% | 12.79% | 62.30% |
| Not pushed: goal reached | 83.98% | 85.55% | 8.30% | 48.05% | 83.98% |
| Not pushed: large miss | 2.15% | 0.88% | 47.95% | 6.54% | 2.15% |
| All: goal reached | 75.78% | 42.77% | 6.98% | 39.50% | 41.99% |
| All: precise stop | 38.18% | 28.56% | 0.73% | 10.99% | 22.07% |
| All: large miss | 3.52% | 32.28% | 51.42% | 9.67% | 32.23% |


## All 28 paired comparisons

Percentage points, ± one standard error. ▼ marks a result significantly worse for the first-named method, ~ marks inconclusive. For large misses, lower is better.

| | Replan − Open | Replan − No coupling | Replan − Nominal | Replan − Stale |
|---|---:|---:|---:|---:|
| Pushed: goal reached | +67.58 ± 1.43 | +61.91 ± 1.49 | +36.62 ± 1.52 | +67.58 ± 1.43 |
| Pushed: large miss | −58.79 ± 1.32 | −50.00 ± 2.00 | −7.91 ± 1.16 | −57.42 ± 1.63 |
| Not pushed: goal reached | −1.56 ± 0.99 ~ | +75.68 ± 1.18 | +35.94 ± 1.25 | +0.00 ± 0.00 ~ |
| Not pushed: large miss | +1.27 ± 0.52 ▼ | −45.80 ± 1.47 | −4.39 ± 0.76 | +0.00 ± 0.00 ~ |
| All: goal reached | +33.01 ± 0.94 | +68.80 ± 1.05 | +36.28 ± 1.11 | +33.79 ± 0.71 |
| All: precise stop | +9.62 ± 1.28 | +37.45 ± 1.32 | +27.20 ± 1.32 | +16.11 ± 0.72 |
| All: large miss | −28.76 ± 0.68 | −47.90 ± 0.91 | −6.15 ± 0.73 | −28.71 ± 0.81 |

## Run

| | |
|---|---|
| Status | complete, 16 of 16 blocks, 2,048 tasks |
| Reviewed code | `88c6212ce97470f43b618191bca68f571a614ad8` |
| Tests | All 29 passed, none skipped, including CUDA. Run once and shared by studies 035–044 at this revision |
| CPU and CUDA smoke comparison | 10,720 integer costs identical, reference digest matched |
| Checks after the run | Totals, rates and paired statistics recomputed for all 16 blocks |
| CPU replay | **Block zero only, as requested.** All 35 scores were identical and the saved model was reproduced exactly. Block 4 is left for the separate reviewer |
| Time | 3.5 s from the start of smoke, 9 s estimated for the full stage |
| Compute, all blocks | 0.50 s wall, 0.49 s CPU |
| Simulation, fitting and scoring, CPU | 0.34 s |
| Ranking candidates, CUDA, including transfers | 0.04 s |
| Shared parity fixture | 0.12 s |
| Peak memory | 24 MiB CUDA reserved, 785 MiB host |

The replay used the same machine and libraries.

## Limits

- There was one correction at a fixed moment, not continuous feedback.
- The push changed speed only. The payload and drag stayed the same.
- No correction was made for multiple comparisons.
