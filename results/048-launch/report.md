# 048 · Swing up from hanging

**Yes, the planned check passed, though most attempts still failed.** With feedback, the pendulum arrived upright in 41.31% of trials and settled in 36.96%. Replaying the same motor commands without feedback almost never worked.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| Does feedback help it arrive upright? | Upright at handoff, feedback over open loop | +40.67 ± 0.98 | Supported |
|  | Upright at handoff, feedback over shuffled commands | +41.31 ± 0.93 | Supported |
|  | Upright at handoff, feedback over balance only | +41.31 ± 0.93 | Supported |

Differences are percentage points, ± one paired standard error over 16 blocks. Supported means better by more than two standard errors, adverse means worse by more than two.

[Summary](summary.json) · [Smoke](smoke.json) · [Example model](model.json) · [Request](../../requests/048-launch.md) · [Design](../../binary/PEND-SWING.md)

## What to notice

- **Passing through upright is not the same as arriving.** Open-loop replay swept near upright about as often as feedback, 47.90% against 48.34%. It was upright at the right moment in 13 of 2,048 trials.
- **Once it arrived, it usually stayed.** 757 of the 846 arrivals settled.
- **Going too fast was a major failure.** Feedback hit the speed limit in 26.46% of trials, worse than open loop at 6.64%.
- **The balance controller alone cannot swing up.** It never came near upright from hanging.

## The test

Each trial starts hanging straight down and at rest. One motor at the shoulder has 2.8 seconds to bring both rods upright, then 2 more seconds to hold them. The motor limit is the same as in 044. All versions follow or replay one swing-up path, computed beforehand for an average pendulum.

Feedback corrects toward the path using noisy sensors and a model of an average pendulum. Open loop replays the commands. Shuffled uses the same commands in random order. Balance only uses the upright controller from the start.

## Scores

| | Feedback | Open loop | Shuffled | Balance only | No torque |
|---|---:|---:|---:|---:|---:|
| Passed near upright | 48.34% | 47.90% | 0% | 0% | 0% |
| Upright at handoff | 41.31% | 0.63% | 0% | 0% | 0% |
| Held for 0.4 s | 38.57% | 0.05% | 0% | 0% | 0% |
| Held for 2 s | 38.33% | 0.05% | 0% | 0% | 0% |
| Settled | 36.96% | 0.05% | 0% | 0% | 0% |
| Overspeed | 26.46% | 6.64% | 0% | 0% | 0% |


## All 24 paired comparisons

Percentage points, ± one standard error. ▼ marks a result significantly worse for the first-named method, ~ marks inconclusive. For overspeed, lower is better.

| | Feedback − Open loop | Feedback − Shuffled | Feedback − Balance only | Feedback − No torque |
|---|---:|---:|---:|---:|
| Passed near upright | +0.44 ± 0.95 ~ | +48.34 ± 1.16 | +48.34 ± 1.16 | +48.34 ± 1.16 |
| Upright at handoff | +40.67 ± 0.98 | +41.31 ± 0.93 | +41.31 ± 0.93 | +41.31 ± 0.93 |
| Held for 0.4 s | +38.53 ± 0.80 | +38.57 ± 0.79 | +38.57 ± 0.79 | +38.57 ± 0.79 |
| Held for 2 s | +38.28 ± 0.76 | +38.33 ± 0.75 | +38.33 ± 0.75 | +38.33 ± 0.75 |
| Settled | +36.91 ± 0.85 | +36.96 ± 0.85 | +36.96 ± 0.85 | +36.96 ± 0.85 |
| Overspeed | +19.82 ± 1.43 ▼ | +26.46 ± 1.13 ▼ | +26.46 ± 1.13 ▼ | +26.46 ± 1.13 ▼ |

## Run

| | |
|---|---|
| Status | complete, 16 of 16 blocks, 2,048 tasks |
| Reviewed code | `6b44941cd1f7e2f139a2bb8b5760bb17c45bf71b` |
| Tests | All 25 passed, none skipped, including CUDA. Run once and shared by studies 045–053 at this revision |
| CPU and CUDA smoke comparison | 456,080 integer costs identical, reference digest matched |
| Checks after the run | Totals, rates and paired statistics recomputed for all 16 blocks |
| CPU replay | **Block zero only, as requested.** All 30 scores were identical and the saved model was reproduced exactly. Block 7 is left for the separate reviewer |
| Time | 7.1 s from the start of smoke, 13 s estimated for the full stage |
| Compute, all blocks | 3.56 s wall, 3.55 s CPU |
| Simulation, fitting and scoring, CPU | 1.78 s |
| Ranking candidates, CUDA, including transfers | 1.66 s |
| Shared parity fixture | 0.12 s |
| Peak memory | 24 MiB CUDA reserved, 792 MiB host |

The replay used the same machine and libraries.

## Limits

- The swing-up path was supplied and computed with known physics. The controller did not discover how to swing up.
- This version was not calibrated to each pendulum. 049 tests that.
- No correction was made for multiple comparisons.
