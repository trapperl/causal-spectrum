# 045 · Detect a changed pendulum

**Yes. Every planned check passed.** The detector noticed 98.83% of hidden payload changes while the pendulum was balancing, with false alarms on 0.78% of unchanged ones.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| Are its decisions better? | Correct decisions, robust over raw | +3.03 ± 0.33 | Supported |
|  | Correct decisions, robust over empirical | +13.82 ± 0.92 | Supported |
|  | Correct decisions, robust over never alarming | +49.02 ± 0.23 | Supported |
| Is it less fooled by a push? | False alarms after a push, robust against raw | −12.89 ± 1.17 | Supported |
|  | False alarms after a push, robust against empirical | −45.70 ± 2.76 | Supported |
| Does it detect changes? | At least 80% | 1,012 of 1,024 (98.83%) | Met |
| Are false alarms rare? | At most 5% | 8 of 1,024 (0.78%) | Met |

Differences are percentage points, ± one paired standard error over 16 blocks. Supported means better by more than two standard errors, adverse means worse by more than two.

[Summary](summary.json) · [Smoke](smoke.json) · [Example model](model.json) · [Request](../../requests/045-detect-change.md) · [Design](../../binary/PEND-ADAPT.md)

## What to notice

- **Limiting outliers was what helped.** Raw uses the same physics without a cap on single surprising readings. It detected slightly more changes, but a push fooled it 14.26% of the time, against 1.37%.
- **The version without physics was easily fooled.** Empirical raised false alarms after 47.07% of pushes.
- **It was usually quick.** 87.11% of changes were caught within 24 steps, about half a second.

## The test

The pendulum is balancing when, in half the trials, its payload suddenly changes by 0.40 kg. Half of all trials also get a push, which should not be mistaken for a change. The detector sees only past sensor readings and motor commands. Every eight steps it asks whether a different payload explains the last 24 steps much better.

Robust limits how much any single reading can count. Raw does not. Empirical learns normal behavior from the first 48 steps, without equations. All three watch the same balancing run.

## Scores

| | Robust | Raw | Empirical | Never alarm | Always alarm | Perfect |
|---|---:|---:|---:|---:|---:|---:|
| Correct decision | 99.02% | 96.00% | 85.21% | 50.00% | 0% | 100% |
| Change detected | 98.83% | 99.22% | 94.53% | 0% | 0% | 100% |
| Detected within 24 steps | 87.11% | 87.50% | 66.70% | 0% | 0% | 100% |
| Alarm before the change | 0% | 0% | 0% | 0% | 100% | 0% |
| False alarm, all unchanged | 0.78% | 7.23% | 24.12% | 0% | 100% | 0% |
| False alarm, pushed | 1.37% | 14.26% | 47.07% | 0% | 100% | 0% |
| False alarm, not pushed | 0.20% | 0.20% | 1.17% | 0% | 100% | 0% |


## All 35 paired comparisons

Percentage points, ± one standard error. ▼ marks a result significantly worse for the first-named method, ~ marks inconclusive. For false alarms and early alarms, lower is better.

| | Robust − Raw | Robust − Empirical | Robust − Never alarm | Robust − Always alarm | Robust − Perfect |
|---|---:|---:|---:|---:|---:|
| Correct decision | +3.03 ± 0.33 | +13.82 ± 0.92 | +49.02 ± 0.23 | +99.02 ± 0.23 | −0.98 ± 0.23 ▼ |
| Change detected | −0.39 ± 0.17 ▼ | +4.30 ± 0.56 | +98.83 ± 0.33 | +98.83 ± 0.33 | −1.17 ± 0.33 ▼ |
| Detected within 24 steps | −0.39 ± 0.36 ~ | +20.41 ± 1.21 | +87.11 ± 1.28 | +87.11 ± 1.28 | −12.89 ± 1.28 ▼ |
| Alarm before the change | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ | −100.00 ± 0.00 | +0.00 ± 0.00 ~ |
| False alarm, all unchanged | −6.45 ± 0.59 | −23.34 ± 1.46 | +0.78 ± 0.29 ▼ | −99.22 ± 0.29 | +0.78 ± 0.29 ▼ |
| False alarm, pushed | −12.89 ± 1.17 | −45.70 ± 2.76 | +1.37 ± 0.57 ▼ | −98.63 ± 0.57 | +1.37 ± 0.57 ▼ |
| False alarm, not pushed | +0.00 ± 0.00 ~ | −0.98 ± 0.55 ~ | +0.20 ± 0.20 ~ | −99.80 ± 0.20 | +0.20 ± 0.20 ~ |

## Run

| | |
|---|---|
| Status | complete, 16 of 16 blocks, 2,048 tasks |
| Reviewed code | `6b44941cd1f7e2f139a2bb8b5760bb17c45bf71b` |
| Tests | All 25 passed, none skipped, including CUDA. Run once and shared by studies 045–053 at this revision |
| CPU and CUDA smoke comparison | 141,200 integer costs identical, reference digest matched |
| Checks after the run | Totals, rates and paired statistics recomputed for all 16 blocks |
| CPU replay | **Block zero only, as requested.** All 42 scores were identical and the saved model was reproduced exactly. Block 1 is left for the separate reviewer |
| Time | 5.2 s from the start of smoke, 11 s estimated for the full stage |
| Compute, all blocks | 1.98 s wall, 1.97 s CPU |
| Simulation, fitting and scoring, CPU | 1.16 s |
| Ranking candidates, CUDA, including transfers | 0.69 s |
| Shared parity fixture | 0.13 s |
| Peak memory | 24 MiB CUDA reserved, 786 MiB host |

The replay used the same machine and libraries.

## Limits

- The detector was given the equations and the possible payloads.
- Every payload change here was 0.40 kg. Smaller changes were not tested here.
- This study measures detection only. Whether it helps balancing is tested in 046.
- No correction was made for multiple comparisons.
