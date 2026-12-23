# 047 · Transfer an update to unseen changes

**The main checks passed, but not the test for a push at the same moment.** With new sizes and timing of change, and no retuning, adapting raised settling on changed trials from 66.50% to 75.88%. When the change and a push came together, it was not clearly better than using average values.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| Does updating help after a change? | Settled on changed trials, adaptive over stale | +9.38 ± 0.96 | Supported |
|  | Settled on changed trials, adaptive over fixed | +1.95 ± 0.79 | Supported |
| Does it help overall? | Settled on all trials, adaptive over stale | +4.64 ± 0.46 | Supported |
|  | Settled on all trials, adaptive over fixed | +4.49 ± 0.40 | Supported |
| Does it do little harm? | Harm on at most 2% of trials | 3 of 2,048 (0.15%) | Met |
| Does it help when a push comes at the same moment? | Changed and pushed, adaptive over stale | +5.86 ± 1.02 | Supported |
|  | Changed and pushed, adaptive over fixed | −2.34 ± 1.38 | Inconclusive |
| Is waiting for an alarm better than always updating? (separate test) | Changed trials, adaptive over always updating | +0.29 ± 0.52 | Inconclusive |
|  | All trials, adaptive over always updating | +0.24 ± 0.24 | Inconclusive |
| Is the robust detector better than the one without equations? (separate test) | Changed trials, adaptive over empirical | +4.98 ± 0.70 | Supported |
|  | All trials, adaptive over empirical | +2.49 ± 0.32 | Supported |

Differences are percentage points, ± one paired standard error over 16 blocks. Supported means better by more than two standard errors, adverse means worse by more than two.

[Summary](summary.json) · [Smoke](smoke.json) · [Example model](model.json) · [Request](../../requests/047-transfer-update.md) · [Design](../../binary/PEND-ADAPT.md)

## What to notice

- **Handling both at once needed two gains, and got one.** Adaptive beat stale, but its result against fixed was −2.34 ± 1.38, which is inconclusive.
- **It missed more changes.** Detection was 64.26%. Some changes here are very small, and the detector ignores anything under 0.12 kg.
- **The gap to perfect knowledge grew.** The true values settled 84.18% of changed trials, against 75.88%.
- **It stayed safe.** Harm occurred in 3 of 2,048 trials, with false alarms on 0.88% of unchanged ones.
- **Always updating was no better here.** The two could not be told apart.

## The test

This repeats 046 with the same detector and settings. The payload change now ranges from almost nothing to 0.80 kg and comes later. When there is a push, it lands at the same moment as the change.

| Version | What it does |
|---|---|
| Adaptive | Updates once, when the robust detector from 045 fires |
| Stale | Keeps the original calibration |
| Fixed | Uses average values throughout |
| Always update | Re-estimates the payload every eight steps |
| Empirical | Updates once, when the detector without equations fires |
| True values | Is told the correct values at once |

Harm is a trial that stale would have settled and this version did not. Rescue is the reverse. Both are shares of all trials.

## Scores

| | Adaptive | Stale | Fixed | Always update | Empirical | True values |
|---|---:|---:|---:|---:|---:|---:|
| All: settled | 80.66% | 76.03% | 76.17% | 80.42% | 78.17% | 84.91% |
| All: stayed up | 81.15% | 77.78% | 78.61% | 81.15% | 79.30% | 84.96% |
| Changed: settled | 75.88% | 66.50% | 73.93% | 75.59% | 70.90% | 84.18% |
| Unchanged: settled | 85.45% | 85.55% | 78.42% | 85.25% | 85.45% | 85.64% |
| Changed and pushed | 56.25% | 50.39% | 58.59% | 56.45% | 52.54% | 69.14% |
| Changed, not pushed | 95.51% | 82.62% | 89.26% | 94.73% | 89.26% | 99.22% |
| Unchanged, pushed | 71.09% | 71.29% | 64.26% | 70.90% | 71.09% | 71.48% |
| Unchanged, not pushed | 99.80% | 99.80% | 92.58% | 99.61% | 99.80% | 99.80% |
| Harm | 0.15% | 0% | 4.20% | 0.54% | 0.34% | 0% |
| Rescue | 4.79% | 0% | 4.35% | 4.93% | 2.49% | 8.89% |
| Change detected | 64.26% |  |  |  | 67.68% |  |
| False alarm | 0.88% |  |  |  | 28.32% |  |
| Alarm before the change | 0.20% |  |  |  | 0.88% |  |
| Detected with the right payload | 56.35% |  |  |  | 41.80% |  |


## All 54 paired comparisons

Percentage points, ± one standard error. ▼ marks a result significantly worse for the first-named method, ~ marks inconclusive. For harm, false alarms and early alarms, lower is better.

| | Adaptive − Stale | Adaptive − Fixed | Adaptive − Always update | Adaptive − Empirical | Adaptive − True values |
|---|---:|---:|---:|---:|---:|
| All: settled | +4.64 ± 0.46 | +4.49 ± 0.40 | +0.24 ± 0.24 ~ | +2.49 ± 0.32 | −4.25 ± 0.43 ▼ |
| All: stayed up | +3.37 ± 0.35 | +2.54 ± 0.38 | +0.00 ± 0.26 ~ | +1.86 ± 0.33 | −3.81 ± 0.40 ▼ |
| Changed: settled | +9.38 ± 0.96 | +1.95 ± 0.79 | +0.29 ± 0.52 ~ | +4.98 ± 0.70 | −8.30 ± 0.78 ▼ |
| Unchanged: settled | −0.10 ± 0.10 ~ | +7.03 ± 0.51 | +0.20 ± 0.28 ~ | +0.00 ± 0.14 ~ | −0.20 ± 0.13 ~ |
| Changed and pushed | +5.86 ± 1.02 | −2.34 ± 1.38 ~ | −0.20 ± 0.60 ~ | +3.71 ± 0.91 | −12.89 ± 1.42 ▼ |
| Changed, not pushed | +12.89 ± 1.48 | +6.25 ± 1.14 | +0.78 ± 0.73 ~ | +6.25 ± 1.14 | −3.71 ± 0.59 ▼ |
| Unchanged, pushed | −0.20 ± 0.20 ~ | +6.84 ± 0.96 | +0.20 ± 0.60 ~ | +0.00 ± 0.29 ~ | −0.39 ± 0.27 ~ |
| Unchanged, not pushed | +0.00 ± 0.00 ~ | +7.23 ± 1.02 | +0.20 ± 0.20 ~ | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ |
| Harm | +0.15 ± 0.08 ~ | −4.05 ± 0.23 | −0.39 ± 0.16 | −0.20 ± 0.13 ~ | +0.15 ± 0.08 ~ |
| Rescue | +4.79 ± 0.49 | +0.44 ± 0.38 ~ | −0.15 ± 0.23 ~ | +2.29 ± 0.34 | −4.10 ± 0.39 ▼ |
| Change detected |  |  |  | −3.42 ± 1.47 ▼ |  |
| False alarm |  |  |  | −27.44 ± 1.10 |  |
| Alarm before the change |  |  |  | −0.68 ± 0.28 |  |
| Detected with the right payload |  |  |  | +14.55 ± 1.84 |  |

## Run

| | |
|---|---|
| Status | complete, 16 of 16 blocks, 2,048 tasks |
| Reviewed code | `6b44941cd1f7e2f139a2bb8b5760bb17c45bf71b` |
| Tests | All 25 passed, none skipped, including CUDA. Run once and shared by studies 045–053 at this revision |
| CPU and CUDA smoke comparison | 797,200 integer costs identical, reference digest matched |
| Checks after the run | Totals, rates and paired statistics recomputed for all 16 blocks |
| CPU replay | **Block zero only, as requested.** All 68 scores were identical and the saved model was reproduced exactly. Block 15 is left for the separate reviewer |
| Time | 6.8 s from the start of smoke, 13 s estimated for the full stage |
| Compute, all blocks | 3.39 s wall, 3.39 s CPU |
| Simulation, fitting and scoring, CPU | 2.19 s |
| Ranking candidates, CUDA, including transfers | 1.08 s |
| Shared parity fixture | 0.12 s |
| Peak memory | 24 MiB CUDA reserved, 795 MiB host |

The replay used the same machine and libraries.

## Limits

- Size, timing and overlap with the push all changed together, so differences from 046 cannot be pinned on one of them.
- The equations, the possible payloads and the update rule were supplied.
- Drag did not change.
- No correction was made for multiple comparisons.
