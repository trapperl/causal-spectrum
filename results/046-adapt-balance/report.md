# 046 · Adapt while balancing

**Yes. Every planned check passed.** When the payload changed mid-balance, updating the model raised settling from 62.60% to 79.30%. This addresses a weakness seen in 044, where an outdated calibration could hurt. Simply updating all the time did slightly better still.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| Does updating help after a change? | Settled on changed trials, adaptive over stale | +16.70 ± 0.95 | Supported |
|  | Settled on changed trials, adaptive over fixed | +11.13 ± 0.73 | Supported |
| Does it help overall? | Settled on all trials, adaptive over stale | +8.40 ± 0.50 | Supported |
|  | Settled on all trials, adaptive over fixed | +11.52 ± 0.64 | Supported |
| Does it do little harm? | Harm on at most 2% of trials | 1 of 2,048 (0.05%) | Met |
| Is waiting for an alarm better than always updating? (separate test) | Changed trials, adaptive over always updating | −1.37 ± 0.64 | **Adverse** |
|  | All trials, adaptive over always updating | −0.93 ± 0.40 | **Adverse** |
| Is the robust detector better than the one without equations? (separate test) | Changed trials, adaptive over empirical | +5.66 ± 0.68 | Supported |
|  | All trials, adaptive over empirical | +2.73 ± 0.48 | Supported |

Differences are percentage points, ± one paired standard error over 16 blocks. Supported means better by more than two standard errors, adverse means worse by more than two.

[Summary](summary.json) · [Smoke](smoke.json) · [Example model](model.json) · [Request](../../requests/046-adapt-balance.md) · [Design](../../binary/PEND-ADAPT.md)

## What to notice

- **It almost never made things worse.** One update in 2,048 trials lost a trial the old model would have settled. It rescued 173.
- **It came close to knowing the truth.** A controller given the true values settled 81.49% of trials, against 80.27%.
- **Always updating won by a small margin**, but it did more harm, 14 trials against 1.
- **Pushes remain the hard part.** On changed trials it settled 97.66% without a push and 60.94% with one. Even the true values reached only 63.28%.
- **The estimate was often rough.** It detected 98.93% of changes, but detected the change and got within 0.10 kg in 70.31%.

## The test

The pendulum is balancing when, in half the trials, its payload changes by 0.40 kg without warning. Later, half the trials get a push. The adaptive controller watches its own readings and can switch once to a new payload estimate. Payloads are swapped in pairs, so the overall mix is the same before and after.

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
| All: settled | 80.27% | 71.88% | 68.75% | 81.20% | 77.54% | 81.49% |
| All: stayed up | 83.45% | 78.08% | 77.69% | 83.69% | 81.30% | 84.67% |
| Changed: settled | 79.30% | 62.60% | 68.16% | 80.66% | 73.63% | 81.35% |
| Unchanged: settled | 81.25% | 81.15% | 69.34% | 81.74% | 81.45% | 81.64% |
| Changed and pushed | 60.94% | 38.87% | 45.51% | 63.67% | 55.66% | 63.28% |
| Changed, not pushed | 97.66% | 86.33% | 90.82% | 97.66% | 91.60% | 99.41% |
| Unchanged, pushed | 63.09% | 62.89% | 46.48% | 64.26% | 63.48% | 63.87% |
| Unchanged, not pushed | 99.41% | 99.41% | 92.19% | 99.22% | 99.41% | 99.41% |
| Harm | 0.05% | 0% | 7.23% | 0.68% | 0.88% | 0.44% |
| Rescue | 8.45% | 0% | 4.10% | 10.01% | 6.54% | 10.06% |
| Change detected | 98.93% |  |  |  | 93.55% |  |
| False alarm | 0.68% |  |  |  | 27.15% |  |
| Alarm before the change | 0.10% |  |  |  | 0.49% |  |
| Detected with the right payload | 70.31% |  |  |  | 58.50% |  |


## All 54 paired comparisons

Percentage points, ± one standard error. ▼ marks a result significantly worse for the first-named method, ~ marks inconclusive. For harm, false alarms and early alarms, lower is better.

| | Adaptive − Stale | Adaptive − Fixed | Adaptive − Always update | Adaptive − Empirical | Adaptive − True values |
|---|---:|---:|---:|---:|---:|
| All: settled | +8.40 ± 0.50 | +11.52 ± 0.64 | −0.93 ± 0.40 ▼ | +2.73 ± 0.48 | −1.22 ± 0.39 ▼ |
| All: stayed up | +5.37 ± 0.46 | +5.76 ± 0.63 | −0.24 ± 0.28 ~ | +2.15 ± 0.42 | −1.22 ± 0.25 ▼ |
| Changed: settled | +16.70 ± 0.95 | +11.13 ± 0.73 | −1.37 ± 0.64 ▼ | +5.66 ± 0.68 | −2.05 ± 0.71 ▼ |
| Unchanged: settled | +0.10 ± 0.10 ~ | +11.91 ± 1.08 | −0.49 ± 0.55 ~ | −0.20 ± 0.53 ~ | −0.39 ± 0.46 ~ |
| Changed and pushed | +22.07 ± 1.67 | +15.43 ± 1.52 | −2.73 ± 1.02 ▼ | +5.27 ± 1.13 | −2.34 ± 1.50 ~ |
| Changed, not pushed | +11.33 ± 1.48 | +6.84 ± 1.04 | +0.00 ± 0.49 ~ | +6.05 ± 0.78 | −1.76 ± 0.49 ▼ |
| Unchanged, pushed | +0.20 ± 0.20 ~ | +16.60 ± 1.66 | −1.17 ± 1.02 ~ | −0.39 ± 1.06 ~ | −0.78 ± 0.92 ~ |
| Unchanged, not pushed | +0.00 ± 0.00 ~ | +7.23 ± 0.98 | +0.20 ± 0.20 ~ | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ |
| Harm | +0.05 ± 0.05 ~ | −7.18 ± 0.56 | −0.63 ± 0.19 | −0.83 ± 0.23 | −0.39 ± 0.10 |
| Rescue | +8.45 ± 0.49 | +4.35 ± 0.44 | −1.56 ± 0.34 ▼ | +1.90 ± 0.40 | −1.61 ± 0.37 ▼ |
| Change detected |  |  |  | +5.37 ± 0.83 |  |
| False alarm |  |  |  | −26.46 ± 1.36 |  |
| Alarm before the change |  |  |  | −0.39 ± 0.17 |  |
| Detected with the right payload |  |  |  | +11.82 ± 1.89 |  |

## Run

| | |
|---|---|
| Status | complete, 16 of 16 blocks, 2,048 tasks |
| Reviewed code | `6b44941cd1f7e2f139a2bb8b5760bb17c45bf71b` |
| Tests | All 25 passed, none skipped, including CUDA. Run once and shared by studies 045–053 at this revision |
| CPU and CUDA smoke comparison | 797,200 integer costs identical, reference digest matched |
| Checks after the run | Totals, rates and paired statistics recomputed for all 16 blocks |
| CPU replay | **Block zero only, as requested.** All 68 scores were identical and the saved model was reproduced exactly. Block 8 is left for the separate reviewer |
| Time | 6.7 s from the start of smoke, 13 s estimated for the full stage |
| Compute, all blocks | 3.40 s wall, 3.39 s CPU |
| Simulation, fitting and scoring, CPU | 2.20 s |
| Ranking candidates, CUDA, including transfers | 1.08 s |
| Shared parity fixture | 0.12 s |
| Peak memory | 24 MiB CUDA reserved, 794 MiB host |

The replay used the same machine and libraries.

## Limits

- The equations, the possible payloads and the update rule were supplied. Even the empirical version uses the physics model to update.
- Drag did not change, and every payload change was 0.40 kg.
- The payload changes instantly without disturbing the motion, which is idealized.
- No correction was made for multiple comparisons.
