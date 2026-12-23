# 037 · Can an active test expose a broken law?

**It passed the required tests, but still missed most broken laws.** Choosing the test by energy caught 39.60%, against 16.16% for a random direction. Simply choosing the largest predicted movement was slightly better.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| Does choosing the test help? | Both correct, energy over random | +23.44 ± 1.13 | Supported |
|  | Both correct, energy over passive | +39.60 ± 1.22 | Supported |
| Does it keep valid laws? | At least 95% | 2,048 of 2,048 (100%) | Met |
| Is energy the best guide? (separate test) | Both correct, energy over motion | −0.54 ± 0.25 | **Adverse** |

Differences are percentage points, ± one paired standard error over 16 blocks. Supported means better by more than two standard errors, adverse means worse by more than two.

[Summary](summary.json) · [Smoke](smoke.json) · [Example model](model.json) · [Request](../../requests/037-challenge-law.md) · [Design](../../binary/TRIO-MATH.md)

## What to notice

- **One test often misses the limit.** The energy test reached the hidden limit in 45.36% of systems. When it did, it caught the broken law 87% of the time.
- **Valid laws were never rejected**, by any method.
- **Staying near the training data reveals nothing.** The passive test caught no broken laws.

## The test

Two systems behave identically where the learner trained. In one of them a hidden stop limits motion farther out. The learner fits a decay law, picks one of 24 release directions, and rejects the law if the new path breaks it by more than 5%.

Energy picks the direction with the highest fitted energy, and motion the one with the most predicted movement. Passive uses a random direction close to the training region.

## Scores

| | Energy | Motion | Random | Passive |
|---|---:|---:|---:|---:|
| Both correct | 39.60% | 40.14% | 16.16% | 0% |
| Broken law caught | 39.60% | 40.14% | 16.16% | 0% |
| Valid law kept | 100% | 100% | 100% | 100% |
| Hidden limit reached | 45.36% | 45.41% | 19.73% | 0% |


## All 12 paired comparisons

Percentage points, ± one standard error. ▼ marks a result significantly worse for the first-named method, ~ marks inconclusive.

| | Energy − Motion | Energy − Random | Energy − Passive |
|---|---:|---:|---:|
| Both correct | −0.54 ± 0.25 ▼ | +23.44 ± 1.13 | +39.60 ± 1.22 |
| Broken law caught | −0.54 ± 0.25 ▼ | +23.44 ± 1.13 | +39.60 ± 1.22 |
| Valid law kept | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ |
| Hidden limit reached | −0.05 ± 0.11 ~ | +25.63 ± 1.06 | +45.36 ± 1.30 |

## Run

| | |
|---|---|
| Status | complete, 16 of 16 blocks, 2,048 tasks |
| Reviewed code | `88c6212ce97470f43b618191bca68f571a614ad8` |
| Tests | All 29 passed, none skipped, including CUDA. Run once and shared by studies 035–044 at this revision |
| CPU and CUDA smoke comparison | 10,768 integer costs identical, reference digest matched |
| Checks after the run | Totals, rates and paired statistics recomputed for all 16 blocks |
| CPU replay | **Block zero only, as requested.** All 16 scores were identical and the saved model was reproduced exactly. Block 5 is left for the separate reviewer |
| Time | 3.2 s from the start of smoke, 9 s estimated for the full stage |
| Compute, all blocks | 0.18 s wall, 0.17 s CPU |
| Simulation, fitting and scoring, CPU | 0.04 s |
| Ranking candidates, CUDA, including transfers | 0.02 s |
| Shared parity fixture | 0.12 s |
| Peak memory | 24 MiB CUDA reserved, 781 MiB host |

The replay used the same machine and libraries.

## Limits

- Each method got one trial. The benefit of several different directions was not tested.
- The learner was given the form of the law and the 5% cutoff.
- No correction was made for multiple comparisons.
