# 041 · Does the decay law help verify memory?

**No. The decay law added nothing.** With and without it, every score was identical in every block. Watching the arm swing freely did help it judge memories, but that did not make it reach more goals.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| Does the decay law help judge memories? | Judged correctly, combined over passive | +0.00 ± 0.00 | Inconclusive |
| Does it improve control? | Goals, combined over passive | +0.00 ± 0.00 | Inconclusive |
| Does the extra observation help judge memories? (separate test) | Judged correctly, combined over brief | +11.18 ± 0.74 | Supported |
|  | Judged correctly, combined over fixed | +11.52 ± 0.81 | Supported |
| Does the extra observation improve control? (reported) | Goals, combined over brief | −0.34 ± 0.32 | Inconclusive |
|  | Goals, combined over fixed | +0.05 ± 0.26 | Inconclusive |

Differences are percentage points, ± one paired standard error over 16 blocks. Supported means better by more than two standard errors, adverse means worse by more than two.

[Summary](summary.json) · [Smoke](smoke.json) · [Example model](model.json) · [Request](../../requests/041-decay-memory.md) · [Design](../../binary/TRIO-WORLD.md)

## What to notice

- **Scoring the raw path was enough.** The free swing already contains what the decay law measures. Using the law in its place was worse, 89.06% against 95.56%.
- **Better judgment did not mean better control.** On changed arms, combined reached fewer goals than brief, −1.27 ± 0.48. Refitting from ten noisy steps can be worse than using a slightly outdated memory.
- **Harm was already rare.** Combined had 0 harmful choices, and brief and fixed had 2 each in 1,024. Always recalling had 178.
- **It kept most good memories**, using 96.39% of those on returning arms.

## The test

The controller remembers one earlier arm. Half the time the same arm returns. Otherwise its drag has changed, sometimes with its payload. The controller must decide whether to trust the memory or refit from a brief trial. Each rule learned its cutoffs from 768 separate examples.

| Rule | What it looks at |
|---|---|
| Brief | A 10-step powered trial |
| Passive | That trial and a free swing |
| Decay | That trial and how well the swing follows the decay law |
| Combined | All three |
| Fixed | The brief trial with the cutoff from 032 |

## Scores

| | Combined | Passive | Decay | Brief | Fixed | Always refit | Always recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| Memory judged correctly | 95.56% | 95.56% | 89.06% | 84.38% | 84.03% | 50.00% | 50.00% |
| Goal reached | 92.82% | 92.82% | 92.97% | 93.16% | 92.77% | 86.67% | 87.45% |
| Precise stop | 66.11% | 66.11% | 66.31% | 67.04% | 66.50% | 52.05% | 62.06% |
| Returning: goal reached | 97.17% | 97.17% | 96.78% | 96.58% | 96.29% | 85.64% | 97.46% |
| Changed: goal reached | 88.48% | 88.48% | 89.16% | 89.75% | 89.26% | 87.70% | 77.44% |
| Returning: memory used | 96.39% | 96.39% | 94.04% | 95.31% | 92.19% | 0% | 100% |
| Changed: memory used | 5.27% | 5.27% | 15.92% | 26.56% | 24.12% | 0% | 100% |
| Changed: harmful choice | 0% | 0% | 0.20% | 0.20% | 0.20% | 0% | 17.38% |


## All 48 paired comparisons

Percentage points, ± one standard error. ▼ marks a result significantly worse for the first-named method, ~ marks inconclusive. For harm, lower is better. How often a source is used has no better direction, so it is unmarked.

| | Combined − Passive | Combined − Decay | Combined − Brief | Combined − Fixed | Combined − Always refit | Combined − Always recall |
|---|---:|---:|---:|---:|---:|---:|
| Memory judged correctly | +0.00 ± 0.00 ~ | +6.49 ± 0.61 | +11.18 ± 0.74 | +11.52 ± 0.81 | +45.56 ± 0.50 | +45.56 ± 0.50 |
| Goal reached | +0.00 ± 0.00 ~ | −0.15 ± 0.27 ~ | −0.34 ± 0.32 ~ | +0.05 ± 0.26 ~ | +6.15 ± 0.63 | +5.37 ± 0.85 |
| Precise stop | +0.00 ± 0.00 ~ | −0.20 ± 0.50 ~ | −0.93 ± 0.54 ~ | −0.39 ± 0.63 ~ | +14.06 ± 0.68 | +4.05 ± 0.74 |
| Returning: goal reached | +0.00 ± 0.00 ~ | +0.39 ± 0.27 ~ | +0.59 ± 0.31 ~ | +0.88 ± 0.32 | +11.52 ± 1.13 | −0.29 ± 0.29 ~ |
| Changed: goal reached | +0.00 ± 0.00 ~ | −0.68 ± 0.38 ~ | −1.27 ± 0.48 ▼ | −0.78 ± 0.38 ▼ | +0.78 ± 0.29 | +11.04 ± 1.80 |
| Returning: memory used | +0.00 ± 0.00 | +2.34 ± 1.07 | +1.07 ± 1.06 | +4.20 ± 1.06 | +96.39 ± 0.80 | −3.61 ± 0.80 |
| Changed: memory used | +0.00 ± 0.00 | −10.64 ± 1.05 | −21.29 ± 1.09 | −18.85 ± 0.94 | +5.27 ± 0.49 | −94.73 ± 0.49 |
| Changed: harmful choice | +0.00 ± 0.00 ~ | −0.20 ± 0.13 ~ | −0.20 ± 0.13 ~ | −0.20 ± 0.13 ~ | +0.00 ± 0.00 ~ | −17.38 ± 1.45 |

## Run

| | |
|---|---|
| Status | complete, 16 of 16 blocks, 2,048 tasks |
| Reviewed code | `88c6212ce97470f43b618191bca68f571a614ad8` |
| Tests | All 29 passed, none skipped, including CUDA. Run once and shared by studies 035–044 at this revision |
| CPU and CUDA smoke comparison | 80,000 integer costs identical, reference digest matched |
| Checks after the run | Totals, rates and paired statistics recomputed for all 16 blocks |
| CPU replay | **Block zero only, as requested.** All 56 scores were identical and the saved model was reproduced exactly. Block 3 is left for the separate reviewer |
| Time | 7.0 s from the start of smoke, 13 s estimated for the full stage |
| Compute, all blocks | 3.56 s wall, 3.56 s CPU |
| Simulation, fitting and scoring, CPU | 3.32 s |
| Ranking candidates, CUDA, including transfers | 0.11 s |
| Shared parity fixture | 0.13 s |
| Peak memory | 24 MiB CUDA reserved, 811 MiB host |

The replay used the same machine and libraries.

## Limits

- The decay law used is an approximation for small swings.
- The extra free swing costs time, which these scores do not charge for.
- Harm means a missed goal that refitting would have reached, in simulation.
- No correction was made for multiple comparisons.
