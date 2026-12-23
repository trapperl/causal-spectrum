# 034 · Can the right intervention expose a hidden load?

**A well-chosen push exposes it, but aiming at the specific question did not help.** The directional push picked the right memory 95.51% of the time, against 82.86% for a random push. Two simpler rules did just as well.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| Does choosing the push help? | Right memory, direction over random | +12.65 ± 1.03 | Supported |
|  | Right memory, direction over blind | +46.63 ± 1.59 | Supported |
| Does it improve forecasts? | Direction over midpoint | +12.33 ± 0.24 | Supported |
| Is aiming at the question better? | Right memory, direction over average | +0.00 ± 0.40 | Inconclusive |
|  | Right memory, direction over motion | +0.39 ± 0.36 | Inconclusive |

Differences are percentage points, ± one paired standard error over 16 blocks. Supported means better by more than two standard errors, adverse means worse by more than two.

[Summary](summary.json) · [Smoke](smoke.json) · [Example model](model.json) · [Request](../../requests/034-directional-probes.md) · [Design](../../binary/BATCHES.md)

## What to notice

- **Aiming made no measurable difference.** Choosing the push that is most informative overall gave the same total, 1,956 of 2,048. Simply choosing the biggest movement gave 1,948.
- **The best push does depend on the question.** In 944 of 2,048 tests (46.09%), the best pushes for payload and for drag swapped ranking. Yet using the right one brought no measurable gain in accuracy.
- **Drag was harder to identify than payload in the ranges tested**, 92.48% against 98.54%.
- **Averaging the two possibilities is limited.** The midpoint forecast was within 0.025 rad 87.46% of the time, against 99.79% after a directional push. The midpoint error formula held in all 65,536 checks.

## The test

Two remembered arms look identical at rest but differ in either payload or drag. The learner knows which pair it faces, not which member. It applies one of 32 pushes of equal length and effort, reads a noisy final angle and speed, and picks the closer memory. It then forecasts 32 new motions.

Direction picks the push that best separates this pair. Average picks the push that is most informative over both questions. Motion picks the largest movement. Midpoint averages the two forecasts without pushing, and blind always picks the first memory.

## Scores

| | Direction | Average | Motion | Random | Midpoint | Blind |
|---|---:|---:|---:|---:|---:|---:|
| Right memory chosen | 95.51% | 95.51% | 95.12% | 82.86% |  | 48.88% |
| Right one, payload differs | 98.54% | 98.24% | 98.05% | 87.40% |  | 49.22% |
| Right one, drag differs | 92.48% | 92.77% | 92.19% | 78.32% |  | 48.54% |
| Forecast within 0.025 rad | 99.79% | 99.76% | 99.78% | 96.18% | 87.46% | 82.40% |
| Large miss, over 0.10 rad | 0% | 0% | 0% | 0.12% | 0.10% | 1.07% |

| Structural check | Result |
|---|---:|
| Best pushes swap ranking between payload and drag | 944 of 2,048 (46.09%) |
| Midpoint error formula holds | 65,536 of 65,536 |

**Directional push chosen in the first test of block zero:** 2.5, 2.5, 2.5, 2.5, 2.5, 2.5 N·m, each held for 6 steps.

## All 22 paired comparisons

Percentage points, ± one standard error. ▼ marks a result significantly worse for the first-named method, ~ marks inconclusive. For large misses, lower is better.

| | Direction − Average | Direction − Motion | Direction − Random | Direction − Blind | Direction − Midpoint |
|---|---:|---:|---:|---:|---:|
| Right memory chosen | +0.00 ± 0.40 ~ | +0.39 ± 0.36 ~ | +12.65 ± 1.03 | +46.63 ± 1.59 |  |
| Right one, payload differs | +0.29 ± 0.41 ~ | +0.49 ± 0.34 ~ | +11.13 ± 0.85 | +49.32 ± 1.86 |  |
| Right one, drag differs | −0.29 ± 0.77 ~ | +0.29 ± 0.69 ~ | +14.16 ± 2.06 | +43.95 ± 1.92 |  |
| Forecast within 0.025 rad | +0.02 ± 0.04 ~ | +0.00 ± 0.03 ~ | +3.61 ± 0.21 | +17.39 ± 0.72 | +12.33 ± 0.24 |
| Large miss, over 0.10 rad | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ | −0.12 ± 0.03 | −1.07 ± 0.09 | −0.10 ± 0.02 |

## Run

| | |
|---|---|
| Status | complete, 16 of 16 blocks, 2,048 tasks |
| Reviewed code | `a72a3a4a6eeab89e770906f501736038e8255194` |
| Tests | All 41 passed, none skipped, including CUDA. Run once and shared by studies 027–034 at this revision |
| CPU and CUDA smoke comparison | 10,128 integer costs identical, reference digest matched |
| CPU replay after the run | **All 16 blocks matched.** Every score was identical and the saved model was reproduced exactly |
| Time | 3.5 s from the start of smoke, 9 s estimated for the full stage |
| Compute, all blocks | 0.41 s wall, 0.40 s CPU |
| Simulation, fitting and scoring, CPU | 0.24 s |
| Ranking candidates, CUDA, including transfers | 0.03 s |
| Shared parity fixture | 0.13 s |
| Peak memory | 24 MiB CUDA reserved, 790 MiB host |

The replay used the same machine and libraries.

## Limits

- The learner was told which pair of memories to separate, which makes the choice easier.
- All three planned pushes scored about the same with these sensors and pairs. Other settings might separate them.
- This is a simulated analogue of the project's directional results. It says nothing about quantum devices.
- No correction was made for multiple comparisons.
