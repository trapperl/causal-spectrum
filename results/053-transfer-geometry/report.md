# 053 · Transfer control to unseen link lengths

**No. The main check failed.** After the rods changed length, adapting the old model with a little new data settled 65.67% of trials. Leaving the old model alone settled 68.26%. Adapting helped with shorter rods and hurt with longer ones.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| Does adapting help? | Settled, adapted over the old model | −2.59 ± 0.97 | **Adverse** |
|  | Settled, adapted over swapped | +23.00 ± 1.35 | Supported |
| Does the old model add anything to the new data? (separate test) | Settled, adapted over new data only | +2.34 ± 0.68 | Supported |
| Does it depend on the change? (reported) | Longer rods, adapted over the old model | −14.75 ± 1.04 | **Adverse** |
|  | Shorter rods, adapted over the old model | +9.57 ± 1.37 | Supported |

Differences are percentage points, ± one paired standard error over 16 blocks. Supported means better by more than two standard errors, adverse means worse by more than two.

[Summary](summary.json) · [Smoke](smoke.json) · [Example model](model.json) · [Request](../../requests/053-transfer-geometry.md) · [Design](../../binary/PEND-DISCOVER.md)

## What to notice

- **The two directions were very different.** Adapting gained 9.57 points on shorter rods and lost 14.75 on longer ones.
- **Looking better in theory did not carry over.** Adapting raised the share of controllers that should be stable from 76.95% to 89.65%. After a push they still did worse, −8.20 ± 1.33. Without a push they did better, +3.03 ± 1.17.
- **The old model was still useful.** Starting from it beat using only the new data, +2.34 ± 0.68.
- **Much better control is possible.** With the true values, 81.79% settled.

## The test

The controller first learns one pendulum from 256 short motions, as in 052. Then both rods become 15 to 30% longer or shorter. It gets 32 new motions and adjusts its old model, without being told what changed.

Old model skips the adjustment. New data only ignores the old model. Swapped uses the model adapted to a different pendulum. Stable in theory checks a simplified pendulum with no noise or motor limits.

## Scores

| | Adapted | Old model | New data only | Swapped | True values | No torque |
|---|---:|---:|---:|---:|---:|---:|
| All: settled | 65.67% | 68.26% | 63.33% | 42.68% | 81.79% | 0% |
| All: stayed up | 73.00% | 73.83% | 71.14% | 54.10% | 81.88% | 0% |
| Longer rods: settled | 64.16% | 78.91% | 62.11% | 51.66% | 83.50% | 0% |
| Shorter rods: settled | 67.19% | 57.62% | 64.55% | 33.69% | 80.08% | 0% |
| Not pushed: settled | 87.50% | 84.47% | 84.28% | 59.08% | 96.88% | 0% |
| Pushed: settled | 43.85% | 52.05% | 42.38% | 26.27% | 66.70% | 0% |
| Stable in theory | 89.65% | 76.95% | 86.96% | 55.52% | 100% | 0% |


## All 35 paired comparisons

Percentage points, ± one standard error. ▼ marks a result significantly worse for the first-named method, ~ marks inconclusive.

| | Adapted − Old model | Adapted − New data only | Adapted − Swapped | Adapted − True values | Adapted − No torque |
|---|---:|---:|---:|---:|---:|
| All: settled | −2.59 ± 0.97 ▼ | +2.34 ± 0.68 | +23.00 ± 1.35 | −16.11 ± 0.78 ▼ | +65.67 ± 0.76 |
| All: stayed up | −0.83 ± 0.91 ~ | +1.86 ± 0.30 | +18.90 ± 1.18 | −8.89 ± 0.89 ▼ | +73.00 ± 0.92 |
| Longer rods: settled | −14.75 ± 1.04 ▼ | +2.05 ± 0.76 | +12.50 ± 1.65 | −19.34 ± 1.27 ▼ | +64.16 ± 1.53 |
| Shorter rods: settled | +9.57 ± 1.37 | +2.64 ± 1.05 | +33.50 ± 1.92 | −12.89 ± 1.21 ▼ | +67.19 ± 1.39 |
| Not pushed: settled | +3.03 ± 1.17 | +3.22 ± 0.94 | +28.42 ± 1.95 | −9.38 ± 0.77 ▼ | +87.50 ± 0.77 |
| Pushed: settled | −8.20 ± 1.33 ▼ | +1.46 ± 0.95 ~ | +17.58 ± 1.37 | −22.85 ± 1.23 ▼ | +43.85 ± 1.01 |
| Stable in theory | +12.70 ± 0.94 | +2.69 ± 0.36 | +34.13 ± 1.53 | −10.35 ± 0.69 ▼ | +89.65 ± 0.69 |

## Run

| | |
|---|---|
| Status | complete, 16 of 16 blocks, 2,048 tasks |
| Reviewed code | `6b44941cd1f7e2f139a2bb8b5760bb17c45bf71b` |
| Tests | All 25 passed, none skipped, including CUDA. Run once and shared by studies 045–053 at this revision |
| CPU and CUDA smoke comparison | 666,000 integer costs identical, reference digest matched |
| Checks after the run | Totals, rates and paired statistics recomputed for all 16 blocks |
| CPU replay | **Block zero only, as requested.** All 42 scores were identical and the saved model was reproduced exactly. Block 12 is left for the separate reviewer |
| Time | 7.7 s from the start of smoke, 13 s estimated for the full stage |
| Compute, all blocks | 4.17 s wall, 4.17 s CPU |
| Simulation, fitting and scoring, CPU | 2.53 s |
| Ranking candidates, CUDA, including transfers | 1.52 s |
| Shared parity fixture | 0.12 s |
| Peak memory | 24 MiB CUDA reserved, 804 MiB host |

The replay used the same machine and libraries.

## Limits

- Both rods always changed in the same direction.
- People chose how strongly each part of the old model is held in place. Other settings were not tested here.
- This run does not show why longer rods got worse.
- No correction was made for multiple comparisons.
