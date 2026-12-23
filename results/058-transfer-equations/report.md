# 058 · Transfer equations across geometries

**Adapting works, but the old equation gave no advantage.** After both rods changed length, 160 short experiments were enough to update the equation and settle 75.00% of trials. Learning a new equation from the same 160 experiments scored exactly the same.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| Does adapting work? | At least 50% settled | 192 of 256 (75.00%) | Met |
| Is it better than the controls? | Settled, refit over old equation | +71.09 ± 4.97 | Supported |
|  | Settled, refit over swapped | +63.28 ± 5.87 | Supported |
|  | Settled, refit over open launch | +74.22 ± 5.59 | Supported |
| Does the old equation help? | Settled, refit over start fresh | +0.00 ± 0.00 | Inconclusive |
| Does the old equation work unchanged? | At least 50% settled | 10 of 256 (3.91%) | **Not met** |
|  | Settled, old equation over swapped | −7.81 ± 5.06 | Inconclusive |

Differences are percentage points, ± one paired standard error over 16 blocks. Supported means better by more than two standard errors, adverse means worse by more than two.

[Summary](summary.json) · [Smoke](smoke.json) · [Example model](model.json) · [Request](../../requests/058-transfer-equations.md) · [Design](../../binary/FREE-PLAN.md)

## What to notice

- **Refit and start fresh matched on every score in every block.** We checked why in block zero. For all four pendulums, both found the same terms, so they ended with identical equations. The 160 experiments were enough to find the terms again.
- **The old equation failed without an update.** It settled 10 of 256 trials, and none with shorter rods.
- **Little was lost to the learned equation.** The planner given the true equation settled 76.56%, a difference that was inconclusive.
- **The rest of the failures lie elsewhere.** 12 of 64 plans were not physically consistent even with the true equation. Longer rods were harder, 64.06% against 85.94% for shorter ones.

## The test

The learner first finds an equation for a pendulum with standard rods, as in 057. Then each rod becomes 15 to 30% longer or shorter, both in the same direction. The learner gets 160 new one-step experiments, 3.2 seconds of motion, and is not told what changed. It then plans a new swing-up.

| Version | What it does |
|---|---|
| Refit | Keeps the old equation's terms and updates its numbers |
| Old equation | Changes nothing |
| Start fresh | Finds terms and numbers from the new experiments only |
| Swapped | Uses another pendulum's refitted equation and plan |

Execution lasts 3.2 seconds for the swing and 2 seconds for the hold, with no reset between. Half the trials get a surprise push at both joints halfway up. Each pendulum has four trials, all using one plan made in advance. There are 64 pendulums and 256 trials.

## Scores

| | Refit | Old equation | Start fresh | Swapped | True equation | Open launch | No hold | No torque |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Upright at handoff | 75.78% | 3.91% | 75.78% | 11.72% | 76.95% | 10.94% | 75.78% | 0% |
| Held for 0.4 s | 75.39% | 3.91% | 75.39% | 11.72% | 76.95% | 0.78% | 47.27% | 0% |
| Held for 2 s | 75.39% | 3.91% | 75.39% | 11.72% | 76.95% | 0.78% | 0% | 0% |
| All: settled | 75.00% | 3.91% | 75.00% | 11.72% | 76.56% | 0.78% | 0% | 0% |
| Not pushed: settled | 77.34% | 4.69% | 77.34% | 12.50% | 78.12% | 1.56% | 0% | 0% |
| Pushed: settled | 72.66% | 3.12% | 72.66% | 10.94% | 75.00% | 0% | 0% | 0% |
| Longer rods: settled | 64.06% | 7.81% | 64.06% | 17.19% | 66.41% | 0% | 0% | 0% |
| Shorter rods: settled | 85.94% | 0% | 85.94% | 6.25% | 86.72% | 1.56% | 0% | 0% |
| Overspeed | 15.23% | 28.12% | 15.23% | 42.97% | 16.02% | 7.03% | 15.23% | 0% |
| Pendulums settled at least once in 4 | 78.12% | 4.69% | 78.12% | 12.50% | 79.69% | 1.56% | 0% | 0% |
| Pendulums settled at least 3 times in 4 | 75.00% | 4.69% | 75.00% | 10.94% | 75.00% | 0% | 0% | 0% |
| Plan consistent with its own equation | 81.25% | 84.38% | 81.25% | 81.25% | 81.25% |  |  |  |
| Equation within 10% | 100% | 0% | 100% | 3.12% | 100% |  |  |  |
| Equation within 10%, high speed | 100% | 54.69% | 100% | 4.69% | 100% |  |  |  |


## All 89 paired comparisons

Percentage points, ± one standard error. ▼ marks a result significantly worse for the first-named method, ~ marks inconclusive. For overspeed, lower is better.

| | Refit − Old equation | Refit − Start fresh | Refit − Swapped | Refit − True equation | Refit − Open launch | Refit − No hold | Refit − No torque |
|---|---:|---:|---:|---:|---:|---:|---:|
| Upright at handoff | +71.88 ± 4.94 | +0.00 ± 0.00 ~ | +64.06 ± 5.92 | −1.17 ± 1.30 ~ | +64.84 ± 4.94 | +0.00 ± 0.00 ~ | +75.78 ± 5.35 |
| Held for 0.4 s | +71.48 ± 4.94 | +0.00 ± 0.00 ~ | +63.67 ± 5.88 | −1.56 ± 1.34 ~ | +74.61 ± 5.49 | +28.12 ± 3.61 | +75.39 ± 5.37 |
| Held for 2 s | +71.48 ± 4.94 | +0.00 ± 0.00 ~ | +63.67 ± 5.88 | −1.56 ± 1.34 ~ | +74.61 ± 5.49 | +75.39 ± 5.37 | +75.39 ± 5.37 |
| All: settled | +71.09 ± 4.97 | +0.00 ± 0.00 ~ | +63.28 ± 5.87 | −1.56 ± 1.34 ~ | +74.22 ± 5.59 | +75.00 ± 5.41 | +75.00 ± 5.41 |
| Not pushed: settled | +72.66 ± 5.38 | +0.00 ± 0.00 ~ | +64.84 ± 5.95 | −0.78 ± 0.78 ~ | +75.78 ± 6.09 | +77.34 ± 5.62 | +77.34 ± 5.62 |
| Pushed: settled | +69.53 ± 4.84 | +0.00 ± 0.00 ~ | +61.72 ± 5.98 | −2.34 ± 2.05 ~ | +72.66 ± 5.38 | +72.66 ± 5.38 | +72.66 ± 5.38 |
| Longer rods: settled | +56.25 ± 7.13 | +0.00 ± 0.00 ~ | +46.88 ± 7.86 | −2.34 ± 2.61 ~ | +64.06 ± 7.38 | +64.06 ± 7.38 | +64.06 ± 7.38 |
| Shorter rods: settled | +85.94 ± 5.58 | +0.00 ± 0.00 ~ | +79.69 ± 6.13 | −0.78 ± 0.78 ~ | +84.38 ± 5.98 | +85.94 ± 5.58 | +85.94 ± 5.58 |
| Overspeed | −12.89 ± 6.18 | +0.00 ± 0.00 ~ | −27.73 ± 7.53 | −0.78 ± 0.78 ~ | +8.20 ± 4.02 ▼ | +0.00 ± 0.00 ~ | +15.23 ± 5.13 ▼ |
| Pendulums settled at least once in 4 | +73.44 ± 5.34 | +0.00 ± 0.00 ~ | +65.62 ± 5.98 | −1.56 ± 1.56 ~ | +76.56 ± 5.80 | +78.12 ± 5.53 | +78.12 ± 5.53 |
| Pendulums settled at least 3 times in 4 | +70.31 ± 5.21 | +0.00 ± 0.00 ~ | +64.06 ± 6.44 | +0.00 ± 2.28 ~ | +75.00 ± 5.59 | +75.00 ± 5.59 | +75.00 ± 5.59 |
| Plan consistent with its own equation | −3.12 ± 5.04 ~ | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ |  |  |  |
| Equation within 10% | +100.00 ± 0.00 | +0.00 ± 0.00 ~ | +96.88 ± 2.13 | +0.00 ± 0.00 ~ |  |  |  |
| Equation within 10%, high speed | +45.31 ± 5.21 | +0.00 ± 0.00 ~ | +95.31 ± 3.40 | +0.00 ± 0.00 ~ |  |  |  |

## Run

| | |
|---|---|
| Status | complete, 16 of 16 blocks, 256 tasks |
| Reviewed code | `7ed01f4d68e6256d460dbd976a3af827c3f3e265` |
| Tests | All 27 passed, none skipped, including CUDA. Run once and shared by studies 054–058 at this revision |
| CPU and CUDA smoke comparison | 928,400 integer costs identical, reference digest matched |
| Checks after the run | Totals, rates and paired statistics recomputed for all 16 blocks |
| CPU replay | **Block zero only, as requested.** All 103 scores were identical and the saved model was reproduced exactly. Block 2 is left for the separate reviewer |
| Time | 67.7 s from the start of smoke, 69 s estimated for the full stage |
| Compute, all blocks | 56.92 s wall, 56.93 s CPU |
| Simulation, fitting and scoring, CPU | 54.97 s |
| Ranking candidates, CUDA, including transfers | 1.80 s |
| Shared parity fixture | 0.15 s |
| Peak memory | 2 MiB CUDA reserved, 789 MiB host |

The replay used the same machine and libraries.

## Limits

- Fewer than 160 experiments were not tested. The old equation might help there.
- The new experiments used very accurate sensors and could start from any position.
- The score should not be compared directly with 053, which used a different task, model and amount of data.
- People supplied the planning and feedback methods and the form the equation could take.
- No correction was made for multiple comparisons.
