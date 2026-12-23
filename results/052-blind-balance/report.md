# 052 · Balance from observations and read out gravity

**Yes to both. Every planned check passed.** With no equations supplied, the controller learned the pendulum's local motion from observations and settled 84.96% of trials. A separate test showed that the strength of gravity can be read from what it learned.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| Can it balance without equations? | Settled, learned over nominal | +5.52 ± 0.44 | Supported |
|  | Settled, learned over swapped | +17.33 ± 0.85 | Supported |
|  | Settled, learned over no torque | +84.96 ± 0.71 | Supported |
| Can gravity be read with known mechanics? | New range, physics readout, at least 80% | 2,041 of 2,048 (99.66%) | Met |
|  | New range, physics readout over always 9.81 | +99.66 ± 0.12 | Supported |
|  | New range, physics readout over shuffled | +69.53 ± 1.04 | Supported |
| Can gravity be read after training on examples? | New range, trained readout, at least 80% | 2,047 of 2,048 (99.95%) | Met |
|  | New range, trained readout over always 9.81 | +99.95 ± 0.05 | Supported |
|  | New range, trained readout over shuffled | +69.82 ± 1.05 | Supported |
| Can a change in gravity be seen with no labels? | Ratio within 10%, at least 80% | 2,048 of 2,048 (100%) | Met |
|  | Ratio within 10%, no labels over assuming no change | +99.90 ± 0.07 | Supported |

Differences are percentage points, ± one paired standard error over 16 blocks. Supported means better by more than two standard errors, adverse means worse by more than two.

[Summary](summary.json) · [Smoke](smoke.json) · [Example model](model.json) · [Request](../../requests/052-blind-balance.md) · [Design](../../binary/PEND-DISCOVER.md)

## What to notice

- **Supplying extra physics added nothing measurable.** Telling the learner how speed changes angle gave 85.50%, and the difference was inconclusive.
- **It came close to the true values**, which settled 87.65%. Most of the gap was on pushed trials.
- **The gravity readings worked outside the training range.** The trained readout learned from gravity between 6 and 11 m/s², and was tested between 3 and 5 and between 12 and 14.
- **Tighter limits show real error.** Within 2%, the physics readout managed 64.11% and the trained one 72.31%. With 16 resets instead of 256, the 10% scores fell to 71.78% and 77.59%.

## The test

**Balancing.** The learner watches 256 short, noisy motions near upright. It fits 20 numbers describing how position, speed and motor torque lead to the next moment. No equation is supplied. A standard planning method then uses those numbers to choose torques.

**Gravity.** The same fit is made on pendulums simulated under different gravity, and never told so. Three methods then read gravity from the 20 numbers:

| Method | What it was given |
|---|---|
| Physics readout | A formula from people, plus the rod lengths and masses. No gravity labels |
| Trained readout | 128 other pendulums with known gravity. No formula |
| No labels | Only which two fits belong to the same pendulum, and which statistic to compare. It gives a ratio, not a value in m/s² |

## Scores

**Balancing**

| | Learned | Learned, angle rule supplied | Nominal | Swapped | True values | No torque |
|---|---:|---:|---:|---:|---:|---:|
| All: settled | 84.96% | 85.50% | 79.44% | 67.63% | 87.65% | 0% |
| All: stayed up | 86.08% | 86.23% | 81.69% | 71.09% | 87.65% | 0% |
| Not pushed: settled | 98.83% | 99.02% | 91.99% | 83.79% | 99.61% | 0% |
| Pushed: settled | 71.09% | 71.97% | 66.89% | 51.46% | 75.68% | 0% |
| Stable in theory | 99.90% | 99.95% | 93.65% | 83.84% | 100% | 0% |

**Reading gravity**

| | Physics readout | Trained readout | Shuffled | Always 9.81 |
|---|---:|---:|---:|---:|
| Normal range, within 10% | 100% | 100% | 29.98% | 41.11% |
| New range, within 10% | 99.66% | 99.95% | 30.13% | 0% |
| Weak gravity, within 10% | 99.32% | 99.90% | 18.16% | 0% |
| Strong gravity, within 10% | 100% | 100% | 42.09% | 0% |
| New range, within 2% | 64.11% | 72.31% | 8.20% | 0% |
| New range, 16 resets, within 10% | 71.78% | 77.59% | 26.17% | 0% |

**Reading the change in gravity between two environments**

| | No labels | Physics readout | Trained readout | No change |
|---|---:|---:|---:|---:|
| Ratio within 10% | 100% | 99.61% | 99.95% | 0.10% |
| Ratio within 2% | 78.61% | 55.47% | 65.23% | 0% |


## All 49 paired comparisons

Percentage points, ± one standard error. ▼ marks a result significantly worse for the first-named method, ~ marks inconclusive.

**Balancing**

| | Learned − Learned, angle rule supplied | Learned − Nominal | Learned − Swapped | Learned − True values | Learned − No torque |
|---|---:|---:|---:|---:|---:|
| All: settled | −0.54 ± 0.42 ~ | +5.52 ± 0.44 | +17.33 ± 0.85 | −2.69 ± 0.38 ▼ | +84.96 ± 0.71 |
| All: stayed up | −0.15 ± 0.34 ~ | +4.39 ± 0.39 | +14.99 ± 0.77 | −1.56 ± 0.36 ▼ | +86.08 ± 0.72 |
| Not pushed: settled | −0.20 ± 0.24 ~ | +6.84 ± 0.68 | +15.04 ± 1.16 | −0.78 ± 0.32 ▼ | +98.83 ± 0.33 |
| Pushed: settled | −0.88 ± 0.68 ~ | +4.20 ± 0.90 | +19.63 ± 1.07 | −4.59 ± 0.68 ▼ | +71.09 ± 1.29 |
| Stable in theory | −0.05 ± 0.05 ~ | +6.25 ± 0.42 | +16.06 ± 1.03 | −0.10 ± 0.10 ~ | +99.90 ± 0.10 |

**Reading gravity**

| | Physics readout − Trained readout | Physics readout − Shuffled | Physics readout − Always 9.81 |
|---|---:|---:|---:|
| Normal range, within 10% | +0.00 ± 0.00 ~ | +70.02 ± 0.74 | +58.89 ± 0.94 |
| New range, within 10% | −0.29 ± 0.12 ▼ | +69.53 ± 1.04 | +99.66 ± 0.12 |
| Weak gravity, within 10% | −0.59 ± 0.24 ▼ | +81.15 ± 1.28 | +99.32 ± 0.25 |
| Strong gravity, within 10% | +0.00 ± 0.00 ~ | +57.91 ± 1.13 | +100.00 ± 0.00 |
| New range, within 2% | −8.20 ± 1.62 ▼ | +55.91 ± 0.97 | +64.11 ± 0.93 |
| New range, 16 resets, within 10% | −5.81 ± 1.89 ▼ | +45.61 ± 1.01 | +71.78 ± 1.03 |

**Reading the change in gravity**

| | No labels − Physics readout | No labels − Trained readout | No labels − No change |
|---|---:|---:|---:|
| Ratio within 10% | +0.39 ± 0.12 | +0.05 ± 0.05 ~ | +99.90 ± 0.07 |
| Ratio within 2% | +23.14 ± 1.12 | +13.38 ± 1.30 | +78.61 ± 0.81 |

## Run

| | |
|---|---|
| Status | complete, 16 of 16 blocks, 2,048 tasks |
| Reviewed code | `6b44941cd1f7e2f139a2bb8b5760bb17c45bf71b` |
| Tests | All 25 passed, none skipped, including CUDA. Run once and shared by studies 045–053 at this revision |
| CPU and CUDA smoke comparison | 666,000 integer costs identical, reference digest matched |
| Checks after the run | Totals, rates and paired statistics recomputed for all 16 blocks |
| CPU replay | **Block zero only, as requested.** All 62 scores were identical and the saved model was reproduced exactly. Block 5 is left for the separate reviewer |
| Time | 8.7 s from the start of smoke, 15 s estimated for the full stage |
| Compute, all blocks | 5.04 s wall, 5.03 s CPU |
| Simulation, fitting and scoring, CPU | 3.37 s |
| Ranking candidates, CUDA, including transfers | 1.54 s |
| Shared parity fixture | 0.12 s |
| Peak memory | 24 MiB CUDA reserved, 813 MiB host |

The replay used the same machine and libraries.

## Limits

- **The learner did not discover gravity as a concept.** People chose the readouts, and either supplied the formula, the labels or the statistic. The result shows that the information is present in what it learned.
- The learner was told which signals to use, the goal, and that motion near upright is roughly linear.
- Balancing starts near upright. The gravity tests used separate motions and did not affect control.
- It used 20.48 seconds of motion per pendulum, far more than 044, so the two should not be compared for efficiency.
- No correction was made for multiple comparisons.
