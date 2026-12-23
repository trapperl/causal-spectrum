# 042 · When should physics trust a neural correction?

**The router worked, but the neural network was not needed.** Choosing between physics and the JEPA correction beat either one alone. A simple correction using only the sensor readings did better than all of them, 93.63% against 89.99%.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| Does the router beat both of its parts? | Within 0.005 rad, router over physics | +11.38 ± 0.55 | Supported |
|  | Within 0.005 rad, router over JEPA correction | +11.08 ± 0.94 | Supported |
| Does it on shifted loads? (separate test) | Within 0.005 rad, router over physics | +6.49 ± 0.66 | Supported |
|  | Within 0.005 rad, router over JEPA correction | +22.27 ± 1.89 | Supported |
| Do the JEPA features help? | Within 0.005 rad, router over raw router | −3.64 ± 0.43 | **Adverse** |
|  | Within 0.005 rad, router over raw correction | −3.64 ± 0.43 | **Adverse** |

Differences are percentage points, ± one paired standard error over 16 blocks. Supported means better by more than two standard errors, adverse means worse by more than two.

[Summary](summary.json) · [Smoke](smoke.json) · [Example model](model.json) · [Request](../../requests/042-predictive-trust.md) · [Design](../../binary/TRIO-WORLD.md)

## What to notice

- **This helps answer a question left open by 031.** Correcting physics is useful, but here the benefit did not need the JEPA. Its features made the correction less reliable, especially on shifted loads, 59.91% against 89.04%.
- **The router used the JEPA correction sensibly.** It chose it for 99.90% of ordinary arms and 55.47% of shifted ones.
- **The raw correction needed no router.** The raw router chose it every time, so those two versions are identical.
- **Better forecasts barely changed the actions.** The best action was chosen 99.23% of the time by the router and 98.96% by physics.

## The test

Physics predicts where an arm will end up. A correction then learns to fix its errors from 256 training arms. The JEPA correction uses sensor readings plus features from a network with 1,009,088 weights. The raw correction uses the sensor readings only, with the same training answers and settings.

The router learned from 768 other arms when to trust each source, using the estimated load and how much the two disagree. Shifted loads are lighter or heavier than anything used in training or calibration.

## Scores

Accuracy limits are in radians. Near-best means within 0.005 rad of the best action.

| | Router | Physics | JEPA correction | Average | Raw router | Raw correction |
|---|---:|---:|---:|---:|---:|---:|
| All, within 0.005 | 89.99% | 78.61% | 78.91% | 79.75% | 93.63% | 93.63% |
| Ordinary, within 0.005 | 97.80% | 81.54% | 97.90% | 92.24% | 98.22% | 98.22% |
| Shifted, within 0.005 | 82.18% | 75.68% | 59.91% | 67.26% | 89.04% | 89.04% |
| All, within 0.025 | 99.83% | 100% | 95.98% | 99.30% | 100% | 100% |
| Shifted, within 0.025 | 99.66% | 100% | 91.97% | 98.61% | 100% | 100% |
| Best action chosen | 99.23% | 98.96% | 98.64% | 98.95% | 99.37% | 99.37% |
| Near-best action | 99.88% | 99.69% | 99.31% | 99.59% | 99.91% | 99.91% |
| Error over 0.05 | 0% | 0% | 0.43% | 0% | 0% | 0% |
| Used physics | 22.31% |  |  |  | 0% |  |
| Used correction | 77.69% |  |  |  | 100% |  |
| Used correction, shifted | 55.47% |  |  |  | 100% |  |
| Used correction, ordinary | 99.90% |  |  |  | 100% |  |

The model file holds the router tables and a recipe to rebuild the network. It contains no neural weights.

## All 44 paired comparisons

Percentage points, ± one standard error. ▼ marks a result significantly worse for the first-named method, ~ marks inconclusive. For large errors, lower is better. How often a source is used has no better direction, so it is unmarked.

| | Router − Physics | Router − JEPA correction | Router − Average | Router − Raw router | Router − Raw correction |
|---|---:|---:|---:|---:|---:|
| All, within 0.005 | +11.38 ± 0.55 | +11.08 ± 0.94 | +10.24 ± 0.78 | −3.64 ± 0.43 ▼ | −3.64 ± 0.43 ▼ |
| Ordinary, within 0.005 | +16.26 ± 0.86 | −0.10 ± 0.10 ~ | +5.57 ± 0.55 | −0.42 ± 0.23 ~ | −0.42 ± 0.23 ~ |
| Shifted, within 0.005 | +6.49 ± 0.66 | +22.27 ± 1.89 | +14.92 ± 1.59 | −6.86 ± 0.88 ▼ | −6.86 ± 0.88 ▼ |
| All, within 0.025 | −0.17 ± 0.13 ~ | +3.85 ± 0.62 | +0.52 ± 0.27 ~ | −0.17 ± 0.13 ~ | −0.17 ± 0.13 ~ |
| Shifted, within 0.025 | −0.34 ± 0.27 ~ | +7.69 ± 1.25 | +1.05 ± 0.54 ~ | −0.34 ± 0.27 ~ | −0.34 ± 0.27 ~ |
| Best action chosen | +0.27 ± 0.07 | +0.60 ± 0.09 | +0.28 ± 0.08 | −0.13 ± 0.04 ▼ | −0.13 ± 0.04 ▼ |
| Near-best action | +0.18 ± 0.03 | +0.56 ± 0.10 | +0.28 ± 0.07 | −0.04 ± 0.02 ▼ | −0.04 ± 0.02 ▼ |
| Error over 0.05 | +0.00 ± 0.00 ~ | −0.43 ± 0.21 | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ |
| Used physics |  |  |  | +22.31 ± 1.39 |  |
| Used correction |  |  |  | −22.31 ± 1.39 |  |
| Used correction, shifted |  |  |  | −44.53 ± 2.76 |  |
| Used correction, ordinary |  |  |  | −0.10 ± 0.10 |  |

## Run

| | |
|---|---|
| Status | complete, 16 of 16 blocks, 2,048 tasks |
| Reviewed code | `88c6212ce97470f43b618191bca68f571a614ad8` |
| Tests | All 29 passed, none skipped, including CUDA. Run once and shared by studies 035–044 at this revision |
| CPU and CUDA smoke comparison | 16,144 integer costs identical, reference digest matched |
| Checks after the run | Totals, rates and paired statistics recomputed for all 16 blocks |
| CPU replay | **Block zero only, as requested.** All 56 scores were identical and the saved model was reproduced exactly. Block 10 is left for the separate reviewer |
| Time | 7.6 s from the start of smoke, 13 s estimated for the full stage |
| Compute, all blocks | 4.00 s wall, 3.99 s CPU |
| Simulation, fitting and scoring, CPU | 3.59 s |
| Ranking candidates, CUDA, including transfers | 0.28 s |
| Shared parity fixture | 0.13 s |
| Peak memory | 24 MiB CUDA reserved, 825 MiB host |

The replay used the same machine and libraries.

## Limits

- The JEPA trained for only 24 batches on 256 arms. This does not rule out a benefit from a better trained network or richer sensors.
- Physics was given the correct form of equation.
- The load mix differs from 031, so the raw percentages should not be compared directly.
- No correction was made for multiple comparisons.
