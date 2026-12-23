# 043 · Combining memory, physics and a JEPA

**Combining the sources worked, but again without needing the JEPA.** The full router was within 0.005 rad 93.63% of the time, better than leaving out either the correction or the memory. The same router with a simple sensor correction reached 95.63%.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| Does combining everything help? | Within 0.005 rad, full over no neural | +5.90 ± 0.50 | Supported |
|  | Within 0.005 rad, full over no memory | +3.63 ± 0.45 | Supported |
| Do the JEPA features help? | Within 0.005 rad, full over raw router | −2.00 ± 0.51 | **Adverse** |
|  | Within 0.005 rad, full over raw correction | +0.11 ± 0.52 | Inconclusive |
| Does it beat each source alone? | Within 0.005 rad, full over physics | +15.10 ± 0.39 | Supported |
|  | Within 0.005 rad, full over memory | +41.66 ± 0.37 | Supported |
|  | Within 0.005 rad, full over JEPA correction | +12.92 ± 0.95 | Supported |
| Does it choose better actions? | Best action, full over no neural | +0.15 ± 0.05 | Supported |
|  | Best action, full over no memory | +0.10 ± 0.02 | Supported |

Differences are percentage points, ± one paired standard error over 16 blocks. Supported means better by more than two standard errors, adverse means worse by more than two.

[Summary](summary.json) · [Smoke](smoke.json) · [Example model](model.json) · [Request](../../requests/043-integrated-control.md) · [Design](../../binary/TRIO-WORLD.md)

## What to notice

- **A neural advantage needed both raw comparisons, and got neither.** The full router lost to the raw router and could not be told apart from the raw correction.
- **The better actions are real but tiny**, 0.15 and 0.10 points. Every router already chose the best action over 99% of the time.
- **Each part helps in a different place.** The correction helped on changed arms, by 13.43 points. Memory helped on returning arms, by 7.13.
- **Adding the correction hurt on returning arms**, −1.64 ± 0.59 against using only physics and memory. Memory alone was best there, at 99.12%.
- **On shifted loads, the gain over no neural was inconclusive**, +1.42 ± 0.86.
- **It rarely trusted an outdated memory**, using one on 5 of 1,024 changed arms.

## The test

This extends 042 with a third source, a memory of an earlier arm built from eight noisy trials. Half the arms return unchanged and half have new payload and drag. Half have ordinary loads and half are outside the range used for training and calibration.

The full router chooses among physics, memory and the JEPA correction. No neural and no memory each leave one out. The raw router replaces the JEPA correction with one that uses only sensor readings. Each router learned from 768 separate arms.

## Scores

Accuracy limits are in radians. Near-best means within 0.005 rad of the best action.

| | Full router | No neural | No memory | Physics | Memory | JEPA correction | Average | Raw router | Raw correction |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| All, within 0.005 | 93.63% | 87.73% | 90.00% | 78.53% | 51.97% | 80.71% | 51.20% | 95.63% | 93.52% |
| Ordinary, within 0.005 | 98.27% | 87.89% | 97.53% | 79.25% | 51.90% | 97.68% | 54.61% | 98.17% | 97.66% |
| Shifted, within 0.005 | 88.99% | 87.57% | 82.47% | 77.81% | 52.03% | 63.75% | 47.78% | 93.09% | 89.38% |
| Returning, within 0.005 | 96.70% | 98.34% | 89.58% | 79.93% | 99.12% | 79.98% | 88.94% | 98.02% | 93.29% |
| Changed, within 0.005 | 90.55% | 77.12% | 90.43% | 77.12% | 4.81% | 81.45% | 13.45% | 93.24% | 93.75% |
| All, within 0.025 | 99.98% | 99.99% | 99.96% | 99.98% | 60.45% | 97.03% | 70.23% | 100% | 100% |
| Shifted, within 0.025 | 99.95% | 99.98% | 99.93% | 99.95% | 61.45% | 94.07% | 67.53% | 100% | 100% |
| Best action chosen | 99.38% | 99.23% | 99.28% | 98.88% | 77.92% | 99.09% | 89.27% | 99.40% | 99.29% |
| Near-best action | 99.88% | 99.76% | 99.83% | 99.57% | 78.39% | 99.67% | 89.94% | 99.89% | 99.89% |
| Error over 0.05 | 0% | 0% | 0% | 0% | 33.39% | 0.29% | 21.34% | 0% | 0% |
| Used physics | 14.70% |  |  |  |  |  |  | 1.71% |  |
| Used correction | 47.66% |  |  |  |  |  |  | 64.11% |  |
| Used memory | 37.65% | 48.44% |  |  |  |  |  | 34.18% |  |
| Used correction, shifted | 37.40% |  |  |  |  |  |  | 63.28% |  |
| Used correction, ordinary | 57.91% |  |  |  |  |  |  | 64.94% |  |
| Used memory, returning | 74.80% | 95.90% |  |  |  |  |  | 68.16% |  |
| Used memory, changed | 0.49% | 0.98% |  |  |  |  |  | 0.20% |  |

The model file holds the router tables and a recipe to rebuild the network. It contains no neural weights.

## All 90 paired comparisons

Percentage points, ± one standard error. ▼ marks a result significantly worse for the first-named method, ~ marks inconclusive. For large errors, lower is better. How often a source is used has no better direction, so it is unmarked.

| | Full router − No neural | Full router − No memory | Full router − Physics | Full router − Memory | Full router − JEPA correction | Full router − Average | Full router − Raw router | Full router − Raw correction |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All, within 0.005 | +5.90 ± 0.50 | +3.63 ± 0.45 | +15.10 ± 0.39 | +41.66 ± 0.37 | +12.92 ± 0.95 | +42.43 ± 0.73 | −2.00 ± 0.51 ▼ | +0.11 ± 0.52 ~ |
| Ordinary, within 0.005 | +10.38 ± 0.64 | +0.73 ± 0.30 | +19.02 ± 0.67 | +46.36 ± 0.31 | +0.59 ± 0.29 ~ | +43.65 ± 0.69 | +0.10 ± 0.17 ~ | +0.61 ± 0.30 |
| Shifted, within 0.005 | +1.42 ± 0.86 ~ | +6.52 ± 1.08 | +11.18 ± 0.84 | +36.96 ± 0.86 | +25.24 ± 1.96 | +41.21 ± 1.52 | −4.10 ± 0.98 ▼ | −0.39 ± 1.09 ~ |
| Returning, within 0.005 | −1.64 ± 0.59 ▼ | +7.13 ± 0.87 | +16.77 ± 0.74 | −2.42 ± 0.58 ▼ | +16.72 ± 0.94 | +7.76 ± 1.14 | −1.32 ± 0.67 ~ | +3.42 ± 0.75 |
| Changed, within 0.005 | +13.43 ± 0.87 | +0.12 ± 0.46 ~ | +13.43 ± 0.81 | +85.74 ± 0.64 | +9.11 ± 1.37 | +77.10 ± 0.79 | −2.69 ± 0.74 ▼ | −3.20 ± 0.80 ▼ |
| All, within 0.025 | −0.01 ± 0.01 ~ | +0.01 ± 0.01 ~ | +0.00 ± 0.00 ~ | +39.53 ± 0.47 | +2.94 ± 0.64 | +29.75 ± 0.69 | −0.02 ± 0.02 ~ | −0.02 ± 0.02 ~ |
| Shifted, within 0.025 | −0.02 ± 0.02 ~ | +0.02 ± 0.02 ~ | +0.00 ± 0.00 ~ | +38.50 ± 0.77 | +5.88 ± 1.28 | +32.42 ± 0.98 | −0.05 ± 0.03 ~ | −0.05 ± 0.03 ~ |
| Best action chosen | +0.15 ± 0.05 | +0.10 ± 0.02 | +0.50 ± 0.06 | +21.45 ± 0.47 | +0.29 ± 0.07 | +10.10 ± 0.37 | −0.02 ± 0.04 ~ | +0.09 ± 0.06 ~ |
| Near-best action | +0.12 ± 0.02 | +0.05 ± 0.01 | +0.31 ± 0.04 | +21.49 ± 0.47 | +0.21 ± 0.06 | +9.93 ± 0.35 | −0.02 ± 0.02 ~ | −0.01 ± 0.02 ~ |
| Error over 0.05 | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ | −33.39 ± 0.64 | −0.29 ± 0.22 ~ | −21.34 ± 0.54 | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ |
| Used physics |  |  |  |  |  |  | +12.99 ± 1.46 |  |
| Used correction |  |  |  |  |  |  | −16.46 ± 2.50 |  |
| Used memory | −10.79 ± 1.86 |  |  |  |  |  | +3.47 ± 2.73 |  |
| Used correction, shifted |  |  |  |  |  |  | −25.88 ± 3.02 |  |
| Used correction, ordinary |  |  |  |  |  |  | −7.03 ± 3.39 |  |
| Used memory, returning | −21.09 ± 3.67 |  |  |  |  |  | +6.64 ± 5.49 |  |
| Used memory, changed | −0.49 ± 0.24 |  |  |  |  |  | +0.29 ± 0.16 |  |

## Run

| | |
|---|---|
| Status | complete, 16 of 16 blocks, 2,048 tasks |
| Reviewed code | `88c6212ce97470f43b618191bca68f571a614ad8` |
| Tests | All 29 passed, none skipped, including CUDA. Run once and shared by studies 035–044 at this revision |
| CPU and CUDA smoke comparison | 19,216 integer costs identical, reference digest matched |
| Checks after the run | Totals, rates and paired statistics recomputed for all 16 blocks |
| CPU replay | **Block zero only, as requested.** All 107 scores were identical and the saved model was reproduced exactly. Block 2 is left for the separate reviewer |
| Time | 8.6 s from the start of smoke, 14 s estimated for the full stage |
| Compute, all blocks | 4.80 s wall, 4.80 s CPU |
| Simulation, fitting and scoring, CPU | 4.27 s |
| Ranking candidates, CUDA, including transfers | 0.41 s |
| Shared parity fixture | 0.12 s |
| Peak memory | 24 MiB CUDA reserved, 825 MiB host |

The replay used the same machine and libraries.

## Limits

- Returning arms with shifted loads had already been measured, so the memory has seen loads the correction never did. The changed-arm rows are the fairer test of new situations.
- The JEPA trained for only 24 batches on 256 arms.
- Actions were scored on final angle only, not on stopping.
- No correction was made for multiple comparisons.
