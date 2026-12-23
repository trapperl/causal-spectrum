# 031 · Does learned arm physics improve a million-parameter JEPA?

**Physics helped the JEPA, but the JEPA did not beat physics.** On extreme loads, having the network correct a physics forecast raised accuracy from 86.28% to 97.61%. The physics forecast alone scored 100%, so the planned claim of a neural advantage is not supported.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| Does physics help on extreme loads? | Residual over spectral | +11.33 ± 1.44 | Supported |
|  | Residual over attached | +11.08 ± 1.41 | Supported |
|  | Residual over wrong | +11.21 ± 1.42 | Supported |
| Is there a neural advantage? | Residual over physics alone | −2.39 ± 0.47 | **Adverse** |
|  | Residual over nonneural | +19.21 ± 0.80 | Supported |
| Does simply attaching physics help? | Attached over spectral | +0.24 ± 0.08 | Supported |
|  | Attached over wrong | +0.12 ± 0.09 | Inconclusive |
| Does spectral alignment help? | Spectral over plain | +2.93 ± 0.61 | Supported |

Differences are percentage points, ± one paired standard error over 16 blocks. Supported means better by more than two standard errors, adverse means worse by more than two.

[Summary](summary.json) · [Smoke](smoke.json) · [Example model](model.json) · [Request](../../requests/031-arm-jepa.md) · [Design](../../binary/BATCHES.md)

## What to notice

- **A neural advantage needed both comparisons, and got one.** Residual beat the nonneural version but lost to direct physics, by 2.39 points at 0.025 rad and 6.52 at 0.005 rad.
- **The network did sharpen ordinary loads.** Within 0.005 rad on ordinary loads, residual scored 98.29% and physics 79.20%, a difference of +19.09 ± 0.91. This split was not planned, and I calculated it from the published block scores.
- **How physics is used matters.** Adding the forecast as one more input gained only 0.24 points, and could not be told apart from adding another arm's forecast.
- **Spectral alignment helped**, by 2.93 points on extreme loads.
- **Ordinary loads at 0.025 rad and branch choice were near their ceilings**, so they say little.

## The test

Two JEPAs with 1,009,088 weights each start from the same values and see the same 256 training arms for 24 batches. One also gets the spectral alignment penalty. Both are then frozen, and small linear heads learn to predict the final angle under four fixed torque plans. Training payloads are 0.30 to 1.00 kg. Half the test arms fall outside that range and are called extreme.

| Version | What the head uses |
|---|---|
| Residual | Spectral JEPA features, trained to correct the physics forecast |
| Attached | Spectral JEPA features plus the physics forecast as an input |
| Wrong | The same, with another arm's physics forecast |
| Spectral, Plain | JEPA features with or without alignment, no physics |
| Linear | Sensor history only |
| Nonneural | Sensor history plus the physics forecast as an input |
| Physics | The fitted arm equation alone |

## Scores

Accuracy is the share of forecasts within the stated number of radians. Near-best means within 0.01 rad of the best branch.

| | All, 0.025 | All, 0.005 | Ordinary, 0.025 | Extreme, 0.025 | Extreme, 0.005 | Best branch | Near-best branch |
|---|---:|---:|---:|---:|---:|---:|---:|
| Residual | 98.80% | 84.99% | 100% | 97.61% | 71.68% | 98.97% | 99.90% |
| Attached | 93.26% | 82.43% | 100% | 86.52% | 65.48% | 98.44% | 99.27% |
| Spectral | 93.14% | 82.31% | 100% | 86.28% | 65.28% | 98.39% | 99.17% |
| Plain | 91.67% | 80.44% | 100% | 83.35% | 61.67% | 98.10% | 99.02% |
| Wrong | 93.20% | 82.42% | 100% | 86.40% | 65.53% | 98.39% | 99.17% |
| Linear | 88.48% | 66.14% | 99.83% | 77.12% | 44.82% | 96.14% | 97.51% |
| Physics | 100% | 78.70% | 100% | 100% | 78.20% | 99.12% | 99.95% |
| Nonneural | 89.15% | 69.35% | 99.90% | 78.39% | 48.22% | 96.73% | 97.95% |

The published model file is a recipe that rebuilds both networks. It contains no neural weights.

## All 84 paired comparisons

Percentage points, ± one standard error. ▼ marks a result significantly worse for the first-named method, ~ marks inconclusive.

| | All, 0.025 | All, 0.005 | Ordinary, 0.025 | Extreme, 0.025 | Extreme, 0.005 | Best branch | Near-best branch |
|---|---:|---:|---:|---:|---:|---:|---:|
| Residual − Attached | +5.54 ± 0.71 | +2.55 ± 1.01 | +0.00 ± 0.00 ~ | +11.08 ± 1.41 | +6.20 ± 1.98 | +0.54 ± 0.30 ~ | +0.63 ± 0.18 |
| Residual − Spectral | +5.66 ± 0.72 | +2.67 ± 1.02 | +0.00 ± 0.00 ~ | +11.33 ± 1.44 | +6.40 ± 2.01 | +0.59 ± 0.30 ~ | +0.73 ± 0.18 |
| Residual − Plain | +7.13 ± 0.64 | +4.54 ± 1.03 | +0.00 ± 0.00 ~ | +14.26 ± 1.29 | +10.01 ± 2.12 | +0.88 ± 0.27 | +0.88 ± 0.16 |
| Residual − Wrong | +5.60 ± 0.71 | +2.56 ± 1.00 | +0.00 ± 0.00 ~ | +11.21 ± 1.42 | +6.15 ± 1.97 | +0.59 ± 0.30 ~ | +0.73 ± 0.17 |
| Residual − Linear | +10.33 ± 0.40 | +18.85 ± 0.81 | +0.17 ± 0.06 | +20.48 ± 0.82 | +26.86 ± 1.59 | +2.83 ± 0.29 | +2.39 ± 0.26 |
| Residual − Physics | −1.20 ± 0.23 ▼ | +6.29 ± 0.85 | +0.00 ± 0.00 ~ | −2.39 ± 0.47 ▼ | −6.52 ± 1.48 ▼ | −0.15 ± 0.37 ~ | −0.05 ± 0.09 ~ |
| Residual − Nonneural | +9.66 ± 0.39 | +15.64 ± 0.87 | +0.10 ± 0.04 | +19.21 ± 0.80 | +23.46 ± 1.66 | +2.25 ± 0.30 | +1.95 ± 0.23 |
| Spectral − Plain | +1.46 ± 0.31 | +1.87 ± 0.59 | +0.00 ± 0.00 ~ | +2.93 ± 0.61 | +3.61 ± 1.14 | +0.29 ± 0.17 ~ | +0.15 ± 0.16 ~ |
| Plain − Linear | +3.20 ± 0.53 | +14.31 ± 0.84 | +0.17 ± 0.06 | +6.23 ± 1.05 | +16.85 ± 1.53 | +1.95 ± 0.26 | +1.51 ± 0.24 |
| Nonneural − Linear | +0.67 ± 0.10 | +3.21 ± 0.24 | +0.07 ± 0.05 ~ | +1.27 ± 0.20 | +3.39 ± 0.26 | +0.59 ± 0.18 | +0.44 ± 0.17 |
| Attached − Spectral | +0.12 ± 0.04 | +0.12 ± 0.05 | +0.00 ± 0.00 ~ | +0.24 ± 0.08 | +0.20 ± 0.09 | +0.05 ± 0.05 ~ | +0.10 ± 0.07 ~ |
| Attached − Wrong | +0.06 ± 0.05 ~ | +0.01 ± 0.11 ~ | +0.00 ± 0.00 ~ | +0.12 ± 0.09 ~ | −0.05 ± 0.27 ~ | +0.05 ± 0.11 ~ | +0.10 ± 0.07 ~ |

## Run

| | |
|---|---|
| Status | complete, 16 of 16 blocks, 2,048 tasks |
| Reviewed code | `a72a3a4a6eeab89e770906f501736038e8255194` |
| Tests | All 41 passed, none skipped, including CUDA. Run once and shared by studies 027–034 at this revision |
| CPU and CUDA smoke comparison | 10,512 integer costs identical, reference digest matched |
| CPU replay after the run | **All 16 blocks matched.** Every score was identical and the saved model was reproduced exactly |
| Time | 9.9 s from the start of smoke, 15 s estimated for the full stage |
| Compute, all blocks | 6.04 s wall, 6.03 s CPU |
| Simulation, fitting and scoring, CPU | 5.86 s |
| Ranking candidates, CUDA, including transfers | 0.04 s |
| Shared parity fixture | 0.13 s |
| Peak memory | 24 MiB CUDA reserved, 834 MiB host |

The replay used the same machine and libraries.

## Limits

- The physics baseline was given the correct form of equation, which makes it very hard to beat.
- The JEPA was trained briefly, on one kind of simulated arm.
- The nonneural version attaches physics as an input. No version tests a nonneural correction to physics, so the benefit of correcting cannot be fully separated from the benefit of the network.
- No correction was made for multiple comparisons.
