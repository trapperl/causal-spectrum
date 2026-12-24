# 094 · Can learned local rules predict motion across hidden material boundaries?

**Yes. All six required checks passed.** Each board was split into twelve hidden horizontal bands of different familiar materials. After watching 32 steps, the learner worked out which material held in each row and predicted a fresh board with the same layout almost as well as if it had been told.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| **Cells where materials matter, one step ahead** | At least 80% right | 100.0% | Met |
|  | Gain over one material for the whole board | +38.78 ± 0.49 points | Supported |
|  | Gain over the map moved by 63 rows | +43.41 ± 2.61 points | Supported |
| **Same, first row below a band boundary, one step ahead** | At least 80% right | 100.0% | Met |
|  | Gain over one material for the whole board | +41.78 ± 0.64 points | Supported |
|  | Gain over one material per row | +30.85 ± 0.58 points | Supported |
|  | Gain over the map moved by 63 rows | +43.44 ± 1.48 points | Supported |
| **Diagonal moves, both ends right, one step ahead** | At least 80% right | 99.9% | Met |
|  | Gain over one material for the whole board | +99.92 ± 0.05 points | Supported |
|  | Gain over the map moved by 63 rows | +66.82 ± 2.97 points | Supported |
| **Movement, one step ahead** | Movement score at least 0.90 | 1.000 | Met |
|  | Gain over one material for the whole board | +0.038 ± 0.001 | Supported |
|  | Gain over the map moved by 63 rows | +0.041 ± 0.002 | Supported |
| **Movement, uncorrected step 7 to 8** | Movement score at least 0.80 | 0.995 | Met |
|  | Gain over one material for the whole board | +0.288 ± 0.003 | Supported |
|  | Gain over the map moved by 63 rows | +0.300 ± 0.013 | Supported |
| **Is there enough to score?** | At least 5% of cells moving, and 50 diagonal moves per world | 57.6% and 132 | Met |

Averages are over 24 independent pairs of boards, ± one standard error. Supported means better by more than two standard errors, and adverse means worse by more than two.

[Summary](summary.json) · [Smoke](smoke.json) · [Review](review.json) · [Request](../../requests/094-mixed-physics.md) · [Design](../../binary/EXTEND.md)

## What to notice

- **The map was nearly perfect.** It matched the true material in almost every row, and its one-step forecasts scored the same as the true-material reference.
- **Boundaries are where the simple controls fail.** One material per row did well overall, 97.4% on cells where materials matter, but only 69.1% just below a band boundary. Grains crossing into a new band follow the band they leave, and only the map that separates empty cells from grains captures that.
- **Diagonal moves needed the full map.** One material for the whole board got none right one step ahead.
- **It is a fixed layout.** The learner was told the bands are horizontal, and the fresh board kept the same layout.

## The test

The learner is a set of lookup tables. Each table looks at some inputs together and stores whole-number votes for each answer, based on how often that answer followed in training. Votes are added up and the highest total wins. It is the same learner as in 070–092.

Each of 24 worlds has twelve horizontal bands, with no barriers between them. Each familiar material appears in four bands. A grain moves by the rule of the band it is leaving, so it can change rules when it crosses into another band.

1. **Calibrate.** For 32 steps the learner compared its three familiar forecasts with the real board, row by row, separately for empty cells and grains. For each row and cell type it kept the material with the fewest errors. That 384-byte map was then frozen.
2. **Transfer.** On a fresh board with the same layout, it predicted each step from the real previous board, and separately made an eight-step forecast from its own predictions.

| Comparison | What it uses |
|---|---|
| One material for the board | The single best familiar material |
| One material per row | The best material for each row, the same for empty cells and grains |
| Map moved by 63 rows | The learned map, shifted to the wrong rows |
| True materials | The real material of each band, for reference only |

## Scores

**One step ahead**, from the real previous board

| Method | Cells where materials matter | First row below a boundary | Diagonal moves | Movement score |
|---|---:|---:|---:|---:|
| **Learned map** | 100.0% | 100.0% | 99.9% | 1.000 |
| One material per row | 97.4% | 69.1% | 68.2% | 0.997 |
| One material for the board | 61.2% | 58.2% | 0.0% | 0.962 |
| Map moved by 63 rows | 56.6% | 56.5% | 33.1% | 0.959 |
| True materials (reference) | 100.0% | 100.0% | 99.9% | 1.000 |

Counts: 168,781 cells where materials matter, 13,893 below a boundary and 3,179 diagonal moves. All 24 pairs were eligible for every comparison.

**Uncorrected forecast, step 7 to 8**

| Method | Cells where materials matter | First row below a boundary | Diagonal moves | Movement score |
|---|---:|---:|---:|---:|
| **Learned map** | 99.5% | 99.6% | 100.0% | 0.995 |
| One material per row | 92.5% | 62.2% | 38.4% | 0.940 |
| One material for the board | 71.4% | 64.2% | 5.0% | 0.708 |
| Map moved by 63 rows | 63.8% | 57.6% | 19.9% | 0.695 |
| True materials (reference) | 99.7% | 99.6% | 100.0% | 0.999 |

**The map itself.** For each row it chose one familiar material for empty cells and one for grains. It named the true material for 100.0% of empty-cell entries and 99.3% of grain entries. Against the true materials, the learned map was slightly but clearly worse on the uncorrected forecast: −0.0040 ± 0.0006 in movement score.

## Size and speed

| | Stored bytes | Table rows | Learning, CPU | Learning, GPU | All predictions, CPU | All predictions, GPU |
|---|---:|---:|---:|---:|---:|---:|
| 081 sand model | 2,078,565 | 103,914 | 3,416.4 ms | 99.1 ms | 41.5 ms | 10.1 ms |

Calibration took 0.11 s on the CPU and 0.03 s on the GPU, and transfer 0.15 s and 0.02 s. CPU and GPU agreed on all 37,748,736 calibration and 31,457,280 transfer cells. Choosing positions ran once on the CPU and took 0.13 s, which is not included above. Each time was measured once, so treat it as approximate. Board energy was unavailable, so there is no energy result.

## Run

| | |
|---|---|
| Status | complete |
| Reviewed code | `994b9ef3a2d0b7d3deea3bf268f8a20a930988a8` |
| Tests | All 238 passed: 211 from earlier studies and 27 new, none skipped |
| Smoke check | 531,441 integer votes identical on CPU and GPU, reference digest matched, 37 s estimated for the full stage |
| CPU and GPU comparison | The trained model was identical, and so were all 531,441 integer votes in the full run |
| Review | Recomputed the comparisons and decisions from the saved record. It did not repeat the training |
| Seeds | 19399800 for smoke, 19400000 for the full run |
| Versions | python 3.12.3, numpy 2.3.5, torch 2.16.0+cu132, cuda 13.2, NVIDIA GeForce RTX 4090 |
| Time | 4.52 s for the full stage, 21 s in all including tests and review |
| Peak memory | 764 MiB CUDA reserved, 1,326 MiB host |
| GPU lock | Held for the whole batch from outside the runner, which does not take it itself |

## Limits

- People told the learner the layout is made of horizontal rows, and the transfer board kept the same layout.
- Only the three familiar materials appeared in the bands.
- The whole board was visible without noise.
- This is one simple simulator with fixed local rules.
- It trained once, so the errors shown do not cover a different training run.
- No neural network was compared.
- No correction was made for multiple comparisons.
