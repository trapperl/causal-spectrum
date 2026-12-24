# 095 · Can the learner find distant causes outside the old ten inputs?

**Yes. All four required checks passed.** Grains jumped two cells at a time, in three different directions the old model's inputs could not see. Searching a 13 × 13 window, the learner picked exactly the six inputs that matter for each jump and then predicted every scored cell correctly.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| **Is movement right?** | At least 0.90 on every jump | 1.000 lowest | Met |
|  | Gain over the old 081 inputs | +0.979 ± 0.001 | Supported |
|  | Gain over random inputs | +0.852 ± 0.001 | Supported |
|  | Lower bound against the oracle above −0.02 | +0.000 | Met |
| **Are both commands right where they differ?** | At least 0.90 on every jump | 1.000 lowest | Met |
|  | Gain over the old 081 inputs | +0.986 ± 0.001 | Supported |
|  | Gain over random inputs | +0.825 ± 0.000 | Supported |
|  | Lower bound against the oracle above −0.02 | +0.000 | Met |
| **Does it react to a distant wall?** | At least 0.90 on every jump | 1.000 lowest | Met |
|  | Gain over the old 081 inputs | +1.000 ± 0.000 | Supported |
|  | Gain over random inputs | +0.918 ± 0.001 | Supported |
|  | Lower bound against the oracle above −0.02 | +0.000 | Met |
| **Is there enough to score?** | At least 5% moving and 5% command-sensitive cells for every jump | 25.5% and 34.8% lowest | Met |

Averages are over 24 independent test boards, with the three jumps averaged within each board, ± one standard error. Supported means better by more than two standard errors, and adverse means worse by more than two.

[Summary](summary.json) · [Smoke](smoke.json) · [Review](review.json) · [Request](../../requests/095-input-discovery.md) · [Design](../../binary/EXTEND.md)

## What to notice

- **It found the right inputs every time.** For all three jumps, its first six picks were exactly the cell, the command and the four distant cells the jump depends on.
- **With the right inputs, prediction was perfect.** Its forecasts were identical to the true outcomes and to the oracle on every test board.
- **The old 081 inputs were useless here.** They look only at the eight neighbours, so they scored near zero and never reacted to a distant wall.
- **Random inputs sometimes got lucky.** For the (1, −3) jump the random layout happened to include some needed cells and scored 0.40.
- **The rules are simple and exact.** Each jump depends on a few cells with no noise, so finding the inputs is most of the problem.

## The test

The learner is a set of lookup tables. Each table looks at some inputs together and stores whole-number votes for each answer, based on how often that answer followed in training. Votes are added up and the highest total wins. It is the same learner as in 070–092.

Each test uses 64 training and 24 test boards of 64 × 64 that wrap around at the edges, with grains and stones. A grain jumps two strides in the direction set by the command, if the midpoint and the landing cell are both empty. There are three jump directions, each learned separately:

| Jump | Stride in rows and columns |
|---|---|
| Sideways | (0, 2) |
| Down and across | (2, 1) |
| Knight-like | (1, −3) |

For each jump the learner chose ten inputs from the 169 cells in a 13 × 13 window plus the command, picking one at a time whichever best separated the training outcomes. It was never told the stride. It then trained the same integer vote tables as before.

| Comparison | Inputs |
|---|---|
| Old 081 inputs | The cell, its eight neighbours and the command |
| Random inputs | The cell, the command and eight random cells |
| Oracle | Only the six inputs that matter, given by people |

All models were frozen before the test boards were opened. A distant-wall probe changes one far cell that the old inputs cannot see, which flips the right answer. Both versions must be right to score.

## Scores

**Scores by jump**

| Jump (rows, columns) | Measure | **Chosen inputs** | Oracle | Random inputs | Old 081 inputs |
|---|---|---:|---:|---:|---:|
| (0, 2) | Movement score | 1.000 | 1.000 | 0.021 | 0.023 |
| (0, 2) | Both commands right | 1.000 | 1.000 | 0.015 | 0.015 |
| (0, 2) | Distant-wall pairs right | 1.000 | 1.000 | 0.000 | 0.000 |
| (2, 1) | Movement score | 1.000 | 1.000 | 0.021 | 0.019 |
| (2, 1) | Both commands right | 1.000 | 1.000 | 0.014 | 0.012 |
| (2, 1) | Distant-wall pairs right | 1.000 | 1.000 | 0.000 | 0.000 |
| (1, -3) | Movement score | 1.000 | 1.000 | 0.402 | 0.022 |
| (1, -3) | Both commands right | 1.000 | 1.000 | 0.495 | 0.014 |
| (1, -3) | Distant-wall pairs right | 1.000 | 1.000 | 0.246 | 0.000 |

**Inputs it chose**, as (row, column) offsets from the cell, in the order picked. "Cmd" is the command.

| Jump | Chosen inputs | All six needed inputs among the first six |
|---|---|---|
| (0, 2) | (0, 0), (0, 4), (0, 2), cmd, (0, -4), (0, -2), (-3, -2), (3, 1), (1, -1), (-6, -1) | yes |
| (2, 1) | (0, 0), (4, 2), cmd, (-4, -2), (-2, -1), (2, 1), (1, 0), (4, 4), (6, -4), (4, -1) | yes |
| (1, -3) | (0, 0), (-2, 6), cmd, (2, -6), (-1, 3), (1, -3), (-1, 0), (-5, 3), (3, -1), (-2, 2) | yes |

The six needed inputs are the cell, the command, and the midpoint and landing cells in both directions. The remaining four picks add nothing.

## Size and speed

| | Stored bytes | Table rows | Learning, CPU | Learning, GPU | All predictions, CPU | All predictions, GPU |
|---|---:|---:|---:|---:|---:|---:|
| Jump (0, 2), chosen | 518,753 | 25,925 | 360.7 ms | 18.7 ms | 65.0 ms | 10.9 ms |
| Jump (0, 2), old 081 | 523,873 | 26,181 | 346.3 ms | 16.2 ms | 63.0 ms | 10.7 ms |
| Jump (0, 2), random | 526,253 | 26,300 | 360.4 ms | 15.5 ms | 69.0 ms | 11.1 ms |
| Jump (0, 2), oracle | 14,445 | 715 | 208.3 ms | 8.4 ms | 24.9 ms | 6.6 ms |
| Jump (2, 1), chosen | 522,173 | 26,096 | 372.8 ms | 15.0 ms | 68.1 ms | 11.2 ms |
| Jump (2, 1), old 081 | 523,873 | 26,181 | 341.4 ms | 15.3 ms | 62.8 ms | 11.0 ms |
| Jump (2, 1), random | 526,453 | 26,310 | 366.6 ms | 15.4 ms | 67.0 ms | 11.1 ms |
| Jump (2, 1), oracle | 14,325 | 709 | 194.8 ms | 9.5 ms | 28.4 ms | 6.5 ms |
| Jump (1, -3), chosen | 527,853 | 26,380 | 341.5 ms | 16.1 ms | 68.8 ms | 10.9 ms |
| Jump (1, -3), old 081 | 523,873 | 26,181 | 342.9 ms | 26.7 ms | 62.5 ms | 10.8 ms |
| Jump (1, -3), random | 518,373 | 25,906 | 343.1 ms | 15.5 ms | 69.1 ms | 10.9 ms |
| Jump (1, -3), oracle | 14,285 | 707 | 205.3 ms | 8.4 ms | 28.3 ms | 6.4 ms |

Choosing inputs ran on the CPU and took 0.23 s for all three jumps, which is not included above. CPU and GPU agreed on all 7,188,480 integer votes. Each time was measured once, so treat it as approximate. Board energy was unavailable, so there is no energy result.

## Run

| | |
|---|---|
| Status | complete |
| Reviewed code | `994b9ef3a2d0b7d3deea3bf268f8a20a930988a8` |
| Tests | All 238 passed: 211 from earlier studies and 27 new, none skipped |
| Smoke check | 1,198,080 integer votes identical on CPU and GPU, reference digest matched, 39 s estimated for the full stage |
| CPU and GPU comparison | All 12 trained models were identical, and so were all 7,188,480 integer votes in the full run |
| Review | Recomputed the comparisons and decisions from the saved record. It did not repeat the training |
| Seeds | 19499800 for smoke, 19500000 for the full run |
| Versions | python 3.12.3, numpy 2.3.5, torch 2.16.0+cu132, cuda 13.2, NVIDIA GeForce RTX 4090 |
| Time | 5.57 s for the full stage, 23 s in all including tests and review |
| Peak memory | 506 MiB CUDA reserved, 1,102 MiB host |
| GPU lock | Held for the whole batch from outside the runner, which does not take it itself |

## Limits

- People supplied the 13 × 13 search window. Causes farther away could not be found.
- Each jump was learned separately, with its own training data.
- The rules are exact and noise-free, and the boards wrap around, which makes them easier to learn than real physics.
- No 081 pretraining or test-time learning was involved.
- It trained once, so the errors shown do not cover a different training run.
- No neural network was compared.
- No correction was made for multiple comparisons.
