# 082 · Does the 078 rule hold up for 128 steps on larger boards?

**Yes. Every required check passed.** A sand rule learned from single steps on 64 × 64 boards was run for 128 steps on boards 16 times larger, using only its own forecasts. It stayed 99.5% right on average, with a change score of 0.98 out of 1.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| **Does the forecast hold up on a larger board?** | Change score over all steps, at least 0.80 | 0.984 | Met |
|  | Change score at step 128, at least 0.75 | 0.973 | Met |
| **Does it follow the commands?** | At least 75% right where the two command plans differ | 97.2% | Met |
| **Does it keep the amount of sand right?** | Average error at step 128 at most 10% | 1.1% | Met |
| **Is it better than simple alternatives?** | Change-score gain over not adjusting for width | +0.521 ± 0.005 | Supported |
|  | Change-score gain over assuming nothing moves | +0.984 ± 0.001 | Supported |

Scores are for 256 × 256 boards, averaged over 12 starting boards with two command plans each, ± one standard error. Supported means better by more than two standard errors, and adverse means worse by more than two.

[Summary](summary.json) · [Smoke](smoke.json) · [Review](review.json) · [Request](../../requests/082-long-sand.md) · [Design](../../binary/NEXT.md)

## What to notice

- **Errors grew slowly.** The change score went from 1.000 at step 1 to 0.973 at step 128, with no corrections along the way.
- **Size made little difference.** Over all steps the change score was 0.979 at 64 × 64, 0.982 at 128 × 128 and 0.984 at 256 × 256.
- **Late steps are easier than they look.** The sand settles. At step 128 only 1.3% of cells were still moving, so a good score partly means the settled pile is right.
- **Late movement is its weak spot.** Scored on step-to-step movement alone, it fell from 1.00 at step 1 to 0.67 at step 128. It predicted slightly more movement than there was. No check was set on this.
- **Adjusting for width was essential.** Without it, the rule followed the commands no better than chance.

## The test

The learner is a set of lookup tables. Each table looks at some inputs together and stores whole-number votes for each answer, based on how often that answer followed in training. Votes are added up and the highest total wins. It is the same learner as in 070–078.

The 078 sand model was rebuilt exactly. It learned from 256 boards of 64 × 64, one step at a time. It looks at ten things: the cell, its eight neighbors and the command.

Its answer for all 59,049 possible inputs was then saved in one table of 59,049 bytes and never changed.

The model stores positions as distances along one long row of cells. On a wider board, "the cell above" is a different distance. People supplied the formula that converts this. The model did not learn it.

Twelve new boards at each size ran under two opposite command plans for 128 steps. All forecasts were fixed before the simulator ran. Nothing was corrected on the way, including the amount of sand.

## Scores

**Learned rule, adjusted for board width**

| Board | Step | Change score | Right where plans differ | Cells right | Sand amount error | Cells really moving | Cells predicted moving | Movement score |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 64 × 64 | 1 | 1.000 | 99.9% | 100.0% | 0.03% | 34.25% | 34.25% | 1.000 |
| 64 × 64 | 8 | 0.996 | 99.4% | 99.9% | 0.24% | 14.42% | 14.42% | 0.990 |
| 64 × 64 | 32 | 0.984 | 96.8% | 99.5% | 0.99% | 2.58% | 2.65% | 0.879 |
| 64 × 64 | 64 | 0.977 | 94.0% | 99.3% | 1.64% | 0.71% | 0.85% | 0.598 |
| 64 × 64 | 128 | 0.968 | 92.9% | 99.0% | 2.69% | 0.20% | 0.37% | 0.371 |
| 64 × 64 | all | 0.979 | 96.1% | 99.3% | 1.58% | 3.15% | 3.28% | 0.908 |
| 128 × 128 | 1 | 1.000 | 99.9% | 100.0% | 0.02% | 41.79% | 41.79% | 1.000 |
| 128 × 128 | 8 | 0.996 | 99.6% | 99.9% | 0.15% | 20.69% | 20.67% | 0.993 |
| 128 × 128 | 32 | 0.987 | 97.2% | 99.5% | 0.33% | 5.65% | 5.71% | 0.924 |
| 128 × 128 | 64 | 0.980 | 94.6% | 99.2% | 0.47% | 2.34% | 2.51% | 0.788 |
| 128 × 128 | 128 | 0.974 | 92.2% | 99.0% | 0.87% | 0.88% | 1.10% | 0.513 |
| 128 × 128 | all | 0.982 | 96.4% | 99.3% | 0.49% | 5.47% | 5.61% | 0.914 |
| 256 × 256 | 1 | 1.000 | 100.0% | 100.0% | 0.01% | 34.65% | 34.64% | 1.000 |
| 256 × 256 | 8 | 0.998 | 99.8% | 99.9% | 0.10% | 17.61% | 17.61% | 0.995 |
| 256 × 256 | 32 | 0.990 | 98.3% | 99.7% | 0.32% | 5.57% | 5.64% | 0.952 |
| 256 × 256 | 64 | 0.983 | 96.2% | 99.4% | 0.54% | 2.94% | 3.05% | 0.865 |
| 256 × 256 | 128 | 0.973 | 93.6% | 99.1% | 1.06% | 1.34% | 1.53% | 0.665 |
| 256 × 256 | all | 0.984 | 97.2% | 99.5% | 0.56% | 5.33% | 5.43% | 0.930 |

The change score compares the board with its start. It divides the cells correctly predicted to have changed by all cells that changed or were predicted to. The movement score does the same between each step and the one before. Both run from 0 to 1.

**Controls over all 128 steps**

| Board | Method | Change score | Right where plans differ | Cells right | Gain of the adjusted rule |
|---|---|---:|---:|---:|---:|
| 64 × 64 | Nothing moves | 0.000 | 50.0% | 68.5% | +0.979 ± 0.003 |
| 128 × 128 | Not adjusted for width | 0.529 | 50.8% | 77.0% | +0.453 ± 0.007 |
| 128 × 128 | Nothing moves | 0.000 | 50.0% | 62.7% | +0.982 ± 0.002 |
| 256 × 256 | Not adjusted for width | 0.463 | 50.3% | 76.9% | +0.521 ± 0.005 |
| 256 × 256 | Nothing moves | 0.000 | 50.0% | 68.6% | +0.984 ± 0.001 |

At 64 × 64 no adjustment is needed, so there is no unadjusted control. A forecast where nothing moves always gets a change score of 0.

The summary includes the middle 64 × 64 cells of one large board, real and predicted, at each listed step.

## Size and speed

| | Stored bytes | Table rows | Learning, CPU | Learning, GPU | All predictions, CPU | All predictions, GPU |
|---|---:|---:|---:|---:|---:|---:|
| Sand model | 778,493 | 38,912 | 1,768.2 ms | 71.3 ms | 11.8 ms | 3.2 ms |

The table used for forecasting is 59,049 bytes. Predictions above cover only filling that table. Forecasting all 128 steps for 24 runs took 43.0 ms on the CPU and 38.5 ms on the GPU at 64 × 64, 148.6 ms on the CPU and 56.9 ms on the GPU at 128 × 128, 585.8 ms on the CPU and 156.7 ms on the GPU at 256 × 256. CPU and GPU agreed on all 515,899,392 forecast cells. Choosing positions ran once on the CPU and took 0.14 s, which is not included above. Each time was measured once, so treat it as approximate. Board energy was unavailable, so there is no energy result.

## Run

| | |
|---|---|
| Status | complete |
| Reviewed code | `5b2699375d326ecc56f8c456fe53cfe3c7ec710e` |
| Tests | All 107 passed, 27 shared, 27 from 073–075, 25 from 076–078 and 28 new, none skipped |
| Smoke check | 177,147 integer votes identical on CPU and GPU, reference digest matched, 44 s estimated for the full stage |
| CPU and GPU comparison | The trained model was identical, and so were all 177,147 integer votes in the full run |
| Review | Recomputed the comparisons and decisions from the saved record. It did not repeat the training |
| Seeds | 18199800 for smoke, 18200000 for the full run |
| Versions | python 3.12.3, numpy 2.3.5, torch 2.16.0+cu132, cuda 13.2, NVIDIA GeForce RTX 4090 |
| Time | 9.05 s for the full stage, 18 s in all including tests and review |
| Peak memory | 656 MiB CUDA reserved, 1,868 MiB host |
| GPU lock | Held for the whole batch from outside the runner, which does not take it itself |

## Limits

- The conversion for wider boards was supplied, so this does not show the learner understanding space by itself.
- Results are averages over 12 boards at each size.
- This is one simple simulator with a fixed local rule. Rules that act over longer distances were not tested.
- It trained once, so the errors shown do not cover a different training run.
- No neural network was compared.
- No correction was made for multiple comparisons.
