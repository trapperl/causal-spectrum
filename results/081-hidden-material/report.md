# 081 · Can one observation change a plan after a visible reset?

**Yes. All three required checks passed.** After watching sand move for one step, the learner named the hidden material correctly every time. It kept only that one fact, moved to a new board, and used it to forecast and plan better than when the material was unknown.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| **Can it tell which material it saw?** | At least 90% identified from one step | 100.0% | Met |
| **Does remembering it improve the forecast?** | At least 80% right where the materials differ | 98.4% | Met |
|  | Gain over not knowing the material | +32.59 ± 0.04 points | Supported |
|  | Gain over remembering the wrong material | +64.39 ± 0.12 points | Supported |
| **Does it lead to better plans?** | Gain over not knowing the material | +1.19 ± 0.15 grains | Supported |
|  | Gain over remembering the wrong material | +2.23 ± 0.27 grains | Supported |
|  | Gain over a random plan | +1.76 ± 0.17 grains | Supported |
|  | Share of the possible improvement, at least 60% | 74.4% | Met |
| **Is knowing better than one good plan for all materials?** | Gain over the best shared plan for each board, picked after seeing the results, no requirement | +1.02 ± 0.15 grains | Supported |

Grains are counted in the target area at the end, averaged over materials and targets. Errors are one standard error over 48 boards. Supported means better by more than two standard errors, and adverse means worse by more than two.

[Summary](summary.json) · [Smoke](smoke.json) · [Review](review.json) · [Request](../../requests/081-hidden-material.md) · [Design](../../binary/NEXT.md)

## What to notice

- **One step was enough.** The right material's forecast missed at most 5 of 4,096 cells, and every wrong one missed at least 72. The three materials are easy to tell apart.
- **Remembering worked as well as being told.** With every identification right, the two gave identical choices.
- **Remembering the wrong material was worse than a random plan**, 75.66 grains against 76.13.
- **The gain in grains is small but consistent.** The remembered material gave 77.89 grains, against 76.70 with the material unknown and 78.50 for the best possible plans.
- **Commands do nothing in the vertical material**, so no plan can help there. All of the gain comes from the other two. In those, the learner found a best possible plan in 124 of 192 cases.

## The test

The learner is a set of lookup tables. Each table looks at some inputs together and stores whole-number votes for each answer, based on how often that answer followed in training. Votes are added up and the highest total wins. It is the same learner as in 070–078.

Each board has one hidden material. In the normal material, blocked grains slide the way the command says. In the reversed one they slide the other way. In the vertical one they only fall straight down.

1. **Learn.** One model trained on 128 boards of 64 × 64 under each command and material, with the material named. It chose its own ten positions: the cell, its eight neighbors and the command.
2. **Observe.** On a new board it saw one real step, compared it with its three forecasts and kept the material that fit best.
3. **Reset.** It moved to a different board. Only the material was carried over.
4. **Plan.** It imagined eight plans of three commands, each held for six steps, from its own forecasts. It picked the plan it predicted would put the most sand in each of two target areas.

All choices were fixed before the simulator ran the real futures.

| Comparison | What it knows |
|---|---|
| Told | The true material |
| Unknown | Nothing. It picks the plan with the best total over all three |
| Wrong | A material remembered from another case |

## Scores

**Grains in the target at the end**, averaged over 48 boards and both targets

| Method | All | Normal | Reversed | Vertical only |
|---|---:|---:|---:|---:|
| Best possible plan | 78.50 | 79.98 | 79.98 | 75.53 |
| Remembered material | 77.89 | 79.06 | 79.07 | 75.53 |
| Told the true material | 77.89 | 79.06 | 79.07 | 75.53 |
| Material unknown | 76.70 | 76.75 | 77.82 | 75.53 |
| Random plan (average) | 76.13 | 76.42 | 76.42 | 75.53 |
| Wrong material remembered | 75.66 | 76.47 | 74.99 | 75.53 |

The best shared plan for each board, picked after seeing the results, averaged 76.87 grains over all materials.

**Final forecast**, right on cells where the three materials end differently

| Forecast | Right |
|---|---:|
| Remembered material | 98.4% |
| Told the true material | 98.4% |
| Material unknown | 65.8% |
| Wrong material remembered | 34.0% |

**Identification**, 48 observations of each material

| True material | Called normal | Called reversed | Called vertical |
|---|---:|---:|---:|
| Normal | 48 | 0 | 0 |
| Reversed | 0 | 48 | 0 |
| Vertical only | 0 | 0 | 48 |

## Size and speed

| | Stored bytes | Table rows | Learning, CPU | Learning, GPU | All predictions, CPU | All predictions, GPU |
|---|---:|---:|---:|---:|---:|---:|
| Sand model | 2,078,565 | 103,914 | 3,405.3 ms | 106.6 ms | 24,516.0 ms | 7,688.1 ms |

Choosing positions ran once on the CPU and took 0.13 s. That is not included above. Prediction times cover the 84,934,656 planned cells and the first observations. Each time was measured once, so treat it as approximate. Board energy was unavailable, so there is no energy result.

## Run

| | |
|---|---|
| Status | complete |
| Reviewed code | `5b2699375d326ecc56f8c456fe53cfe3c7ec710e` |
| Tests | All 107 passed, 27 shared, 27 from 073–075, 25 from 076–078 and 28 new, none skipped |
| Smoke check | 21,528,576 integer votes identical on CPU and GPU, reference digest matched, 85 s estimated for the full stage |
| CPU and GPU comparison | The trained model was identical, and so were all 256,573,440 integer votes in the full run |
| Review | Recomputed the comparisons and decisions from the saved record. It did not repeat the training |
| Seeds | 18099800 for smoke, 18100000 for the full run |
| Versions | python 3.12.3, numpy 2.3.5, torch 2.16.0+cu132, cuda 13.2, NVIDIA GeForce RTX 4090 |
| Time | 39.61 s for the full stage, 52 s in all including tests and review |
| Peak memory | 764 MiB CUDA reserved, 1,324 MiB host |
| GPU lock | Held for the whole batch from outside the runner, which does not take it itself |

## Limits

- The three materials were named during training. It picked among known options and did not discover a new one.
- The learner compared its own forecasts to identify the material, but people designed that step, the plans and the targets.
- It observed the whole board, without noise.
- This is one simple simulator with fixed rules.
- The gain over the best shared plan was not computed by the runner. It is worked out from the published counts.
- It trained once, so the errors shown do not cover a different training run.
- No neural network was compared.
- No correction was made for multiple comparisons.
