# 084 · Can one observation guide 128 steps in a continuously flowing world?

**Yes. All six required checks passed.** The learner watched one step to work out a hidden material, then forecast 128 steps on a new board where sand kept pouring in. In the last quarter its movement forecast scored 0.998 out of 1, and its plans were almost the best possible.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| **Can it tell which material it saw?** | At least 90% identified from one step | 100.0% | Met |
| **Does the sand really keep moving?** | At least 5% of cells moving in every quarter | lowest quarter 22.3% | Met |
| **Is late movement right?** | Movement score in steps 97–128 at least 0.70 | 0.998 | Met |
|  | Gain over not knowing the material | +0.294 ± 0.004 | Supported |
|  | Gain over the wrong material | +0.465 ± 0.006 | Supported |
| **Is the final board right?** | At least 80% right where the materials differ | 99.9% | Met |
|  | Gain over not knowing the material | +33.29 ± 0.02 points | Supported |
|  | Gain over the wrong material | +66.54 ± 0.05 points | Supported |
| **Does it lead to better plans?** | Gain over not knowing the material | +2.83 ± 0.27 grains | Supported |
|  | Gain over the wrong material | +4.37 ± 0.39 grains | Supported |
|  | Gain over a random plan | +3.14 ± 0.29 grains | Supported |
|  | Share of the possible improvement, at least 60% | 98.7% | Met |
| **Is the amount of sand right?** | Average error at the end at most 10% | 0.12% | Met |
|  | Average mismatch with sand added and removed at most 10% | 0.25% | Met |

Averages are over 24 starting boards, ± one standard error. Supported means better by more than two standard errors, and adverse means worse by more than two.

[Summary](summary.json) · [Smoke](smoke.json) · [Review](review.json) · [Request](../../requests/084-continuous-flow.md) · [Design](../../binary/FRONTIER.md)

## What to notice

- **Constant movement did not break the forecast.** About 22% of cells were still moving at the end, and the movement score barely changed, from 0.9997 to 0.9981.
- **This does not mean the weakness in 082 is gone.** There the movement score fell to 0.67 as the sand settled. These boards look different and never settle, so the two scores are not directly comparable.
- **Its plans were nearly perfect.** It found a best possible plan in 94 of 96 cases where commands matter, and got 98.7% of the possible improvement.
- **Not knowing the material barely beat a random plan**, 203.40 grains against 203.09. Even the best shared plan picked in hindsight reached only 203.42.
- **Normal and reversed are the same test twice.** Every plan's opposite is also on the menu, so a plan in the reversed material gives exactly the same grain counts as its opposite in the normal one. The real counts confirm this for every board. Together they carry less evidence than two separate materials would. The errors shown are not affected, because they are based on boards.

## The test

The learner is a set of lookup tables. Each table looks at some inputs together and stores whole-number votes for each answer, based on how often that answer followed in training. Votes are added up and the highest total wins. It is the same learner as in 070–082.

The 081 model was rebuilt exactly. It learned from 128 boards of 64 × 64 under three named materials: blocked grains slide with the command, slide against it, or only fall straight down.

1. **Observe.** It saw one real step on a separate board and kept the material that fit best. The right material missed at most 9 of 4,096 cells and every wrong one at least 48.
2. **Reset.** It moved to a new, larger board of 128 × 128. Only the material was carried over.
3. **Flow.** Before each step, sand was added at random places in the top row and removed from the bottom row. The schedule was set in advance and given to the learner. Nothing else in its forecast was corrected.
4. **Plan.** It forecast four plans of two commands, each held for 64 steps, and picked the one it predicted would leave the most sand in each of two target areas.

Everything was fixed before the simulator ran the real futures. The rows where sand is added and removed are left out of the movement and accuracy scores.

## Scores

**Movement by quarter.** The movement score compares each step with the one before. It divides the changes predicted exactly right by all changes that happened or were predicted. It runs from 0 to 1.

| Steps | Cells moving | Normal | Reversed | Vertical only | Score, remembered | Score, unknown | Score, wrong |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1–32 | 24.3% | 25.0% | 25.0% | 22.9% | 1.000 | 0.834 | 0.710 |
| 33–64 | 23.2% | 24.9% | 24.9% | 19.8% | 0.999 | 0.760 | 0.604 |
| 65–96 | 22.6% | 24.8% | 24.8% | 18.0% | 0.998 | 0.721 | 0.554 |
| 97–128 | 22.3% | 24.9% | 24.9% | 17.1% | 0.998 | 0.704 | 0.533 |

**Grains in the target at the end**, averaged over 24 boards and both targets

| Method | All | Normal | Reversed | Vertical only |
|---|---:|---:|---:|---:|
| Best possible plan | 206.28 | 197.85 | 197.85 | 223.12 |
| Remembered material | 206.24 | 197.79 | 197.79 | 223.12 |
| Told the true material | 206.24 | 197.79 | 197.79 | 223.12 |
| Material unknown | 203.40 | 193.50 | 193.58 | 223.12 |
| Random plan (average) | 203.09 | 193.08 | 193.08 | 223.12 |
| Wrong material remembered | 201.87 | 193.44 | 189.04 | 223.12 |

The best shared plan for each board, picked after seeing the results, averaged 203.42 grains.

**Final board**, right on cells where the three materials end differently

| Forecast | Right |
|---|---:|
| Remembered material | 99.9% |
| Told the true material | 99.9% |
| Material unknown | 66.6% |
| Wrong material remembered | 33.4% |

**Identification**, 24 observations of each material

| True material | Called normal | Called reversed | Called vertical |
|---|---:|---:|---:|
| Normal | 24 | 0 | 0 |
| Reversed | 0 | 24 | 0 |
| Vertical only | 0 | 0 | 24 |

## Size and speed

| | Stored bytes | Table rows | Learning, CPU | Learning, GPU | All predictions, CPU | All predictions, GPU |
|---|---:|---:|---:|---:|---:|---:|
| Sand model | 2,078,565 | 103,914 | 3,584.3 ms | 109.9 ms | 148.6 ms | 29.4 ms |

Forecasts used one table of 177,147 bytes holding the model's answer for every possible input. Predictions above cover filling that table and the first observations. Forecasting all 603,979,776 cells took 3.24 s on the CPU and 0.67 s on the GPU, and every cell matched. Choosing positions ran once on the CPU and took 0.14 s, which is not included above. Each time was measured once, so treat it as approximate. Board energy was unavailable, so there is no energy result.

## Run

| | |
|---|---|
| Status | complete |
| Reviewed code | `1fe6ad49a162b5d1f43e6660a30b1df3a364bea6` |
| Tests | All 127 passed, 27 shared, 27 from 073–075, 25 from 076–078, 28 from 079–082 and 20 new, none skipped |
| Smoke check | 752,625 integer votes identical on CPU and GPU, reference digest matched, 50 s estimated for the full stage |
| CPU and GPU comparison | The trained model was identical, and so were all 1,416,177 integer votes in the full run |
| Review | Recomputed the comparisons and decisions from the saved record. It did not repeat the training |
| Seeds | 18399800 for smoke, 18400000 for the full run |
| Versions | python 3.12.3, numpy 2.3.5, torch 2.16.0+cu132, cuda 13.2, NVIDIA GeForce RTX 4090 |
| Time | 15.58 s for the full stage, 27 s in all including tests and review |
| Peak memory | 1,340 MiB CUDA reserved, 2,726 MiB host |
| GPU lock | Held for the whole batch from outside the runner, which does not take it itself |

## Limits

- The three materials were named during training. The learner picked among known options.
- People supplied the schedule of added sand, the conversion to wider boards, the plans and the targets.
- With only four plans, choosing well is easier than in a larger menu.
- The material was easy to identify and never changed during a run.
- This is one simple simulator with fixed local rules.
- It trained once, so the errors shown do not cover a different training run.
- No neural network was compared.
- No correction was made for multiple comparisons.
