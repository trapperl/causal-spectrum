# 064 · Predict what a push will do from a memory of bits

**Yes. Every planned check passed.** Using stored bits and vote counts, with no physics equations, the learner said which way both joints would go under a left push and a right push. It got all four answers right for 67.48% of new pendulums, about the same as using full numbers (67.38%).

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| Can it predict both pushes? | All four at 0.20 s, at least 60% | 1,382 of 2,048 (67.48%) | Met |
| Does it use both the motion and the push? | All four at 0.20 s over ignores the push | +45.02 ± 1.60 | Supported |
|  | All four at 0.20 s over only the push | +38.28 ± 1.00 | Supported |
|  | All four at 0.20 s over shuffled | +39.40 ± 0.95 | Supported |
|  | All four at 0.20 s over keeps going | +59.42 ± 1.24 | Supported |
| Do seven bits per reading beat one? | All four at 0.20 s over one bit each | +13.62 ± 0.89 | Supported |
|  | All eight over one bit each | +17.43 ± 1.26 | Supported |
| Is it close to full numbers? | All four at 0.20 s, no more than 5 points below | +0.10 ± 0.64, bound −1.18 | Met |
| Does it hold at both times? | All eight, at least 40% | 1,029 of 2,048 (50.24%) | Met |
|  | All eight over ignores the push | +37.89 ± 1.15 | Supported |
|  | All eight over only the push | +35.25 ± 1.03 | Supported |
| Does it match full numbers later? (reported) | All four at 0.50 s over full numbers | −1.46 ± 0.73 | **Adverse** |

Differences are percentage points, ± one paired standard error over 16 blocks. Supported means better by more than two standard errors, adverse means worse by more than two.

[Summary](summary.json) · [Smoke](smoke.json) · [Example model](model.json) · [Every prediction](evidence.json) · [Request](../../requests/064-direct-prediction.md) · [Design](../../binary/DIRECT.md)

## What to notice

- **More bits per reading helped a lot.** One yes/no answer per reading got 53.86%. Seven got 67.48%. In 062, one bit per reading had also lost a lot, but that was a different task and its scores can't be compared with these.
- **Both ingredients were needed.** Knowing only the push gave 29.20%, and ignoring it gave 22.46%. A forecast that ignores the push can be fully right only when both pushes give the same directions. That happened for 491 of 2,048 pendulums, so its ceiling was 23.97%.
- **Looking further ahead was not harder.** All four were right for 70.46% at 0.50 s, against 67.48% at 0.20 s.
- **Full numbers were slightly better at 0.50 s**, by 1.46 points. That loss is only just past the two-error line, at 2.006 standard errors.
- **The shoulder was harder than the elbow**, 77.49% against 86.38%. Left and right pushes were about equally easy.
- **It still missed often.** All eight answers were right for about half of the pendulums, 50.24%.
- **The score for what the push changes added nothing new.** For bits, one bit each, full numbers and only the push, it matched the 0.20 s score on every single pendulum.

## The test

Each new double pendulum has its own hidden lengths, weight and friction. After it has been moving for a moment, the learner gets four quick readings of both angles and both speeds. It then answers eight yes/no questions: will each angle be higher after 0.20 and 0.50 seconds, if the motor pushes left, and if it pushes right?

It has a memory of 4,096 other pendulums. Half were pushed left and half right, and each was seen with only one push. It finds the 15 most similar histories for each push and takes a majority vote. All answers are fixed before the simulator plays out either push.

| Method | What changes |
|---|---|
| Bits | Seven yes/no answers per reading, 112 bits per history |
| One bit each | One yes/no answer per reading, 16 bits per history |
| Full numbers | Same readings and voting, but compares the actual numbers |
| Ignores the push | Pools both halves of the memory |
| Only the push | Ignores the motion and gives the most common outcome for each push |
| Shuffled | Outcomes mixed up within each push |
| Keeps going | Assumes each joint keeps moving the way it was |

## Scores

| | Bits | One bit each | Full numbers | Ignores the push | Only the push | Shuffled | Keeps going |
|---|---:|---:|---:|---:|---:|---:|---:|
| All four, 0.20 s | 67.48% | 53.86% | 67.38% | 22.46% | 29.20% | 28.08% | 8.06% |
| All four, 0.50 s | 70.46% | 52.78% | 71.92% | 23.97% | 20.17% | 19.87% | 4.59% |
| All eight, both times | 50.24% | 32.81% | 50.05% | 12.35% | 14.99% | 13.04% | 3.17% |
| Shoulder, both pushes | 77.49% | 66.65% | 77.98% | 37.35% | 60.89% | 60.30% | 24.41% |
| Elbow, both pushes | 86.38% | 79.35% | 85.74% | 54.79% | 44.34% | 42.82% | 22.71% |
| Left push, both joints | 82.71% | 75.15% | 82.71% | 61.13% | 61.82% | 59.91% | 32.03% |
| Right push, both joints | 83.15% | 75.88% | 83.20% | 48.88% | 60.16% | 58.50% | 33.11% |
| What the push changes | 67.48% | 53.86% | 67.38% | 23.97% | 29.20% | 29.20% | 23.97% |


## All 48 paired comparisons

Percentage points, ± one standard error. ▼ marks a result significantly worse for the first-named method, ~ marks inconclusive.

| | Bits − One bit each | Bits − Full numbers | Bits − Ignores the push | Bits − Only the push | Bits − Shuffled | Bits − Keeps going |
|---|---:|---:|---:|---:|---:|---:|
| All four, 0.20 s | +13.62 ± 0.89 | +0.10 ± 0.64 ~ | +45.02 ± 1.60 | +38.28 ± 1.00 | +39.40 ± 0.95 | +59.42 ± 1.24 |
| All four, 0.50 s | +17.68 ± 1.23 | −1.46 ± 0.73 ▼ | +46.48 ± 1.27 | +50.29 ± 1.03 | +50.59 ± 1.37 | +65.87 ± 1.18 |
| All eight, both times | +17.43 ± 1.26 | +0.20 ± 0.72 ~ | +37.89 ± 1.15 | +35.25 ± 1.03 | +37.21 ± 1.16 | +47.07 ± 1.19 |
| Shoulder, both pushes | +10.84 ± 1.22 | −0.49 ± 0.82 ~ | +40.14 ± 1.82 | +16.60 ± 1.48 | +17.19 ± 1.51 | +53.08 ± 1.48 |
| Elbow, both pushes | +7.03 ± 0.86 | +0.63 ± 0.65 ~ | +31.59 ± 1.00 | +42.04 ± 1.27 | +43.55 ± 1.09 | +63.67 ± 1.03 |
| Left push, both joints | +7.57 ± 0.87 | +0.00 ± 0.50 ~ | +21.58 ± 1.08 | +20.90 ± 0.83 | +22.80 ± 0.79 | +50.68 ± 1.21 |
| Right push, both joints | +7.28 ± 0.86 | −0.05 ± 0.63 ~ | +34.28 ± 1.35 | +23.00 ± 0.82 | +24.66 ± 1.00 | +50.05 ± 1.32 |
| What the push changes | +13.62 ± 0.89 | +0.10 ± 0.64 ~ | +43.51 ± 1.70 | +38.28 ± 1.00 | +38.28 ± 0.99 | +43.51 ± 1.70 |

## Run

| | |
|---|---|
| Status | complete, 16 of 16 blocks, 2,048 new pendulums, 128 per block, 16 separate memories of 4,096 |
| Reviewed code | `521fd700eb887c07c01b550b399729b1ce3066e0` |
| Tests | All 10 passed, none skipped, including CUDA |
| CPU and CUDA smoke comparison | 141,072 integer costs identical, reference digest matched |
| Checks after the run | Totals, rates and paired statistics recomputed for all 16 blocks |
| CPU replay | **Block zero only, as requested.** All 56 scores were identical and the saved model was reproduced exactly. Block 14 is left for the separate reviewer |
| Evidence check | The audit checked every prediction against what happened in all 16 blocks, without new trials |
| Versions | python 3.12.3, numpy 2.3.5, torch 2.16.0+cu132, cuda 13.2, device NVIDIA GeForce RTX 4090 |
| Time | 5.0 s from the start of smoke, 10 s estimated for the full stage |
| Compute, all blocks | 1.65 s wall, 1.64 s CPU |
| Simulation, fitting and scoring, CPU | 1.44 s |
| Searching the memory, CUDA, including transfers | 0.08 s |
| Parity fixture | 0.13 s |
| Peak memory | 60 MiB CUDA reserved, 805 MiB host |

The replay used the same machine and libraries.

## Limits

- **Only directions are predicted.** The run says nothing about how far or how fast the joints move.
- The learner does not feed its own predictions back in to look further ahead, and it controls nothing.
- There were only two pushes and two times. The push strength was chosen during development so that both the motion and the push mattered.
- New pendulums came from the same ranges as the memory, so nothing outside its experience was tested.
- The simulator, the sensor noise and the full-number comparison use ordinary decimals. Only the learner is integer-only.
- The 5-point margin was chosen for this study.
- No correction was made for multiple comparisons.
