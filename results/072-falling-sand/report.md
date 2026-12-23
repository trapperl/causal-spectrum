# 072 · Predict falling sand from pictures alone

**Yes. Every planned check passed.** After seeing single steps on small boards, the learner predicted 24 steps on boards 16 times larger, using only its own predictions. It scored 95.65% on changes in one world and 96.36% in the other. It was not perfect: no board was right in every cell for all 24 steps.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| **Does it learn how sand moves?** | Change score at least 60%, right world | 95.65% | Met |
|  | Change score at least 60%, left world | 96.36% | Met |
|  | Right world, against separate cells | +63.94 ± 0.34 | Supported |
|  | Right world, against shuffled | +67.85 ± 0.46 | Supported |
|  | Right world, against nothing moves | +95.65 ± 0.47 | Supported |
| **Does it learn the right world's rules?** | Right world, right-world rules against left-world | +25.76 ± 0.39 | Supported |
|  | Left world, left-world rules against right-world | +26.49 ± 0.38 | Supported |

The change score counts only places where something moved, or was predicted to. 100% is perfect. Differences are percentage points averaged over 16 boards, ± one standard error. Supported means better by more than two standard errors.

[Summary](summary.json) · [Smoke](smoke.json) · [Review](review.json) · [Request](../../requests/072-falling-sand.md) · [Design](../../binary/SHARED.md)

## What to notice

- **It learned each world's own rules.** The two worlds differ only in which way blocked sand slides. Rules from the wrong world scored about 70%, against about 96% for the right ones.
- **Where the two worlds gave different results**, right-world rules got 94.10% of cells right in their own world and 5.90% in the other.
- **It held up over time.** On the last of 24 frames the change scores were still 93.57% and 94.74%.
- **It was good on every board.** The lowest scores were 92.38% in the right world and 95.12% in the left.
- **Small mistakes add up.** No board was exactly right throughout, and the amount of sand was off by 2.87% and 2.17% on average. Nothing in the learner forces it to keep the same amount of sand.
- **Cells must be read together.** Reading the nine nearby cells separately made every grain vanish, and it scored 31.71%.
- **The tables are small**, 154,878 bytes for each world.

## The test

The learner is a set of lookup tables. Each table looks at a fixed group of inputs, and stores whole-number votes for each answer based on how often that answer followed in training. Votes from all tables are added up and the highest total wins. The same code is used for digits in 070, text in 071 and sand in 072, but each task learns its own tables. People chose which inputs go together.

Here the input is a cell and its eight neighbors, and the answer is that cell's color in the next frame: empty, grain or wall. Sand falls when it can and slides diagonally when blocked. In one world it slides right, in the other left. The learner is never told these rules or which world it is in. It learns each world from 576 pairs of 16 × 16 pictures.

It then gets 16 new starting boards of 64 × 64 and predicts 24 frames, each from its own last prediction. All predictions are saved before the simulator runs the test boards.

| Method | What it uses |
|---|---|
| Right-world rules | Seven groups of nearby cells, learned in the right world |
| Left-world rules | The same groups, learned in the left world |
| Separate cells | Nine nearby cells, one at a time, learned in the right world |
| Shuffled | Same groups, learned from mixed-up answers |
| Nothing moves | Repeats the first frame |

## Scores

**Right world**

| | Change score | Change score, last frame | Changed cells right | All cells right | Average over three colors | Right where the worlds differ | Error in amount of sand | Boards fully right |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Right-world rules | 95.65% | 93.57% | 97.35% | 98.39% | 98.29% | 94.10% | 2.87% | 0 of 16 |
| Left-world rules | 69.89% | 72.62% | 81.82% | 87.87% | 88.93% | 4.69% | 2.17% | 0 of 16 |
| Separate cells | 31.71% | 31.59% | 50.00% | 63.03% | 46.85% | 50.00% | 100.00% | 0 of 16 |
| Shuffled | 27.80% | 27.99% | 49.41% | 56.28% | 33.30% | 49.38% | 99.72% | 0 of 16 |
| Nothing moves | 0.00% | 0.00% | 0.00% | 66.04% | 69.54% | 49.78% | 0.00% | 0 of 16 |

**Left world**

| | Change score | Change score, last frame | Changed cells right | All cells right | Average over three colors | Right where the worlds differ | Error in amount of sand | Boards fully right |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Right-world rules | 69.87% | 72.17% | 81.91% | 87.86% | 88.85% | 5.90% | 2.87% | 0 of 16 |
| Left-world rules | 96.36% | 94.74% | 97.81% | 98.68% | 98.62% | 95.31% | 2.17% | 0 of 16 |
| Separate cells | 31.69% | 31.62% | 50.00% | 63.03% | 46.85% | 50.00% | 100.00% | 0 of 16 |
| Shuffled | 27.80% | 28.02% | 49.45% | 56.30% | 33.32% | 49.54% | 99.72% | 0 of 16 |
| Nothing moves | 0.00% | 0.00% | 0.00% | 66.10% | 69.59% | 50.22% | 0.00% | 0 of 16 |

**Correct cells by color**

| | Empty | Grain | Wall |
|---|---:|---:|---:|
| Right world, right-world rules | 99.34% | 95.52% | 100.00% |
| Right world, left-world rules | 89.85% | 76.93% | 100.00% |
| Right world, separate cells | 100.00% | 0.00% | 40.56% |
| Right world, shuffled | 99.07% | 0.09% | 0.75% |
| Right world, nothing moves | 70.04% | 38.59% | 100.00% |
| Left world, right-world rules | 90.05% | 76.49% | 100.00% |
| Left world, left-world rules | 99.39% | 96.48% | 100.00% |
| Left world, separate cells | 100.00% | 0.00% | 40.56% |
| Left world, shuffled | 99.09% | 0.11% | 0.75% |
| Left world, nothing moves | 70.09% | 38.69% | 100.00% |

## Size and speed

| | Stored tables, bytes | Table rows | Learning, CPU | Learning, GPU | All predictions, CPU | All predictions, GPU |
|---|---:|---:|---:|---:|---:|---:|
| Right-world rules | 154,878 | 7,736 | 62.8 ms | 6.9 ms | 250.7 ms | 55.4 ms |
| Left-world rules | 154,878 | 7,736 | 59.4 ms | 5.3 ms | 247.2 ms | 53.0 ms |
| Separate cells | 670 | 27 | 48.7 ms | 5.7 ms | 183.6 ms | 48.5 ms |
| Shuffled | 154,878 | 7,736 | 59.9 ms | 5.2 ms | 169.5 ms | 52.6 ms |

Each time was measured once, so treat it as approximate. Board energy was unavailable, so there is no energy result.

## Run

| | |
|---|---|
| Status | complete |
| Reviewed code | `a9b531222386200ef1ef38e1552000eaaa9e6a4b` |
| Tests | All 27 passed, none skipped, including CUDA |
| Smoke check | 110,592 integer votes identical on CPU and GPU, reference digest matched, 46 s estimated for the full stage |
| CPU and GPU comparison | All 4 trained models were identical, and so were all 18,874,368 integer votes in the full run |
| Review | Recomputed the main comparisons and decisions from the saved counts. It did not repeat the training |
| Seeds | 17099800 for smoke, 17100000 for the full run |
| Versions | python 3.12.3, numpy 2.3.5, torch 2.16.0+cu132, cuda 13.2, NVIDIA GeForce RTX 4090 |
| Time | 1.62 s for the full stage, 9 s in all including tests and review |
| Peak memory | 38 MiB CUDA reserved, 951 MiB host |
| GPU sharing | This runner does not take the project's GPU lock itself. No other project job was running |

## Limits

- **The learner was told where to look.** The cell and its neighbors contain everything the sand rules need, and people chose that view. It did not discover it.
- Each world has one fixed rule. The learner did not have to work out which world it was in or change its mind.
- There are no actions and no control, only prediction.
- The larger boards were made by the same generator as the small ones.
- Separate cells and shuffled were trained only on the right world, so only their right-world scores are fair comparisons.
- It trained once, so the errors shown do not cover a different training set.
- The 60% limit was chosen for this study.
- No correction was made for multiple comparisons.
