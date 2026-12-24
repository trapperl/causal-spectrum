# 092 · Can a world model remember two new laws when they return?

**Yes. All seven required checks passed.** In one long stream, two unfamiliar kinds of sand each appeared twice, between familiar ones. The learner made one table per new law. When each law came back, it recognised it after one step and reused the right table in all 48 returns.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| **Does it learn each new law the first time?** | Movement score at least 0.80, late in the first encounter | 0.990 | Met |
|  | Gain over picking a familiar material | +0.618 ± 0.003 | Supported |
| **Does it recall a law from memory?** | Movement score at least 0.80 on the second step of a return, predicted before any update | 0.988 | Met |
|  | Gain over picking a familiar material | +0.651 ± 0.001 | Supported |
|  | Gain over one overwritten slot | +0.654 ± 0.002 | Supported |
| **Is the normal forecast right on return?** | The same, for the ordinary forecast | 0.988 | Met |
|  | Gain over picking a familiar material | +0.651 ± 0.001 | Supported |
|  | Gain over one overwritten slot | +0.443 ± 0.034 | Supported |
| **Does it reuse the right table?** | At least 90% of 48 returns pick the original table after one step, unchanged since | 48 of 48 | Met |
| **Does it keep familiar materials right?** | Movement score at least 0.90 once settled | 1.000 | Met |
|  | Lower bound of gain over familiar selection above −0.01 | +0.000 | Met |
| **Does it avoid false alarms?** | New tables on at most 1% of familiar steps | 0.0% | Met |
| **Is there enough movement?** | At least 5% of cells moving | 24.8% | Met |

Averages are over 24 independent worlds, ± one standard error. Movement scores run from 0 to 1. Supported means better by more than two standard errors, and adverse means worse by more than two.

[Summary](summary.json) · [Smoke](smoke.json) · [Review](review.json) · [Request](../../requests/092-continual-recall.md) · [Design](../../binary/CONTINUAL.md)

## What to notice

- **Recall came from memory, not relearning.** On the second step of a return, before any update, the four-slot learner scored 0.988. A learner with one slot, which had overwritten the law, scored 0.334.
- **With one slot, it relearned every time.** It made 96 tables against 48 and did about twice the updates.
- **Familiar materials were unaffected**, scoring the same as the familiar-only selector once settled.
- **The first step of any change is still a surprise.** Everything scored about 0.32 on that step. Recognising a law after one step is not the same as expecting it.
- **Both new laws worked.** The diagonal law scored 0.984 on recall and the sideways law 0.992.

## The test

The learner is a set of lookup tables. Each table looks at some inputs together and stores whole-number votes for each answer, based on how often that answer followed in training. Votes are added up and the highest total wins. It is the same learner as in 070–089.

Each of 24 worlds runs 72 steps on one 128 × 128 board, with no resets and no hint of which material is in force. Familiar materials alternate with two unfamiliar ones, each appearing twice in random order:

| New law | How the sand moves |
|---|---|
| Diagonal | Slides diagonally in the pushed direction if free, otherwise stays put (as in 089) |
| Sideways | A new law, introduced in this study |

The learner uses the same slot memory and error thresholds as 091, with four slots. At each step it also makes a separate forecast for the next step, from whichever table fits best, before any counts are updated. That probe tests recall without any new learning.

| Comparison | Memory |
|---|---|
| Four slots | Up to four learned tables, oldest replaced first |
| One slot | The same learner with room for only one learned table |
| Familiar only | The three familiar tables, no learning |

## Scores

**Movement score by situation**, 0 to 1

| Situation | Transitions | **Four slots** | One slot, overwritten | Familiar materials only |
|---|---:|---:|---:|---:|
| First encounter, surprise step | 48 | 0.318 | 0.318 | 0.318 |
| First encounter, second step before any update | 48 | 0.341 | 0.341 | 0.342 |
| First encounter, later steps | 96 | 0.990 | 0.990 | 0.372 |
| Return, surprise step | 48 | 0.323 | 0.323 | 0.323 |
| Return, second step before any update | 48 | 0.988 | 0.334 | 0.337 |
|   Diagonal law only | 24 | 0.984 | 0.314 | 0.308 |
|   Sideways law only | 24 | 0.992 | 0.353 | 0.366 |
| Return, second step, ordinary forecast | 48 | 0.988 | 0.545 | 0.337 |
| Return, later steps | 96 | 0.989 | 0.990 | 0.358 |
| Familiar material, settled | 833 | 1.000 | 1.000 | 1.000 |
| All steps | 1,728 | 0.876 | 0.859 | 0.650 |

Each forecast starts from the real current board. On a surprise step nothing yet signals the change, so all methods score the same.

**Memory**

| | Four slots | One slot | Familiar only |
|---|---:|---:|---:|
| New tables made | 48 | 96 | 0 |
| Updates | 106 | 208 | 0 |
| Integer votes recomputed | 18,777,582 | 36,846,576 | 0 |
| Count bytes reserved, all boards | 136,048,896 | 34,012,224 | 0 |
| New tables made on a return | 0 | 48 | 0 |
| Returns that reused the original table untouched | 48 of 48 | 0 of 48 | — |

With one slot, each new law overwrote the last, so every return had to be learned again.

## Size and speed

| | Stored bytes | Table rows | Learning, CPU | Learning, GPU | All predictions, CPU | All predictions, GPU |
|---|---:|---:|---:|---:|---:|---:|
| 081 sand model | 2,078,565 | 103,914 | 3,594.3 ms | 109.2 ms | 40.9 ms | 10.5 ms |

Lookups for the four-slot learner took 1.12 s on the CPU and 0.63 s on the GPU, and updates 0.96 s and 0.10 s. CPU and GPU agreed on all 787,218,432 candidate cells, counts and update votes. Choosing positions ran once on the CPU and took 0.13 s, which is not included above. Each time was measured once, so treat it as approximate. Board energy was unavailable, so there is no energy result.

## Run

| | |
|---|---|
| Status | complete |
| Reviewed code | `f68c5e453d742bd08db22b506843b8c66fc93565` |
| Tests | All 211 passed: 27 shared, 27 from 073–075, 25 from 076–078, 28 from 079–082, 20 from 083–084, 28 from 085–086, 27 from 087–089 and 29 new, none skipped |
| Smoke check | 531,441 integer votes identical on CPU and GPU, reference digest matched, 53 s estimated for the full stage |
| CPU and GPU comparison | The trained model was identical, and so were all 531,441 integer votes in the full run |
| Review | Recomputed the comparisons and decisions from the saved record. It did not repeat the training |
| Seeds | 19199800 for smoke, 19200000 for the full run |
| Versions | python 3.12.3, numpy 2.3.5, torch 2.16.0+cu132, cuda 13.2, NVIDIA GeForce RTX 4090 |
| Time | 14.50 s for the full stage, 31 s in all including tests and review |
| Peak memory | 766 MiB CUDA reserved, 1,326 MiB host |
| GPU lock | Held for the whole batch from outside the runner, which does not take it itself |

## Limits

- People set the thresholds, the number of slots and the replacement rule.
- Four slots were enough for two new laws, so replacement was never tested under pressure.
- The whole board was visible without noise.
- This is one simple simulator with fixed local rules.
- It trained once, so the errors shown do not cover a different training run.
- No neural network was compared.
- No correction was made for multiple comparisons.
