# 088 · Do weighted future paths improve forecasts through hidden switches?

**No. One of five required checks failed.** Spreading probability over 17 possible futures helped a lot in the blocks where the material really changed. Over all blocks, where it matters, it was no better than committing to one future, because hedging cost almost as much in the far more common quiet blocks.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| **Is it better calibrated overall where materials matter?** | Brier gain over committing to one path | +0.0003 ± 0.0012 | Inconclusive |
|  | Brier gain over weighting all 17 paths equally | +0.2075 ± 0.0073 | Supported |
| **Does it help when the material changes mid-forecast?** | Brier gain over one path, blocks with a change | +0.0759 ± 0.0052 | Supported |
| **Does it help across the whole board?** | Brier gain over one path, all interior cells | +0.00025 ± 0.00004 | Supported |
| **Does it avoid harm when nothing changes?** | Lower bound for accuracy change against one path, quiet blocks, above −0.01 | +0.000 | Met |
| **Does updating the risk help?** | Brier gain over a fixed one-fifth risk, separate | −0.0019 ± 0.0005 | **Adverse** |
| **Do varied switch times help?** | Brier gain over switching only at step one, separate | +0.0011 ± 0.0002 | Supported |

The Brier score measures how far the predicted probabilities are from what happened, from 0 (perfect) to 1. Gains are reductions, ± one standard error over 24 boards. Where materials matter means cells whose next state depends on the material. Supported means better by more than two standard errors, and adverse means worse by more than two.

[Summary](summary.json) · [Smoke](smoke.json) · [Review](review.json) · [Request](../../requests/088-multiple-futures.md) · [Design](../../binary/ADAPT.md)

## What to notice

- **Its best guess never changed.** Its accuracy was identical to committing to one path on every board. Only the probabilities moved.
- **Hedging paid off when a change happened** and cost when it did not. In the 72 blocks with a change its Brier score fell from 0.504 to 0.428. In the 312 quiet blocks it rose from 0.0004 to 0.0125. Overall the two balanced out.
- **Updating the risk made it worse.** A fixed one-fifth chance of a change beat the updated estimate where it matters. With only 16 blocks per board the estimate is probably too noisy to help.
- **Varied switch times helped a little** over allowing a change only at step one.
- **Equal weights on all 17 paths did best in changed blocks** but far worse overall. It hedges too much when nothing changes.

## The test

The learner is a set of lookup tables. Each table looks at some inputs together and stores whole-number votes for each answer, based on how often that answer followed in training. Votes are added up and the highest total wins. It is the same learner as in 070–086.

This uses the sand setup from 086: the 081 model rebuilt exactly, 24 new 128 × 128 boards, three familiar materials and three hidden changes per board, at least 16 steps apart. Sand is added and removed on a fixed schedule known to the learner.

The board is forecast in 16 blocks of eight steps, all locked before seeing the outcome. For each block the learner imagines 17 futures. One keeps the current material. Each of the other 16 switches to one of the two other materials at one of the eight steps.

| Method | How the futures are weighted |
|---|---|
| Weighted paths | The chance of a change starts at one fifth and rises with each block on this board where a change was seen. It is split evenly over the 16 switching futures |
| One path (086) | Only the current material |
| Fixed one-fifth risk | As weighted, but the chance never updates |
| Switch only at step one | As weighted, but changes can only happen at the first step |
| All 17 paths equal | Each future gets the same weight |
| Unknown material | The most common answer across the three materials |

Each method gives a probability for every cell at step eight, scored against what happened.

## Scores

**Brier score at step eight**, lower is better. Accuracy is the share of cells where the most likely answer was right.

| Method | Overall, where materials matter | Overall, all interior | Blocks with a change, where materials matter | Quiet blocks, where materials matter | Accuracy overall, where materials matter | Accuracy, blocks with a change |
|---|---:|---:|---:|---:|---:|---:|
| **Weighted paths** | 0.0718 | 0.00328 | 0.4281 | 0.0125 | 92.8% | 49.6% |
| One path (086) | 0.0721 | 0.00353 | 0.5040 | 0.0004 | 92.8% | 49.6% |
| Fixed one-fifth risk | 0.0699 | 0.00313 | 0.4090 | 0.0134 | 92.8% | 49.6% |
| Switch only at step one | 0.0729 | 0.00347 | 0.4275 | 0.0136 | 92.8% | 49.6% |
| All 17 paths equal | 0.2793 | 0.00714 | 0.2169 | 0.2885 | 65.4% | 63.7% |
| Unknown material | 0.3215 | 0.01120 | 0.3738 | 0.3119 | 67.9% | 62.6% |

Blocks: 384 in all, 72 with a change and 312 without. Cells where materials matter: 86,127 overall.

**Gains of weighted paths**, Brier score, positive favors weighted

| Against | Overall, where materials matter | Outcome | Blocks with a change | Outcome | Quiet blocks | Outcome | All interior | Outcome |
|---|---:|---|---:|---|---:|---|---:|---|
| One path (086) | +0.0003 ± 0.0012 | Inconclusive | +0.0759 ± 0.0052 | Supported | −0.0121 ± 0.0008 | **Adverse** | +0.00025 ± 0.00004 | Supported |
| Fixed one-fifth risk | −0.0019 ± 0.0005 | **Adverse** | −0.0192 ± 0.0018 | **Adverse** | +0.0009 ± 0.0005 | Inconclusive | −0.00014 ± 0.00001 | **Adverse** |
| Switch only at step one | +0.0011 ± 0.0002 | Supported | −0.0006 ± 0.0016 | Inconclusive | +0.0011 ± 0.0001 | Supported | +0.00019 ± 0.00002 | Supported |
| All 17 paths equal | +0.2075 ± 0.0073 | Supported | −0.2112 ± 0.0140 | **Adverse** | +0.2760 ± 0.0092 | Supported | +0.00386 ± 0.00027 | Supported |
| Unknown material | +0.2497 ± 0.0048 | Supported | −0.0543 ± 0.0102 | **Adverse** | +0.2994 ± 0.0043 | Supported | +0.00792 ± 0.00035 | Supported |

**Memory.** Every one of the 72 changes was detected after the block it fell in, with 0 false alarms. The estimated chance of a change in a block averaged 18.6%. The starting guess was one fifth.

## Size and speed

| | Stored bytes | Table rows | Learning, CPU | Learning, GPU | All predictions, CPU | All predictions, GPU |
|---|---:|---:|---:|---:|---:|---:|
| Sand model | 2,078,565 | 103,914 | 3,482.0 ms | 109.6 ms | 41.2 ms | 10.4 ms |

Forecasts used one table of 177,147 bytes. Running all 1,007,812,608 forecast cells took 5.48 s on the CPU and 1.14 s on the GPU, and every cell matched. Choosing positions ran once on the CPU and took 0.14 s, which is not included above. Each time was measured once, so treat it as approximate. Board energy was unavailable, so there is no energy result.

## Run

| | |
|---|---|
| Status | complete |
| Reviewed code | `1be5d7ddc0e91e57e6970580bab61908a9abc929` |
| Tests | All 182 passed, 27 shared, 27 from 073–075, 25 from 076–078, 28 from 079–082, 20 from 083–084, 28 from 085–086 and 27 new, none skipped |
| Smoke check | 531,441 integer votes identical on CPU and GPU, reference digest matched, 45 s estimated for the full stage |
| CPU and GPU comparison | The trained model was identical, and so were all 531,441 integer votes in the full run |
| Review | Recomputed the comparisons and decisions from the saved record. It did not repeat the training |
| Seeds | 18799800 for smoke, 18800000 for the full run |
| Versions | python 3.12.3, numpy 2.3.5, torch 2.16.0+cu132, cuda 13.2, NVIDIA GeForce RTX 4090 |
| Time | 12.99 s for the full stage, 27 s in all including tests and review |
| Peak memory | 764 MiB CUDA reserved, 1,325 MiB host |
| GPU lock | Held for the whole batch from outside the runner, which does not take it itself |

## Limits

- The 17 futures were supplied. Two changes in one block are not covered, although none happened here.
- With three materials and a whole visible board, changes were always detected after the fact.
- Only step eight of each block was scored.
- This is one simple simulator with fixed local rules.
- It trained once, so the errors shown do not cover a different training run.
- No neural network was compared.
- No correction was made for multiple comparisons.
