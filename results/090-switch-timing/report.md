# 090 · Can elapsed time predict material changes and improve eight-step forecasts?

**Partly. It predicted when changes would come, but the forecasts barely improved.** Learning from separate boards how long a material usually lasts made its change predictions clearly better. The board forecasts improved in blocks where a change happened and got worse in quiet ones. Two of four required checks failed, so the overall result is **not met**.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| **Does elapsed time predict changes better?** | Change-prediction Brier gain over the running per-board estimate (088) | +0.0378 ± 0.0028 | Supported |
|  | The same over the overall training rate | +0.0241 ± 0.0029 | Supported |
| **Does it improve the forecast where materials matter?** | Step-eight Brier gain over the running estimate | +0.0052 ± 0.0021 | Supported |
|  | The same over the overall training rate | +0.0025 ± 0.0020 | Inconclusive |
| **Does it beat committing to one future (missed in 088)?** | Step-eight Brier gain over one path | +0.0055 ± 0.0035 | Inconclusive |
| **Does it avoid harm in quiet blocks?** | Lower bound for accuracy change against one path, above −0.01 | +0.000 | Met |
| **Does it beat a fixed 20% risk?** | Step-eight Brier gain, separate | +0.0031 ± 0.0019 | Inconclusive |

Brier scores measure how far predicted probabilities are from what happened, from 0 (perfect) to 1. Gains are reductions, ± one standard error over 24 boards. Where materials matter means cells whose next state depends on the material. Supported means better by more than two standard errors, and adverse means worse by more than two.

[Summary](summary.json) · [Smoke](smoke.json) · [Review](review.json) · [Request](../../requests/090-switch-timing.md) · [Design](../../binary/CONTINUAL.md)

## What to notice

- **It discovered the waiting time on its own.** In training, no block that began within 8 steps of a change contained another one. So right after a change it gave a 0.8% chance of another, where 088's running estimate gave 22.7%. It was never told about the 16-step minimum.
- **Its risk tracked real changes.** Blocks that held a change got an average 29.6% chance, quiet blocks 15.0%.
- **The forecast gain was small and mostly inconclusive.** It was clearly better in blocks with a change, but worse than every other method in quiet ones. Overall it beat the running estimate by a hair and was too close to call against the rest.
- **Its best guess never changed.** Accuracy was identical for every method on every board. Only the probabilities moved.

## The test

The learner is a set of lookup tables. Each table looks at some inputs together and stores whole-number votes for each answer, based on how often that answer followed in training. Votes are added up and the highest total wins. It is the same learner as in 070–089.

This uses the same sand setup as 086 and 088: the 081 model rebuilt exactly, three familiar materials, 128 × 128 boards and three hidden changes per board, at least 16 steps apart. Sand is added and removed on a known schedule.

1. **Learn timing.** On 64 separate boards the learner watched every step, worked out the material from its own forecast errors and counted, for each eight-step block, whether a change happened. It grouped those counts by how long the material had lasted, in four-step bins. The table was then frozen.
2. **Forecast.** On 24 new boards it forecast each eight-step block across 17 possible futures, as in 088. The chance of a change in the block came from the frozen table, looked up by how long the current material had lasted.

| Method | Chance of a change in a block |
|---|---|
| Elapsed time | From the training table, by time since the last change |
| Running estimate (088) | From changes seen so far on this board |
| Overall training rate | From the same training boards, ignoring time |
| Fixed 20% | Always one in five |
| One path | Never changes |

## Scores

**Chance of a change given to each block**, average

| Method | Blocks with a change (72) | Quiet blocks (312) | Block right after a change (72) | Change-prediction Brier |
|---|---:|---:|---:|---:|
| **Elapsed time** | 29.6% | 15.0% | 0.8% | 0.1283 |
| Running estimate (088) | 15.8% | 19.8% | 22.7% | 0.1660 |
| Overall training rate | 18.8% | 18.8% | 18.8% | 0.1523 |
| Fixed 20% | 20.0% | 20.0% | 20.0% | 0.1525 |
| One path | 0.0% | 0.0% | 0.0% | 0.1875 |

No block right after a change contained another change, because changes were at least 16 steps apart.

**Brier score at step eight**, lower is better

| Method | Overall, where materials matter | Overall, all interior | Blocks with a change | Quiet blocks |
|---|---:|---:|---:|---:|
| **Elapsed time** | 0.0696 | 0.00304 | 0.3455 | 0.0156 |
| Running estimate (088) | 0.0748 | 0.00338 | 0.3933 | 0.0128 |
| Overall training rate | 0.0721 | 0.00325 | 0.3829 | 0.0115 |
| Fixed 20% | 0.0726 | 0.00325 | 0.3782 | 0.0130 |
| One path | 0.0750 | 0.00365 | 0.4613 | 0.0003 |

The last two columns are where materials matter. Accuracy was the same for every method on every board, because the stay path always kept the most weight.

**Gains of elapsed time**, Brier score, positive favors elapsed time

| Against | Overall | Outcome | Blocks with a change | Outcome | Quiet blocks | Outcome | All interior | Outcome |
|---|---:|---|---:|---|---:|---|---:|---|
| Running estimate (088) | +0.0052 ± 0.0021 | Supported | +0.0478 ± 0.0073 | Supported | −0.0028 ± 0.0013 | **Adverse** | +0.00034 ± 0.00005 | Supported |
| Overall training rate | +0.0025 ± 0.0020 | Inconclusive | +0.0374 ± 0.0061 | Supported | −0.0041 ± 0.0011 | **Adverse** | +0.00021 ± 0.00004 | Supported |
| Fixed 20% | +0.0031 ± 0.0019 | Inconclusive | +0.0328 ± 0.0057 | Supported | −0.0025 ± 0.0011 | **Adverse** | +0.00021 ± 0.00004 | Supported |
| One path | +0.0055 ± 0.0035 | Inconclusive | +0.1159 ± 0.0120 | Supported | −0.0153 ± 0.0010 | **Adverse** | +0.00061 ± 0.00008 | Supported |

**What it learned from 64 training boards.** Blocks counted by how long the material had lasted when the block began.

| Steps since last change | Quiet blocks | Blocks with a change | Chance given |
|---|---:|---:|---:|
| 0–3 | 167 | 0 | 0.6% |
| 4–7 | 89 | 0 | 1.1% |
| 8–11 | 161 | 6 | 4.1% |
| 12–15 | 69 | 15 | 18.0% |
| 16–19 | 113 | 36 | 24.0% |
| 20–23 | 40 | 22 | 34.3% |
| 24–27 | 66 | 37 | 35.2% |
| 28–31 | 24 | 8 | 24.3% |
| 32–35 | 44 | 20 | 30.4% |
| 36–39 | 15 | 5 | 24.0% |
| 40–43 | 22 | 18 | 42.2% |
| 44–47 | 7 | 6 | 38.9% |
| 48–51 | 8 | 8 | 42.9% |
| 52–55 | 3 | 3 | 36.4% |
| 56–59 | 3 | 4 | 41.7% |
| 60–63 | 1 | 1 | 28.6% |
| 64–67 | 0 | 3 | 50.0% |
| All, pooled | 832 | 192 | 18.8% |

The table takes 264 bytes. Every one of the 72 test changes was detected after the fact, with 0 false alarms.

## Size and speed

| | Stored bytes | Table rows | Learning, CPU | Learning, GPU | All predictions, CPU | All predictions, GPU |
|---|---:|---:|---:|---:|---:|---:|
| Sand model | 2,078,565 | 103,914 | 3,528.6 ms | 108.5 ms | 40.5 ms | 10.6 ms |

Imagining all futures took 5.27 s on the CPU and 1.55 s on the GPU. Watching each step took 1.82 s and 0.50 s. CPU and GPU agreed on all 405,798,912 training cells, 1,007,812,608 test cells and 94,371,840 endpoint probabilities. Choosing positions ran once on the CPU and took 0.14 s, which is not included above. Each time was measured once, so treat it as approximate. Board energy was unavailable, so there is no energy result.

## Run

| | |
|---|---|
| Status | complete |
| Reviewed code | `f68c5e453d742bd08db22b506843b8c66fc93565` |
| Tests | All 211 passed: 27 shared, 27 from 073–075, 25 from 076–078, 28 from 079–082, 20 from 083–084, 28 from 085–086, 27 from 087–089 and 29 new, none skipped |
| Smoke check | 531,441 integer votes identical on CPU and GPU, reference digest matched, 57 s estimated for the full stage |
| CPU and GPU comparison | The trained model was identical, and so were all 531,441 integer votes in the full run |
| Review | Recomputed the comparisons and decisions from the saved record. It did not repeat the training |
| Seeds | 18999800 for smoke, 19000000 for the full run |
| Versions | python 3.12.3, numpy 2.3.5, torch 2.16.0+cu132, cuda 13.2, NVIDIA GeForce RTX 4090 |
| Time | 18.20 s for the full stage, 34 s in all including tests and review |
| Peak memory | 764 MiB CUDA reserved, 1,326 MiB host |
| GPU lock | Held for the whole batch from outside the runner, which does not take it itself |

## Limits

- The training and test boards follow the same change schedule, so the timing transfers by design.
- The 17 possible futures were supplied, and two changes in one block are not covered.
- Only step eight of each block was scored.
- This is one simple simulator with fixed local rules.
- It trained once, so the errors shown do not cover a different training run.
- No neural network was compared.
- No correction was made for multiple comparisons.
