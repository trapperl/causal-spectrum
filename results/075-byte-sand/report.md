# 075 · Follow changing commands for 32 steps

**Yes. Every required check passed.** Out of 257 positions, the learner found exactly the ten that matter: the cell, its eight neighbors and the command. One model then predicted 32 steps under changing commands, with a change score of 97.21%. It was slightly worse than using the same ten positions in a hand-made order.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| **Does it learn how sand moves?** | Change score at least 60% | 97.21% | Met |
|  | Gain over random positions | +73.32 ± 0.21 | Supported |
|  | Gain over nothing moves | +97.21 ± 0.13 | Supported |
| **Does it use the command?** | It chose to look at the command | yes | Met |
|  | At least 75% right where the two futures differ | 96.82% | Met |
|  | Gain there over not being told the command | +46.82 ± 0.18 | Supported |
| **Is it as good as the hand-made order?** | Change score, no requirement | −1.95 ± 0.14 | **Adverse** |
|  | Where the two futures differ, no requirement | −1.32 ± 0.23 | **Adverse** |

The change score counts only places that changed, or were predicted to. 100% is perfect. Gains are percentage points averaged over 32 starting boards, ± one standard error. Supported means better by more than two standard errors, and adverse means worse by more than two.

[Summary](summary.json) · [Smoke](smoke.json) · [Review](review.json) · [Request](../../requests/075-byte-sand.md) · [Design](../../binary/LAGS.md)

## What to notice

- **Nobody told it the picture was a grid.** It saw a flat list of bytes and worked out which ones were the cells above, below and beside each target.
- **It follows commands.** From the same start, two opposite plans lead to different futures. In the cells where they differ, it was right 96.82% of the time. Without the command, a model can only get 50%.
- **Order matters a little.** The learned and hand-made models use the same ten positions. The tables are built up in the order chosen, and the hand-made order scored 1.95 points higher.
- **It held up on every board.** The lowest change score was 95.78%.
- **It is still not exact.** None of the 64 paths was right in every cell, and the amount of sand was off by 2.20% on average.

## The test

The learner is a set of lookup tables. Each table looks at some inputs together and stores whole-number votes for each answer, based on how often that answer followed in training. Votes are added up and the highest total wins.

In 070–072 people chose which inputs to look at. **Here the learner chooses.** It starts with nothing and adds one input at a time, each time taking the one that best sorts the training examples by their answer. Each search looks at no more than 8,192 training examples. The tables are then built from all of them.

Sand falls when it can and slides diagonally when blocked. A command at each step says whether it slides left or right. The learner trained on 128 boards of 64 × 64, seeing one step under each command. It was not told the rules or the shape of the board.

It then got 32 new boards. Each was run under two opposite plans of 32 commands. The learner saw only the first frame and the commands, and used its own predictions from there on. All predictions were fixed before the simulator produced the real futures.

| Method | What it uses |
|---|---|
| Learned positions | Ten positions chosen by the learner |
| Hand-made order | The same ten positions, in an order chosen by a person |
| Not told the command | The learned positions without the command |
| Random positions | Random cells, with the command kept |
| Nothing moves | Repeats the first frame |

## Scores

| | Change score | Right where the futures differ | All cells right | Error in amount of sand | Paths fully right |
|---|---:|---:|---:|---:|---:|
| Learned positions | 97.21% | 96.82% | 99.13% | 2.20% | 0 of 64 |
| Hand-made order | 99.16% | 98.14% | 99.73% | 0.60% | 0 of 64 |
| Not told the command | 74.95% | 50.00% | 91.01% | 20.42% | 0 of 64 |
| Random positions | 23.89% | 45.73% | 54.95% | 99.52% | 0 of 64 |
| Nothing moves | 0.00% | 50.00% | 68.10% | 0.00% | 0 of 64 |

**Learned positions against each other method**

| Against | Change score | Outcome | Where the futures differ | Outcome |
|---|---:|---|---:|---|
| Hand-made order | −1.95 ± 0.14 | **Adverse** | −1.32 ± 0.23 | **Adverse** |
| Not told the command | +22.26 ± 0.47 | Supported | +46.82 ± 0.18 | Supported |
| Random positions | +73.32 ± 0.21 | Supported | +51.09 ± 0.18 | Supported |
| Nothing moves | +97.21 ± 0.13 | Supported | +46.82 ± 0.18 | Supported |

**Order in which positions were chosen**

| | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Learned | the cell itself | above | below | left | the command | above left | below left | right | above right | below right |
| Hand-made | the cell itself | above | below | the command | left | right | below left | below right | above right | above left |

## Size and speed

| | Stored bytes | Table rows | Learning, CPU | Learning, GPU | All predictions, CPU | All predictions, GPU |
|---|---:|---:|---:|---:|---:|---:|
| Learned positions | 678,693 | 33,922 | 811.1 ms | 43.8 ms | 2,284.8 ms | 652.2 ms |
| Hand-made order | 678,593 | 33,917 | 823.5 ms | 156.7 ms | 2,234.6 ms | 1,383.8 ms |
| Not told the command | 339,023 | 16,940 | 716.7 ms | 129.8 ms | 1,699.2 ms | 1,241.3 ms |
| Random positions | 947,973 | 47,386 | 754.5 ms | 21.7 ms | 1,844.7 ms | 859.6 ms |

Choosing positions ran on the CPU and took 0.13 s for one search. That is not included above. Each time was measured once, so treat it as approximate. Board energy was unavailable, so there is no energy result.

## Run

| | |
|---|---|
| Status | complete |
| Reviewed code | `cfde760518cada7b43892b2575b57b696c3087a3` |
| Tests | All 54 passed, 27 shared and 27 new, none skipped |
| Smoke check | 3,145,728 integer votes identical on CPU and GPU, reference digest matched, 61 s estimated for the full stage |
| CPU and GPU comparison | All 4 trained models were identical, and so were all 100,663,296 integer votes in the full run |
| Review | Recomputed the comparisons and decisions from the saved record. It did not repeat the training |
| Seeds | 17499800 for smoke, 17500000 for the full run |
| Versions | python 3.12.3, numpy 2.3.5, torch 2.16.0+cu132, cuda 13.2, NVIDIA GeForce RTX 4090 |
| Time | 18.85 s for the full stage, 29 s in all including tests and review |
| Peak memory | 252 MiB CUDA reserved, 1,376 MiB host |
| GPU lock | Held for the whole batch from outside the runner, which does not take it itself |

## Limits

- The candidate list was built around each target cell and included everything the rules need. People also chose to use ten positions.
- The commands were given. It did not plan or choose actions to reach a goal.
- The test boards came from the same generator and had the same size as the training boards.
- This is one simple simulator with fixed rules.
- It trained once, so the errors shown do not cover a different training run.
- No neural network was compared.
- No correction was made for multiple comparisons.
