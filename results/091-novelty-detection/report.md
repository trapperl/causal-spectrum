# 091 · Can the learner recognize that none of its familiar rules fits?

**Yes. All eight required checks passed.** Nobody told the learner when to learn. When an unfamiliar kind of sand appeared, it noticed after one step in all 24 cases, started a new table and learned the law. It never started a table by mistake on familiar materials.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| **Does it notice the new law?** | At least 90% detected within two observations | 100.0% | Met |
| **Does it avoid false alarms?** | At most 1% false new tables at familiar changes, and at other familiar steps | 0 of 72 and 0 of 696 | Met |
| **Does it avoid making duplicate tables?** | At most 10% of new-law episodes with a second table | 0% | Met |
| **Does it learn the new law?** | At least 80% right on new-law cells, last two steps | 99.5% | Met |
|  | Gain over the first step after the change | +99.50 ± 0.04 points | Supported |
| **Does it carry over to a new board?** | At least 80% right on new-law cells | 99.1% | Met |
|  | Gain over learning without the command | +21.55 ± 0.10 points | Supported |
|  | Gain over picking a familiar material | +99.09 ± 0.06 points | Supported |
| **Is movement right on the new board?** | Movement score at least 0.80 | 0.973 | Met |
|  | Gain over learning without the command | +0.390 ± 0.002 | Supported |
|  | Gain over picking a familiar material | +0.623 ± 0.002 | Supported |
| **Is there enough to score?** | At least 5% of cells moving and 5% new-law cells | 20.7% and 21.6% | Met |
| **Does it keep familiar materials intact?** | Lower bound of movement gain over familiar selection, familiar twin, above −0.01 | +0.000 | Met |

Averages are over 24 matched pairs of boards, ± one standard error. New-law cells are those where all three familiar materials would predict wrong. Supported means better by more than two standard errors, and adverse means worse by more than two.

[Summary](summary.json) · [Smoke](smoke.json) · [Review](review.json) · [Request](../../requests/091-novelty-detection.md) · [Design](../../binary/CONTINUAL.md)

## What to notice

- **One wrong step was enough.** On the step the new law appeared, its best familiar table got 24% of interior cells wrong. Familiar steps averaged a tiny fraction of a percent, so the two were easy to tell apart.
- **It learned as fast as in 089**, without being told when. It was 93.4% right on new-law cells after two observations and 99.3% after three.
- **The familiar twin was untouched.** Its forecasts on a new board were as good as picking a familiar material.
- **The command input mattered again.** Without it, the learner split the new law into two tables and reached only 78% on new-law cells.
- **The thresholds were set by people.** They were tuned on development runs before this one, and a new law that differs on only a few cells could slip past them.

## The test

The learner is a set of lookup tables. Each table looks at some inputs together and stores whole-number votes for each answer, based on how often that answer followed in training. Votes are added up and the highest total wins. It is the same learner as in 070–089.

Each of 24 pairs of twin boards gets the same start, commands and added sand for 32 steps, with three hidden material changes. The first two are to familiar materials. At the third, one twin, picked at random, gets the unfamiliar sand from 089: it slides diagonally in the pushed direction when free and otherwise stays put. The other twin gets a familiar material.

The learner keeps the three familiar tables and up to four empty slots. After each step it checks which table would have predicted best:

| Smallest error | What it does |
|---|---|
| 1% of cells or less | Uses that table |
| Above 1%, up to 5% | Uses it, and refines it if it is a learned table |
| Above 5% | Extends the current learned table if it has not seen this command, otherwise starts a new table |

It never sees the true material or when it changes. After 32 steps everything is frozen and each twin is tested on a fresh board under its final material.

## Scores

**After the new law appears.** Step 0 is the surprise, predicted before anything is known.

| Step | Cells moving | New-law cells right: **Learner** | Learner without the command | Best familiar material | Nothing moves | Movement score: **Learner** | Learner without the command | Best familiar material | Nothing moves |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 18.4% | 0.0% | 0.0% | 0.0% | 63.2% | 0.266 | 0.266 | 0.266 | 0.000 |
| 1 | 19.3% | 58.7% | 62.1% | 0.0% | 60.8% | 0.456 | 0.394 | 0.295 | 0.000 |
| 2 | 21.1% | 93.4% | 74.3% | 0.0% | 57.4% | 0.904 | 0.602 | 0.322 | 0.000 |
| 3 | 21.7% | 99.3% | 67.0% | 0.0% | 56.5% | 0.976 | 0.504 | 0.332 | 0.000 |

**New boards, everything frozen.** Four one-step forecasts each.

| Twin | New-law cells right: **Learner** | Learner without the command | Best familiar material | Nothing moves | Movement score: **Learner** | Learner without the command | Best familiar material | Nothing moves |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Met the new law | 99.1% | 77.5% | 0.0% | 59.2% | 0.973 | 0.584 | 0.350 | 0.000 |
| Stayed familiar | — | — | — | — | 1.000 | 1.000 | 1.000 | 0.000 |

**Memory.**

| | Learner | Without the command |
|---|---:|---:|
| New tables made, all 24 episodes | 24 | 48 |
| Episodes with a second table | 0% | 100% |
| Updates | 58 | 54 |
| Integer votes recomputed | 10,274,526 | 9,565,938 |
| Count bytes reserved, all boards | 272,097,792 | 272,097,792 |

The learner without the command made a second table in every episode, probably because, without the command, one direction's examples could not explain the other.

**Why the familiar materials score zero on new-law cells.** A cell counts as new-law only when all three familiar materials would get it wrong, so picking one of them is wrong there by definition. The learner without the command and the movement score over all cells are the fairer comparisons.

## Size and speed

| | Stored bytes | Table rows | Learning, CPU | Learning, GPU | All predictions, CPU | All predictions, GPU |
|---|---:|---:|---:|---:|---:|---:|
| 081 sand model | 2,078,565 | 103,914 | 3,526.1 ms | 110.6 ms | 40.5 ms | 10.1 ms |

Lookups for the learner took 0.58 s on the CPU and 0.14 s on the GPU, and updates 0.55 s and 0.04 s. CPU and GPU agreed on all 481,296,384 candidate cells, counts and update votes. Choosing positions ran once on the CPU and took 0.13 s, which is not included above. Each time was measured once, so treat it as approximate. Board energy was unavailable, so there is no energy result.

## Run

| | |
|---|---|
| Status | complete |
| Reviewed code | `f68c5e453d742bd08db22b506843b8c66fc93565` |
| Tests | All 211 passed: 27 shared, 27 from 073–075, 25 from 076–078, 28 from 079–082, 20 from 083–084, 28 from 085–086, 27 from 087–089 and 29 new, none skipped |
| Smoke check | 531,441 integer votes identical on CPU and GPU, reference digest matched, 47 s estimated for the full stage |
| CPU and GPU comparison | The trained model was identical, and so were all 531,441 integer votes in the full run |
| Review | Recomputed the comparisons and decisions from the saved record. It did not repeat the training |
| Seeds | 19099800 for smoke, 19100000 for the full run |
| Versions | python 3.12.3, numpy 2.3.5, torch 2.16.0+cu132, cuda 13.2, NVIDIA GeForce RTX 4090 |
| Time | 8.85 s for the full stage, 26 s in all including tests and review |
| Peak memory | 766 MiB CUDA reserved, 1,326 MiB host |
| GPU lock | Held for the whole batch from outside the runner, which does not take it itself |

## Limits

- People set the error thresholds, the number of slots and the replacement rule.
- Only one unfamiliar law was tested, and it was very different from the familiar ones.
- The whole board was visible without noise.
- This is one simple simulator with fixed local rules.
- It trained once, so the errors shown do not cover a different training run.
- No neural network was compared.
- No correction was made for multiple comparisons.
