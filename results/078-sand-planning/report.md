# 078 · Choose commands to move sand to a target

**Yes. Every required check passed.** For each new board the learner imagined all 16 command plans, then picked the one it predicted would put the most sand in a target area. It got 93% of the way from a random plan to the best possible plan, and beat the best single plan picked in hindsight.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| **Does it pick better plans?** | Gain over a random plan | +4.37 ± 0.29 grains | Supported |
|  | Gain over always pushing toward the target | +6.38 ± 0.49 grains | Supported |
|  | Gain over reading the commands backwards | +6.50 ± 0.45 grains | Supported |
|  | Share of the possible improvement, at least 60% | 93.0% | Met |
| **Are its plans right for each board?** | Gain over the same plans given to other boards, p at most 0.01 | +3.54 grains, p = 0.0001 | Met |
| **Is it better than one fixed plan?** | Gain over the best single plan, picked after seeing the results, no requirement | +1.83 ± 0.22 grains | Supported |

Gains are grains of sand in the target area at the end, averaged over 64 boards and both targets, ± one standard error. Supported means better by more than two standard errors, and adverse means worse by more than two.

[Summary](summary.json) · [Smoke](smoke.json) · [Review](review.json) · [Request](../../requests/078-sand-planning.md) · [Design](../../binary/SCALE-UP.md)

## What to notice

- **It plans using only its own forecasts.** It never saw the real result of any plan before choosing.
- **The best possible plan for each board** put in 81.05 grains on average. The learner's choice put in 80.72, against 76.35 for a random plan.
- **More choices helped.** Picking from 16 plans beat picking from 8, 4 or 2.
- **Its choices are specific to each board.** Giving its choices to other boards lost 3.54 grains.
- **It beat a strong simple rule, by a small margin.** The best single plan, chosen after seeing every result, scored 78.89. The learner beat it by 1.83 grains on average. This comparison was not computed by the runner. It is worked out from the published counts.
- **"Toward the target" was the worst plan.** It scored below random, and its opposite was the best single plan. The run does not show whether the label or the intuition behind it is wrong.

## The test

The learner is a set of lookup tables. Each table looks at some inputs together and stores whole-number votes for each answer, based on how often that answer followed in training. Votes are added up and the highest total wins. It is the same learner as in 070–075. This batch asks what happens when it gets more to work with.

Sand falls when it can and slides diagonally when blocked. A command at each step says whether it slides left or right. The learner trained on 256 boards of 64 × 64, seeing one step under each command. As in 075 it chose its own ten positions: the cell, its eight neighbors and the command.

On each of 64 new boards it tried all 16 plans of four commands, each held for six steps. That is 24 steps per plan, predicted from its own forecasts. It counted the grains it predicted in each of two target areas, on the left and right, and picked the best plan for each. All choices were fixed before the simulator ran the real futures.

## Scores

**Grains in the target at the end**, averaged over 64 boards and both targets

| Method | Grains |
|---|---:|
| Best possible plan for each board | 81.05 |
| Learned, choosing from 16 plans | 80.72 |
| Learned, choosing from 8 | 80.06 |
| Learned, choosing from 4 | 79.75 |
| Learned, choosing from 2 | 79.32 |
| Best single plan, picked after seeing the results | 78.89 |
| Same choices, given to other boards (average) | 77.18 |
| Random plan (average) | 76.35 |
| Always toward the target | 74.34 |
| Commands read backwards | 74.22 |

**Gain of 16 plans over smaller menus**

| Menu | Gain, grains | Outcome |
|---|---:|---|
| 2 plans | +1.40 ± 0.19 | Supported |
| 4 plans | +0.97 ± 0.19 | Supported |
| 8 plans | +0.66 ± 0.14 | Supported |

**Other measures.** It chose the best possible plan in 105 of 128 cases and missed the best by 0.33 grains on average. Its predicted grain counts were off by 0.82 grains per plan on average. In 9,999 shuffles of choices between boards, none did as well as the real assignment.

**Best single plans.** For the left target, plan 1111. For the right target, plan 0000. Each digit is one command, held for six steps. The plans labeled "always toward the target" were 0000 and 1111, the opposite of these, and they were the worst single plans for both targets.

## Size and speed

| | Stored bytes | Table rows | Learning, CPU | Learning, GPU | All predictions, CPU | All predictions, GPU |
|---|---:|---:|---:|---:|---:|---:|
| Sand model | 778,493 | 38,912 | 1,762.0 ms | 70.8 ms | 26,360.8 ms | 15,344.7 ms |

Choosing positions ran once on the CPU and took 0.13 s. That is not included above. Prediction time covers all 100,663,296 predicted cells. Each time was measured once, so treat it as approximate. Board energy was unavailable, so there is no energy result.

## Run

| | |
|---|---|
| Status | complete |
| Reviewed code | `12bb1ea87358a23682df3862cdaee7baac484ae1` |
| Tests | All 79 passed, 27 shared, 27 from 073–075 and 25 new, none skipped |
| Smoke check | 18,874,368 integer votes identical on CPU and GPU, reference digest matched, 99 s estimated for the full stage |
| CPU and GPU comparison | All 1 trained models were identical, and so were all 301,989,888 integer votes in the full run |
| Review | Recomputed the comparisons and decisions from the saved record. It did not repeat the training |
| Seeds | 17799800 for smoke, 17800000 for the full run |
| Versions | python 3.12.3, numpy 2.3.5, torch 2.16.0+cu132, cuda 13.2, NVIDIA GeForce RTX 4090 |
| Time | 53.16 s for the full stage, 67 s in all including tests and review |
| Peak memory | 464 MiB CUDA reserved, 1,678 MiB host |
| GPU lock | Held for the whole batch from outside the runner, which does not take it itself |

## Limits

- The targets, the 16 plans and the scoring were supplied. The learner only chose among them.
- It made one choice per board and never looked at the board again during the 24 steps.
- The gain over the best single plan is small, and was not a required check.
- This is one simple simulator with fixed rules.
- It trained once, so the errors shown do not cover a different training run.
- No neural network was compared.
- No correction was made for multiple comparisons.
