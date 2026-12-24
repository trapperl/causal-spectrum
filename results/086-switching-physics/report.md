# 086 · Can a frozen world model adapt after an unannounced change?

**Yes. All six required checks passed.** The material changed three times on each board without warning. After each change the learner made one wrong forecast, compared it with what happened, and switched to the right material for the next step. It never switched by mistake.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| **Does it notice a change after one step?** | At least 90% of 72 changes identified on the next step | 100.0% | Met |
| **Does it stay put when nothing changes?** | At most 1% false changes on unchanged twins | 0.0% | Met |
| **Does the sand keep moving?** | At least 5% of cells moving in the last quarter | 25.1% | Met |
| **Is it right again after a change?** | At least 90% right where the materials differ, after the surprise step | 100.0% | Met |
|  | Gain over keeping the first material | +48.26 ± 4.17 points | Supported |
|  | Gain over not knowing the material | +30.55 ± 1.14 points | Supported |
| **Is step-by-step movement right?** | Movement score at least 0.90, surprise steps included | 0.999 | Met |
|  | Gain over keeping the first material | +0.017 ± 0.003 | Supported |
|  | Gain over not knowing the material | +0.016 ± 0.002 | Supported |
| **Do eight-step forecasts hold?** | Movement score at least 0.80 on the last step | 0.981 | Met |
|  | Gain over keeping the first material | +0.048 ± 0.005 | Supported |
|  | Gain over not knowing the material | +0.043 ± 0.001 | Supported |

Averages are over 24 starting boards, ± one standard error. Movement scores run from 0 to 1. Supported means better by more than two standard errors, and adverse means worse by more than two.

[Summary](summary.json) · [Smoke](smoke.json) · [Review](review.json) · [Request](../../requests/086-switching-physics.md) · [Design](../../binary/EXPAND.md)

## What to notice

- **Recovery took exactly one step, every time.** All 72 changes were caught on the first step after them. Before that, no method can know, and the updating forecast scored 35.6% where materials differ on those steps.
- **Once updated, it matched being told.** From one step after a change, it was as good as the forecast given the true material.
- **Keeping the first material fell apart over time.** Where materials differ it was right 53.1% of the time well after a change, against 100.0% for the updating forecast.
- **Eight-step forecasts suffer when a change falls inside them.** In those blocks the updating forecast was right only 49.6% where materials differ, worse than not knowing the material at 62.3%. It commits to one material for all eight steps. Blocks without a change were nearly perfect.
- **Identifying the material was easy.** With only three familiar materials and a whole board to compare, a single step was always enough.

## The test

The learner is a set of lookup tables. Each table looks at some inputs together and stores whole-number votes for each answer, based on how often that answer followed in training. Votes are added up and the highest total wins. It is the same learner as in 070–084.

The 081 model was rebuilt exactly and never changed. It learned from 128 boards of 64 × 64 under three named materials: blocked grains slide with the command, slide against it, or only fall straight down. Its answers for every possible input were stored in one table.

Each of 24 new 128 × 128 boards had a warm-up step to identify the first material. Then it split into two twins that got the same random commands and added sand:

| Twin | Material |
|---|---|
| Changing | Switches three times at hidden, random steps, at least 16 steps apart |
| Unchanged | Stays the same for all 128 steps |

At each step the learner forecast the next board under its current guess. After seeing the real board it kept whichever material would have fit best. The change schedule was never visible to it. Separately, every eight steps it made a forecast eight steps ahead without corrections.

| Comparison | What it uses |
|---|---|
| Updating | The material that fit the last step |
| First material kept | The material from the warm-up step, never updated |
| Unknown | The most common answer across the three materials |
| Told the material | The true material, for reference only |

Sand is added at the top and removed at the bottom on a fixed schedule known to the learner. Those rows and the walls are left out of the scores.

## Scores

**Step by step, by time since the last change.** Each step is forecast from the real current board.

| When | Steps | Right where materials differ: Updating | First material kept | Unknown | Told the material | Movement score: Updating | First material kept | Unknown | Told the material |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Before the first change | 936 | 99.9% | 99.9% | 66.3% | 99.9% | 1.000 | 1.000 | 0.983 | 1.000 |
| The step a change happens | 72 | 35.6% | 44.9% | 61.7% | 100.0% | 0.944 | 0.953 | 0.967 | 1.000 |
| One step after | 72 | 100.0% | 45.1% | 62.1% | 100.0% | 1.000 | 0.962 | 0.973 | 1.000 |
| Two or three steps after | 144 | 100.0% | 46.6% | 63.4% | 100.0% | 1.000 | 0.974 | 0.981 | 1.000 |
| Four or more steps after | 1,848 | 100.0% | 53.1% | 70.1% | 100.0% | 1.000 | 0.976 | 0.985 | 1.000 |
| Unchanged twins, all steps | 3,072 | 99.9% | 99.9% | 65.7% | 99.9% | 1.000 | 1.000 | 0.955 | 1.000 |

Steps are summed over boards. On unchanged twins, the updating and first-material forecasts are the same.

**Eight-step forecasts**, scored on the last step only, from the board at the start of the block

| Blocks | Count | Right where materials differ: Updating | First material kept | Unknown | Told the material | Movement score: Updating | First material kept | Unknown | Told the material |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| All | 384 | 92.9% | 76.0% | 67.4% | 93.3% | 0.981 | 0.933 | 0.937 | 0.983 |
| No change inside the block | 312 | 99.9% | 78.7% | 68.2% | 99.9% | 1.000 | 0.944 | 0.946 | 1.000 |
| A change inside the block | 72 | 49.6% | 57.0% | 62.3% | 52.9% | 0.904 | 0.886 | 0.902 | 0.914 |

"Told the material" gets the material in force when the block starts, so it also misses changes inside the block.

**Each kind of change**

| From | To | Changes | Boards | Right on the next step | Right where materials differ, at the change | One step later |
|---|---|---:|---:|---:|---:|---:|
| Normal | Reversed | 13 | 11 | 13 of 13 | 14.3% | 100.0% |
| Normal | Vertical only | 13 | 12 | 13 of 13 | 44.1% | 100.0% |
| Reversed | Normal | 10 | 10 | 10 of 10 | 16.8% | 100.0% |
| Reversed | Vertical only | 10 | 10 | 10 of 10 | 41.0% | 100.0% |
| Vertical only | Normal | 16 | 13 | 16 of 16 | 37.8% | 100.0% |
| Vertical only | Reversed | 10 | 9 | 10 of 10 | 38.0% | 100.0% |

Every change was caught after exactly one observed step. No change was missed and there were no false alarms on changing or unchanged boards. The very first material, seen during the warm-up step, was identified correctly on all 24 boards.

## Size and speed

| | Stored bytes | Table rows | Learning, CPU | Learning, GPU | All predictions, CPU | All predictions, GPU |
|---|---:|---:|---:|---:|---:|---:|
| Sand model | 2,078,565 | 103,914 | 3,645.1 ms | 109.7 ms | 40.2 ms | 10.3 ms |

Forecasts used one table of 177,147 bytes. Predictions above cover filling that table. Running all 454,164,480 forecast cells took 1.43 s on the CPU and 0.35 s on the GPU, and every cell matched. Choosing positions ran once on the CPU and took 0.14 s, which is not included above. Each time was measured once, so treat it as approximate. Board energy was unavailable, so there is no energy result.

## Run

| | |
|---|---|
| Status | complete |
| Reviewed code | `dc056b93f3f879fd122eed01771405b27d1f69bc` |
| Tests | All 155 passed, 27 shared, 27 from 073–075, 25 from 076–078, 28 from 079–082, 20 from 083–084 and 28 new, none skipped |
| Smoke check | 531,441 integer votes identical on CPU and GPU, reference digest matched, 44 s estimated for the full stage |
| CPU and GPU comparison | The trained model was identical, and so were all 531,441 integer votes in the full run |
| Review | Recomputed the comparisons and decisions from the saved record. It did not repeat the training |
| Seeds | 18599800 for smoke, 18600000 for the full run |
| Versions | python 3.12.3, numpy 2.3.5, torch 2.16.0+cu132, cuda 13.2, NVIDIA GeForce RTX 4090 |
| Time | 8.90 s for the full stage, 21 s in all including tests and review |
| Peak memory | 764 MiB CUDA reserved, 1,324 MiB host |
| GPU lock | Held for the whole batch from outside the runner, which does not take it itself |

## Limits

- Only the three trained materials were used. A material it had never seen was not tested.
- People supplied the schedule of added sand, the conversion to wider boards and the rule of keeping the best-fitting material.
- Changes were abrupt and the whole board was visible without noise.
- This is one simple simulator with fixed local rules.
- It trained once, so the errors shown do not cover a different training run.
- No neural network was compared.
- No correction was made for multiple comparisons.
