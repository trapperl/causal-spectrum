# 093 · Can compact memory keep more unfamiliar rules under the same byte limit?

**Yes. All eight required checks passed.** Three new kinds of sand each appeared and later returned. Under a byte limit that only fits two full learned tables, a compact memory kept all three and reused the right one in all 72 returns, matching a memory that needs 2.6 times as many bytes.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| **Is the byte limit really tight?** | The two-slot full-count memory loses a rule before it returns, in all 24 worlds | 24 of 24 | Met |
| **Does it learn each new rule?** | Movement score at least 0.80, late in the first encounter | 0.957 | Met |
| **Does it recall a rule from memory?** | Movement score at least 0.80 on the second step of a return, before any update | 0.989 | Met |
|  | Gain over two full-count slots | +0.398 ± 0.031 | Supported |
|  | Gain over two compact slots | +0.398 ± 0.031 | Supported |
| **Is it as good as more memory?** | Lower bound against three full-count slots above −0.02 | +0.000 | Met |
| **Does it reuse the right table?** | At least 90% of 72 returns pick the original table, unchanged since | 72 of 72 | Met |
| **Is the normal forecast right on return?** | Movement score at least 0.80, ordinary second step | 0.989 | Met |
|  | Gain over two full-count slots | +0.197 ± 0.024 | Supported |
| **Does it keep familiar materials right?** | Movement score at least 0.90 once settled, and new tables on at most 1% of familiar steps | 1.000 and 0.0% | Met |
| **Is there enough movement?** | At least 5% of cells moving | 25.6% | Met |

Averages are over 24 independent worlds, ± one standard error. Movement scores run from 0 to 1. Supported means better by more than two standard errors, and adverse means worse by more than two.

[Summary](summary.json) · [Smoke](smoke.json) · [Review](review.json) · [Request](../../requests/093-memory-pressure.md) · [Design](../../binary/EXTEND.md)

## What to notice

- **The trick is dropping old counts.** A learned rule needs its counts only while it is still being learned. Compact memory keeps the finished table for older rules and recycles one set of counts, so three slots take 1,771,529 bytes against 3,129,655 for two full slots.
- **Two slots were not enough.** Both two-slot memories lost a rule before it came back, 42 times in all, and had to relearn it. Only 30 of 72 returns found their table intact.
- **Compact matched the larger memory.** Three compact slots scored the same as three full-count slots on recall, and kept 72 of 72 tables untouched, against 70 of 72. The full-count version sometimes kept refining an older table on a return, which compact memory cannot do.
- **The first step of a change is still a surprise** for every method, scoring about 0.37.

## The test

The learner is a set of lookup tables. Each table looks at some inputs together and stores whole-number votes for each answer, based on how often that answer followed in training. Votes are added up and the highest total wins. It is the same learner as in 070–092.

This extends 092. Each of 24 worlds runs 65 steps on one 128 × 128 board with no resets. Familiar materials alternate with three new rules, each introduced and later returning, in random order:

| New rule | How the sand moves |
|---|---|
| Diagonal | Slides diagonally in the pushed direction if free, otherwise stays put |
| Sideways | Moves sideways in the pushed direction if free |
| Upward | Moves straight up into free space |

All methods use the same error thresholds as 091 and 092 to decide when to start a new table, and replace the oldest table when full.

| Method | Slots | Can refine | Bytes kept per world |
|---|---:|---|---:|
| Compact, 3 slots | 3 | Newest table only | 1,771,529 |
| Full counts, 2 slots | 2 | Any | 3,129,655 |
| Compact, 2 slots | 2 | Newest table only | 1,712,479 |
| Full counts, 3 slots | 3 | Any | 4,605,881, over the limit |

The byte counts include the familiar tables and all slots, empty or not.

## Scores

**Memory and its cost per world**

| Method | Bytes kept per world | Within the limit | Returns reusing the original table | Tables made on a return | Tables replaced | Updates |
|---|---:|---|---:|---:|---:|---:|
| **Compact, 3 slots** | 1,771,529 | yes | 72 of 72 | 0 | 0 | 125 |
| Full counts, 2 slots | 3,129,655 | yes | 30 of 72 | 42 | 66 | 205 |
| Compact, 2 slots | 1,712,479 | yes | 30 of 72 | 42 | 66 | 204 |
| Full counts, 3 slots | 4,605,881 | no | 70 of 72 | 0 | 0 | 129 |

The limit is 3,129,655 bytes per world, what two full-count slots need. Compact memory keeps only the finished prediction table for older rules and one shared set of counts for the newest.

**Returns that reused the original table, by rule**, out of 24 each

| Method | Diagonal | Sideways | Upward |
|---|---:|---:|---:|
| **Compact, 3 slots** | 24 | 24 | 24 |
| Full counts, 2 slots | 6 | 10 | 14 |
| Compact, 2 slots | 6 | 10 | 14 |
| Full counts, 3 slots | 22 | 24 | 24 |

**Movement score by situation**, 0 to 1

| Situation | Transitions | **Compact, 3 slots** | Full counts, 2 slots | Compact, 2 slots | Full counts, 3 slots |
|---|---:|---:|---:|---:|---:|
| First encounter, later steps | 144 | 0.957 | 0.957 | 0.957 | 0.957 |
| Return, surprise step | 72 | 0.365 | 0.365 | 0.365 | 0.365 |
| Return, second step before any update | 72 | 0.989 | 0.591 | 0.591 | 0.989 |
|   Diagonal rule | 24 | 0.980 | 0.500 | 0.500 | 0.980 |
|   Sideways rule | 24 | 0.987 | 0.621 | 0.621 | 0.987 |
|   Upward rule | 24 | 0.999 | 0.771 | 0.771 | 0.999 |
| Return, second step, ordinary forecast | 72 | 0.989 | 0.792 | 0.792 | 0.989 |
| Return, later steps | 144 | 0.987 | 0.975 | 0.974 | 0.988 |
| Familiar material, settled | 679 | 1.000 | 1.000 | 1.000 | 1.000 |
| All steps | 1,560 | 0.823 | 0.811 | 0.811 | 0.823 |

The three per-rule rows split the second-step-before-update row. Each forecast starts from the real current board.

## Size and speed

| | Stored bytes | Table rows | Learning, CPU | Learning, GPU | All predictions, CPU | All predictions, GPU |
|---|---:|---:|---:|---:|---:|---:|
| 081 sand model | 2,078,565 | 103,914 | 3,507.0 ms | 110.4 ms | 39.9 ms | 10.6 ms |

Lookups for compact memory took 0.88 s on the CPU and 0.62 s on the GPU, and updates 1.14 s and 0.20 s. CPU and GPU agreed on all 1,115,947,008 candidate cells, counts and votes. Choosing positions ran once on the CPU and took 0.13 s, which is not included above. Each time was measured once, so treat it as approximate. Board energy was unavailable, so there is no energy result.

## Run

| | |
|---|---|
| Status | complete |
| Reviewed code | `994b9ef3a2d0b7d3deea3bf268f8a20a930988a8` |
| Tests | All 238 passed: 211 from earlier studies and 27 new, none skipped |
| Smoke check | 531,441 integer votes identical on CPU and GPU, reference digest matched, 63 s estimated for the full stage |
| CPU and GPU comparison | The trained model was identical, and so were all 531,441 integer votes in the full run |
| Review | Recomputed the comparisons and decisions from the saved record. It did not repeat the training |
| Seeds | 19299800 for smoke, 19300000 for the full run |
| Versions | python 3.12.3, numpy 2.3.5, torch 2.16.0+cu132, cuda 13.2, NVIDIA GeForce RTX 4090 |
| Time | 19.81 s for the full stage, 39 s in all including tests and review |
| Peak memory | 766 MiB CUDA reserved, 1,375 MiB host |
| GPU lock | Held for the whole batch from outside the runner, which does not take it itself |

## Limits

- People set the thresholds, the number of slots, the replacement order and the byte limit.
- Compact memory cannot go back and improve an older rule. That cost nothing here, because each rule was learned fully the first time.
- The whole board was visible without noise.
- This is one simple simulator with fixed local rules.
- It trained once, so the errors shown do not cover a different training run.
- No neural network was compared.
- No correction was made for multiple comparisons.
