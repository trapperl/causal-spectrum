# 130 · Letting neighboring grains touch improved the forecast

**Passed all four primary comparisons.** With one extra observation, the full forest rule reduced errors across 16 steps by **16.0% on familiar worlds and 19.1% on new regions** relative to the single-parity rule used in 129. Permitting readable adjacent grains also improved on the intermediate rule that permits both parities but forbids neighbors.

[Fixed protocol](protocol.md) · [Proof and integer model](math.md) · [Frozen code and pilot](https://github.com/trapperl/causal-spectrum/commit/89543be0076f7147264f52d945bcad85e779ebe1) · [Scores](summary.json) · [Fitted model](model.u16)

Each policy measured exactly **144 previously unknown directions** with one command. The three main policies shared the same estimates before the question and the same decoder afterward. The experiment changed which placements were allowed. It ran on CPU without access to the GPU models from 129.

## Forecast errors

Each entry is the average number of incorrectly predicted cells across all 16 boards, out of 9,216 per world. Lower is better. Each stream contains 8,192 fresh worlds. A trajectory counts as perfect only if every cell agrees at every step.

| Placement | Familiar errors | Transfer errors | Familiar perfect paths | Transfer perfect paths |
|---|---:|---:|---:|---:|
| All odd or all even per line | 771.19 | 717.10 | 250 | 1 |
| Mixed parity, no neighbors | 707.58 | 653.72 | 580 | 2 |
| **Full readable forest** | **647.77** | **579.84** | **1,472** | **2** |

| Stream and comparison | Errors avoided ± paired SE | Reduction | Forest wins | Ties | Forest losses |
|---|---:|---:|---:|---:|---:|
| Familiar vs parity | 123.42 ± 1.76 | 16.0% | 6,348 | 276 | 1,568 |
| Familiar vs separated | 59.82 ± 1.45 | 8.5% | 5,249 | 639 | 2,304 |
| Transfer vs parity | 137.26 ± 1.85 | 19.1% | 6,538 | 27 | 1,627 |
| Transfer vs separated | 73.89 ± 1.55 | 11.3% | 5,719 | 58 | 2,415 |

All four gains exceeded twice the paired standard error. These are unadjusted comparisons across worlds under one fitted model. The optimizer exactly maximizes an uncertainty score. It can still pick a worse board for a particular world.

## What changed in the question

![A worked line where adjacent sites are safe to read](line.svg)

The full rule admits 103,816 of the 134,596 possible six-grain placements on a 24-cell line before excluding previously observed directions. Only 1,848 have a single parity. With the full rule, an average of 22.25 of 24 familiar lines and 23.13 of 24 transfer lines used both parities. No false reading or inconsistent reply was found.

The full optimizer picked the vertical command in 7,119 familiar and 8,188 transfer worlds. Both commands are available but their hidden fields differ in construction. **Holding the axis fixed** to vertical still reduced errors from 775.67 to 649.99 on familiar worlds and from 717.25 to 579.79 on transfer. The latter result was indistinguishable from letting the full rule choose its axis. Most of the improvement came from where the grains were put.

## Where the model still fails

On the full forest board, only 24.57 of 1,152 directions per familiar world and 19.28 per transfer world were wrong on average. That corresponds to 97.87% and 98.33% direction accuracy. High average accuracy coexisted with frequent trajectory errors.

A [post-score replay](diagnostic.json) broke out the hidden relation between commands, which the learner never receives. It kept the original questions, decoder and test cases. The group totals reproduce the original forest scores.

| True relation | Worlds | Mean wrong directions | Mean forecast errors | First error on step one | Perfect 16-step paths |
|---|---:|---:|---:|---:|---:|
| Global, familiar | 2,054 | 0.85 | 28.19 | 183 | 1,472 |
| Smooth regions, familiar | 6,138 | 32.50 | 855.10 | 5,880 | 0 |
| Voronoi regions, transfer | 8,192 | 19.28 | 579.84 | 6,996 | 2 |

**All 1,472 perfect familiar paths came from the global subset.** The full direction map was exactly right on 1,370 global cases and zero regional cases. Both perfect transfer paths were possible despite an imperfect map. The learner made a first-step mistake in 95.8% of smooth regional worlds and 85.4% of transfer worlds. There is substantial room to improve the inferred map before addressing long-horizon error propagation.

## What the decoder contributed

Hold the forest question fixed and vary only how the unmeasured directions are filled. The coupled decoder combines the local estimates for each command with an estimate of whether the two directions agree. These comparisons use the same answer, with the question originally chosen by the coupled model.

| Completion on the forest reply | Familiar errors | Transfer errors |
|---|---:|---:|
| Neighbor vote | 1,200.55 | 1,141.90 |
| Learned tables for each command separately | 1,148.36 | 1,087.08 |
| Coupled tables | **647.77** | **579.84** |

The separate 129 practice policy, using its own vote to choose and complete the board, scored 1,251.77 and 1,214.92 errors. The coupled decoder on that same vote-selected question scored 827.82 and 766.26. Neither comparison uses any 129 trained weights.

## Resource use and verification

The fitted [table file](model.u16) contains **5,724 bytes**. That excludes the program, class index, working arrays and graph. Learning, selecting observations, completing maps and executing forecasts use integers or Booleans. The synthetic generator and reporting also use floating point.

One CPU run in this workspace used Python 3.12.16 and NumPy 2.3.5 on Linux x86-64 with one OpenBLAS and OpenMP thread. Fitting on 8,192 worlds took 5.90 seconds. All ten arms on both streams took another 103.44 seconds. Peak process RSS was 78.2 MiB.

The [separate CPU timing](cost.json) measured the forest learner alone on practice cases, excluding world generation, the environment's replies and scoring. Median time to process four observations, choose one question, complete the map after the answer and forecast 16 steps was 8.25 ms at batch size one. Batches of 64 reached 979 worlds/s. Peak process RSS in this timing run was 37.0 MiB. This is a workspace CPU measurement without a matched GPU or transformer timing.

All 20 study tests passed. An independent enumeration recovered all 6,644,224 legal line assignments. The full audit refitted the model and reproduced the model bytes, transcripts, forecasts, scores and decisions. The [protocol](protocol.md) lists the replay commands. For the two supplemental checks run the following from the project root.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python binary/diagnose130.py | cmp - results/130-forest/diagnostic.json
python binary/cost130.py results/130-forest/model.u16
~~~

## Next question

Can the learner estimate where the command relation changes using only the observed pairs? On fresh worlds, keep the budget fixed and compare the present local tables with a spatial estimate of the pairing field. Report global and varying cases separately, including first-step failures, complete paths, computation and memory. The forest optimizer can also be tested with 129's frozen neural probabilities once those weights are available on the training machine.
