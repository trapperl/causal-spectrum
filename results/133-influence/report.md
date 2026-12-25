# 133 · Which direction mistakes matter most?

**Passed all four primary comparisons.** With the same 144 new readings, weighting uncertainty by predicted influence reduced 16-step forecast errors by **1.87% on familiar worlds and 1.71% on transfer worlds**. The model got more directions wrong on both streams. It also produced 100 fewer perfect familiar forecasts. The improvement came from smaller errors over longer forecasts on worlds with regional variation.

[Protocol](protocol.md) · [Frozen code and pilot](https://github.com/trapperl/causal-spectrum/commit/28187f2f3b335308ddc5f552aebc75e42345a7e3) · [Score](summary.json) · [Reference replay](audit.json) · [CPU timing](cost.json)

## One more observation

After four calibration boards the [130 integer model](../130-forest/report.md) estimates the direction a grain will move at each site under each command. The baseline spends its next observation on the most uncertain directions it can read together. The new rule also estimates **how soon getting a direction wrong could change a board**.

For each world the model simulated 32 independent futures on its current map. A direction matters when its command is active, its site is occupied and at least one landing starts empty. Reversing it then changes whether a free landing fills, even during a collision. [See the worked example](pivotal.svg). A direction that first matters on step 1 gets 16 points for that simulation, one that first matters on step 16 gets one, and one that never matters gets zero. The total is T. The combined priority is uncertainty U times T.

Every strategy used the same placement solver, readout, fitted 5,724-byte table and forecast graph. Each committed before seeing any new reply. The real start and commands were hidden from selection. We counted wrong cells across 16 self-fed boards, out of 9,216 per world. Lower is better.

## Primary results

Each row compares the same 8,192 worlds. Gain is control minus combined in errors per world, with one paired standard error. Wins favor combined. Shuffling reassigns the time scores among eligible sites in each line while keeping uncertainty fixed.

| Stream | Control | Control mean | Combined mean | Gain ± SE | Reduction | Wins / ties / losses |
|---|---|---:|---:|---:|---:|---:|
| Familiar | Uncertainty | 653.51 | 641.31 | 12.19 ± 1.01 | 1.87% | 3,620 / 1,710 / 2,862 |
| Familiar | Shuffled | 664.84 | 641.31 | 23.53 ± 1.17 | 3.54% | 3,938 / 1,591 / 2,663 |
| Transfer | Uncertainty | 578.03 | 568.16 | 9.87 ± 1.01 | 1.71% | 4,046 / 828 / 3,318 |
| Transfer | Shuffled | 589.91 | 568.16 | 21.75 ± 1.20 | 3.69% | 4,531 / 391 / 3,270 |

All four gains exceeded two paired standard errors and cleared the separate 1% size check. Against uncertainty the totals fell by 99,894 and 80,820 incorrect cells. Combined shared an average of 116.0 and 130.9 of the 144 readings with uncertainty. The two strategies chose exactly the same readings on zero familiar worlds and one transfer world.

## When the gain appears

Combined did worse on steps 1 and 2 and better on each step from 3 to 16, comparing sample means. **Cumulative** errors first fell below baseline at step 4 on familiar worlds and step 5 on transfer. The forecast became more accurate over time relative to baseline even as errors grew in both forecasts.

| Measure | Familiar U | Familiar U × T | Transfer U | Transfer U × T |
|---|---:|---:|---:|---:|
| Wrong directions per map | 24.66 | 25.77 | 19.31 | 20.50 |
| Wrong cells at step 1 | 6.56 | 6.82 | 5.09 | 5.38 |
| Wrong cells at step 16 | 61.01 | 59.85 | 58.05 | 56.98 |
| Perfect maps | 1,337 | 1,191 | 0 | 0 |
| Perfect 16-step paths | 1,436 | 1,336 | 0 | 1 |

The familiar stream contains two distinct cases. The split uses the true relationship between the commands and is available only to the scorer.

| Relationship | Worlds | U | U × T | Errors avoided ± SE |
|---|---:|---:|---:|---:|
| Globally constant | 1,971 | 29.69 | 36.16 | **−6.47 ± 1.15** |
| Smoothly varying | 6,221 | 851.15 | 833.04 | **+18.11 ± 1.27** |
| Transfer, irregular regions | 8,192 | 578.03 | 568.16 | **+9.87 ± 1.01** |

Combined lost 209 perfect familiar forecasts and gained 109. All of those changes came from the globally constant group. On those worlds the relationship between horizontal and vertical directions is the same everywhere. Neither strategy produced a perfect path in the smooth group. A method chosen for exact recovery would face a different decision from one chosen for mean error.

## Forcing one mistake

Before receiving the extra reply, pick two unmeasured directions on the same axis with equal **estimated** uncertainty. Within their matched group choose the lowest and highest T. The scorer then flips just one of those directions at a time in an otherwise true map and runs the same private forecast. Each of the 16,384 pairs had at least four candidates and distinct time scores.

![How one wrong direction affects each subsequent board](damage.svg)

| Stream | Low T errors | High T errors | High minus low ± SE | Ever diverged, low / high |
|---|---:|---:|---:|---:|
| Familiar | 24.76 | 58.85 | 34.09 ± 0.68 | 42.7% / 87.9% |
| Transfer | 23.33 | 59.57 | 36.24 ± 0.68 | 40.7% / 87.8% |

The high-score flip cost **2.38× and 2.55×** as many wrong cells on average. Much of that contrast comes from whether the mistake ever affects the board. Among paths that diverged, low and high means were 58.0 and 66.9 on familiar worlds, 57.3 and 67.8 on transfer. Those conditional groups contain different worlds. All 32,768 forced flips matched the [first-divergence proof](protocol.md#one-direction-two-possible-landings), including paths that stayed exact.

This intervention forces a wrong direction. A real observation can change estimates at many neighboring sites, and many mistakes can interact. The single-flip ratio therefore cannot be read as the expected benefit of buying a whole board.

## How errors spread

For diagnostics only, predict one step at a time from the true previous board. The direct count is the total errors under that reset. Propagated errors appear only in the self-fed forecast. Canceled errors appear only in the reset prediction. The exact cell identity is **self-fed = direct + propagated − canceled**. The following means are rounded.

| Stream and policy | Direct | Propagated | Canceled | Self-fed |
|---|---:|---:|---:|---:|
| Familiar U | 113.37 | 570.95 | 30.81 | 653.51 |
| Familiar U × T | 106.68 | 563.23 | 28.61 | 641.31 |
| Transfer U | 90.44 | 511.16 | 23.58 | 578.03 |
| Transfer U × T | 85.41 | 504.78 | 22.03 | 568.16 |

Both direct and propagated errors fell. Some of the gain was offset by fewer cancellations. Wrong sites remained clustered. Relative to uniform placement of the same number of distinct wrong sites per world, the adjacent-pair ratio changed from 2.65 to 2.58 and from 3.94 to 3.76. The raw number of adjacent wrong pairs rose slightly on both streams. These counts describe cell differences, without assigning them to particular grain tracks.

## Other ways to prioritize a direction

F counts visits and P counts pivotal uses, including repeats. These secondary comparisons were fixed before scoring. Positive values favor the alternative over uncertainty alone.

| Alternative | Familiar mean | Gain ± SE | Transfer mean | Gain ± SE |
|---|---:|---:|---:|---:|
| F | 942.24 | −288.74 ± 2.67 | 877.79 | −299.76 ± 2.62 |
| P | 953.09 | −299.59 ± 2.69 | 885.76 | −307.73 ± 2.62 |
| T | 979.14 | −325.63 ± 2.73 | 910.55 | −332.53 ± 2.65 |
| U × F | 639.74 | +13.76 ± 1.29 | 572.44 | +5.59 ± 1.36 |
| U × P | 640.21 | +13.29 ± 1.29 | 571.70 | +6.33 ± 1.35 |
| T breaks U ties | 653.20 | +0.31 ± 0.17 | 577.86 | +0.17 ± 0.18 |

Using influence alone was costly. Breaking uncertainty ties alone gave inconclusive gains. U × F and U × P both had slightly lower familiar means than U × T, within two paired standard errors. On transfer U × T beat them by 4.27 ± 1.09 and 3.54 ± 1.06 errors. There is little evidence for a unique best formula across both streams.

## CPU cost and verification

The scored run took 149.5 seconds across both streams. Peak process memory was 97.1 MiB. This includes all nine strategies, two forced flips, scoring, question checks and diagnostics. The machine exposed one CPU to the process and reported an AMD EPYC 9V74. The environment used Linux x86-64, Python 3.12.16 and NumPy 2.3.5 with one NumPy thread. No GPU was used.

A [separate timing check](../../binary/cost133.py) after scoring ran one policy at a time on 130 stress practice inputs. It included reading the observations, selecting a board, completing the map and forecasting 16 steps. Combined also paid for drawing and simulating its 32 imagined futures. Timings exclude real world generation, simulator replies, scoring and model loading.

| Worlds per batch | Timed pairs | U median | U × T median | Median paired slowdown |
|---|---:|---:|---:|---:|
| 1 | 64 | 7.49 ms | 12.08 ms | 1.59× |
| 32 | 12 | 48.34 ms | 84.02 ms | 1.84× |

Each row used two warm-up pairs and alternating order. The ratio is the median of paired ratios. The modest forecast improvement costs substantial extra CPU time at this implementation speed. These are measurements on this host, with no direct comparison to the 4090.

All 19 tests for 133 and 20 regression tests for 130 passed. The full reference audit regenerated the same worlds and decisions and replaced packed forecast scoring with the original unpacked graph. It matched all results and the digest in 198.9 seconds. It shares the generator, selector and metric definitions. This checks consistency on the original worlds.

Result SHA-256 `ea3761667db054bee97aa1e442b620319165fc9235421082837fbe33b267dbb1`

Run the [verification commands](protocol.md#reproduce) from the repository root. The chart and additional timing check can be regenerated separately. Timings will vary.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python binary/plot133.py results/133-influence/summary.json | cmp - results/133-influence/damage.svg
python binary/cost133.py
~~~

## Limits and next question

The integer model, motion graph, board solver and influence formula were supplied. The selection and forecast logic used bits and integers. World generation and statistical reporting used floating point. The paired standard errors measure world variation for this one table. The secondary contrasts have no multiplicity correction. The result demonstrates a reversal between map accuracy and forecast quality within an integer model. Whether it explains the neural results in [132](../132-cross/report.md) remains open.

A next CPU test could keep pure uncertainty when at least 16 observed pairings agree unanimously, the existing signal used by [130's table](../../binary/table130.py). Otherwise use U × T. This decision can be made before the extra observation. Test on fresh worlds with both perfect paths and total forecast errors as explicit criteria. The true group labels used for the breakdown above must stay hidden.
