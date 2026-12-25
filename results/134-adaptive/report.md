# 134 · Choosing when to use influence

**Passed all six primary checks.** On 8,192 fresh familiar worlds the adaptive rule kept every one of the uncertainty baseline's **1,501 perfect forecasts** and reduced its total cell errors by **2.37%**. Against always weighting by influence, it gained **68 perfect paths** and reduced errors by **0.18%**. On 8,192 transfer worlds it always chose influence, matching [133's rule](../133-influence/report.md) exactly. None of the three strategies produced a perfect transfer forecast.

[Protocol](protocol.md) · [Frozen code and pilot](https://github.com/trapperl/causal-spectrum/commit/0068ad8a66ed72d516aa9228149bda9d28db034b) · [Score](summary.json) · [Replay](audit.json) · [CPU timings](cost.json)

## What changed

After four calibration observations, compare the horizontal and vertical signs at every site where both are known. They might always match, always be opposites or vary from site to site.

* With at least 16 such sites and unanimous evidence for one relationship, measure uncertain directions using [130's rule](../130-forest/report.md).
* Otherwise, simulate 32 possible futures and weight uncertainty by how early a mistake could affect the forecast, using 133's rule.

This [switch](../../binary/adapt134.py) uses the same public evidence that 130 already used for completing a map. We supplied the switch and kept the learned 5,724-byte integer table, solver and forecast graph fixed. Each policy received exactly 144 new readings from one additional board. Each forecast used a private start and commands and fed its own predictions back for 16 steps.

## What the paired test found

The error measure counts wrong cells across all 16 boards, out of 9,216 per world. A perfect path is correct on every cell at every step. All comparisons use the same fresh worlds within each stream.

| Policy | Familiar errors per world | Familiar perfect paths | Transfer errors per world | Transfer perfect paths |
|---|---:|---:|---:|---:|
| Uncertainty only (U) | 644.70 | 1,501 | 579.84 | 0 |
| Always use influence (C) | 630.58 | 1,433 | 569.74 | 0 |
| **Adaptive (A)** | **629.44** | **1,501** | **569.74** | **0** |

Positive gains favor adaptive. Error gains are incorrect cells avoided per world. Perfect-path gains are percentage points. Each uncertainty is one paired standard error. A win means fewer errors or a newly perfect path, depending on the row.

| Required comparison | Gain ± SE | Wins / ties / losses | Requirement |
|---|---:|---:|---|
| Familiar errors vs U | +15.263 ± 0.968 | 3,460 / 2,269 / 2,463 | Above two SE |
| Transfer errors vs U | +10.094 ± 1.029 | 4,008 / 858 / 3,326 | Above two SE |
| Familiar errors vs C | +1.136 ± 0.303 | 284 / 7,701 / 207 | No increase |
| Transfer errors vs C | 0 ± 0 | 0 / 8,192 / 0 | No increase |
| Familiar perfect paths vs C | +0.830 ± 0.226 | 206 / 7,848 / 138 | Above two SE |
| Familiar perfect paths vs U | 0 ± 0 | 0 / 8,192 / 0 | No decrease |

The decline in error relative to U was 125,032 cells on familiar worlds and 82,686 cells on transfer, or 2.37% and 1.74%. The three checks allowing a tie compare these sample totals. They do not establish population equivalence.

The historical deficit in 133 was 100 paths. On the new worlds C fell behind U by 68. Adaptive recovered that entire net difference. Versus C, **206 paths became perfect and 138 stopped being perfect**. Versus U, the same 1,501 paths were perfect under both strategies.

## Why the switch worked here

| True relationship, available to the scorer | Worlds | A chose U | A chose C | U errors | C errors | A errors |
|---|---:|---:|---:|---:|---:|---:|
| Constant across the board | 2,075 | 2,075 | 0 | 30.42 | 34.90 | 30.42 |
| Smoothly varying | 6,117 | 0 | 6,117 | 853.08 | 832.64 | 832.64 |
| Irregular transfer regions | 8,192 | 0 | 8,192 | 579.84 | 569.74 | 569.74 |

In these samples every globally paired world had unanimous evidence and every varying world had a contradiction. The fewest paired sites in any main world was 80. These data test the value of unanimity but tell us little about whether 16 is a good minimum. All perfect main paths came from the constant group. The rule chose the stronger strategy on average in each group, with no access to its true label.

Assigning U to 2,075 familiar worlds at random would give **634.15 mean errors and 1,450.2 perfect paths in expectation**. Adaptive achieved 629.44 and 1,501. This calculation averages over every assignment of that size. On transfer there was only one assignment because all worlds used C.

The [133 result](../133-influence/report.md#when-the-gain-appears) about map accuracy also held here. Relative to U, adaptive left more directions wrong on average (25.53 vs 24.58 familiar and 20.47 vs 19.27 transfer) while reducing long-run forecast errors.

## Stress test · one exceptional site

The main experiments use large regions. In a separate 2,048 worlds we reversed the vertical direction at exactly one random site in an otherwise globally paired world. Detecting that exception from the two commands requires observing both directions at that site.

![Two practice worlds where unanimous initial readings hide one exception](coverage.svg)

The [illustration](../../binary/plot134.py) uses practice batch 0, worlds 0 and 2. The crosses show the scorer's private information. Both examples led the model to choose U.

For either command a site has a 1/4 chance of appearing on one board. Two independent boards cover it with probability 1 − (3/4)² = 7/16. Initial coverage under both commands has probability (7/16)² = **49/256**, or 19.14%. We expected 392 detections. We observed **389**.

* The rule used U in the remaining **1,659 worlds (81.0%)**, even though every world had an exception.
* The extra adaptive observation exposed 272 further exceptions. In all, 661 were revealed and 1,387 remained unpaired.
* In the 272 cases with a newly revealed contradiction, adaptive averaged 272.68 errors, compared with 72.47 where the exception stayed unpaired. A contradiction disables the table's global inference. These cases differ in which sites the solver selected, so the difference cannot show that learning a fact caused the extra errors.

| Single-exception worlds | Errors per world | Perfect paths |
|---|---:|---:|
| Uncertainty only | 120.47 | 334 |
| Always use influence | 115.44 | 334 |
| Adaptive | 118.77 | 336 |

Adaptive saved 1.70 ± 0.78 errors relative to U. It averaged 3.33 ± 1.99 **more** errors than C, a difference within two paired standard errors. The stress test was secondary. It shows why unanimity cannot certify a global law when exceptions are sparse.

## Cost on one CPU

On the familiar stream A skipped all 32 imagined futures on 2,075 worlds, saving 66,400 simulations (25.3%) compared with C. It saved none on transfer. The paired experiment still generated the draws needed by its controls.

[Separate timings](cost.json) used 64 single-world practice cases per group after two warmups, with rotating policy order. These medians cover observation decoding, planning including any imagined paths, completion and forecasting. They exclude real world generation, simulator replies, RNG setup, scoring and model loading.

| Practice group | U median | C median | A median |
|---|---:|---:|---:|
| Global | 7.13 ms | 11.43 ms | 7.44 ms |
| Smooth regional | 7.29 ms | 11.36 ms | 11.78 ms |

Across paired runs, median A time divided by C time was 0.68 on global cases and 1.05 on regional cases. This is a small timing sample on a single host. Each adaptive choice and forecast endpoint matched its selected control.

## Verification and limits

The run used one visible CPU on an AMD EPYC 9V74 host, Linux x86-64, Python 3.12.16 and NumPy 2.3.5. All 13 tests for 134 and all 39 regression tests for 130 and 133 passed. The scored run took 97.7 seconds and peaked at 46.5 MiB of process memory. Selection and prediction used integer and Boolean operations. Generation and statistical reporting used floating point. There was no GPU work.

The reference replay took 92.0 seconds. It selected the control questions using 130's table evidence and scored all 18,432 worlds with the unpacked graph. All decisions, scores and digests matched. The replay shares the generator and controls. See the [reproduction commands](protocol.md#reproduce). Regenerate the figure with `python binary/plot134.py` from the repository root.

Result SHA-256 `218f9bd3d44cdd020e48fe364958ef6c7de25d71ef0d265851e60a50837018c1`

The standard errors describe variation across worlds for one fitted table. The broad regional patterns were easy to distinguish from global alignment, while the single-exception diagnostic showed the limits of the same evidence. A next study could test whether keeping the global relationship as a default with local exceptions helps when a contradiction appears. It would need to check that the model can still recognize broad regional changes.
