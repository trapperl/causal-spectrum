# 137 · Where does a fifth observation help most?

**The learned ranking passed 8 of 14 checks.** In mixed groups it cut forecast errors by **3.19%** relative to the best simple ranking. Within families the gain was **0.11%**, too small to distinguish from zero by the preset rule. Keep the learned ranking as a candidate for mixed groups. The evidence falls short of adopting it across both settings.

[Protocol](protocol.md) · [Frozen code and practice run](https://github.com/trapperl/causal-spectrum/commit/e87555a05b37cfee3311d5ffec90c585fee4d9dc) · [Results](summary.json) · [Reference replay](audit.json) · [Previous model](../136-selector/model.json)

Every world starts with four observations. Only 8, 16 or 24 worlds in each group of 32 can receive a fifth, worth 144 new directions. [134](../134-adaptive/report.md) designed the proposed board and [135's fallback](../135-exceptions/report.md) filled in the missing directions. Only the choice of which worlds got the extra board changed. The [136](../136-selector/report.md) ranking was frozen throughout. Nobody choosing a world saw its family, fifth reply or future.

We measured wrong cells over 16 self-fed steps per world, including worlds left with four boards. Lower is better. Both settings use 128 independent blocks and give equal weight to the three budgets. The within-family comparison covers 24,576 worlds across six streams. The mixed comparison uses 4,096 other worlds.

## All required comparisons

Disagreement sums how far the table's estimates move when it combines the two directions at each site. Uncertainty measures the spread of each estimate. Influence weights uncertainty by when a mistake could change the future. Each score was summed either over all unknown directions or over the proposed board alone.

![The learner passes every mixed comparison and only the comparison with random spending within families](comparison.svg)

The learner averaged **774.24** errors within families and **758.16** in mixed groups. Positive differences below favor the learner. The uncertainty shown in the table is one paired standard error. To pass against a control, the mean saving had to reach 1% of that control's errors and exceed two paired standard errors.

| Alternative | Within families, errors saved ± SE | Reduction | Mixed, errors saved ± SE | Reduction |
|---|---:|---:|---:|---:|
| All unknowns, uncertainty | 2.98 ± 0.57 | 0.38% | 33.17 ± 1.76 | 4.19% |
| All unknowns, disagreement | 0.85 ± 0.52 | 0.11% | 24.96 ± 1.64 | 3.19% |
| All unknowns, influence | 1.74 ± 0.58 | 0.22% | 33.07 ± 1.73 | 4.18% |
| Proposed board, uncertainty | 2.31 ± 0.59 | 0.30% | 33.62 ± 1.68 | 4.25% |
| Proposed board, disagreement | 6.94 ± 0.55 | 0.89% | 27.49 ± 1.73 | 3.50% |
| Proposed board, influence | 1.80 ± 0.61 | 0.23% | 33.23 ± 1.66 | 4.20% |
| Expected random spending | 17.90 ± 0.52 | 2.26% | 37.48 ± 1.18 | 4.71% |

Within families five of six mathematical comparisons cleared the uncertainty check. None reached 1%. Disagreement over all unknowns missed both thresholds. It had the lowest mean error of the six mathematical rules in each pooled comparison.

## What changed when the budget moved?

Each row uses the same worlds for both rules. Perfect means every cell matched at every step.

| Group | Extra boards per 32 | Learned errors | Disagreement errors | Perfect with learner | Perfect with disagreement |
|---|---:|---:|---:|---:|---:|
| Within | 8 | 949.28 | 949.50 | 312 | 805 |
| Within | 16 | 770.95 | 772.00 | 669 | 1,265 |
| Within | 24 | 602.48 | 603.76 | 1,385 | 1,674 |
| Mixed | 8 | 938.09 | 955.01 | 39 | 240 |
| Mixed | 16 | 750.74 | 781.73 | 98 | 281 |
| Mixed | 24 | 585.63 | 612.60 | 263 | 297 |

**Fewer wrong cells came with fewer completely correct paths at every budget.** For example, at 16 in the mixed groups the learner saved 30.98 errors per world but lost 183 perfect paths on balance. The training target rewards the size of an error reduction. Finishing the last few mistakes earns little under that target.

### Where the boards went

The middle two columns use separate single-family cohorts, averaging the three budgets. The next column measures the mean gain if all those worlds get a fifth board instead of none. The last two columns count allocations at 16/32 in the **mixed** sample. Family names enter only after ranking.

| Family | Learned errors | Disagreement errors | Gain from fifth board | Learned picks | Disagreement picks |
|---|---:|---:|---:|---:|---:|
| Scattered | 976.64 | 969.54 | 479.16 | 6 | 330 |
| New shapes | 713.95 | 717.16 | 729.17 | 322 | 234 |
| Single | 392.41 | 397.36 | 707.47 | 189 | 560 |
| Patch | 643.82 | 647.88 | 776.46 | 490 | 193 |
| Familiar | 976.61 | 980.06 | 715.34 | 435 | 446 |
| Transfer | 941.99 | 938.54 | 768.77 | 606 | 285 |

The learner largely skipped scattered exceptions in mixed groups. An extra board helped less there on average. When all 32 worlds had scattered exceptions, the learner lost to disagreement. These descriptive comparisons suggest that differences between families matter. They cannot isolate the cause of the mixed gain. Across all 28,672 worlds an extra board helped 28,655 times and hurt 17 times.

## How much did a changed decision buy?

Let a world's gain be its four-board error minus its five-board error. At a fixed quota, a policy's cost is the four-board total minus the sum of its selected gains. Shared selections cancel when comparing two policies. Count one replacement for each selection unique to the learner, with one displaced choice on the other side. Across the three budgets a world can count more than once.

| Compared with disagreement | Replacements / slots | Net errors saved | Net saving per replacement |
|---|---:|---:|---:|
| Within families | 11,430 / 36,864 | 62,806 | 5.49 |
| Mixed | 2,496 / 6,144 | 306,658 | 122.86 |

This is a ratio of totals. The sampling unit remains the paired block. A second bound comes from picking the largest realized gains with hindsight under the same quotas. Within families that would lower random spending's 792.14 errors to 720.00. In mixed groups it would lower 795.64 to 714.26. The learner captured 24.8% and 46.1% of those respective margins. Hindsight sees a private future the learner cannot know.

## Verification and limits

The original CPU run took 167.39 seconds and peaked at 39.0 MiB resident memory on Linux x86-64 with Python 3.12.16 and NumPy 2.3.5. The reference replay took 393.92 seconds and reproduced the result digest exactly. Both used one thread for numerical libraries. Timings include simulation, scoring and overlapping CPU work. They do not measure the latency of an individual policy.

All 106 tests for 130 and 133–137 passed. The [reference path](protocol.md#reproduction) shares the generator and statistical code. A [separate arithmetic check](../../binary/check137.py) reconstructs both pooled decisions from saved totals, overlaps and paired moments without generating any worlds. Run the protocol commands and then these from the repository root.

~~~sh
python binary/check137.py
python binary/plot137.py | cmp - results/137-allocation/comparison.svg
~~~

These are controlled synthetic forecasts with a single fitted ranking. The next question is whether a reading helps because of what it reveals about the *other* direction at the same site. An equal amount of uncertainty can hide different amounts of information about that partner.
