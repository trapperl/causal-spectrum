# 138 · What a measurement reveals about a second direction

**The new model reduced mean error but passed only 6 of 10 adoption checks.** It saved **0.496%** against the original learned ranking within families and **0.253%** in mixed groups. Both improvements cleared two paired standard errors. Both fell short of the 1% target. The simpler mathematical rule also deserves a closer look. Used on its own, it had lower mean error than the new model in five of the six individual families.

[Protocol and derivation](protocol.md) · [Frozen models, code and practice](https://github.com/trapperl/causal-spectrum/commit/7c9e13a682947fef37e115a4193f8fa3fcabba8a) · [Model](model.json) · [Results](summary.json) · [Training replay](train-audit.json) · [Test replay](audit.json)

## One reading can answer two questions

A site has a direction for each of two commands. Suppose both look equally likely to be positive or negative. Measuring one removes half an expected mistake. If the directions are independent, that is all we gain at this site. If they always match or always oppose one another, the reading also resolves the other direction. The gain doubles even though the measured direction had the same uncertainty.

The [integer calculation](../../binary/value138.py) compares the best guess of the other direction before observing a reply with the best guess for each possible reply. Sum this expected reduction over the 144 proposed readings. Add the expected errors removed on the measured directions themselves to obtain the joint score. This freezes the current local evidence. A real observation can also change nearby predictions and the decision to use a global rule.

We kept the [136](../136-selector/report.md) training examples, target and tree algorithm fixed. The first 14 inputs reproduced the original ranking model exactly. **Direct fit** added just the expected gain on measured signs. **Augmented** added that input plus the partner gain and joint score. These two additional inputs are tested together. Both fits predict how many incorrect forecast cells a fifth observation will prevent.

![Two competing fifth boards in practice. The augmented model selects a board with fewer expected direct corrections but more partner corrections, saving 14 additional errors in this group.](example.svg)

This [practice illustration](../../binary/plot138.py) uses zero-based row numbers from mixed group 1. Both fits had 16 boards to spend and agreed on 15 recipients. The augmented model moved row 21 ahead of row 5. Row 21 offered fewer expected direct corrections, but its estimated gain on the other directions more than compensated. The realized improvement of 14 cells belongs to this example alone. The tree fits also use the original inputs.

## Fresh results

We tested 28,672 worlds disjoint from [137](../137-allocation/report.md). Each group of 32 could spend 8, 16 or 24 observations. The model saw four calibration boards and could design its proposed fifth board before ranking. Every policy used the same [134 questions](../134-adaptive/report.md) and [135 fallback](../135-exceptions/report.md). The score sums incorrect cells over all 16 self-fed steps, up to 9,216 per world, then averages over worlds and budgets. Lower is better.

| Ranking | Within families | Mixed groups |
|---|---:|---:|
| **Augmented** | **766.39** | **757.02** |
| Direct fit | 768.42 | 757.49 |
| Original 136 learner | 770.21 | 758.94 |
| Disagreement across all unknowns | 772.18 | 785.94 |
| Direct score alone | 769.02 | 774.27 |
| Joint score alone | 767.36 | 767.35 |
| Expected random spending | 789.64 | 798.01 |
| Best possible with hindsight | 717.33 | 717.02 |

### Required comparisons

The gain is the control's error minus the augmented model's error, with one paired standard error. Each setting has 128 independent blocks. Each comparison required a gain greater than twice its standard error. Comparisons with 136 and disagreement also required at least a 1% reduction.

| Setting | Control | Errors saved ± SE | Reduction | Two SE | 1% |
|---|---|---:|---:|---|---|
| Within | Direct fit | 2.031 ± 0.247 | 0.264% | Pass | — |
| Within | Original 136 | 3.820 ± 0.311 | 0.496% | Pass | Miss |
| Within | Disagreement | 5.785 ± 0.524 | 0.749% | Pass | Miss |
| Mixed | Direct fit | 0.470 ± 0.521 | 0.062% | Miss | — |
| Mixed | Original 136 | 1.924 ± 0.663 | 0.253% | Pass | Miss |
| Mixed | Disagreement | 28.919 ± 1.621 | 3.680% | Pass | Pass |

The additional partner features helped the fitted ranking most clearly within families. Their incremental effect in mixed groups was inconclusive. **Used without the trees**, joint saved 1.667 ± 0.216 errors over direct within families and 6.918 ± 0.697 in mixed groups. This diagnostic supports the value of considering both signs even when no extra model is trained.

### How much depends on the family mix?

| Single-family groups | Original 136 | Augmented | Joint alone | Joint error minus augmented ± SE |
|---|---:|---:|---:|---:|
| Scattered | 979.57 | 973.42 | 968.43 | −4.99 ± 0.84 |
| New shapes | 707.94 | 705.77 | 703.02 | −2.75 ± 0.57 |
| Single exception | 389.91 | 382.46 | 382.17 | −0.29 ± 0.48 |
| Patch | 631.13 | 630.79 | 630.12 | −0.67 ± 0.47 |
| Familiar | 970.13 | 966.87 | 985.27 | +18.40 ± 1.80 |
| Transfer | 942.60 | 939.06 | 935.12 | −3.93 ± 1.05 |

The new fit had a lower point estimate than 136 in all six streams. Against the joint score alone, **the pooled advantage came from familiar worlds**. The single-exception and patch differences were small relative to their uncertainty.

A [post-score calculation](../../binary/balance138.py) shows how sensitive the comparison is. Holding the other five families equally common, let p be the fraction of whole groups from the familiar stream. The observed mean advantage of augmented over joint becomes

$$
18.4004p - 2.5249(1-p) \quad \text{errors per world}.
$$

The fitted line crosses zero at **12.07%**. The experiment gave familiar groups one sixth of the weight. This reweights existing group averages. It does not predict what happens when families compete for the same budget *inside* a group. In the separate mixed test the augmented ranking beat joint by 10.33 ± 1.00 errors per world. The crossing is descriptive and cannot serve as a validated switching threshold.

### Perfect forecasts and budget

Each count below is out of 24,576 worlds within families or 4,096 in mixed groups. A perfect forecast must match every cell at every step.

| Group | Boards per 32 | Augmented errors | 136 errors | Perfect augmented | Perfect 136 | Perfect disagreement |
|---|---:|---:|---:|---:|---:|---:|
| Within | 8 | 941.89 | 944.87 | 321 | 343 | 835 |
| Within | 16 | 763.19 | 766.99 | 696 | 709 | 1,311 |
| Within | 24 | 594.10 | 598.78 | 1,339 | 1,474 | 1,714 |
| Mixed | 8 | 941.53 | 940.88 | 35 | 34 | 230 |
| Mixed | 16 | 750.40 | 751.45 | 99 | 96 | 283 |
| Mixed | 24 | 579.12 | 584.49 | 233 | 268 | 299 |

The group averages conceal a small loss against 136 at the tightest mixed budget. Disagreement still produced more perfect forecasts at every quota. Reducing total mistakes and finishing a nearly correct forecast remain different objectives.

## Cost and reproducibility

Training on the original 8,192 worlds reproduced the 136 ask trees and both target totals before fitting the two extensions. The 32-tree augmented ranking occupies 3,270 bytes of compact JSON versus 3,128 for the original and 3,282 for direct fit. These sizes exclude feature names, the base table, program and workspace. The new features use fixed-point integers. Synthetic generation and statistical reporting still use floating point.

Training took 76.78 seconds with 38.6 MiB peak resident memory. The training replay took 191.73 seconds. Testing took 73.14 seconds with four CPU workers. The largest worker peak during testing was 34.3 MiB. This excludes the other workers and parent. The test replay took 327.61 seconds. The model and test digests matched exactly. These are wall times on Linux x86-64 with Python 3.12.16 and NumPy 2.3.5, including overlapping CPU work. They are unsuitable for comparing individual policy latency.

### What the ranking itself costs

On an AMD EPYC 9V74 80-Core Processor, the [practice benchmark](cost.json) timed only the choice of recipients, given the four-board readings and proposed boards. It ran each rule in every timing position on 14 practice groups of 32, checking all three quotas against the full evaluator. We took the median of four process CPU times for each group and then the median across groups.

| Ranking | CPU milliseconds per 32 worlds |
|---|---:|
| Disagreement | 4.730 |
| Original 136 | 10.565 |
| Joint score alone | 5.827 |
| Augmented | 15.972 |

The median paired difference between augmented and 136 was +6.243 ms per group. The measurement includes feature construction, model evaluation where applicable and stable ranking. It excludes loading, proposing boards, obtaining replies and forecasting. It measures CPU time in this implementation, with no claim about consumer hardware or end-to-end latency.

### Verification

All 19 new tests passed. The [replay commands](protocol.md#data-and-verification) describe the shared components. These commands check the primary arithmetic from saved totals and squared differences, reproduce the reweighting, rebuild the practice figure and repeat the timing. Run them from the repository root.

~~~sh
python binary/balance138.py
python binary/plot138.py | cmp - results/138-value/example.svg
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python binary/cost138.py
~~~

## Next test

Keep both the joint score and the augmented fit as candidates. On new groups, test whether a model can choose between them from the distribution of public evidence across the group. Start with the fraction of worlds in which both commands show a unanimous relationship. Compare with each fixed ranking using the same quotas, include mixtures never used for fitting and track perfect forecasts explicitly. Family labels and private futures must remain unavailable to the chooser.
