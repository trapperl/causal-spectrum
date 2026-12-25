# 138 · What does one direction teach us about the other?

[137](../137-allocation/report.md) found a 3.19% gain over all-sign disagreement on mixed cohorts but only 0.11% within families. It also found fewer perfect paths. This CPU study asks whether two directions with equal uncertainty can have different value because reading one may reveal its partner.

## What changes

Keep the [136 training worlds](../../binary/world136.py), target, integer tree algorithm, [134 board proposal](../../binary/adapt134.py), [135 fallback](../../binary/decide136.py) and [137 budgets and scoring](../137-allocation/protocol.md). Each world gets four initial boards. The rankers see a proposed fifth board with one command and 144 new signs. All masks are locked before any fifth reply. Use one stable order per group of 32 for quotas 8, 16 and 24. The world type, scored future, hidden map and reply are unavailable for ranking.

Use the four nonnegative integer masses of [table 130](../../binary/table130.py) with the current fallback's relationship estimate. A row is the sign to be read, a column its partner. Each mass multiplies the evidence for that row, column and their XOR. For example, given positive sign estimates a, b and disagreement estimate d on a scale Q = 4,096, the mass for row 0 and column 1 is (Q − a)b d. All four masses sum to Z. Let r and c denote their row and column totals.

* **Direct** estimates how many sign mistakes the reading corrects on its own. The score is min(r₀, r₁) / Z.
* **Joint** adds the reduction in mistakes on the partner. Before reading, predicting the more likely column costs min(c₀, c₁) / Z. After reading, each row gets its own prediction. Its contribution to the expected remaining cost is the smaller entry in that row divided by Z.

Thus the [joint score](../../binary/value138.py) is

$$
J = \frac{\min(r_0,r_1)+\min(c_0,c_1)-\sum_i \min(m_{i0},m_{i1})}{Z}.
$$

If both signs are fair and independent, the direct and joint scores are both ½. If they always agree or always disagree, the direct score is still ½ while the joint score is 1. A known partner contributes nothing. The partner gain is nonnegative because a predictor can ignore the reading. It is at most the smaller row's probability because always using the larger row's best answer can lose only on the smaller row. Therefore direct ≤ joint ≤ twice direct before rounding.

This is exact for optimal binary decisions under fixed masses. The masses combine dependent local estimates. They do not form a calibrated posterior. A real fifth reply also changes nearby inputs and global decisions, and the actual decoder rounds its marginals. A predicted sign correction has no fixed exchange rate with forecast cells.

Each site score is rounded separately to the nearest multiple of 1/4,096 with ties to even. The four products are a subset of eight summing to Q³. The scaled numerator is at most Q⁴ = 2⁴⁸, inside signed 64 bits. Sum 144 rounded scores per board. Divide the sums and their difference by 16, rounding down, to obtain features no larger than 36,864. The raw rankings use the sums before division.

## Fit and comparisons fixed before scoring

On 8,192 original training worlds, [fit](../../binary/train138.py) to the four-board error minus five-board error over one private 16-step future. Verify that fitting to the 14 old inputs reproduces the entire 136 ask model and both error totals. Keep the same 32 depth-three integer trees per fit, shrinkage, threshold selection algorithm and tie rules. The [stored artifact](model.json) has digest `2feb7a3c50c86b87971965b4d930a17853904faa63930ce3d4921062cb3c088f`.

| Rule | Public inputs |
|---|---|
| Augmented | Original 14, direct, partner gain and joint |
| Direct fit | Original 14 plus direct |
| Learned | Original frozen 136 ask model |
| Disagreement | Sum of absolute changes between direct and coupled 130 estimates on all unknown signs, the strongest simple rule pooled in 137 |
| Direct, joint | Each local score used alone |
| Random, oracle | Exact expected uniform spending and the best allocation given the future, for context |

The [primary test](../../binary/assess138.py) compares **augmented** with direct fit, learned and disagreement. Average incorrect cells over the 16 self-fed steps per world, equally weighting the three quotas. Use the same paired blocks as 137. Within families, sum all six family cohorts with a common index into one block. Mixed cohorts each form a block. Each setting has 128 independent blocks.

Require a positive saving greater than two paired standard errors against all three controls in both settings. Also require at least 1% lower error than learned and disagreement in each setting. These ten checks must all pass. The direct-fit comparison isolates the additional partner features, with no size threshold. Compute the checks by integer cross multiplication. Compare joint against direct separately as a diagnostic. Per-family and per-budget results, random, hindsight and perfect-path counts are descriptive. Pooled perfect counts sum the three budgets and may count a world three times. The study conditions on one training sample and makes no adjustment for the series of prior studies.

## Data and verification

The [runner](../../binary/run138.py) reproduces 137's generator with new roots. In order, streams are scattered, novel, single, patch, familiar, transfer and mixed. Use practice roots 16800138–16800144 with two cohorts each and final roots 23800000–23800006 with 128 each. Every generator takes [root, cohort, role] as in 137. This gives 448 practice and 28,672 new test worlds. In [practice](pilot.json), augmented averaged 784.63 errors within families and 677.58 in mixed cohorts. Practice has no verdict.

Run from the repository root with Python 3.12 and NumPy 2.3.5. The commands below replay saved records. For a first run use a clean output directory as the positional argument on both scripts and omit the audit flags. Multiple workers process independent streams and reduce them in fixed order.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest discover -s binary -p 'test_*138.py'
python binary/train138.py --audit
python binary/run138.py --pilot --audit
python binary/run138.py --workers 4 --audit
~~~

The reference path uses Python fractions and maximizes correct decisions per row for both local scores. It checks the original controls with 137, reconstructs 134's choice from both alternatives, verifies 135's completions, walks each tree row by row, sorts with Python and scores unpacked forecasts. It also scores the actual augmented 16/32 maps with 131. It shares the generator, evidence lookup and prior reconstruction, fitting algorithm and summary arithmetic. Timing and memory are outside the result digests.
