# 137 · Which worlds deserve the next measurement?

## Decision fixed before final scoring

[136](../136-selector/report.md) trained a separate value predictor on 8,192 worlds. It improved on random spending at 24 observations per 32 worlds. We now ask whether it adds enough beyond six mathematical rankings to justify including a learned value predictor in an integrated model. **No fitting, threshold selection or model updates in 137.** This tests the frozen integer pipeline. A neural system that chooses different questions and makes different mistakes needs its own paired training targets.

Each cohort has 32 worlds. Allocate exactly 8, 16 or 24 fifth observations, each providing 144 new signs. At each budget use the same order with stable ties by input row. Compute errors over all 32 worlds including the unselected ones. Use two separately generated settings.

* **Within families.** 128 cohorts in each of six streams, equally weighted.
* **Mixed.** 128 cohorts, with the family drawn independently and uniformly for every world. The rankers cannot see the family.

The primary endpoint in each setting is mean incorrect forecast cells per world over all 16 steps (maximum 9,216), averaged equally across the three budgets. A pass requires the learned policy to reduce this error by **at least 1%** versus **each** of the six rules and expected random spending, with **each** positive difference greater than two paired standard errors, in **both** settings. The 1% point-estimate threshold is a practical design choice. The uncertainty check is against zero. This is one conjunction of 14 requirements. A single miss fails the adoption test. Stream and budget breakdowns are descriptive. We will report margins and failures. The design does not adjust for the adaptive history of the entire research series.

## What can be observed?

1. Read the first four calibration replies using [130](../../binary/study130.py). Every world uses the same frozen [table](../130-forest/model.u16) and [135 fallback](../135-exceptions/report.md). Preserve all measured signs exactly.
2. [Propose](../../binary/allocate137.py) one board per world with [134](../../binary/adapt134.py), using [130's forest optimizer](../../binary/forest130.py). Check six readable grains per line and 144 new signs. All rankings are locked from this public information and independent proxy paths before any fifth reply. The allocator has no access to true directions, family, private start, future commands or results.
3. To score all policies on identical worlds, simulate all replies after the lock. A selected world gets the five-board fallback map. Every other world keeps its four-board fallback map. The stored fifth training board is unused. Score both maps using [graph 110](../../binary/motion129.py) with self-fed starts against the independent simulator. The same potential outcomes suffice for every fixed allocation. We match observation counts. The policies can take different CPU time.

[136's ask ensemble](../136-selector/model.json) receives the unchanged 14 public features, including roughness, disagreement among measured pairs and total uncertainty. Rank by predicted signed reduction in forecast error. Check its 24-world mask against [136](../../binary/study136.py) every time. The frozen artifact digest is `f763c0152a7eea01b2d01f0020064440a00a7c97bc1625854e6f76bde0efd410`.

For each [integer table](../../binary/table130.py) estimate q on a 0–4096 scale, let d be the direct local estimate before coupling the two direction fields. Compute three priorities per sign and sum each over (a) all unknown signs and (b) only the 144 on the proposed board. Larger sums go first.

| Priority | Definition |
|---|---|
| Uncertainty | U = floor(q × (4096 − q) / 1024) |
| Disagreement | Absolute difference between q and d. This compares two estimators derived from the same table. |
| Influence | U times [133's temporal score](../../binary/influence133.py) from 32 independent 16-step paths on the thresholded q map. Even worlds where 134 used uncertainty alone receive this score for comparability. |

All aggregates fit in signed 64-bit integers. The largest single influence term is 4096 × 512. The random control is exact in expectation. At quota k it incurs (1 − k/32) times the four-board total plus k/32 times the five-board total. The scorer-only oracle takes the k largest realized signed reductions, even if some are negative. Record no/all observation totals, helpful and harmful measurements, ties at the cutoff, shared selections with the learner, perfect forecasts and spending by family.

## Data and uncertainty

[Generation](../../binary/allocate137.py) uses the 136 families. Scattered and novel have 36 exceptions. Novel chooses a band, four separated squares or a grown region with equal probability. Single has one exception and patch one 6 × 6 square. Familiar and transfer use [129](../../binary/world129.py). Each NumPy 2.3.5 generator starts from [root, cohort index, role], with roles 0–6 for the field, calibration, scored future, proxy futures, family, shape and placement.

| Stream | Root | Cohorts |
|---|---:|---:|
| Practice mixed / practice novel | 16700137 / 16700138 | 4 each |
| Scattered / novel / single / patch | 23700000 through 23700003 | 128 each |
| Familiar / transfer / mixed | 23700004 through 23700006 | 128 each |

This gives 28,672 fresh test worlds. [Practice](pilot.json) checked implementation and replay on 256 other worlds. The learned policy averaged 768.05 errors in mixed practice and 718.53 in novel practice. Practice has no verdict.

[Analysis](../../binary/assess137.py) uses integer quarter errors for random spending and signed differences. Within families block i sums all three budgets across the six independent cohorts numbered i. Mixed block i sums the three budgets on its own cohort. Thus each primary comparison has 128 independent paired blocks. Divide each difference by four, the number of worlds and the number of budgets in its block. The standard error is the sample standard deviation of the 128 paired means divided by √128. Use exact integer cross multiplication for both checks. Counts in the output follow rule_order and family_order. In each contrast, total and squares are sums before division by unit. A positive saved value favors the learner.

## Reproduction

Run from the repository root with Python 3.12 and NumPy 2.3.5. The evaluator refuses to replace existing records. For a new run provide a new destination and omit the audit flag. Only the precommitted reference replay may revisit scored data here.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest discover -s binary -p 'test_*137.py'
python binary/run137.py --pilot --audit
python binary/run137.py --audit
~~~

[Reference evaluation](../../binary/run137.py) reconstructs the 134 choice from both controls, checks candidate maps with 135's reference functions, walks trees row by row, sums indexed signs, sorts with Python, replays unpacked forecasts and independently scores the actual 16/32 learned maps via 131. The generator, table, influence calculation, public features, forest solver and summary arithmetic are shared. Environment and timing are excluded from digests.
