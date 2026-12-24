# 122 · Can discarded plans teach a reusable skill?

Freeze the training split, [fitted module](model.json), [pilot](pilot.json), [planner](../../binary/scope_retain.py), [independent replay](../../binary/replay122.py), [retention checks](../../binary/retention122.py) and [warning test](../../binary/warning122.py) before scoring **22200000–22200119**. Keep the decision even if secondary transfer tests look better. No 4090 job is involved.

## Train separately

Use the 80 paired, changed, double and ordinary worlds of [121](../121-disagreement/report.md) as development data. Exclude merged and shuffled worlds from ranker fitting. Use only 16- and 24-step goals. Replay the original two searches and check the route, goal and start hashes, both full orders and chosen words. Add four independent new 24-step starts and words per training world with tags 122301 and 122302. All training searches follow the old log policy. The pilot is for development and covers all six families.

For every nonterminal expansion of 16 candidates, label the actual generating prefix one and all others zero. Continue recording all negatives after a drop. A different word might work too, so this label is a proxy. The generating word supplies training labels only. The [trainer](../../binary/train122.py) uses the first depth at which none of the eight retained prefixes is correct to upweight that entire decision by eight across all fits. No training label, true route, seed or intermediate goal is available to the planner.

[Fit](../../binary/ranker122.py) ridge logistic regression by iteratively reweighted normal equations. Use 16 as the ridge coefficient and 0.01 on the intercept. Input columns include log, squared and clipped losses, excess surprise below 0.001 and 0.1, marginal variance, current mismatches, relative ranks, an indicator for rejection by log and the count of nonpositive goal probabilities. Continuous features subtract the eighth order statistic of that feature and divide by its population standard deviation floored at one. Ranks count strictly better values in units of eight. Include four parent features and interactions with remaining time, clipped at 20 then centered and scaled by 10. Lower negative fitted logit ranks first. The model includes three separate sets of coefficients for controlled comparisons.

- **log** uses 121's marginal log ranking with a probability floor of 0.000001.
- **floor** uses the nearest horizon knot from 121's development calibration, ties toward shorter times. Use 0.000001 up to 12 steps including the current action, 0.0001 through 20 and 0.001 beyond.
- **local** trains on all examples without parent features.
- **kept** uses parent features but fits only the eight retained rows per decision. Relative ranks, normalizations and the first-loss weights remain shared. This control isolates the contribution of the rejected rows to fitting.
- **learned** includes current and parent features and all discarded examples.

The first unweighted development fit used only 121's two original searches per training world. Only 14 of 20,480 discarded rows were positive. Its standalone learned policy achieved 16/24 long pilot goals against 19 for log, with no new goals. After expansion and weighting, 59 of 71,680 discarded examples are positive. The final pilot again gives 16/24 and 19/24. All four retries preserve the 19 with no additions. The pilot misses the three gain checks. Do not tune further on scored data.

## Test a replacement and an addition

Repeat the same six groups as 121 twenty times on new seeds. The 12 pilots start at 15400122. Reuse 119's safe observation procedure and 110's prediction graph. Include unresolved worlds. Tags 122101 and 122102 select a new start and a uniform 32-bit word per world. Stop after 8, 16, 24 and 32 actions for four reachable goals. Restart search each time. Each policy sees only its own surviving prefixes. Each retains up to eight. Tie by ascending word and choose by exact Hamming error at the end. Compare all selected words with actual simulator outcomes.

A single pass costs 332, 1,660, 4,012 or 7,388 board updates across the four horizons. For a protected addition, first run log. If its forecast matches the goal, return it. Otherwise charge a full second pass and take its plan only if the predicted Hamming error is strictly lower. Every retry method pays for exactly the same set of tasks. The benchmark computes all standalone arms regardless of the gate, sharing identical board updates, then accounts for each deployment policy separately. These are logical update budgets. Wall times need not match. Two passes can cost twice as much as one.

## Seven required checks

1. Single-pass budgets match and all retry policies have equal update totals at every horizon.
2. All inferred maps are complete and correct.
3. All selected endpoint predictions are exact.
4. The protected learned addition loses zero exact log successes at all four horizons.
5. It improves exact goals over log alone on the two long horizons.
6. It improves over a protected kept-only retry at equal work.
7. It improves over a protected horizon-floor retry at equal work.

For checks 5–7 average the two 24- and 32-step exact indicators within each world. Require each mean paired gain to exceed twice its paired world standard error, as in 121. All checks are necessary. Compare standalone rankings, parent ablation, preservation or loss of the generating sequence and 32-step performance in the two excluded families separately. Count local rescues against log on the same candidates, repeated rescues and subsequent losses. Retain the actual scores when modular pairing helps but dropping the old planner would hurt.

The separate retention audit rechecks observations, graph truth table, both 32-step paths before and after attachment, and 121's decisions on independent eight-step goals for every world. Report any changed behavior even if the seven primary checks pass.

## Exploratory transfer without training a failure detector

At step eight of each 32-step log search, record the maximum learned logit of the eight log survivors. Never feed this signal back into search. Higher confidence predicts eventual success. Compare to the best-to-eighth log margin, the kept-only fit and the local fit. Compute ROC area with half credit for ties. Also restrict to tasks where the generating sequence still survives through step eight. This retrospective subset measures anticipation of a future loss. The survival label is unavailable to the signal.

For each subset require at least five successes and five failures. Use the paired variance of row and column means of the success-by-failure comparison matrix, each divided by its class size. Flag transfer only if gains over chance, margin and kept each exceed two standard errors. Report both subsets and no multiplicity adjustment. Evidence here indicates transfer within a synthetic task family. It cannot establish general emergence.
