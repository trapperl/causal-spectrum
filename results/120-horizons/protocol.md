# 120 · How much detail and how many possibilities should a planner keep?

Freeze the [code](../../binary/scope_horizons.py), [weights](weights.json), [pilot](pilot.json) and decision before scoring seeds **22000000–22000071**. Publish every case and keep the decision even if a secondary comparison looks better. The primary question is whether the two changes proposed after [119](../119-counter/report.md) improve exact goal attainment under a fixed budget.

## Training and evaluation

Use the 72 previously scored 119 worlds as development data. [Recreate](../../binary/weights120.py) their 16 paired continuations for each of the two first actions. Match the inferred route and measured outcome hashes. At horizons 2, 4, 8, 16, 24 and 32 compare predicted and measured occupancy of individual cells and aligned 4 × 4 and 12 × 12 regions. Divide each mean squared error by that scale's development mean squared error under the correct first action.

For each training endpoint take the normalized loss under the opposite first action minus that under the correct action. Fit nonnegative weights by least squares toward a unit advantage, with ridge coefficient one percent of the mean diagonal of the second-moment matrix, floored at 1e-12. Normalize weights to sum to one. Linearly interpolate the weights and scale errors separately at intermediate horizons. The scale weights remain frozen across all pilot and test worlds. The final action always uses exact Hamming distance.

The 12 pilot worlds start at 15400120. They overlap other development seeds and are excluded from scoring. The 72 fresh worlds repeat paired, changed, merged, shuffled, double and ordinary 12 times in that order, with the same generators and safe map inference as 119. Keep any unresolved map. All methods get identical inferred routes and observation budgets. No planner receives the generator, true routes, requested word or intermediate reference states.

For each world use one new starting board (random tag 120101) and one uniform 32-bit command word (tag 120102). Form four goals from its first 8, 16, 24 and 32 commands. Each planner receives **one goal at a time**, with its horizon, and restarts from the original board. No earlier goal or retained path is available in a later task. Credit any sequence attaining the whole goal. Report original word recovery separately.

## Search policies

Use [119's flow projection](../../binary/scope_flow.py) of equally likely unknown future actions and its exact learned graph for prefix advancement. At the depth where a candidate action is taken, use weights for that action plus the remaining steps. Keep the smallest word on a tie. A [native CPU kernel](../../binary/flow120.c) optionally executes the same double-precision flow operations with independent boards in adjacent lanes. The reference is NumPy.

| Name in record | Ranking before the last step | Width allocation |
|---|---|---|
| cells | Cell squared error as in 119 | Fixed |
| region4 | Squared differences in 4 × 4 densities | Fixed |
| region12 | Squared differences in 12 × 12 densities | Fixed |
| equal | Equal shares of the three normalized losses | Fixed |
| learned | Fitted horizon weights on the normalized losses | Fixed |
| early | Cell squared error | Wider early |
| both | Fitted horizon weights | Wider early |
| log | Negative log probability of the requested grain or vacancy at each cell, floored probability 1e-6 | Fixed |
| log_early | Same marginal log loss | Wider early |

Log loss is a separate secondary comparison motivated by confident errors. It ranks marginal predictions. Correlations between cells prevent interpreting their product as an exact joint probability.

## Equal work

A retained prefix of length $t$ at horizon $H$ has two possible children. Each costs one exact transition and $H-t-1$ projections. Charge both, including updates shared by identical prefixes. The total is $2\sum_{t=0}^{H-1}w_t(H-t)$. Here $w_t$ is the number of parents kept at that depth. Width eight retains all prefixes while fewer than eight exist.

Wider early keeps 12 prefixes from depth four through $2+H/4$ inclusive. Reduce all later widths by the same whole number that fits the extra cost. Pay any remainder by taking one more slot from later depths in descending cost order, skipping costs above the remaining amount. Count the work of the final expansion. The [implementation](../../binary/scope_beam.py) shares equal computations but only allows a policy to rank children of its own surviving prefixes.

| Horizon | Total board updates per method | Fixed exact + projected | Wider early exact + projected |
|---:|---:|---:|---:|
| 8 | 332 | 94 + 238 | 86 + 246 |
| 16 | 1,660 | 222 + 1,438 | 196 + 1,464 |
| 24 | 4,012 | 350 + 3,662 | 300 + 3,712 |
| 32 | 7,388 | 478 + 6,910 | 406 + 6,982 |

These are board updates. Wall time can differ by operation and ranking criterion. Record every surviving prefix, the first depth that drops the generating sequence, final word, predicted outcome digest, forecast error, achieved goal error, and work.

## Six required checks

Require all six for the overall decision. For each policy average the two exact-goal indicators at 24 and 32 steps within a world. Subtract the 119 cell baseline on the same world. A supported gain requires the mean of these paired differences to exceed twice its paired standard error. Use worlds as independent units. There is no multiplicity adjustment. Report all horizons and the secondary comparisons separately.

1. Each planner meets the same update total at each horizon.
2. All inferred maps are fully resolved and correct.
3. Every planner forecasts its chosen endpoint exactly, even on a goal miss.
4. Horizon weights alone show a supported gain.
5. Wider early search alone shows a supported gain.
6. Both changes together show a supported gain.

The pilot passed checks 1–3 and missed 4–6. On its 24 long goals, the baseline reached 16, each primary variant reached 15, and each log variant reached 18. Run the full record twice through the CPU runner, then [independently reconstruct](../../binary/replay120.py) ancestry, observation-free search work, reference goals and chosen outcomes using flat proposal counts.
