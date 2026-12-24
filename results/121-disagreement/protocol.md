# 121 · Does a second opinion save good plans?

In [120](../120-horizons/report.md), ranking candidate plans by the log loss of the goal reached 100/144 long goals. Squared error reached 91. That was a secondary analysis. Replicate it as the sole primary contrast on **120 fresh worlds** and test a separate idea about conflicting ranks.

## Locked comparisons

Use [119's map inference](../../binary/scope_counter.py) and [120's goal and evaluation procedure](../../binary/scope_horizons.py). Load the same frozen 110 graph and learn the links by observing each new world. Keep all results, including incomplete maps. Use the six groups paired, changed, merged, shuffled, double and ordinary in that order, repeated 20 times on seeds **22100000–22100119**. Reserve 15400121–15400132 for the pilot. These development cases can overlap earlier pilots.

Use tag 121101 for the initial board and 121102 for a uniform 32-bit word. The evaluator takes its first 8, 16, 24 and 32 commands to make four reachable goals. Start search over for each goal. The planner gets a starting board, inferred routes, graph, horizon and goal. It has no access to reference words, intermediate goals or the simulator. After all choices are locked, execute each chosen word to measure the whole endpoint. Any exact match earns credit, including a different word.

Advance each child with the learned graph. Before the final step, project the remaining unknown commands with 119's marginal occupancy approximation. For probability $p_i$ of occupancy and desired occupancy $y_i$, let $q_i$ equal $p_i$ when occupied in the goal and $1-p_i$ otherwise. Compare these orders, best first, with ties broken by ascending word.

- **cells** minimizes $\sum_i(p_i-y_i)^2$.
- **log** minimizes $-\sum_i\log(\max(10^{-6},\min(1,q_i)))$, exactly as in 120. This is a ranking of marginal events. The cells are correlated.
- **one** keeps all shared winners and replaces the worst log-only winner with the best squared-only winner if the top eight sets differ.
- **two** uses the same rule for up to two slots, limited by the number of differences.
- **near** drops the same option as one on its own candidates and adds the ninth by log rank. This checks whether taking the next option on a dispute is enough.

Use 8 slots, keeping all children when there are fewer. No replacement occurs on agreement. All five methods rank the final expansion by exact cell mismatch and choose the first word. Each policy expands only its own survivors. Share identical calculations but charge every arm one exact update and all remaining projections per child. At horizon $H$ the cost is $2\sum_{t=0}^{H-1}\min(8,2^t)(H-t)$ or 332, 1,660, 4,012 and 7,388 board updates respectively. Ranking arithmetic and elapsed time can differ.

## Decision and attribution

The study passes only if all four checks pass.

1. All methods meet the update budgets and evaluate 16 terminal words per goal.
2. All inferred links are correct and resolved.
3. All chosen endpoint forecasts are exact, even on failures.
4. The log gain over cells on the two long horizons exceeds twice its paired standard error. Average the two differences of goal indicators within each world before estimating the mean and standard error across worlds.

Report every horizon separately and retain the official decision regardless of other findings. Comparisons of one, two and near against log, one against near and two against one are secondary. Report the same paired statistics without multiplicity correction. No tuning on scored worlds.

At each step record both rankings as permutations of the word-sorted children. One hexadecimal digit per position suffices for 16 children. Count disputes between top sets, actual slot replacements and additions or evictions of the generating prefix relative to log on the **same parents**. Count cases with any such rescue separately from individual rescues. Track whether those cases reached the goal, how often log missed it, and all gains and losses relative to running log from the start. A substitution can also affect a later decision. A local rescue need not explain a difference in final outcomes.

## Development and audit

[Check calibration](../../binary/calibration121.py) on the 72 worlds of 119 at horizons 2, 4, 8, 16, 24 and 32. Verify the training digests and endpoints. Count rare outcomes at free sites and compare four probability floors in the [saved record](calibration.json). Use symmetric clipping for normalized log loss. Increasing the planner's one-sided floor can only decrease its own loss on a fixed sample. Keep the 120 floor for all arms regardless of the development curve.

On [12 pilot worlds](pilot.json), log reached 19/24 long goals, cells 16/24 and each replacement policy 18/24. Checks 1–3 passed. The gain of 0.125 was below twice the paired standard error of 0.06528. No pilot goals enter the scored comparison.

Freeze this document, [implementation](../../binary/scope_disagreement.py), tests, calibration and pilot before scoring. Run the full CPU study twice with the source and result digest checks. [Independently decode](../../binary/replay121.py) both records to check ancestry, slot substitutions, work, actual endpoints and, for exact maps, all terminal rankings and selected forecasts. The independent audit takes intermediate permutations as recorded. Full regeneration recomputes their values.
