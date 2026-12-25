# Does conditioning search on the target improve planning?

Freeze the [planner](../../binary/spectrum_guided.py), [closed-set test](../../binary/spectrum_cuts.py), [ending test](../../binary/spectrum_endings.py), [scoring program](../../binary/spectrum_guided_check.py) and this protocol before opening any new scores. The [original task](demo.json) and [previous 32 worlds](planning.json) informed design and parameter choices. These include inspecting generating routes after decisions, trying different scores and selecting sample and ending counts. Those worlds are development data only.

## Fresh comparison

* Use 32 independent worlds with seeds 42852000 through 42852031 inclusive. No filtering or replacement. Use [the same generator](../../binary/spectrum_demo.py), target layout 3 and challenge 20. Each world has a new map, 144 occupied cells at the start, two commands and one reachable 32-move goal.
* Resolve both directions at each cell from the same eight direct reset boards per world. Give each method only the learned map, start, target and horizon. Never use the generating word, intermediate targets, seed or simulator to choose a plan. Score the chosen commands in the independent simulator and compare each predicted board to actual execution.
* Share the original width-16 first plan. Stop on an exact forecast. Otherwise, compare retrying at width 48 with the target-guided width-48 retry. Alternate which retry runs first by world parity. Keep the original answer on a tie or a worse prediction. Never use one retry to initialize the other.
* The new retry uses six ending commands, 64 lanes, up to four preferred endings during sampling, deterministic pairwise balanced middle actions, a spatial count penalty and 5/8 of the parent's excess cost. Exhaust the remaining combinations once they fit into the 64 lanes. On a miss with live prefixes, spend remaining ranking updates on local edits to the best known plan. Try one or two bit flips, then remove a block of one to four moves and insert an equal-length block anywhere. After length one, also try replacing six adjacent moves. Skip duplicate words and impossible endings. Check every proposed edit by forward execution. Accept only strict improvements. Stop on success, a failed pass or exhaustion. Charge each batch of up to 64 edits for 32 packed steps.

## Resources

Use one CPU process, no GPU and one numerical library thread. Include the first search in both costs and charge all retry work including filtering, packing, ranking and replay. Exclude common graph compilation, environment setup, the eight observations and independent scoring. The same 2.5-second process CPU allowance applies per world and method. A late retry falls back to the initial plan. A late initial answer is a miss with no endpoint. Finish execution to record the full cost and deterministic answer. The cutoff is for scoring. Report any difference in success before applying it.

After the common first plan, cap each method at 2,622 ordinary graph transitions and 32,864 full-board ranking updates. These are the maxima for the existing width-48 retry. Count one fixed-point projection or one bit-parallel step of 64 futures as one ranking update. Both use one 64-bit value per cell per candidate. Their instruction counts differ. Report their counts separately, along with the number of individual simulated transitions, actual CPU time and combined peak resident memory. CPU time includes the extra work outside the counted updates.

Before local edits the guided upper bounds are 126 + 20 × 96 + 32 = 2,078 ordinary transitions, 64 × 26 + 96 × (6 + … + 25) = 31,424 packed updates and 26 + 64 × 6 = 410 projections. The cuts can only reduce the number of states entering a level. Local edits use at most the difference between 32,864 and the sum of projections and packed updates. One replay of the best replacement suffices.

## Decision

Compare exact executed goals under the CPU allowance, paired by world. Report both directions of disagreement, both successes and both failures. Require more exact goals and a two-sided exact binomial p-value below 0.05 on discordant worlds to claim a gain on this distribution. Otherwise report the comparison as inconclusive or favoring the control as appropriate. Separately report endpoint errors, wrong forecast cells, previous successes retained, CPU totals, median and nearest-rank 95th percentile. Use first-run timings. Repeat once to audit the deterministic decisions and work counts.

The comparison tests the entire search change on one family of fully measured worlds. It cannot isolate the contribution of each component or establish performance on uncertain maps, other environments or against transformers.
