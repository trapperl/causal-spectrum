# When to run a large model on the 4090

**Update after 125.** The [126 protocol](INQUIRY126.md) tests a learned observer at two capacities against a transformer. It keeps the graph and short search fixed. This is a separate intervention benchmark. The proposal below concerns a longer-horizon planner.

**Recommendation after 121.** Start with a short test of learning which partial plans are worth keeping. Leave the predictor fixed for that test. A longer training run makes sense once success on fresh worlds is still improving with the number of examples or the capacity of a learned component. This is a proposal. It creates no compute request.

## What can already change after training?

| Change | What stays fixed | What the system still needs |
|---|---|---|
| Choose more informative observations | The [110 prediction graph](../results/110-probes/report.md) | A new probe design and observations of the current layout. [113](../results/113-buckets/report.md) took four target boards per command in place of 16 with the same grains, preserving all 312 exact paths. |
| Choose different commands for a goal | The same graph and, within each world, the inferred routes | A planner, a goal and a ranking rule. [121](../results/121-disagreement/report.md) changes which programs survive search. |
| Remember a new motion rule | A separate earlier system's familiar rules and input positions | Examples of the new rule and a fitted local table. [093](../results/093-memory-pressure/report.md) reused the right compact table on 72/72 returns. |
| Recognize inputs outside the current representation | No universal guarantee | [095](../results/095-input-discovery/report.md) had to discover where to look for longer jumps. A planner cannot supply a missing measurement by itself. |

These experiments involved different levels of engineering. The observation and search procedures were supplied in code. New links are inferred from data on each new layout. The 74 bytes in 110 count the graph, excluding link tables, interpreter, learner and planner. The earlier memory study used a different model. Combining the abilities in one continuously adapting system remains a separate test.

## Proposed short pilot

1. **Pick a trainable quantity.** Use the project's count tables to estimate how often a candidate starts the sequence that produced the goal. For each candidate record steps remaining, relative log and squared ranks, gaps to the eighth place cutoff and how much loss comes from very low predicted probabilities. Test whether the previous step’s scores help detect recurring errors. Bin the gaps on training data. Include all children of the current beam, even when the answer has already fallen out. Keep the generating word solely for constructing training labels and evaluating results. The label is a proxy because distinct sequences may reach the same goal.
2. **Keep an honest comparison.** Split by whole world before generating examples. Withhold some combinations of layout and motion as a transfer test. Compare the frozen log ranking, a horizon-dependent probability floor and the learned ranking on identical observations. Keep eight slots and the same board updates. Track exact goals at 8, 16, 24 and 32 steps, endpoint errors, time per goal, peak memory and total learned bytes. Test wider search separately to isolate the value of extra compute at decision time.
3. **Vary size deliberately.** Try nested training sets of 64, 256 and 1,024 worlds if the measured throughput allows. Separately vary table capacity at fixed data. Use smoothed counts and back off to coarser bins when examples are scarce. Freeze all choices before opening a final untouched set. A larger batch can improve throughput without increasing model capacity.
4. **Check the GPU path.** Implement batched prefix advancement, marginal projection and ranking. Compare against the CPU reference on a fixed smoke set. Require exact integer states, decisions and counts, with a declared tolerance on floating scores. Measure end-to-end time including data generation and transfers. Start with a one-minute smoke test and a pilot capped at 30 minutes.

## When to go overnight

I would continue if the larger setting beats the fixed planner and the previous size on the long validation goals by more than two paired world standard errors, retains exact endpoint forecasts, and the timing estimate makes an overnight run worthwhile. If two sizes tie, inspect errors and representation coverage before buying more of the same data. If wider search alone helps, spend the next run on planning. If forecasts themselves fail in new environments, measure rule coverage, input discovery and memory before growing the predictor.

Follow the [compute protocol](../COMPUTE.md). Use one reviewed job, at most 20 GiB of GPU memory and 16 GiB of host memory, a hard limit of ten hours, resumable checkpoints at least every 30 minutes and usable partial results. Keep local output below 20 GB and the published summary below 1 MiB. This requires a compact results format for large batches. Previous GPU work establishes feasibility for some operations. In [093](../results/093-memory-pressure/report.md), the CPU and GPU agreed on over a billion candidate cells, counts and votes. The current planner still needs its own parity and speed checks.
