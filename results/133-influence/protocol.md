# 133 · Does it help to measure directions that can change a forecast?

In [132](../132-cross/report.md), counting wrong directions and counting wrong forecast cells gave different rankings on transfer. Here we test one possible reason. A direction can be uncertain yet have little effect over the next 16 steps. Can we spend one observation more effectively by estimating that effect?

This CPU experiment holds [130's table](../130-forest/model.u16), [placement solver](../../binary/forest130.py), [readout](../../binary/read130.py) and the 110 forecast graph fixed. No refitting or neural weights. The main test changes the priorities used to place grains. A separate intervention checks whether the score identifies costly individual mistakes.

## One direction, two possible landings

![Two examples of reversing a direction, with blocking and a collision](pivotal.svg)

Consider two copies of a world initially on the same board. They differ in one site’s direction under one command. A step is **pivotal** for that direction if the command is selected, the site is occupied and at least one of its two neighboring landings starts empty.

* If the direction is unused, nothing changes. With both landings occupied the grain stays for either direction, and no other proposal can enter those landings.
* At an empty landing there are at most two possible senders. It fills if exactly one sends. Reversing one proposal toggles that condition even when the other sender would collide with it.

Thus the first pivotal step along the unchanged path is exactly the first step on which the two boards differ. This follows by induction up to the first difference. After that, errors can cancel or spread. The proof gives neither the size nor the duration of the error. [The example check](../../binary/example133.py) enumerates all 3⁷ surrounding assignments on an eight-site ring. [A test](../../binary/test_influence133.py) also flips all 1,152 directions separately in one 24 × 24 practice world.

## Information budget

Use the unchanged [129 worlds](../../binary/world129.py). Two observations per command reveal a subset of the hidden directions. Convert those four replies to a partial map. The coupled integer table computes a score q out of 4,096 for each positive direction. Clamp known entries. Resolve 0.5 ties toward positive. The resulting estimate drives 32 simulated futures per world. Each gets an independently drawn start with 144 grains and 16 fair commands. These simulations share the distribution of the task. They never use the hidden test start, commands or unobserved directions.

Commit all nine questions before any reply. Each gets one reset and one command, with six grains per cyclic line, revealing exactly 144 previously unmeasured directions. For each question maximize the sum of its priorities over the same readable placements. Keep 130's tie rules, including horizontal on equal board totals. Reject a repeat, illegal board, false reading or incorrect placement objective. Each arm updates the table prediction using only its own reply and the original observations. The table weights never change.

## Priorities

For each direction let U = floor(q(4096−q)/1024). On the 32 simulations count how often the command uses that occupied origin (F) and how many such uses are pivotal (P). For each simulation add 17−t to T if the first pivotal step is t in 1 through 16, otherwise add zero. T measures how much time remains when an error first matters. [Packed simulation](../../binary/influence133.py) keeps the 32 paths in separate bits.

| Question | Priority | Purpose |
|---|---|---|
| uncertainty | U | Reproduce the 130 forest baseline |
| **combined** | **U × T** | **Primary candidate** |
| shuffled | U × shuffled T | Preserve U at each site and the multiset of T among eligible sites within each line and command. Randomize their alignment. |
| frequency | F | Visit counts alone |
| influence | P | Count pivotal uses including repeats |
| temporal | T | Time remaining alone |
| u_frequency | U × F | Weight by visits |
| u_influence | U × P | Weight by pivotal uses |
| tiebreak | 18,433 U + floor(T/4) | Preserve maximum total uncertainty. Use a coarse T to choose among equal totals. |

T is at most 512. The tie term sums to at most 144 × 128 = 18,432 per board. No gain in that term can override a unit of U. The maximum priority is below the solver's 100,000,000 limit.

## Streams and decision

Use NumPy 2.3.5 with [root, batch index, substream]. Streams 0–5 generate the hidden field, calibration boards, private forecast, imagined forecasts, shuffle orders and diagnostic axis independently. Batches have 32 worlds. Familiar worlds mix globally constant and smoothly varying relationships between commands. Transfer uses Voronoi regions from eight seeds on the torus.

| Use | Familiar root | Transfer root | Batches | Worlds per stream |
|---|---:|---:|---:|---:|
| Practice | 16300133 | 16300134 | 0–3 | 128 |
| Test | 23300000 | 23300001 | 0–255 | 8,192 |

Score each arm on the same private start and commands. Each forecast feeds its previous prediction into the next step. Count incorrect cells over the 16 boards, out of 9,216 per world.

**Pass only if combined reduces mean errors by more than two paired standard errors against both uncertainty and shuffled in both streams.** For the n world differences (control minus combined), sum S and sum of squares V, require S > 0 and (n−1)S² > 4(nV−S²) in all four comparisons. Report effect sizes, paired standard errors and wins, ties and losses. Separately flag whether all four reductions reach 1% of their respective control totals. The flag and all other analyses are secondary. A miss completes the experiment. No adjustment across experiments or secondary comparisons. Errors quantify variation across worlds conditional on one fitted table.

[Practice results](pilot.json) were available before freezing. Combined reduced mean errors from 647.36 to 644.31 and 571.73 to 562.63. Some secondary products had lower practice means. Keep U × T as the main candidate. Generate the final streams only after committing this protocol and code.

## Diagnostics fixed before scoring

* **Matched flips.** Before the reply, draw one axis per world. Among unmeasured directions on it take the largest U with at least four entries. If necessary use the largest group, breaking size ties toward larger U. Pick minimum and maximum T, preferring the first and last row-major site respectively on ties. Keep every world including ties and singletons. The scorer flips each chosen bit separately in an otherwise true map. Compare high minus low errors and the fraction of paths that ever differ. Flag a damage difference above two paired standard errors on both streams. Check each first divergence against the proof. The forced errors do not measure how often a model makes those errors on its own.
* **Spread.** Count errors by step, first mismatch, exact paths and returns to a perfect board. For each predicted map also forecast one step from the true previous board at each time. Call these mismatches direct. Count self-fed mismatches absent in that replay as propagated and replay mismatches missing in the self-fed run as canceled. Check that errors equal direct + propagated − canceled. Count new, persistent and resolved mismatches at fixed cells.
* **Map and placement.** Record wrong directions, distinct wrong sites and unordered pairs of wrong neighboring sites including wraparound. For w uniformly scattered distinct wrong sites on a 24 × 24 torus, expected adjacent pairs are 2w(w−1)/575. Compare sums over worlds. Record chosen axis, overlap with uncertainty, priority totals and the split by global versus regional relationship. These are descriptive comparisons.

## Reproduce

Run from the repository root. [The runner](../../binary/run133.py) checks the 5,724-byte table by SHA-256. The deterministic record includes source hashes and stream digests of generated data, decisions, replies, maps and per-world scores. Timings and machine details remain outside that digest. The full reference audit reruns every policy and uses [the unpacked forecast graph](../../binary/spread133.py) for scoring. It reuses the original worlds and decision rule.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest discover -s binary -p 'test_*130.py'
python -m unittest discover -s binary -p 'test_*133.py'
python binary/example133.py --check | cmp - results/133-influence/pivotal.svg
python binary/run133.py results/133-influence --pilot --audit --reference
python binary/run133.py results/133-influence --audit --reference
~~~

For first scoring only, omit both audit flags and use a directory with no summary.json. The runner refuses to overwrite a result.
