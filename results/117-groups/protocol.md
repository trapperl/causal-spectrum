# 117 · Which connected choices can one more board settle?

Freeze the code, pilot and decision before running 144 fresh worlds at seeds 21700000–21700143. Report the decision regardless of outcome. The 12 development seeds starting at 15400117 overlap previous pilots and carry no weight in the full decision.

[116](../116-observe/report.md) left 9,483 uncertain sites in its 24 coupled worlds. An independent post-score analysis found only 8,467 free binary choices. Here the learner must discover those connections from observations and choose a second board before seeing the answer. The statistic of primary interest is how many uncertain sites it resolves.

## Worlds and limits

Repeat coupled, shuffled, double, separated, ordinary, coupled in that order 24 times. Each is a new draw. Use [116's sampling](../116-observe/protocol.md) and [calibration](../../binary/scope_observe.py) unchanged. Shuffled uses coupled directions with a uniform permutation of the target cells. Coupled is primary (48 worlds). Shuffled tests transfer without spatial structure. Double uses unselected random direction triples with both rare source origins masked. Separated and ordinary are controls that should need no second probe. These frequencies are deliberate stress tests.

The motion rule, complete observations and ability to reset remain fixed. Each command uses eight source transitions, four target panels and at most one isolated grain across source and target. Reproduce exactly the planned first board of 116 when it triggers. Allow at most **one further target board total** per policy. Only unresolved origins can hold grains on it. Record both board counts and grain counts, including common costs. A repeated response may be shared across policies. Each is charged its own full budget.

Only the fixed displacement sets established from observations and the shared material correspondence inferred as in 115 are available. The learner gets no label grid, true ordering, group name or held-out path. Its only randomized placement is the uniform control. Keep the 74-byte graph from 110 unchanged. The solver, planner and per-layout routing tables are external to that graph.

## Identifying and measuring groups

Use 116's observed constraints and first answer to build signed edges between binary variables. A unary observation anchors the connected component. An unanchored component has two orientations. Its members change together, even when their chosen labels disagree. Verify the resulting free sites and dimension against elimination. Include singletons. Skip the extension on an incomplete correspondence, on unsupported initial ambiguity, or if more than two candidate senders could reach a destination among the original uncertain sites. Keep these worlds in all forecast scores and fail the grouping requirement.

For an empty destination with up to two possible senders, exactly one is odd parity. Compute arrival rank on group flips and count individually recoverable sites before observing the board. After the response use both arrivals and departures, and apply 116's harmonic estimates and weighted completion for provisional guesses. Never count a guessed label as resolved.

The planner searches both commands. Each origin gives an edge between its two possible destinations. A path between occupied endpoints or a cycle creates a dependence. Forbid these selections and multiple representatives of one group. Remove redundant conflicts and minimize the cost of deletions with a memoized include-or-exclude search on separate blocks. A greedy fallback after the soft threshold of 20,000 memo entries per command must be flagged as uncertified. The mathematical claim concerns maximum arrival rank when using at most one board of unresolved grains. The search can take exponential time. Extra information from departures is scored separately.

Compare the sets of recoverable group coordinates. Prefer a strict superset. For incomparable designs maximize rank, then the number of sites guaranteed resolved, then the sum of group priorities. Priority is one minus the smallest absolute harmonic margin within the group, rounded in millionths. Ties between commands favor zero. This order also sets the cost in each command's search.

## Comparisons

Let k be the number of grains chosen by the new planner. All methods lock their locations and commands before any second response. Use identical inference and forecasting afterward.

| Name | Second board |
|---|---|
| Planned | Optimized representatives and command |
| Prior | No second board, unchanged planned 116 |
| Margin | The k least confident unresolved sites on the planned command |
| Random | Uniform k unresolved sites without replacement on the planned command |
| Roots | Choose k distinct groups by size, then priority, then first index. Use the lowest site index in each on the planned command. |
| Repeat | Planned positions with the command from the first board |
| All | Every unresolved site on the planned command. Report its larger cost separately. |

## Decision

Forecast two complementary 32-step paths per world with the frozen graph. Lock all paths before computing outcomes. Every cell at every step must agree for a path to count. Report certified and provisional links separately, calibration and probe replay errors, component counts, scores and costs. Retain 116's rule for undefined motion rates. The paired unit is a world. A supported gain exceeds twice the paired standard error of the differences across worlds. This is a decision rule without multiplicity correction.

Require all of the following.

- At least 90% of primary worlds need the second observation. Average at least 200 free groups and ten multi-site groups per primary world.
- Match boards and grains for planned, margin, random, roots and repeat in each world. Respect the isolated budget.
- All worlds support the binary representation. Both command searches finish without fallback whenever required.
- Zero falsely certified links and zero replay errors on calibration and observed boards for every policy in every group.
- On the primary sample leave at most 10% of the initial free groups and at most 10% of their sites after the second board. Planned gains one independent bit per placed grain, with actual reductions matching guaranteed rank and site counts.
- Support a paired gain in resolved site counts over each of margin, random, roots and repeat on the primary group. Leave no more uncertain sites than all, using fewer grains.
- At least 50% exact planned paths on primary worlds with a supported paired increase over prior.
- At least 90% of shuffled worlds need another board. Leave at most 10% of their free groups.
- No second boards and no planned link errors for ordinary and separated controls.

Report all comparisons including failures, certification rates among exact forecasts, uncertainty on shuffled layouts and the maximum search effort. The [independent replay](../../binary/replay117.py) reconstructs the blocked family after scoring, traces flips relative to a reference map, checks both boards' guarantees, verifies every final partition digest and unresolved mask, and checks the saved reference trajectories. The [small exhaustive tests](../../binary/test_scope_represent.py) allow multiple representatives per group when testing the arrival-rank optimum.
