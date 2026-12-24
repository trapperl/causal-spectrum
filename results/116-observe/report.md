# 116 · What does the model still need to observe?

**Missed one of nine [frozen checks](https://github.com/trapperl/causal-spectrum/commit/84b0de7587c8ce5fe608d750331694ea1eb0bf26).** On the 48 primary worlds the model detected 9,327 independent choices that the old observations could never settle. It designed one new board per world and recovered all of them. Both 32-step forecasts were exact in every primary world, **96/96** against **0/96** for unchanged 115 and **4/96** for uniform random placement at the same cost.

The strongest control put the same grains in the same places and always issued command 0. It scored **90/96**. The planned command improved the exact-path rate by 6.25 percentage points, below twice the paired standard error of 3.53 points. Only three of 48 worlds separated these policies on exact paths. The experiment supports targeting the uncertain sites. It leaves the extra benefit of choosing the command unsettled on the primary distribution.

[Protocol](protocol.md) · [Mathematics and proofs](math.md) · [Frozen pilot](pilot.json) · [Fresh results](summary.json) · [Independent replay](replay.json) · [Component counts](dimensions.json)

## What the learner knew before spending a board

The learner started with the source observations, four target panels per command and isolated queries used by [115 active](../115-repair/report.md). It recovered the three directions of each command and their shared correspondence in all 144 worlds. It received no correct labels, material ordering, group name or reference paths. All policies used the same frozen [110 graph](../110-probes/summary.json). No weights were trained. The graph occupies 74 bytes. The mathematical routines, link tables and probe planner are separate.

1. **Identify the gaps.** Solving the two commands separately left 123,669 primary links unresolved. Matching the material classes and enforcing 115's arrival constraints reduced that to 18,654 links, representing 9,327 shared choices. Each alternative was blocked whenever the original panels tested it. Changing any subset preserved every observed transition. Every old primary map replayed perfectly and every one contained errors.
2. **Separate proofs from estimates.** Across all five groups the binary equations added zero rank on the old panels after 115's deductions. Every remaining choice was independently hidden in the unrestricted shared-map model. A graph Laplacian used neighboring certified labels to estimate the unresolved ones. It cut primary link errors from 9,410 to 554, a 94.1% reduction without another observation. All 18,654 uncertain links stayed provisional.
3. **Design an observation.** The learner searched cyclic projections and checked which alternatives would produce distinguishable arrivals. It found a separating projection modulo three in 20 primary worlds and modulo six in 28. When that shortcut failed, it compared both commands using guaranteed recovery from linear equations and tried removing blockers. It selected every board before seeing any response.
4. **Update and test.** The learner combined observed arrivals and departures, solved the equations, estimated any remaining free choices and replayed the observations. It then locked both complementary forecasts before scoring. Every planned map replayed perfectly. On the coupled group, perfect replay still left 616 incorrect links, all marked unresolved.

## Primary results

One site controls two command-specific links. A forecast counts only if every cell is right at every step. All methods share 1,248 initial transitions and 823,160 placed grains across these 48 worlds. The table counts only additional boards and grains.

| Policy | Boards | Grains | Wrong links | Unresolved links | Exact paths / 96 |
|---|---:|---:|---:|---:|---:|
| 115 active | 0 | 0 | 9,410 | 18,654 | 0 |
| Equations with 115 preferences | 0 | 0 | 9,410 | 18,654 | 0 |
| Spatial estimates | 0 | 0 | 554 | 18,654 | 5 |
| Uniform random placement | 48 | 9,327 | 496 | 16,948 | 4 |
| Random among uncertain sites, small budget | 48 | 949 | 502 | 16,756 | 6 |
| Smallest spatial margins | 48 | 949 | 26 | 16,756 | 74 |
| Economy | 48 | 949 | 26 | 16,756 | 74 |
| Planned positions, always command 0 | 48 | 9,327 | 26 | 868 | 90 |
| Planned, no spatial completion | 48 | 9,327 | 0 | 0 | 96 |
| **Planned** | **48** | **9,327** | **0** | **0** | **96** |

The small-budget comparison isolates where to spend the grains. At the same 949-grain cost, prioritizing small margins gained 70.83 percentage points in exact paths over sampling unresolved sites uniformly (paired SE 6.63). It saved 89.8% of the additional grains relative to full planning and lost 22 exact paths. It saved no transitions. Every primary world still contained uncertified guesses under this policy. The full board needed no spatial guesses for completion.

The other primary gains in exact paths were 100 points over 115 (SE 0) and 95.83 over uniform placement (SE 2.92). The frozen spatial comparisons used link accuracy. Smoothing gained 4.00 points over equations alone (SE 0.18), and small margins gained 0.215 points over the matched subset (SE 0.020). These are paired study checks across worlds, without adjustment for multiple comparisons.

## Transfer and limits

| Distribution | Worlds | 115 exact paths | Random exact paths | Planned exact paths | Planned extra boards | Planned extra grains |
|---|---:|---:|---:|---:|---:|---:|
| Separated, primary | 48 | 0/96 | 4/96 | 96/96 | 48 | 9,327 |
| Coupled | 24 | 0/48 | 0/48 | 0/48 | 24 | 23,465 |
| Scrambled target | 24 | 0/48 | 0/48 | 48/48 | 24 | 4,884 |
| Random double omission | 24 | 46/48 | 46/48 | 48/48 | 1 | 736 |
| Ordinary control | 24 | 48/48 | 48/48 | 48/48 | 0 | 0 |

Across this deliberately mixed sample, the planned policy reduced link errors from 45,282 to 616. It achieved 240/288 exact paths. The model requested 97 extra transitions, bringing the total from 3,696 to 3,793. It added 38,412 grains to the shared 2,467,891. Of 663,552 links, 18,966 remained provisional. **Zero of the 644,586 links marked certain were wrong.** The simulator provided observations and scoring. Every forecast came from the frozen graph with its inferred routes.

### When one board cannot suffice

All 24 coupled worlds had a one-board impossibility certificate before probing. If a hidden site and both its possible destinations are independently ambiguous, placing all three grains blocks that site. Omitting any of the three leaves the omitted site's label hidden. Greedily finding disjoint triples proved that even the best single board would leave at least 182–297 independent choices per world, depending on the world. This claim allows arbitrary shared label maps. A stronger prior restricting the layout generator can change it.

The planner reduced unresolved links by 69.4%, from 62,010 to 18,966, and errors by 98.0%, from 30,434 to 616. Direct arrival rows could individually resolve 17,138 sites. Combining their equations guaranteed 18,941 before any answer. Including actual outcomes and departures resolved 21,522 of 31,005 independent sites. The [component check](math.md) found 8,467 remaining free binary choices across 9,483 unresolved sites. In each world 267–451 free choices survived. Replacing spatial completion with the old preference on the identical planned boards produced 9,410 errors. Spatial information helped complete the map even when it could not prove it.

On these layouts every policy missed every exact path. Planned mean interior and boundary motion IoU were 66.85% and 65.82%. Crossing and collision accuracy were 76.68% and 77.55%. Terminal motion IoU fell to 32.54%. Small map errors accumulated. The low-margin policy also made more wrong links than sampling among uncertain sites at equal cost, 4,558 versus 2,288. A local margin can miss the value of spreading observations across a large connected region.

### When smoothness fails

The scrambled controls preserved the material counts and destroyed local structure. Harmonic guesses made 4,808 errors against 4,768 for the old fallback. The observed chance-corrected neighbor agreement lay between −0.017 and 0.032 in all 24 cases, below the 0.25 threshold. Economy used the full design in all of them and got 48/48 paths. Only five scrambled worlds contributed to planned interior IoU because the other 19 had no interior motion. Every path was scored.

Economy also retained full planning on the coupled group because of the impossibility certificate. Across all groups it used 29,406 extra grains and 97 boards, achieving 216/288 paths. It traded 24 paths for 9,006 fewer grains. This policy is exploratory. On the random double omissions, only one world needed another observation. This illustrates why the engineered stress distributions should stay separate from ordinary performance estimates.

## Audit and next question

The [pilot](pilot.json) includes the original 188-site development case and is excluded from the fresh scores. The full record regenerated exactly. A [separate implementation](../../binary/replay116.py) replayed the target calibrations, pins, extra observations and 288 reference paths using flat destination counts. Simultaneously flipping the independently hidden choices preserved every checked observation. No policy marked such a witness certain. A second, post-score [graph traversal](../../binary/dimensions116.py) reproduced every planned uncertainty mask and residual dimension. The learner and independent replay packed 5,419 and 5,201 disjoint triples respectively, using different traversal orders. Both are lower bounds.

For 117, can the learner choose one representative of each still-free component, then design the next board around those representatives? The example in [the mathematical note](math.md) needs to distinguish 317 independent choices across 349 sites. Test a fresh matched-budget comparison against repeatedly probing the least confident sites and against reusing the first command. Preserve exact-path scoring and the distinction between a correct guess and a certified map.
