# 117 · Which unknowns can one observation resolve together?

**The planner settled 18,051 of 19,199 uncertain sites on 48 fresh coupled worlds.** It placed 16,091 grains, one per selected independent choice. The remaining 1,960 deductions came from connections to sites with no grain on the second board. Exact 32-step forecasts rose from **0/96 to 88/96**. Placing a grain at every uncertain site used 3,108 more grains and achieved 32/96.

**The experiment missed one of nine [frozen requirements](https://github.com/trapperl/causal-spectrum/commit/0a4425f2470803af5a15c99a51dd847903064093).** It required every starting ambiguity to consist of individually blocked sites. In one random double-omission control, four sites were already linked before the first board. The original policy resolved that world and got both forecasts right, but the extension declared the starting pattern unsupported. The decision remains a miss. A [separate diagnostic](early.json) explains the four-site loop below.

[Protocol](protocol.md) · [Mathematical derivation and sources](math.md) · [Pilot](pilot.json) · [Full scores](summary.json) · [Independent replay](replay.json) · [Residual bounds](limits.json)

## How the learner selected its next observation

The study reused [116](../116-observe/report.md) through its first planned board. No policy received a true label, group membership, generator identity or correct direction ordering. The mathematical routines are supplied algorithms operating on the observed moves. The frozen 74-byte graph from 110 predicts subsequent states given the inferred routing tables. Its size excludes those tables, the planner and the interpreter. No neural-network training was involved.

1. **Locate connected unknowns.** Use observed arrivals and departures to build equations specifying which pairs of site choices must agree or disagree. A known value anywhere in a connected group fixes the rest. Otherwise the whole group has one free bit. The [signed graph](../../binary/scope_components.py) found 17,238 free groups across 19,199 primary sites. Of these groups, 1,845 contained more than one site. The largest contained four.
2. **Choose representatives.** Some sites can answer the same question. Which one holds a grain matters because an occupied cell blocks incoming moves. The [planner](../../binary/scope_represent.py) found cycles and blocked paths that make measurements dependent. It selected representatives that avoided these conflicts and compared both commands before seeing either response.
3. **Predict the gain.** The design guaranteed 16,091 independent answers and 18,051 individually recovered sites. The measurements delivered exactly those counts. All 12 remaining incorrect links were marked provisional. One site controls a link under each of the two commands.
4. **Forecast and check.** All methods locked their predictions before the reference trajectories were scored. Every cell must match at every step for a path to count. Spatial estimates completed unresolved sites for forecasting. No estimate by itself was treated as proof.

The [mathematical note](math.md) traces three ideas to Quantum Reality and its P versus NP work. They are signed components, selection of independent representatives and comparison of what each measurement can distinguish. The new step here accounts for measurements that physically block one another. Tests evaluated every subset in 30 small geometries, including multiple representatives from one group. The optimizer matched the best arrival rank and recovered-site count on all 30.

## Primary comparison on 48 coupled worlds

The prior row stops after 116's observation. Other rows get one further board each. Planned, margin, uniform, first representative and repeated command use identical grain counts within each world. All policies use the same update and provisional completion rules.

| Policy | Additional grains | Free choices left | Unresolved sites | Wrong links | Exact paths / 96 |
|---|---:|---:|---:|---:|---:|
| 116 on these worlds | 0 | 17,238 | 19,199 | 1,230 | 0 |
| Least confident sites | 16,091 | 3,789 | 4,016 | 108 | 46 |
| Uniform uncertain sites | 16,091 | 3,723 | 3,879 | 228 | 13 |
| First representative of each selected group | 16,091 | 2,509 | 2,732 | 92 | 53 |
| Planned positions with the first command repeated | 16,091 | 2,133 | 2,295 | 92 | 58 |
| Every uncertain site | 19,199 | 2,181 | 2,320 | 146 | 32 |
| **Optimized representatives and command** | **16,091** | **1,147** | **1,148** | **12** | **88** |

The planner resolved 93.3% of the free choices and 94.0% of the sites. It removed 99.0% of the previous link errors. The same number of grains placed at the least confident sites touched only 14,953 distinct groups. Choosing distinct groups by size and uncertainty avoided duplicates, yet always using the first site in each group left many measurements blocked.

Mean gains were 59.75 resolved sites per world over least confidence (paired SE 3.18), 56.90 over uniform selection (2.18), 33.00 over first representatives (2.90) and 23.90 over repeating the command (3.20). Each exceeded twice its paired standard error. Exact-path gain over the prior was 91.67 percentage points (SE 4.03). The 48 worlds are the paired units. These decision rules have no multiplicity adjustment.

The planner changed commands in 32 primary worlds. Every primary comparison of the two optimized boards revealed some groups that the other board would miss. At seed 21700042 the commands tied at 343 bits and 390 sites, but shared only 320 group answers. A single rank count cannot tell which 23 answers each command uniquely supplies.

### How certain was a correct forecast?

Forty-three primary worlds had every link correct. A further world had two wrong links that neither reference path exposed. **Every primary map still contained uncertified labels.** The planner left 3–50 independent choices per world. A [post-score packing proof](math.md) showed at least 2–39 choices must survive any second board, depending on the world, with the first probe fixed. This includes information from departures. It assumes any shared label map consistent with the observations is allowed. A stronger geometric prior could shrink that family.

On the primary group, mean interior and boundary motion IoU were 99.39% and 99.36%. Crossing and collision accuracy were 99.59% and 99.65%. Final-step motion IoU was 97.76%. All planned maps replayed all of their observations exactly.

## Transfer, budgets and failures

| Distribution | Worlds | First boards | Second boards | Prior exact paths | Planned exact paths | Planned wrong links |
|---|---:|---:|---:|---:|---:|---:|
| Coupled | 48 | 48 | 48 | 0/96 | 88/96 | 12 |
| Shuffled coupled | 24 | 24 | 24 | 0/48 | 0/48 | 264 |
| Random double omission | 24 | 1 | 0 | 48/48 | 48/48 | 0 |
| Separated | 24 | 24 | 0 | 48/48 | 48/48 | 0 |
| Ordinary | 24 | 0 | 0 | 48/48 | 48/48 | 0 |

**Shuffling exposed a real limit.** On the permuted layouts 8,098 grains resolved 9,168 of 9,435 sites. Free choices fell from 8,365 to 267. The surviving guesses accounted for 264 wrong links. Every shuffled forecast path had at least one error. The component mathematics transferred, while spatial interpolation was unreliable. Only six shuffled worlds contributed to interior motion IoU because the other 18 had no interior motion. All 48 paths counted.

The total cost across the deliberately mixed sample was 3,696 calibration transitions including 240 isolated queries, 97 first boards and 72 second boards. The corresponding grain totals were 2,469,638, 76,780 and 24,189. Planned scored 232/288 exact paths against 144/288 after the first board alone. No policy certified an incorrect link. This sampling mix deliberately emphasizes hard worlds and cannot estimate how often they occur naturally.

### Why the grouping check failed

At seed 21700032, 779 sites had two choices after calibration. The learner counted 775 sites whose two possible destinations were always blocked. The other four occupied columns 0, 12, 24 and 36 on row 28. Their destinations formed a cycle. The observations already imposed three independent equations on these four sites. All four could switch together. They contributed **one** free choice.

The frozen rule required the blocked-site count to equal the binary-site count. It stopped the extension here, even though 116's first board resolved all 779 sites. There was no search timeout. Both commands finished uncapped in all 72 worlds where a second board was requested. The largest search stored 2,563 residual problems, below the 20,000-entry threshold.

The [post-score diagnostic](../../binary/early117.py) instead checked that each initially empty destination on each calibration panel had at most two possible senders. This let the learner form groups immediately. It found 776 degrees of freedom. A replacement first board on the original command needed just 776 grains to resolve all 779 sites. The counterfactual used only that replacement answer, recovered all 4,608 links and reproduced both paths. This is one reused case. It does not establish how broadly the earlier grouping rule will work.

## Verification and next experiment

The full record regenerated exactly. [Independent replay](../../binary/replay117.py) verified the target observations and 288 reference paths, then checked component digests, open-site masks and projected gains on all 143 eligible worlds. The unsupported world remains in the scores and has a separate diagnostic. [Residual bounds](../../binary/limits117.py) additionally proved that none of the 72 active worlds could become fully identifiable after a single additional board under the stated assumptions.

For 118, test grouping directly from calibration and designing the first board with the second one in mind. Keep the same two-board allowance, compare against frozen 117 on fresh seeds and include shuffled layouts. Measure how often the pair of boards can certify the entire map, even when a plan maximizing the first board's rank leaves hidden choices later.
