# 114 · How does the model know what to ask next?

**Missed one requirement.** The model recovered 126 of 144 direction sets (87.5%). The [protocol saved before scoring](https://github.com/trapperl/causal-spectrum/commit/c62de658692b2fea7ee36efada14a7a405adfb33) required 90%, or at least 130. Every other decision check passed. The model chose a useful observation on **82 of 82 attempts**. It missed 18 opportunities because it found no contradiction in its source observations.

At the same observation cost, the active model made **112 of 144 exact forecasts**, compared with 26 for random selection. A forecast counts only if every cell matches at every one of 32 self-fed steps. The experiment used the [74-byte prediction graph from 110](../110-probes/summary.json) without retraining.

## What the model asked

In world 21400000, command 0, the learner knew two possible moves, (1, 4) and (6, −2), expressed as (row, column) displacements. At just one origin, row 6 and column 32 counting from zero, the observed arrivals ruled out both. Nine other moves remained possible. The learner put a single grain there on an empty source board. It moved six rows and five columns, revealing (6, 5). The random probe rediscovered (6, −2). On the new layout the active method got all 2,304 links for this command right. The random method accepted 689 wrong links as unique matches.

### Why that question works

For an origin s, write O(s) for the times it contains a grain, D(s) for the times that grain departs and A(z) for the times an empty site z fills. A displacement d can be true only if

$$
D(s)=O(s) \cap A(s+d).
$$

A departure fills the destination. A grain that stayed cannot have aimed at an empty cell that filled. It would have moved there or caused a collision cancelling the arrival. Packing the eight observation times into one byte lets the program test the equality with integer operations.

The learner keeps all offsets that survive the test at each origin. A singleton certifies a direction. If an occupied site's remaining options have **no overlap** with the directions already certified, there must be a missing direction. Put one grain at that site in isolation. There is no blocker or rival, so its endpoint reveals the answer. The detector never consults the true direction count.

When several sites qualify the learner picks one with the most remaining possibilities. Under a uniform local prior this maximizes the answer entropy, log₂ of that count. Disjointness alone guarantees novelty. The comparison tests the whole selection policy and does not isolate a separate advantage for the entropy tie-break.

## Matched comparison

In 72 worlds one material covered 1, 4 or 16 of the 2,304 source sites, with 24 worlds per size. On fresh target layouts it covered 635–857 sites. Each world had two commands. Each command had eight ordinary source transitions and four designed target transitions, visiting every target origin once. Each active or random intervention used one extra source transition with one grain. Both methods received the same alarms, chose before seeing either answer and spent **1,810 transitions each** across these worlds. Random drew uniformly from previously occupied sites with multiple remaining options. It found one new direction in 82 draws.

| Method | Extra probes | Complete sets / 144 | Exact paths / 144 | Wrong links accepted / accepted | Boundary motion IoU |
|---|---:|---:|---:|---:|---:|
| Active | 82 | 126 | 112 | 7,788 / 322,061 | 81.88% |
| Random | 82 | 45 | 26 | 40,384 / 279,156 | 30.28% |
| Fixed departure evidence from 112 | 0 | 34 | 18 | 44,252 / 273,358 | 25.20% |
| Passive, including stationary grains | 0 | 44 | 26 | 40,384 / 278,299 | 30.22% |
| Pooled contradictions | 0 | 83 | 70 | 26,700 / 301,617 | 56.47% |
| Supplied directions, hidden map | 0 | 144 | 144 | 0 / 331,776 | 100% |

A link is accepted when exactly one candidate gives a perfect signature. This is conditional on the candidate list. Ambiguous or unmatched guesses still count in forecasts and overall errors. Active accepted 97.07% of all links and was wrong on 2.42% of those accepted, versus 14.47% for random. Across all links, active made 15,994 errors. Pooled inference adds a unique direction shared by all contradictory sites when one exists. It costs no extra observation, but relies on a shared missing explanation.

The 72 worlds are the paired units. The exact-path gain over random was 59.72 percentage points with a paired standard error of 5.82 points. Direction recovery gained 56.25 points with a standard error of 4.42 points. Each gain also exceeded two paired standard errors against fixed and passive methods, as did the reduction in wrongly accepted links per total link. The [scored record](summary.json) includes the counts, all gains and the failed recovery decision.

## Where the detector went silent

| Source | Incomplete after passive evidence | Alarms | Silent misses | Complete after active queries | Exact paths |
|---|---:|---:|---:|---:|---:|
| 1 rare site | 45 | 28 | 17 | 31/48 | 18/48 |
| 4 rare sites | 40 | 39 | 1 | 47/48 | 46/48 |
| 16 rare sites | 15 | 15 | 0 | 48/48 | 48/48 |
| Ordinary source, separate control | 0 | 0 | 0 | 48/48 | 48/48 |

The [independent source replay](replay.json) reproduced all 192 decisions, including both query selections and their answers. Stationary evidence was essential to rule out the known directions at six selected sites. Of the 18 missed command sets, the missing material never held a grain in two, held grains that never left in 14, and produced departures that were consistent locally with a known direction in two. No alarm was false.

## What the missed cases teach us

Two [post-score checks](ambiguity.json) examined the limits of the evidence. Neither changed a scored prediction.

1. **Could the source have looked exactly the same under different rules?** Even when given the source layout and the other two true directions, five of the 18 cases admitted multiple displacements that reproduced every source observation. In two cases all 166 permitted alternatives including the actual direction were indistinguishable. For the other 13 the extra information given to this diagnostic singled out the truth. The learner itself did not have that information.
2. **Should the model recheck its map after seeing the target?** Applying the local contradiction test to the four existing target boards exposed 17 of the 18. Replaying those same boards with the decoded map and frozen graph revealed discrepancies in **18/18**, with **0/174** flags on complete sets across both study and control worlds. For example, in world 21400052, command 1, the local check was silent but the reconstructed boards differed in 92 cell values.

A replay error identifies an inconsistency. It does not, by itself, say which grain to probe or guarantee recovery. A fresh study should test whether the model can use this signal to repair a map within a fixed budget. The evidence here assumes deterministic synchronous moves, full observations, a fixed link per origin and command, an allowed search window, and controlled resets. The 74-byte graph excludes the routing tables, planner and observation logic.

## Reproduce

[Protocol](protocol.md) · [Learner](../../binary/scope_questions.py) · [Experiment](../../binary/scope_inquiry.py) · [Tests](../../binary/test_scope_inquiry.py) · [Independent replay](../../binary/replay_inquiry114.py) · [Post-score checks](../../binary/ambiguity114.py)

Use Python 3.12.16 and NumPy 2.3.5 from the project root. The first command replays all six policies and checks the saved record. A verified record can contain a failed decision.

~~~sh
python binary/scope_run.py results/114-inquiry --audit
python binary/replay_inquiry114.py
python binary/ambiguity114.py
python -m unittest discover -s binary -p 'test_scope_inquiry.py'
~~~
