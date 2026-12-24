# 115 · Can the model locate a prediction error and repair its map?

**Passed all [prespecified checks](https://github.com/trapperl/causal-spectrum/commit/cdb8d449c5ff17a624fd653cbef6cf2ab9a3bed7).** On 72 fresh rare-material worlds, the 114 baseline missed 14 command-specific direction sets. Replaying the calibration boards identified all 14 with no false alarms. The active policy corrected all 12,109 wrong links, bringing exact forecasts from **120/144 to 144/144**. It used the same [74-byte graph from 110](../110-probes/summary.json) throughout.

The most economical successful policy first tried to explain the errors using the existing observations. In the primary group it solved every case without an extra target probe. On a separate stress test where the hidden move was always blocked, it needed an additional observation in each of the 24 affected commands.

## What the model did

1. **Replay.** Learn from eight source transitions per command, using [114's single-grain query](../114-inquiry/report.md) when a source contradicts every known direction. Decode four controlled boards on the new target layout. Use the decoded map and frozen graph to predict the same four transitions. A discrepancy marks a possible omission.
2. **Locate.** A departure with no new arrival at any known destination proves that this origin uses an unknown direction. If there is no such departure, look for a grain that stayed even though every known destination was open. A blocked hidden move could explain it. A collision with an unknown rival could also explain it, so the stationary test is a heuristic.
3. **Observe.** If the command still has its single query, place one grain at the chosen origin on an empty target board. Its destination reveals its link. No policy gets more than one isolated grain per command across source and target combined. The four original target boards are reused without redesign.
4. **Repair.** Restrict each origin's possible links by the observations. An empty destination that fills must have exactly one sender. If it stays empty, zero or multiple proposals are possible. Remove incompatible choices and repeat. The joint solver tries all correspondences between the two commands' discovered direction sets. It keeps assignments consistent with both commands and any isolated answers. It marks remaining ambiguity before choosing a fallback for prediction.

This uses a supplied assumption that the two commands act on the same partition of sites into materials, with distinct displacements per material for each command. It learns the correspondence without receiving the partition, its true ordering or the motion map. The search and the routing tables are outside the graph's 74 bytes.

## Exact 32-step forecasts

A path counts only if every cell matches at every step. Two complementary command streams share a fresh starting board per world. All eight policies locked their forecasts before held-out outcomes were computed. The first column is the primary test. The other groups are reported separately because they use different sampling conditions.

| Policy | Rare source / 144 | Ordinary control / 48 | Blocked / 48 | Both commands missing a direction / 48 |
|---|---:|---:|---:|---:|
| Active, solve jointly | 144 | 48 | 48 | 48 |
| Uniform random target | 126 | 48 | 12 | 8 |
| Random among rejected links | 142 | 48 | 48 | 30 |
| Active, solve separately | 128 | 48 | 0 | 16 |
| Infer without a target query | 144 | 48 | 0 | 46 |
| Selective query | 144 | 48 | 48 | 48 |
| 114 baseline on the same seeds | 120 | 48 | 0 | 0 |
| Correct direction sets supplied | 144 | 48 | 48 | 48 |

The primary set contains 24 worlds each with 1, 4 or 16 rare source sites. Its active forecasts reproduced 449,530 crossings and 286,327 collisions. Across the primary worlds, active targeting gained 16.67 percentage points in exact paths over 114 (paired standard error 4.42 points), and 12.50 points over uniform random targeting (3.92 points). The gain over random selection among rejected links was 1.39 points (1.39 points). That last comparison did not clear the study's two-standard-error threshold. The 72 worlds are the paired units.

### How much did another observation buy?

| Group | Shared source queries | Active target queries | Selective target queries | Wrong links before repair | Wrong links after selective repair |
|---|---:|---:|---:|---:|---:|
| Rare | 92 | 14 | 0 | 12,109 | 0 |
| Ordinary | 0 | 0 | 0 | 0 | 0 |
| Blocked | 14 | 24 | 24 | 18,383 | 0 |
| Both missing | 0 | 48 | 2 | 40,160 | 0 |

Active targeting hit a wrong origin and revealed a new direction on all 86 target queries. The same triggers with uniformly random sites found 29 new directions, and drawing randomly among rejected sites found 75. The primary active and matched controls used 1,834 total transitions apiece. The baseline and selective policy used 1,820. This includes eight source observations and four target panels per command, plus any isolated probes.

The inference-only comparison assumes a single missing offset. It intersects the offsets compatible with every unexplained departure and every arrival lacking a known sender. A unique survivor is a candidate for repairing the map. The selective policy uses this result without a target query only if both maps resolve completely and replay successfully. Across all four groups it spent **26 instead of 86 target probes**. Counting all calibration transitions, the totals were 3,588 and 3,648. These savings apply to this sample mix.

### Why pairing the commands mattered

In world 21500096, command 1, the model knew offsets (−4, −6) and (−1, −5). The four boards kept the missing horizontal move blocked. The predicted observations differed at 84 cell values. Both known destinations of the grain at (0, 0) were initially empty, yet the grain stayed. When isolated, it went to (0, 3).

The additional direction alone left 1,457 link choices unresolved for this command. Solving it alone reproduced all four boards with **658 wrong links**. Matching the direction classes to the other command resolved the entire map, fixing all 700 original errors. In all 24 blocked worlds, the separate-command solver found the right direction sets and still missed every path. In those same worlds the joint solver got all 48 paths exactly right.

## A counterexample from development

The [separate 12-world pilot](pilot.json) did not establish a supported primary gain and missed two of its four double-omission paths. In pilot world 15400125, both repaired maps reproduced the original panels and both isolated answers. Each command still had 188 unresolved sites, with 90 wrong fallback choices per command.

The [ambiguity check](ambiguity.json) verified that at those 188 unqueried sites the original material and an alternative material both point to occupied destinations under both commands. Their proposals cannot affect a move. Any subset of these sites can therefore switch labels without changing an observed transition. That gives at least **2¹⁸⁸ observationally equivalent assignments** if arbitrary shared label maps are permitted. Changing all 188 labels changed 114 and 134 cell values on the first step of the two held-out trajectories. These alternatives need not belong to the narrower Voronoi generator.

The same check found no such blocked alternatives on the full seeds. This does not prove all possible maps identifiable. A successful replay is a consistency test. The solver can overestimate ambiguity, and a confident answer still depends on the direction list and the shared-material assumption.

## Record and verification

[Protocol](protocol.md) · [Full record](summary.json) · [Independent query checks](replay.json) · [Learner](../../binary/scope_consistency.py) · [Runner](../../binary/scope_repair.py) · [Constraint tests](../../binary/test_scope_consistency.py) · [Study tests](../../binary/test_scope_repair.py)

The [flat-index checker](../../binary/replay_repair115.py) reconstructs the target observations, initial errors, all three target site choices and their isolated responses without the graph runtime or repair solver. A [second check](../../binary/ambiguity115.py) reproduces all 288 scored and 24 pilot reference paths and checks the alternative assignments. The main audit reruns the complete prediction and scoring pipeline.

Run from the repository root with Python 3.12.16 and NumPy 2.3.5.

~~~sh
python binary/scope_run.py results/115-repair --audit
python binary/scope_run.py results/115-repair --pilot --audit
python binary/replay_repair115.py
python binary/ambiguity115.py
python -m unittest discover -s binary -p 'test_scope_consistency.py'
python -m unittest discover -s binary -p 'test_scope_repair.py'
~~~
