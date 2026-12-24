# 112 · Learn which directions are possible before choosing probes

**Passed.** From eight ordinary transitions per command on a source layout, the learner recovered all 48 sets of displacements across 24 worlds. On a different layout in each world it then used 158 controlled transitions in total, averaging **3.29 per command**. It recovered all 110,592 destination links. The same frozen graph from 110 predicted all 48 paths of 32 steps exactly, including 150,493 crossings and 96,273 collisions.

| Target calibration | Correct links | Boundary motion IoU | Exact crossings | Exact collisions | Exact paths |
|---|---:|---:|---:|---:|---:|
| Discovered directions, designed probes | 100% | 100% | 100% | 100% | 48/48 |
| Discovered directions, shuffled probes | 76.08% | 14.90% | 20.69% | 16.73% | 0/48 |
| Discovered directions, ordinary boards | 59.15% | 11.11% | 15.41% | 7.02% | 0/48 |
| Supplied unordered directions, designed probes | 100% | 100% | 100% | 100% | 48/48 |
| True links | 100% | 100% | 100% | 100% | 48/48 |

## From observations to a set of directions

A world has three hidden materials. For each command the simulator chooses three different offsets from the 168 noncentral positions of a 13 × 13 window. It draws the two triples independently. The learner receives the window and the observed boards. It does not receive the number of directions, their values, or the material labels. It assumes a fixed link per site and command and the same possible directions on the two layouts.

Whenever a grain departs from a site, its true destination must change from empty to occupied. At that origin intersect the relative positions of all such arrivals across its departures. A single survivor certifies a direction. Pool these certified directions over origins, separately for each command. Multiple survivors provide no certificate. Within this model a true direction cannot be eliminated, but a rare direction may go unwitnessed.

After two source boards, 0/48 sets were complete. After four, 47/48 were complete. After eight, 48/48 were complete. At eight, each recovered direction had between 21 and 76 certifying origins. Only the eight-board version determined the target probes. The source cost was 384 transitions, in addition to the 158 on targets. The graph's earlier training cost is separate.

On the target layout the planner uses [111's coloring and frozen-model decoder](../111-design/report.md). It chose three boards for 34 commands and four for 14. Shuffling preserves the number of grains on each panel and visits every origin once. The ordinary-board control uses the same number of transitions and the coincidence votes of 108. This changes both observations and decoder. The simulator provides outcomes only during calibration and evaluation. The graph still receives routed cell states and capped counts of possible arrivals. The 74 bytes exclude these operations and the per-layout links.

## What the sample missed

An [independent post-score enumeration](../../binary/stencil_audit.py) checked all 48 plans for minimality within the tested family and counted **all 776,216 unordered triples**. A plan assigns one board to each residue of (ay + bx) mod k, with k dividing 48. The table gives the least k separating the three displacements in that family, assuming the full set has been discovered.

| Boards | Triples |
|---:|---:|
| 3 | 542,208 |
| 4 | 195,148 |
| 6 | 22,672 |
| 8 | 14,636 |
| 12 | 1,240 |
| 16 | 312 |

For each pair of offsets, the checker marks every coefficient pair that gives different residues. A triple is separable when the three masks share a bit. The exact uniform mean is 3.453 boards. The 24-world sample omitted all 38,860 triples requiring more than four in this family. The count is a property of the planner and does not measure whether the source observations recover the directions.

## Decision and checks

Each world contributes one observation to each paired contrast. All five methods lock both paths before the first held-out outcome. Required checks were complete direction recovery, no wrong or ambiguous links, at most six target boards per command on average, 95% exact paths and 98% for the five motion and event measures. Activity had to reach 5%, with 50 crossings and collisions per world on average. Boundary, crossing and collision gains over shuffled and ordinary starts had to exceed two paired standard errors. The boundary lower bound against supplied directions had to exceed −0.01.

[Record](summary.json) · [Exhaustive counts](coverage.json) · [Learner](../../binary/scope_stencil.py) · [Simulator and scorer](../../binary/stencil_world.py) · [Learner tests](../../binary/test_scope_stencil.py) · [Simulator tests](../../binary/test_stencil_world.py)

Run `python binary/scope_run.py results/112-stencil --audit` for full replay and `python binary/stencil_audit.py` for the independent count.
