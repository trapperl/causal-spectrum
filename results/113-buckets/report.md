# 113 · Four boards cover even the hardest direction triples

**Passed.** The [112 enumeration](../112-stencil/coverage.json) found 312 direction triples for which the original planner needed 16 boards per command. The new planner used four on every one. Target calibration fell from 4,992 transitions to 1,248 with the same total number of placed grains. Both designs recovered every link and predicted every cell on all 312 paths.

| Calibration on new layout | Boards per command | Correct links | Boundary motion IoU | Exact crossings | Exact collisions | Exact paths |
|---|---:|---:|---:|---:|---:|---:|
| Group residues into intervals | 4 | 100% | 100% | 100% | 100% | 312/312 |
| Shuffled intervals | 4 | 78.12% | 15.43% | 21.98% | 18.88% | 0/312 |
| One board per residue, as in 112 | 16 | 100% | 100% | 100% | 100% | 312/312 |
| True destinations | 0 | 100% | 100% | 100% | 100% | 312/312 |

## What changed

The old planner chose a modulus k and put each residue of ay + bx on a separate board. The new planner first tries three colors modulo three. If that fails, it projects each site onto a circle with 48 positions and groups the residues into four intervals, 0–11, 12–23, 24–35 and 36–47. It searches for coefficients a, b that separate the projected displacements by **at least 12 positions around the circle**. Requiring gcd(a, b, 48) to divide 12 gives four equally populated intervals.

Two sites in the same interval are at most 11 positions apart on the circle. If two distinct sources on one board could reach the same destination, their projected difference would be a difference of two displacements, at least 12 positions apart. Thus their possible destinations are disjoint. For the same reason, at most one of a grain's destinations is occupied. This lets the frozen graph distinguish a blocked link from the alternatives using [111's decoder](../111-design/report.md).

## When are three boards enough?

Assume that every origin must be tested and possible destination sets of simultaneous probes must be disjoint. Each grain reserves three destinations, so a board holds at most 768 test grains. Covering all 2,304 origins takes at least three boards. At equality every origin appears once. Give each origin its board number as a color.

Two sites whose difference equals a difference of displacements cannot share a color. Translate the three offsets to 0, u and v. For any x, the sites x, x+u, x+v must have three different colors. So must x+u, x+v, x+u+v. Consequently x and x+u+v have the same color, and x−u has the color of x+v. Three consecutive sites along u therefore always have three different colors. The colors repeat with period exactly three.

If any two offsets coincide modulo three in both coordinates, choose their difference as u. Then 16u is zero on the 48 × 48 torus. A sequence with period exactly three cannot close after 16 steps. Such a triple requires at least four boards.

Conversely, suppose the offsets are distinct as vectors modulo three. Each of their three pair differences rules out one line of coefficient pairs (a, b) over the field of three elements. Three lines through zero cover at most seven of the nine pairs. Some pair separates all three residues, giving three boards.

An [independent exhaustive check](../../binary/bucket_audit.py) verifies a balanced four-board projection for every remaining triple. For each difference it marks projections that separate the pair, then intersects the three masks. It also counts the three-board cases independently by choosing one point from each of three distinct residue classes.

| Minimum under these separation and coverage conditions | Unordered triples in the search window |
|---|---:|
| 3 boards | 542,208 |
| 4 boards | 234,008 |
| Unresolved | 0 |

This covers all 776,216 unordered triples from the 168 noncentral positions in the 13 × 13 window on this torus. It establishes a property of the probe geometry **given the right direction set**. It makes no claim of optimality over designs that exploit collisions, region priors or joint information across commands.

## Forecast study

The stress test used each of the 312 hardest triples once, shuffling them into 156 pairs and randomizing the assignments to materials. Each pair defined two commands in a fresh world. The learner had to rediscover the directions from eight ordinary source transitions per command, an additional 2,496 transitions in each calibration strategy. This brings total calibration from 7,488 to 3,744 transitions. The same 74-byte graph from [110](../110-probes/report.md) served all worlds without refitting. Discovery recovered all 312 sets. The candidate decoded all 718,848 links with a unique exact signature per site and command.

Each target layout provided a fresh start. The two complementary 32-step forecasts for each method were locked before revealing the outcomes. There were 1,234,633 crossings and 749,915 collisions. Each event requires all participating sources and the destination to agree before and after. Results are means over the 156 paired worlds. This deliberately selected set measures the difficult cases for the old design. It does not estimate the usual gain under uniform sampling.

The gates required all direction sets, at most four boards against 16, zero wrong or ambiguous links, at least 95% exact paths, 98% on all five motion and event rates, 5% activity and at least 50 crossings and collisions per world on average. Boundary, crossing and collision gains over shuffled boards had to exceed twice the paired standard error. The boundary lower bound against 16 boards had to exceed −0.01.

[Scored record](summary.json) · [Independent count](coverage.json) · [Implementation](../../binary/scope_buckets.py) · [Tests](../../binary/test_scope_buckets.py)

Run `python binary/scope_run.py results/113-buckets --audit` for full replay and `python binary/bucket_audit.py` for the independent count.
