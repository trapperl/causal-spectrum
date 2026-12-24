# 111 · When a grain stays still, which way was it trying to go?

**Passed.** Three controlled boards per command recovered all 110,592 links in 24 new layouts. The [74-byte graph fitted in 110](../110-probes/summary.json) stayed frozen. It predicted every cell on all 48 new 32-step paths, including 71,764 crossings and 27,186 collisions. Calibration used half as many transitions as the six-board design and the same total number of placed grains.

| Method | Boards per command | Correct links | Boundary motion IoU | Exact crossings | Exact collisions | Exact paths |
|---|---:|---:|---:|---:|---:|---:|
| Designed probes, model decoding | 3 | 100% | 100% | 100% | 100% | 48/48 |
| Same boards, departure votes from 108 | 3 | 66.59% | 25.97% | 33.74% | 30.10% | 0/48 |
| Shuffled placements, model decoding | 3 | 86.04% | 18.85% | 21.92% | 18.11% | 0/48 |
| Require every destination open | 4 | 100% | 100% | 100% | 100% | 48/48 |
| Original design and votes from 110 | 6 | 100% | 100% | 100% | 100% | 48/48 |

## How to ask a more informative question

The experiment supplies three possible displacements, one row forward and one column left, straight or right. For each divisor k of 48 the planner searches colors of the form (ay + bx) mod k. One board contains all the grains of one color. If the three displacement residues differ, two sources on that board cannot share a possible destination. A shared destination would force the two displacements to have the same residue. Requiring all three residues to be nonzero gives the four-board solution (2y + x) mod 4.

Allowing one zero residue gives **x mod 3**. Fill every third column. A grain can move left or right into an empty column. Its straight destination is occupied at the start of the step, even if that other grain later moves. A grain that stays put therefore identifies the straight link. This inference depends on deterministic moves and synchronous blocking.

The decoder predicts the outcome of each candidate direction with the frozen graph. For each source it compares the departure bit and the arrivals at initially empty candidate sites with the observation. It picks the smallest number of discrepancies, breaking ties by the first direction. There was exactly one perfect match per link. On shuffled boards 26,939 links lacked a unique perfect match. Each shuffled board has the same 768 grains as its unshuffled counterpart and every source appears once.

The older departure vote saw no evidence at 36,950 stationary grains and defaulted to left on a tie. Its error count depends on this tie rule. Defaulting to straight would happen to solve those ties here. The comparison measures the behavior of the saved algorithm and does not establish that all simpler decoders must fail.

## Why two fixed boards cannot guarantee recovery

Consider a single command and arbitrary independent links, with identical grains and only the before and after boards visible. Every site must be probed at least once. Call the sites probed only on the first board A, and those probed only on the second B.

1. Each A must have at least two empty candidate destinations on the first board. Two blocked choices would look identical. Each empty site there is a B. The same argument applies with the boards exchanged.
2. Two adjacent A sites share two possible destinations. If both are empty, swapping their destinations gives identical observations. With one empty, a collision there looks the same as both grains choosing the blocked site. With neither empty, step 1 fails. Other sources can be fixed to avoid the contested site. Hence adjacent A sites are impossible, and so are adjacent B sites.
3. An A now forces two B sites diagonally below it. Each B has both diagonals open on the second board and its center blocked. The pair can collide on their shared diagonal or both choose their blocked centers, again giving identical observations. Other sources can avoid that shared site. Neither of the two B links affects the first board.

Symmetry excludes a B as well. With every site probed twice both boards are full and reveal nothing. This lower bound concerns **fixed, single-command, one-step probes on unrestricted fields**. It does not cover adaptive designs, using correlations between commands, or exploiting the geometry of the particular regions.

## Scoring and reproduction

Each world contributes one paired observation per contrast. Both complementary paths were frozen for every method before scoring on a fresh start. A path requires every cell correct at all steps. The decision required zero wrong or ambiguous links, evidence of stationary grains, at most three boards (four with open destinations), 95% exact paths, 98% on all five motion and event rates, 5% activity and 50 crossings and collisions per world on average. Boundary, crossing and collision gains over both three-board controls had to exceed twice their paired standard error. The lower bound for boundary motion against each longer design had to exceed −0.01.

[Implementation](../../binary/scope_design.py) · [Tests](../../binary/test_scope_design.py) · [Record](summary.json)

Run `python binary/scope_run.py results/111-design --audit` to replay every observation and forecast. The tests also check the frozen graph directly on all 144 local feature assignments compatible with a grain contributing to its destination count.
