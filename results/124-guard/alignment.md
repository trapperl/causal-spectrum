# The unresolved map in world 22400028

**Post-score diagnostic.** This single world accounts for all 1,460 wrong links and all 28 incorrect endpoint forecasts in [124](report.md). The original system marked every site provisional. It reproduced the eight target calibration boards perfectly, then failed both independent 32-step paths. Two additional observations recovered all the links. Log search then solved the same four goals without a retry. The [diagnostic](alignment.json) leaves the original observations, scores and decision untouched.

[Code](../../binary/alignment124.py) · [Tests](../../binary/test_alignment124.py) · [Frozen study](protocol.md)

## What the observations allow

Condition on the observed displacement sets, the frozen deterministic graph, complete board observations, and a shared but otherwise arbitrary material map on the target. Each of three materials has one distinct displacement under each command. The correspondence between the two sets is unknown. No source pairing, spatial regularity, hidden seed or goal board supplies additional evidence about the target. A new measurement places grains on a reset board and observes one command for one step. Cost counts boards and total grain placements.

The addresses wrap on a 48 × 48 grid. In the order used by the learner, the row and column displacements are

| Index | Command 0 | Command 1 |
|---|---|---|
| 0 | (−3, 3) | (1, 3) |
| 1 | (−1, −6) | (2, −6) |
| 2 | (2, 1) | (2, −1) |

The [original constraints](../../binary/scope_consistency.py) propagate observed departures, occupied destinations, required arrivals, and one isolated target observation per command. They eliminate four of the six permutations. The two survivors match index 2 to itself and either preserve or exchange indices 0 and 1. The [binary solver](../../binary/scope_measure.py) requires a unique alignment. It abstained. The fallback guessed 725 links incorrectly for command 0 and 735 for command 1.

The remaining ambiguity can be counted exactly.

1. **There are 1,440 independent binary choices.** Command 0 leaves 1,479 sites unresolved and command 1 leaves 1,491. The intersection has 1,440 sites. Under either alignment, each such site has exactly two choices. Every other site is fixed once the alignment is known.
2. **Every combination is possible.** For each alignment, the code constructs a complete map and verifies the original panels and isolated observations. Each of the 1,440 sites was probed once on the four panels for each command. Both candidate destinations were occupied whenever that site had a grain. Under the graph, neither proposal can move it or affect a different arrival. Any subset of these sites can independently switch labels without changing a single observed cell.
3. **The alignment contributes one more bit.** At site 1056 the second command is already determined, but the first has different displacements under the two alignments. The two sets of maps are disjoint. Their union contains $2 \times 2^{1440}=2^{1441}$ distinct joint route maps.

The proof uses necessary constraints to bound the count above, then constructs enough valid maps to meet that bound. It does not assume that constraint propagation is generally sufficient.

## Why fewer observations cannot work

Every independent site must have a grain on at least one new board. Otherwise changing its outgoing links is invisible. With just 1,440 grain placements, every one of those sites would be probed exactly once and no other site would be probed. Reverse the correspondence of indices 0 and 1. At each independent site choose the label that reproduces the direction for the **one** command observed there. Complete the fixed sites according to the reversed alignment. Every measured proposal and therefore every response is unchanged. This argument also covers adaptive schedules because identical prior answers lead to the same subsequent boards. At least **1,441 placements** are necessary.

One board cannot suffice at any grain budget. It would have to occupy all 1,440 independent sites. The code counts 763 such origins for command 0 and 814 for command 1 whose two candidate destinations are themselves independent sites. At any one of those origins both destinations would be blocked, leaving that origin's label unobserved. At least **two boards** are necessary.

## A construction meeting both bounds

Take all 1,440 independent origins and the first separating site, 1056. Use command 0 on two reset boards. Put a grain on the first board if the origin's row divided by two and rounded down is even, and on the second otherwise. This places 718 and 723 grains respectively.

All candidate moves on these sites are (−3, 3) and (−1, −6). Their difference is two rows and −9 columns. A translation by this difference exchanges the two stripe colors, including across the wraparound edge. This is the [two-color construction from 118](../../binary/scope_coloring.py).

- Within either board, distinct occupied origins cannot share a candidate destination. A collision between the two shifts would require origins in opposite colors. A single shift is already one-to-one.
- The two candidate destinations of a single origin have opposite colors. At least one is empty. If a grain arrives, its location identifies the direction. If neither candidate receives a grain, only the blocked choice can explain the observation.

Read site 1056 to fix the alignment. In this world the first two labels swap. Combining the measured choices with the other forced labels gives all 4,608 links. The algorithm plans both boards before seeing either answer. Ground truth enters the evaluation and the observation function, never the board design.

## Checks and limits

The code verifies that the repaired map replays the original panels and both new boards. The two complementary paths went from 24,216 and 24,340 cell errors to zero. The unchanged original planner then solved the 8-, 16-, 24- and 32-step goals on the first pass. The tests also generated three alternate assignments per alignment. All six reproduced the pre-existing panels and were recovered exactly.

These are conditional bounds for this observation interface and this evidence. A generator-specific prior, a trusted correspondence from another world, additional observations, or longer trajectories could change them. Fresh tests should determine how often the certificate applies and what to do when its assumptions fail.
