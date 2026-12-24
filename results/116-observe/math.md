# 116 · Counting choices without listing maps

[Experiment](report.md) · [Learner](../../binary/scope_measure.py) · [Equations](../../binary/scope_parity.py) · [Independent component check](../../binary/dimensions116.py)

The learner's question is whether changing a proposed map could change an observable board. It can answer part of that question before spending the board. The component count below is a post-score verification of the frozen model's rank and certainty flags. It used no additional transitions.

## Connections to earlier work

- [Contextual equivalence](../../docs/context.md) compares patterns by the contexts that distinguish them. Here two routes can be equivalent under the measured panels and disagree on a different intervention.
- The [exact-one work](../../research/bqp-cancellation-geometry/sudoku/solution_structure.md) separates supported alternatives from raw candidates. Here blocking proves actual independence for a subset of choices. The Sudoku theorem does not apply directly because empty destinations can have several senders.
- The [representation discovery example](../../research/bqp-cancellation-geometry/sudoku/invention.md) explains why parity alone can accept three senders. The planner checks fan-in before it counts an available equation.
- The [measurement analysis](../../research/bqp-cancellation-geometry/surviving_controls.md) asks which combinations can reach a specified readout. Here the readout is the next board. The linear calculation follows from this simulator's collision rule. It needs no circuit simulation.
- [113's cyclic projections](../113-buckets/report.md) and a spatial graph Laplacian play different roles. The first can certify that a board separates alternatives. The second ranks provisional guesses under a smoothness assumption.

## What is still possible after calibration?

Assume the recovered displacement sets and their common material correspondence. Work over all shared label maps. No condition on the number of regions is imposed. A resolved site takes its unique label. For a binary site let $z_i$ choose between its two surviving labels.

Suppose that whenever a grain at $i$ was present on any calibration panel, **both** destinations were occupied at the start of that panel. The site must also be unpinned. Either proposal is then irrelevant to every move. Changing any subset of these sites preserves every calibration board on both commands. Given one consistent map, $b$ such sites witness at least $2^b$ distinct maps. If these exhaust the unresolved choices and all other labels are fixed, the count is exact within this model. The witness need not be a possible draw from the region generator.

More generally an affine system on $b$ bits with rank $r$ has $2^{b-r}$ solutions when consistent. This is only an upper bound when some nonlinear constraints have been omitted. A pivot can depend on free variables. Only a unit row after reduction certifies an individual choice.

## Designing a measurement

For an empty destination with at most two possible senders, the indicator for exactly one proposal equals their sum modulo two. A grain contributes $z_i$ to one destination and $1+z_i$ to the other. An already known sender adds a constant. The coefficient matrix can be built before seeing the response. The response determines the right-hand side.

For a candidate board, reduce the homogeneous rows together with the history's homogeneous rows. If every vector in the kernel has zero at site $i$, every response fixes that site's value. This gives the planner the number of **individually recoverable** labels, distinct from rank. For example, one equation on two unknowns can identify their relative choice without fixing either one.

A shortcut is a cyclic projection $c(y,x)=(ay+bx)\bmod k$ with $k$ dividing 48. Suppose all selected origins project to one color, and the possible displacements have distinct nonzero projected shifts. Then all destinations start empty. Different shifts cannot share a destination because their colors differ. Equal shifts cannot collide because translation is injective. Each origin therefore has two private possible landing cells. With columns equal to differences of the two single-grain arrival vectors, $D^\top D=2I$. Each column carries a separately readable choice. The planner searches the projected shifts, without needing a dense matrix.

## A lower bound for every one-board design

For one command, take a blocked independent origin $i$ whose two candidate destinations $a,b$ are themselves blocked independent origins. If a board omits a grain at any member of this triple, that member's label remains invisible. If it contains all three, $i$ stays invisible. This argument also allows other occupied cells and obstacles.

Disjoint triples give distinct invisible sites whose alternatives can still be changed together. Pack triples for each command separately. The smaller count is a lower bound on bits remaining after **any** single board with either command. Greedy packing suffices for a valid bound. It need not give the maximum packing. The [independent replay](../../binary/replay116.py) visits triples in another order.

## Exact count after a binary measurement

For the independent audit, take a compatible map as reference. Write $f_i=1$ when an alternative flips its label. Consider a board containing only grains from the independent family, with at most two possible senders per initially empty cell. Build an undirected graph with one vertex per choice, including absent grains.

1. A destination with one possible sender anchors that sender at $f_i=0$. A flip would change the observed arrival.
2. A destination with two possible senders imposes $f_i=f_j$. Flipping one toggles the arrival parity. Flipping both preserves it.
3. A present origin is anchored if exactly one of its possible destinations newly filled. Changing its target would change its departure. An initially occupied destination never counts as newly filled.

These conditions are sufficient as well as necessary. The first two preserve every arrival, and the third then preserves every departure. Absence of a grain imposes no condition on its outgoing link. Within a component all flip indicators coincide. An anchored component is fixed. Every unanchored component can flip as a unit, independently. With $c$ unanchored components there are exactly $2^c$ possibilities within this family. The union of those components gives the full set of unresolved sites.

The [post-score checker](dimensions.json) skips unsupported cases instead of extending this claim to them. All 144 scored worlds met its conditions, including the no-query cases with zero unresolved sites. It reproduced every planned rank reduction and open-site mask by graph traversal. [Tests](../../binary/test_dimensions116.py) compare this count with exhaustive assignments on small boards.

### Worked example from seed 21600001

The learner found 1,284 independent choices. Its triple packings of 201 and 219 proved at least 201 bits must remain after a single board. It chose command 1 and 999 grains. Direct arrival rows identified 723 sites. Elimination guaranteed 820 individual labels before the answer arrived. After the answer and departure checks the total rank was 967. There were 349 unresolved sites in 317 unanchored components. The compatible family shrank from $2^{1284}$ to $2^{317}$ and still produced 16 incorrect provisional links.

This also gives a specific next question. A further board must include a grain from each remaining free component to identify the full map. One representative per component is sufficient when their possible landing cells are empty and disjoint. Whether to choose different representatives, combine overlapping equations or spend additional boards is open. No second board was used here.
