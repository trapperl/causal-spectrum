# Learning transformations from conflicts

[Solver](adaptive.py) · [Map finder](map_search.py) · [Verification](map_checks.log) · [One-path construction](map_witness.py) · [Earlier representation learning](representations.md)

A triangle with three colors stalled the [previous adaptive pipeline](adaptive_checks.log) even with 64 probes. Its probes asked whether a choice was impossible. Every allowed assignment to one edge extends to a coloring, so those probes cannot help. We now ask whether one choice can be **moved** to another without losing feasibility. Starting from just the permitted tuples, the engine found five verified maps to one representative of the six choices on a single edge. Existing pair filtering then returned a valid coloring.

The new stage starts automatically when the previous pipeline stalls. It builds a graph from shared tuple choices, looks for alternatives with matching structural signatures, and tries to construct a permutation between them. It can even use the previous pair solver on possible images of choices. On success it checks the permutation and removes redundant possibilities. The algorithm designs the individual transformations. We supplied the representation, the tests for useful transformations and the fallback order.

## What transferred

We fixed the code and protocol (source revision `1fcc596159`) before generating [these cases](map_plan.md). Unknown always counts as undecided. The previous adaptive pipeline includes equations, symbol discovery, events and up to 64 one-level probes. The extension adds weighted maps after failure. The maps-only column starts with events and pair filtering.

| Problem | Previous adaptive | Maps only | Extended adaptive |
|---|---:|---:|---:|
| 12 graphs at 40% edge probability | 4 | 8 | 9 |
| 12 graphs at 65% edge probability | 8 | 12 | 12 |
| 6 grids missing three symbols | 0 | 4 | 4 |
| 6 grids missing four symbols | 0 | 0 | 0 |

[Graph results](map_graph.log) · [Sudoku results](map_grid.log) · [End-to-end check](map_integration.log) · [Generator](map_transfer.py)

The graphs have seven vertices and independent color renamings. Exhaustive enumeration found 14 feasible and 10 impossible instances. All nine extra decisions were colorings. The Sudoku grids are shuffled cyclic 9×9 examples with multiple solutions. Requiring a permutation to preserve the family of exact-one groups as well as the weights solved only one of the twelve. The earlier [dedicated transformation solver](transforms.md) solved all six three-symbol cases and none of the four-symbol cases. These comparisons establish no overall Sudoku record. The new stage works directly on unnamed tuple events and improves the adaptive pipeline.

A second test isolates discovery of maps. Each input has three classes of eleven elements joined in a triangle by perfect matchings or their complements. Matching around the triangle yields a permutation of the first class. Renaming its elements conjugates that permutation. Conversely a conjugacy extends along two matchings and respects the third by the cycle condition. Comparing cycle lengths therefore supplies independent ground truth. Ten of twenty pairs admit a map. Greedy refinement found six. Turning images into pair problems with a budget of 400 candidate images found all ten. The exact rule below also found all ten and decided the ten negative cases. [Log](map_links.log)

## Why forgetting the names of the requirements works

Use [shared tuple events](alphabets.py). Each group requires exactly one event. Pairs that cannot coexist conflict. Keep all within-group conflicts, plus those found by [pair support](partners.py). Let m be the number of group occurrences, counting repeated groups, and let w(x) count how many groups contain event x. For any conflict-free set S,

$$
\sum_{x\in S}w(x)=\sum_{j=1}^m |S\cap G_j|\leq m.
$$

Each summand on the right is zero or one. Equality holds exactly for a cover. Thus a permutation preserving weights and conflicts acts on covers even if a whole named group maps to a set absent from the group list. This is why a general graph operation can act on a Sudoku grid without knowing which vertices encode rows, boxes or digits. The implementation checks the actual weights and compatibility masks before using any map.

**Batch rule.** Choose a target b in one exact-one group. For each source a in a subset of its other options, find a verified permutation taking a to b. A cover contains at most one of the sources. Apply the corresponding permutation if there is one. The resulting cover contains b and avoids every source. Covers avoiding the sources are already usable. Deleting this whole batch therefore preserves feasibility. All later certificates use the restricted problem. This argument does not preserve the number of solutions.

## When discovery is guaranteed

For each vertex, start with its coverage weight as a color. Refine by its previous color and the multiset of neighbor colors until stable. Isomorphisms must preserve every round, by induction. For a prescribed image a to b, give a in one copy and b in the other a common fresh color and refine the copies together. Different color histograms exclude a map. Stable colors alone do not certify one.

**Proposition.** The finder decides existence of a weight- and conflict-preserving permutation with a specified image whenever, after that initial rooted refinement, every pair of classes has one of four adjacency patterns. These are empty, full, a perfect matching or its complement. Within one class disregard the diagonal. The class sizes can be unbounded. In particular the condition always holds when every stable class has at most three vertices.

**Proof.** Stability gives a constant neighbor count from one class into another. A nonuniform matching or its complement has a unique exceptional neighbor or nonneighbor per vertex, with the two classes equally large. When both conventions work, use neighbors in both copies. Each resulting link is reversible and carries the name of its destination class. The uniform adjacencies need no further checks. Matching degrees and class sizes determine which convention to use, and mismatching degrees would already rule out an isomorphism.

Pick an unmapped vertex. Try each unused target in its class. A proposed image determines all images along exceptional links by following the same class names. Inconsistent paths or duplicate images reject that root. A successful propagation maps a whole connected component bijectively onto a target component, since the image is closed under every reversible link. A different successful pairing for this component can be exchanged with the first by composing their isomorphisms. Thus taking the first success preserves existence of a full match. Continuing proves completeness. Within a class of size at most three a regular simple graph is empty or complete. Between distinct classes of sizes two and three, equal edge counts in both directions force uniform adjacency. Two equal sizes at most three allow only the four patterns above. A singleton also forces uniform adjacency. This proves the special case.

Outside that condition, the algorithm tries an explicit alignment. For a small enough unresolved problem it assigns one Boolean option to each possible image x to y, with exactly one image per source and one preimage per target. Two image choices must agree about adjacency and avoid collisions. The existing pair filter can discard unsupported choices in this second problem. The default budget is 96 potential images, above which this extra filter is skipped. Remaining ties get a single greedy continuation. A missed map is possible. Only a verified full permutation justifies deletion. Exact propagation after a greedy choice is exact only for the resulting restricted question.

For explicitly listed events and groups this pass costs polynomial time. There are at most quadratically many seed pairs per round. Refinement and greedy individualization each strictly split a class when continuing. Root testing in the matching case checks at most quadratically many root pairs with polynomial work per pair. The image problem has at most quadratically many options and pair filtering deletes entries monotonically. Each successful round removes at least one event. This bounds the map stage, with unknown allowed. It does not bound a complete search or the bit complexity of every earlier prototype.

The distinction between [constraint and solution symmetries](https://www.cs.ox.ac.uk/activities/constraints/publications/CP05symmetry.pdf) is established. [Colored graph isomorphism at multiplicity three](https://pages.cs.wisc.edu/~dieter/Papers/3gi.pdf) has stronger known complexity results for that special case. The proof here explains this specific implementation and its application to the project. We make no priority claim.

## A limit that persists with exponentially many solutions

For each of the eight undecided grids, we recomputed stable colors on the final graph. Within every remaining exact-one group the colors are all distinct. This rules out **every** permutation of the specified type taking any option to a different option of its group. More time on the map search cannot change that conclusion for these residuals.

For example, in [four missing symbols, case 0](map_grid.log), 149 surviving events have 50 stable colors. There are no same-color conflict pairs anywhere. An independent enumeration after the reduction found exactly **198** distinct valid completions. The solver never sees them. Taking t independent copies of this residual gives a finite constraint network with exactly 198 to the power t completions. Refinement on a disjoint union of identical graphs reproduces the colors in each copy by induction. Exchanging copies cannot send a choice to a conflicting one. Pair support stays closed because all cross-copy pairs have support independently. This proves a limitation of the deletion rule even for exponential multiplicity. The disjoint union is a constraint network. We have not embedded it as one larger Sudoku.

[Checks](map_checks.py) · [Results and counts for all eight stalls](map_checks.log). We also compared the map finder against all permutations for every simple graph on five labeled vertices and checked 1,000 small networks against explicit assignments. The latter included 317 deletion batches and 574 transformed covers using a source choice. The map pass left 18 networks undecided.

## Constructing one completion

We tried taking a whole stable class together and compared it to selecting the first event in the smallest unresolved group. Both continue pair filtering after each commitment. Neither backtracks. Stable color is only a necessary condition for symmetry and does not justify assigning a whole class together. These choices are guesses. If they lead to a contradiction the result is **unknown**. A completed witness is checked against the original tables.

On the original twelve grids the single path solved all twelve even without map discovery. This motivated a second freeze (source revision `4b1bbd50a0`) before a [fresh comparison](witness_plan.md) on twelve more 9×9 examples with four or five whole symbols erased. Six use additional permutations of the cyclic grid. Six use 40 random two-digit trades per grid. A trade swaps one connected component of the two digits under common row, column and box membership. Every affected unit contains both occurrences in the component, so validity is preserved. The resulting examples may be closely related.

| Fresh results | Completed | Committed choices |
|---|---:|---:|
| Single path alone | 12/12 | 136 |
| Verified maps, then single path | 12/12 | 93 |
| Verified maps, then whole classes | 3/12 | 50 including incomplete runs |

The second method also verified 100 maps. Fewer guesses do not establish less work. The optional adaptive witness step uses the simpler single path on the original problem after the previous stages stall. On the earlier 77 unique boards the single path alone completed 72 and failed on five. The earlier integrated method already solved all 77 with bounded probes. [Construction controls](witness_transfer.log) · [Failures on unique grids](witness_panel.log)

A next proof question is whether a proposed first choice can be certified by moving only completions that contain a competing choice. Such conditional maps need not preserve the whole weighted graph. The [earlier directed repairs](transforms.md) are one starting point.

## Reproduce

Run from the parent research directory with Python 3.12. The adaptive command reads one JSON object. Set maps to false to replay the earlier pipeline. Set witness to true to allow the additional one-path construction. The standard map stage needs no trial budget. A Python audit callback in map_search.solve receives the current masks and batch of maps before each deletion.

~~~sh
echo '{"sizes":[3,3,3],"relations":[[[0,1],[[0,1],[0,2],[1,0],[1,2],[2,0],[2,1]]],[[0,2],[[0,1],[0,2],[1,0],[1,2],[2,0],[2,1]]],[[1,2],[[0,1],[0,2],[1,0],[1,2],[2,0],[2,1]]]]}' | python -S -m sudoku.adaptive
sha256sum -c sudoku/map.sha256
sha256sum -c sudoku/witness.sha256
python -S -m sudoku.map_transfer graph
python -S -m sudoku.map_transfer grid
python -S -m sudoku.map_transfer links
python -S -m sudoku.map_checks
python -S -m sudoku.map_integration
python -S -m sudoku.witness_transfer
python -S -m sudoku.witness_panel "$CORPUS"
~~~

CORPUS is the [previous Champagne data](capacity.md). The exponential enumeration in the checks is for verification only.
