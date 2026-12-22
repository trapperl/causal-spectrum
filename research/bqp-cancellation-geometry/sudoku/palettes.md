# Discovering which choices should become sets

[Solver](palette_sets.py) · [Tests](palette_checks.py) · [Results](palette_checks.log) · [Replay data](palette_proof.json) · [Previous obstruction](substitutions.md#3-an-infinite-limit-for-this-search)

The 36-row problem that stopped the substitution pass can now be refuted from its shuffled conflicts. The solver finds seven groups, each needing a distinct nonempty proper subset of three colors. There are only six. This is the earlier nine-versus-eight argument with the empty and full sets already accounted for.

The practical question was how to **find** those groups without knowing which rows represented ordered pairs. A pair of rows can have many of the same conflicts. Taking their common neighbors, then taking common neighbors again, finds two sides that must use disjoint sets of colors. Overlaps between different pairs of sides tell us which color sets must differ.

## Results

| Constructed square-box Sudoku | Verified missing digits | Outcome |
|---|---:|---|
| Ordered pairs, 9 indices | 18,866 | Active branch refuted |
| Ordered pairs, 8 indices | 13,096 | Second completion, 6,587 placements changed |
| Both directions, 4 indices | 6,436 | Active branch refuted |
| Both directions, 3 indices | 2,329 | Second completion, 1,206 placements changed |

Each compressed puzzle has a known inactive completion for clue generation. The solver receives the scrambled holes and missing symbols for each affected row and column. Box checks repeat column checks in this strip. The tests independently consume every missing symbol exactly once. An active contradiction eliminates a branch, never the whole puzzle. A constructed completion proves feasibility and does not force any placement. The existing pipeline still solves all 57 ordinary archived grids, with zero additional removals from the optional global pass.

## 1. The change of variables

A row requires one choice. Use the existing [matching and alignment routine](phases.py) to find regions whose neighboring rows forbid matched pairs of choices. Transport option names around the region and require consistent alignment. This gives a graph whose rows have $k$ common labels. Adjacent rows must differ. The alignment need not agree with any generator names.

Let $(P_i,N_i)$ be a complete bipartite subgraph with nonempty sides. Edges within a side are allowed. Put $S_i$ equal to the set of colors used on $P_i$. No row in $N_i$ can use any member of $S_i$. Thus $S_i$ is nonempty and proper. Every row in $P_i\cap N_j$ witnesses

$$
S_i\setminus S_j\ne\varnothing.
$$

Write this as an arrow $i\to j$. A single arrow implies different sets. Two opposite arrows imply **incomparability**, meaning neither set contains the other. These are necessary conditions even for a partial selection of bipartite subgraphs.

**Exactness criterion.** Suppose the chosen bipartite subgraphs cover all edges and each row lies on at most one positive and one negative side. Assign nonempty proper subsets satisfying all the arrows. For a row in both $P_i$ and $N_j$, pick any member of $S_i\setminus S_j$. For a single side use any member of the indicated set or its complement. Uncovered rows are isolated and can use any color. Every original edge crosses a pair of sides and therefore gets different colors. This proves equivalence of feasibility. The proposed sets may overestimate the colors ultimately used.

**Discovery.** For each pair of vertices with at least two common neighbors, take that common neighborhood and its full common neighborhood as the two sides. Deduplicate, sort by decreasing product of side sizes, and keep a candidate when it covers at least one remaining edge. Finish with stars centered at vertices of greatest remaining degree. A row used twice determines the XOR of two side orientation bits. Propagate those parity conditions. Abstain if there is a conflict or a row is used more than twice. The existence of a different cover remains possible.

**Construction.** When arrows form a directed acyclic graph, start source masks at $2^k-2$ and decrease by one per step of longest path. If every mask stays positive, each arrow goes from a larger integer to a smaller one. The larger mask has a bit absent from the smaller. For other instances the solver can also try equally sized subsets, taking only as many as needed. Both paths check the original assignment.

## 2. Two bounds and a reusable reduction

When every pair of groups has an arrow in at least one direction, their number cannot exceed $2^k-2$. With arrows in both directions the stronger bound is

$$
w(k)=\binom{k}{\lfloor k/2\rfloor}.
$$

Here is a proof that also explains why the operation can repeat. Partition all subsets into nested chains whose sizes run from $a$ to $k-a$ in single steps. Start with the empty ground set. On adding a new element, replace each old chain by the old chain followed by its largest set with the new element added. The remaining copies with the new element, excluding the largest copy, form a second chain if nonempty. Both chains have symmetric endpoint sizes on the enlarged ground set and every subset occurs exactly once. Each chain meets the lower middle level exactly once. Thus there are $w(k)$ chains.

Incomparable sets must lie in different chains. Consequently the graph joining mutually distinguished groups needs a proper coloring using at most $w(k)$ labels. Conversely, if **all** arrows are reciprocal, give distinct labels distinct middle-size subsets. This supplies all required distinctions. Under the exactness criterion above, the original coloring problem is equivalent to this smaller coloring problem. A partition into chains proves necessity. The solver never materializes the partition.

The solver searches for a clique exceeding either bound. If a reciprocal problem remains unresolved and the number of groups decreases, it can apply the same operation again. When three colors remain after a reduction, the earlier [two-input maps](borrow.md) are also available. For example, a shuffled 40-row network shrank to 11 rows and the earlier maps exposed the odd cycle. A 48-row counterpart produced a checked witness.

## 3. Why the discovery works on two entire families

**Ordered pairs.** On $n$ indices take rows $(i,j)$ for $i<j$. Conflict edges join consecutive pairs $(i,j),(j,h)$. For each internal index $j$, the incoming and outgoing rows form a complete bipartite graph with side sizes $j$ and $n-1-j$, counting from zero.

For two rows with different first indices and different last indices, a shared neighbor has to connect the end of one to the beginning of the other. At most one direction is possible under the increasing order. Thus pairs with at least two common neighbors must share an endpoint in the same role. Closing their common neighborhoods recovers exactly the groups with both sides of size at least two. Every such group is generated. Its edges belong to no other group.

For $n\ge5$ the remaining edges form two stars of degree $n-2$ sharing one leaf. Both centers are recovered by the maximum-degree rule. The isolated row $(0,n-1)$ needs no group. Every pair of internal indices shares a row, so the parity solution orients all groups consistently up to simultaneous reversal. The arrow graph is a total order on $n-2$ groups. For $k\ge3$, discovery therefore rejects exactly when $n>2^k$ and constructs a witness otherwise. The tests check 8/9, 16/17 and 32/33 under independent relabelings.

**Reciprocal pairs.** Start with any simple connected graph of minimum degree at least three. Replace each edge by both directed arcs. Take one row per arc and connect consecutive arcs in either order, including reversals. Incoming and outgoing arcs at each original vertex give a bipartite subgraph with both sides of size at least three.

Two arcs sharing their first endpoint or sharing their last endpoint generate the true subgraph at that endpoint. Two arcs with unrelated first and last endpoints have at most two common neighbors, the two possible connectors. When there are two connectors, they too have distinct first endpoints and distinct last endpoints. Thus a spurious candidate has at most four crossing edges. All true candidates have at least nine and come first. Each has a crossing edge from a walk that does not immediately reverse, which belongs to no other true candidate. Once all true candidates have been taken every edge is covered. This recovers the original graph up to labeling. Every original edge gives two opposite arrows.

For a complete starting graph on $n\ge4$ vertices the algorithm decides exactly whether $n\le w(k)$. The tests check 3/4, 6/7 and 10/11, including the small feasible case $n=3$ separately. For any starting graph of minimum degree at least three the discovery guarantee is for the **reduction**. The resulting coloring problem can still be difficult. In particular $w(3)=3$, so this step can return an arbitrary smaller three-color problem.

Repeating the reciprocal construction on the four-clique preserves minimum degree at least three. A test starting with 540 shuffled rows recovered successive sizes 60, 12 and 4, where four incomparable sets exceed the bound of three. At each generation we forget directions and replace edges by both orientations afresh.

## 4. Relation to earlier work

These coloring bounds are established mathematics. The [shift graph formula](https://mathworld.wolfram.com/ShiftGraph.html) is classical. Theorem 2 of Rorabaugh, Tardif, Wehlau and Zaguia, [Iterated Arc Graphs](https://arxiv.org/pdf/1610.01259), reports the 1981 Poljak–Rödl characterization for symmetric inputs. The paper's general directed iteration is different from reintroducing both orientations at every step here. The project work is the automated recovery from anonymous choice conflicts, integration with the Sudoku solver, the discovery guarantees for this implementation and the replay checks. We make no priority claim.

## 5. Costs, verification and an open case

On $r$ rows there are at most $\binom r2$ initial pair candidates. Each neighborhood operation, edge coverage test, parity propagation and greedy clique search is polynomial in the explicit graph size. A mask has $k$ bits. The implementation generates at most one middle subset per label used, never a list of length $2^k$. A recursive reduction strictly decreases row count and occurs only if the new color bound is smaller than the new row count. The existing terminal map search uses the polynomial, nonbranching path. This bounds the cost of the pass, with permission to return unknown.

Negative replay verifies that the declared colors permute each original row, that every claimed crossing forbids equal colors, and that all claimed set distinctions follow. For an intermediate step the verifier retains only mutual distinctions, a necessary graph even if some constraints were ignored. It checks the terminal contradiction there. No guessed cover or greedy search is trusted. Positive replay checks all original conflicts. The [tests](palette_checks.py) also reject damaged proofs and compare 500 small networks to independent exact search. The original set pass returned 62 valid assignments, 12 correct refutations and 426 unknowns. With the [relation extension](relations.md) these counts are now 84, 138 and 278.

**Mixed directions exposed the limit of the original pass.** Take all increasing pairs on $n$ indices and add each reverse pair ending at zero. In the natural representation the palette at zero is incomparable with every other palette. The remaining palettes are pairwise distinct. On three colors any nonempty proper set has exactly three incomparable partners. For a singleton these are the other two singletons and its complement. Complementation gives the two-element case. Thus $n=5$ is impossible. For $n=4$, give zero a singleton and arrange its three incomparable partners in decreasing size on the other indices. This works. The original cover heuristic failed to orient its chosen sides on the tested examples, and the two uniform counting bounds alone would also miss the negative case. The [next step](relations.md) recovers the overlapping groups and proves an exact bound for this family, including the effect of deleting a row leaving zero.

Run from the parent directory with assertions enabled. Use `--write` on the first command to regenerate the saved records.

~~~sh
python -S -m sudoku.palette_checks
python -S -m sudoku.substitution_checks
python -S -m sudoku.attainment_checks
python -S -m sudoku.global_checks
~~~
