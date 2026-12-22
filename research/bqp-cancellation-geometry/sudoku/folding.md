# Discovering a smaller problem with a guaranteed way back

[Table solver](margin_folding.py) · [Sudoku projection](band_projection.py) · [Integration](complete.py) · [Checks](folding_checks.py) · [Results](folding_checks.log) · [Previous question](simplification.md)

The previous matching construction came with a decoder that knew the layout. Here the input is a grid. The algorithm computes counts, searches across three choices of coordinates, and checks a sufficient condition for **every** solution of a smaller problem to extend. Only then does it ask for a single solution of that problem.

The most reusable result is about integer tables. We can merge labels with proportional demands in any order, reach the same partition and lift any solution of the final problem. There is no search over merge sequences. We also give a limit on this operation that applies even to merges chosen with perfect information.

## 1. What remains after forgetting physical positions?

Suppose every clue lies in one band of a Sudoku with box side $q$ and board side $N=q^2$. Also try the transposed board so a single occupied stack is covered. Reject repeated clues first. Record three pair totals in the occupied band.

| Pair | Total |
|---|---|
| Row $i$, box $j$ | Number of empty cells in their intersection |
| Row $i$, digit $k$ | One if the row still needs the digit, zero otherwise |
| Box $j$, digit $k$ | One if the box still needs the digit, zero otherwise |

We want nonnegative integers $T_{ijk}$ with exactly these pair totals, obtained by summing over the omitted index. Every completion gives such a table. Conversely, place the digits of each row-box pair in its holes in any order. A digit appears at most once per box. Within one band a column stays in one box, so there is no additional column conflict. To fill another band, copy the complete band with a cyclic shift of the columns within every stack. Use every shift exactly once with shift zero in the original band. Each column then receives every symbol of one complete box. Swapping two rows of an initially blank band gives a second solution for $q>1$.

Thus this projection is exact for finding a witness. It also decides multiplicity here whenever we find one witness. It does not count completions. No placement in a reconstructed witness is thereby proved mandatory. With clues in several bands the column argument can fail. The integration requires the stated condition.

## 2. A general merge theorem

Consider any three finite axes $X,Y,Z$ with prescribed nonnegative integer totals on pairs from different axes. There are no additional restrictions on individual triples. Zero pair totals forbid their incident triples. Remove labels of total zero. For any label, its totals to each of the two other axes must sum to the same value. Otherwise the table is infeasible.

**Rule.** For each label concatenate its two vectors of pair totals, keeping coordinate identities. Divide by the greatest common divisor of the positive entries. Equal normalized vectors on the same axis can be merged by summing their unnormalized totals. Repeat after each merge. The implementation uses sparse integer vectors.

**Theorem 1.** The rule preserves feasibility in both directions. Every table of the reduced problem can be lifted in polynomial time. All maximal sequences give the same final partition of the original labels, up to renaming.

**Proof of restoration.** Suppose $x,x'$ merge. Adding their two slices of a witness gives a witness after merging. Conversely let $M_{jk}$ be the combined slice in any reduced witness. The desired row and column sums for $x'$ are the same fraction $\lambda$ of the margins of $M$ by proportionality. We need to split $M$ entry by entry into two integral parts.

Form a network with supplies equal to the desired row sums, demands equal to the desired column sums and capacities $M_{jk}$ between rows and columns. The fractional assignment $\lambda M$ proves there is enough capacity. Start at zero and send as many whole units as possible on each augmenting path, allowing earlier routes to be reversed. If augmentation stops, the vertices reachable from the source form a cut saturated in the forward direction with no reverse flow. Its capacity equals the achieved flow. The fractional solution rules out stopping below the target. All changes were integral. Use the resulting flow for $x'$ and the remainder for $x$. This preserves all other margins. Undo merges in reverse order.

**Proof of order independence.** Two disjoint available merges commute. On different axes the first replaces the same two coordinates by their sum in both profiles of the second, preserving proportionality. On the same axis disjoint merges leave each other's profiles unchanged. Two overlapping merges involve three proportional vectors, and either choice can be followed by adding the third. The two paths therefore meet with identical classes and totals. Each step decreases the number of labels. Induction on that number, joining any two distinct first steps as just described, proves the result.

Order independence is specific to this rule at a fixed stage. It does not imply that arbitrary transformations commute. In particular, merging can hide another useful representation, so the solver also checks the original axes for a matching projection.

**Corollary.** If one axis has at most two labels after merging, the remaining problem is one capacitated flow. For a first slice, take the opposite pair totals as capacities and its incident totals as supplies and demands. Balance makes the remainder have exactly the required totals for the other slice. With one label the entire capacity is required. A shortage proves impossibility. No hypothesis about Sudoku or about the sizes of the other two axes is needed.

## 3. Discover a single matching whose every solution lifts

A single slice of a three-way table is always a necessary flow problem. Generally a successful flow can leave impossible requirements for the other slices. We use the following sufficient conditions before committing to a witness. They are computed from the pair totals alone.

Try every label $z$ on every axis with only unit positive incident totals. Call its axis $Z$ and the others $X,Y$. Let $R,C$ be the labels on $X,Y$ needing $z$, and $E,F$ the remaining labels on those axes. Write $a_{xy}$ for the $X,Y$ pair totals and $b_{xk},c_{yk}$ for the other totals. By balance $|R|=|C|$. Retain just the bipartite graph on $R,C$ with edges wherever $a_{xy}>0$. Any solution places $z$ on a perfect matching of this graph.

The following tests use nonempty $E,F$.

1. All members of $E$ have identical totals to $C$ and to $Z$. Likewise all members of $F$ have identical totals to $R$ and to $Z$. The $E,F$ rectangle is constant, or constant except for a deficit of one on each edge of a perfect matching between $E,F$.
2. For each $k\ne z$, the total demand from $R$ for $k$ is at most the total from $F$ for $k$. Similarly demand from $C$ is at most demand from $E$.
3. For an edge $x,y$ in the $R,C$ rectangle, let $d_x,d_y$ be the sums of that row and column **in the rectangle**. Require

$$
\sum_{k\ne z}\min(b_{xk},c_{yk})>d_x+d_y-4.
$$

**Theorem 2.** Under these tests the projection onto placements of $z$ is exactly the set of perfect matchings of the retained graph. A polynomial-time construction restores a table for any selected matching.

**Proof.** Place $z$ on the chosen matching. Fill the remaining units of the rectangle in any order with an available common label other than $z$. Before filling a unit at $x,y$, at most $d_x-2$ other nonpivot units at $x$ have been used, since one unit went to $z$ and the current unit is still open. The analogous bound at $y$ is $d_y-2$. Each use can reduce the displayed common supply by at most one. Test 3 ensures a choice exists.

If there is a deficit matching in $E,F$, add one unit to each deficient entry and give every spare vertex one unit of demand for a temporary label. We can reuse the now exhausted name $z$. All rows of $E$ are now identical, as are all columns of $F$. Merge each of these groups into a single vertex $e,f$ by Theorem 1.

The rectangle $R,C$ is exhausted. All remaining needs of a member of $R$ must go to $f$, and those of a member of $C$ to $e$. For each label the leftover at $e$ equals that at $f$ by balance. These amounts are nonnegative by test 2, because filling the rectangle only reduced the original demands from $R,C$. Assign the leftovers to the pair $e,f$. Balance at those vertices gives the prescribed total for the pair. Restore the merged groups by integral flow.

When a temporary label was used, its occurrences form a perfect matching between $E,F$. Permute the restored vertices of $E$ to place those occurrences on the original deficit matching. This preserves all other totals because the rows were identical after adding the temporary units. Remove the temporary occurrences. The initial choice on $R,C$ is untouched.

## 4. Why this recovers the previous family automatically

In the [previous construction](simplification.md#4-encoding-matching-with-ordinary-clues) there are $q=2m$ rows and boxes in the occupied band. The special digit has $m$ missing rows and $m$ missing boxes. Their rectangle has one slot per present graph edge. Outside it, the two spare groups meet test 1, including the fixed diagonal. No nonpivot digit is needed more than $m$ times on either active side, and each is needed by all $m$ opposite spare vertices. This proves test 2.

If row $x$ and box $y$ have $u,v$ missing-edge clues, their common nonpivot supply is at least $2m-1-u-v$. Their degrees in the rectangle sum to $2m-u-v$. This proves test 3. For $m>1$ all row and box labels are active somewhere in the table. The case $m=1$ reduces directly by the small-axis corollary.

The argument uses no cyclic formula for the missing-edge clues. Any consistent symbols from the same $2m-1$ nonpivot digits work there. Placement within each row-box intersection is arbitrary. Consistent renaming, changing the band, relabeling rows and stacks, or transposing the grid preserves the guarantee. Discovery never receives the generator's graph, chosen digit, ordering or solution. If a previous step already decides the input it can bypass the special digit entirely.

## 5. Repeating the operation and bounding its cost

When the two exact projections stall, the solver examines a necessary flow for each individual label on each axis. A shortage proves impossibility. If a flow exists, remove each used arc in turn and recompute. An arc whose removal makes the flow impossible belongs to every feasible slice, so at least one unit of its triple is mandatory. Subtract all such units found in that slice and try merging again. The changes are jointly valid because every witness uses every mandatory unit. Save the triples and add them back during reconstruction, interleaving them with the appropriate inverse merges.

Let $V$ count initial labels and $W$ be the total of one pair matrix. There are at most $V$ committed label merges across the run and at most $W$ rounds removing units. A stage checks at most $2V$ possible matching coordinates across the merged and unmerged views. Each of the $V$ local flow tests uses at most $1+V^2$ flows including arc deletions. Each flow has $O(V)$ vertices, $O(V^2)$ edges, and at most $W$ augmentations even by the elementary integral bound. Counts have $O(\log(W+1))$ bits. Splitting and the temporary matching add polynomial work. This elementary bound is polynomial for explicit Sudoku, where $W\le q^3$, or for explicitly listed units. It is pseudopolynomial in general binary-encoded totals.

A stage without a certified transformation returns unknown. The [complete solver](complete.py) keeps its earlier search fallback. The bound is for discovery and reconstruction, with no bound of this kind proved for fallback.

## 6. Why no better choice of a single pair can make this universal

There are solvable tables on which **every** first merge of two labels on any axis admits a reduced witness that cannot be split. Here a merge means just adding the pair demands of the two labels, with no additional information. This rules out a universal theorem asserting that some pair always has the lifting property. It says nothing against retaining extra constraints, choosing a special reduced witness, or changing many coordinates together.

Use three axes on the same $q=5s$ labels, $s$ odd. Every pair of different labels across axes requires one unit and every equal pair requires zero. This is an actual Sudoku projection. In the first band use the filler columns of the earlier construction, with one variable position per row-box pair. In those positions give just the diagonal symbols $i$ at $(i,i)$, using zero-based symbol names. The unfilled entries have exactly the stated totals.

Identify the labels with $\mathbb Z_s\times\mathbb Z_5$. A solution places the coordinatewise midpoint $(x+y)/2$ at each off-diagonal cell. Division by two is valid since both orders are odd. For fixed $x$ this map of $y$ is bijective and takes $x$ to $x$. The same holds in the other direction. This proves feasibility and supplies a witness.

Choose the five labels with first coordinate zero, numbered 0 through 4. The midpoint solution restricts to a full off-diagonal solution there. Merge rows 0 and 1. Keep the solution outside this subsystem, summing rows 0 and 1 where appropriate. Replace just the five-label subsystem by this table of symbol sets.

| Row / column | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| Merged 0 and 1 | 4 | 0 | 3, 4 | 1, 2 | 2, 3 |
| 2 | 1 | 3 | Empty | 4 | 0 |
| 3 | 2 | 4 | 0 | Empty | 1 |
| 4 | 3 | 2 | 1 | 0 | Empty |

Each column has every other symbol exactly once. The merged row has one each of symbols 0 and 1, two of every other symbol, and the prescribed number of entries per column. Yet its symbol 0 in column 1 has no possible source. Original row 0 cannot use symbol 0 and original row 1 cannot use column 1. This reduced witness has no lift. Simultaneous relabeling and permutation of the axes preserve the original demands, so the same obstruction applies to every pair on every axis.

There are no proportional profiles here. Each single-label projection is a derangement problem on $q-1$ labels. Cyclic shifts by one and two give disjoint solutions, so no arc is forced. The pivot demand test fails since $q-2$ exceeds one. The original method therefore returns unknown on this family despite the short midpoint construction. The [joint rotation extension](orbit_coordinates.md) now solves it automatically and the checks run both versions. This example distinguishes selecting a **coordinated** representation from combining individual labels.

## 7. What was tested

[Reproduction code](folding_checks.py) · [Output](folding_checks.log)

| Test | Result |
|---|---|
| All 530 graphs with one through three vertices per side, converted to shuffled Sudokus | 255 solved, 275 refuted, zero search nodes |
| 120 additional graphs with shuffled clues and newly assigned blocker symbols | 61 solved, 59 refuted, all agreed with enumeration |
| Every available matching for original graph sides two and three | 392 restored to tables with the selected matching intact |
| Balanced two-by-two transportation tests with capacities through two | All 1,575 compared with enumeration, 1,215 feasible |
| 250 integer tables with repeated scaled profiles | Opposite merge orders agreed on all partitions, 1,696 merges in each order |
| Diagonal obstruction | Checked reduced witnesses without lifts at Sudoku sides 25, 225 and 625 |

The scrambled inputs move the occupied band, permute digits, rows and stacks, and independently shuffle positions within each row-box intersection. Some are transposed. For three larger examples, the method found the following representations.

| Sudoku side | Blanks | Automatically selected problem | Result |
|---:|---:|---|---|
| 484 | 224,081 | $12\times12\times2$ totals after 40 merges | Two valid grids restored |
| 484 | 224,071 | Matching of size 11 on 111 edges | Two valid grids restored |
| 484 | 224,061 | Matching of size 11 on 101 edges | No perfect matching, puzzle impossible |

Most blanks are in empty bands, which the project could already fill. The new work concerns the 473, 463 and 453 blanks respectively in the occupied band or stack.

For a separate check we drew positions in a single band and selected locally legal clues without using a graph or a solution. Every decision agreed with the old band search. All constructed witnesses were checked on every row, column, box and clue. The first sample was used during development. The other two used separate seeds.

| Side and seed | Solved | Refuted | Unknown |
|---|---:|---:|---:|
| 9, seed 273 | 347 | 420 | 233 |
| 9, seed 8441 | 337 | 445 | 218 |
| 16, seed 8442 | 14 | 113 | 73 |
| Total | 698 | 978 | 524 |

The table includes the [matching and partial rotation extension](profiles.md). Before this addition the same draws gave 608 solved, 978 refuted and 614 unknown.

These are restricted inputs. No claim about the success rate on ordinary puzzles follows. The 57 archived grids still use their previous methods. Run the following from the parent directory with assertions enabled.

~~~sh
python -S -m sudoku.folding_checks
python -S -m sudoku.complete_checks
~~~
