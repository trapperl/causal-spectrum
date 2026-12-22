# Finding where to apply a transformation

[Solver](focus.py) · [Weighted search](focus_weights.py) · [Proof and limit](focus_proof.md) · [Network tests](focus_checks.log) · [Compressed Sudoku tests](focus_strip.log)

**Result.** Starting from shuffled constraints alone, we recovered a 666-row contradiction inside the [1,370-row obstruction](phases.md#6-limit-and-next-test). We then removed the obvious separator. In a 2,664-row graph with 20 neighbors at every vertex, the solver still isolated a 666-row proof. No test used supplied membership information or a known solution to choose the subset.

We also found a small example where even exhaustive subset selection with the old square test fails. Allowing different weights on different equations succeeded. The [proof draft](focus_proof.md) explains why a polynomial-time weighted procedure can capture every contradiction that the specific earlier integer square checker would find on any subset of an aligned graph. Its theoretical bound is enormous. The practical search is deliberately bounded.

## 1. The setting and what is verified

We reuse [guard extraction](borrow.md) and [matching transport](phases.md). Here a row is a choice variable in the recovered network. It is different from a physical Sudoku row. Within an aligned region each row has $k$ options. Matching conflicts identify common names across rows so the constraints become unequal labels on edges. If the matchings disagree around a cycle or an extra internal conflict prevents this representation, the region can be missed.

An impossible subset of rows refutes the entire active branch. For replay we extract the indicated rows, reconstruct their names from their own internal conflicts and repeat the integer matrix check. Every internal edge must be a full matching in consistent coordinates. A regression test rejects a false four-clique assembled from two matching edges and four partial conflicts. No step of the discovery process has to be trusted. A positive template must pass a different test. It must respect every internal edge and lift every legal input on the retained boundary. A valid network assignment must also extend through the original signed equations before it is returned as a Sudoku witness. The deduction path never treats values chosen by a template as forced.

## 2. Search where one variable separates the work

The first pass finds biconnected blocks by [depth-first search and low links](https://collaborate.princeton.edu/en/publications/algorithm-447-efficient-algorithms-for-graph-manipulation/). Treat each bridge as a two-row block. The blocks of a connected graph meet in a tree through articulation vertices. A child has one shared row with its parent.

* A square contradiction in any block is sufficient. This recovers the previous example with one bridge and two very different sides. A bipartite side can make the full matrix indefinite without altering the obstruction in the other block.
* If every block has a template, process parents before children. Permute each child's labels to agree at its one shared row. No edge joins separate interiors, so the templates fit together. Verify the combined template on the entire region and use the earlier [two-row boundary construction](phases.py).

In the test with 24 pentagons sharing a vertex and a private leaf on every vertex, the previous whole-region template search missed. The solver combined 24 cycle templates and 97 bridge templates on 194 rows. It retained two rows and verified that all six legal inputs lift. This shows that discovery can help construct an answer as well as rule out a branch.

## 3. Use a failed square test to locate another subset

For adjacency matrix $A$, $m$ edges and $N$ rows, the previous square test seeks positive definiteness of

$$
M=2mI+N(k-1)A.
$$

A nonzero $v$ with $v^TMv\le0$ shows why that test cannot work on the whole region. Coordinates with large magnitude can come from the part that masks the contradiction. They need not be the contradictory rows.

Starting with the first coordinate vector, repeat $v\gets(DI-A)v$ for $12\operatorname{bitlength}(N)$ steps, where $D$ is maximum degree. This favors low adjacency eigenvalues. Sort the absolute coordinate values. Split at the largest adjacent ratio above two, using denominator at least one and keeping at least two vertices on each side. Test connected pieces on **both** sides, stopping at a verified proof. This is an integer proposal rule with polynomial bit sizes. It makes no inference from a failed proposal.

### A family where the split is guaranteed, even after arbitrary renaming

Let $G$ be a [polarity graph from the previous note](phases.md#5-an-infinite-family-beyond-the-previous-tests), at a prime $q\equiv1\pmod4$ with $q\ge37$, using four labels. The three-label control at $q=17$ works too. Let $n$ be its size and $d=(q+1)/2$ its degree. Its nonconstant adjacency eigenvalues have magnitude at most $\sqrt q$, and the earlier square check succeeds on $G$.

Make four layers of $n$ rows. The two outer layers are copies of $G$. The two middle layers are the bipartite double cover, with a cross edge for each orientation of each base edge. Match each outer layer to its adjacent middle layer by row identity. The [generator](focus_family.py) alone knows this order. If $B$ denotes base adjacency, the combined adjacency is

$$
A=\begin{pmatrix}
B&I&0&0\\
I&0&B&0\\
0&B&0&I\\
0&0&I&B
\end{pmatrix}.
$$

All $N=4n$ rows have degree $D=d+1$. The graph has no triangles or four-cycles. A cycle using a matching must cross it twice, and its middle endpoints are on the same side of the double cover. A four-cycle wholly in the cover would project to a four-cycle in the base. There is no articulation vertex. Indeed the base stays connected after one deletion. Otherwise a remaining component of size $s\le n/2$ would have at most $s$ edges leaving it originally. Subtract the mean from its indicator and apply the nonconstant eigenvalue bound to see that the cut has at least $(d-\sqrt q)s(1-s/n)>s$ edges. In the four-layer graph the surviving outer layers therefore stay connected internally. There are surviving paths through the middle joining them. Every remaining middle vertex can reach an outer layer directly or through a neighbor.

For each eigenvalue $\lambda$ of $B$, reflection across the layers gives a symmetric two-dimensional action with diagonal $\lambda,\lambda$ and off-diagonal one. The antisymmetric action has diagonal $\lambda,-\lambda$ and off-diagonal one. Thus the four eigenvalues are $\lambda\pm1$ and $\pm\sqrt{\lambda^2+1}$. The unique least eigenvalue is $-r$, where $r=\sqrt{d^2+1}$. The whole square test fails because $D-(k-1)r<0$.

The least eigenvector has constant magnitudes on each layer. Its middle entries have magnitude $d+r$ times its outer entries, since the first row of the antisymmetric action gives $y=-(d+r)x$. All other eigenvalues of $DI-A$ are nonnegative and at most $D+\sqrt q+1$. Their ratio to the dominant eigenvalue $D+r$ is at most $4/5$ since $2+\sqrt q+d\le(4/5)(2d+1)$ for these $q$.

Normalize the dominant vector to unit length. Each entry has magnitude at least $1/((d+r)\sqrt N)$. From any starting coordinate, after dividing the iterate by $(D+r)^t$, the dominant contribution at every coordinate therefore has magnitude at least $1/((d+r)^2N)>N^{-3}$. All remaining contributions together have Euclidean norm at most $(4/5)^t$. At the implemented $t$ this is below $N^{-3}/4$ for these sizes. Each entry has relative error below one quarter. Within a magnitude class the largest ratio is at most $5/3$, while the gap between classes is at least $3(d+r)/5>2$. The split recovers both outer copies, either of which suffices. This is a guarantee for this family. A different spectrum can give different behavior.

## 4. What if every subset fails the test?

Give three labels to a seven-cycle with a hub adjacent to every cycle vertex. Add one row adjacent to two cycle vertices at distance two. In any coloring the hub leaves only two labels around an odd cycle. The extra row is irrelevant. Deleting any hub or cycle vertex makes that eight-row obstruction colorable, and a row with two neighbors always extends with three labels.

The nine-row graph is a single block. The [test](focus_checks.py) tried the old square check on all 511 nonempty subsets. None passed. Instead of choosing only zero or uniform weights, we let each diagonal and edge receive its own integer coefficient. The exact search used nonpositive directions from failed matrix checks to update these weights, then tried dropping rows while retaining a proof. It found a certificate on exactly the eight necessary rows. The search did not use the exhaustive subset test as input.

For the [full argument](focus_proof.md) we prove a polynomial simulation of the old subset search and exhibit an impossible 21-row graph that defeats every such weighted matrix, even with real coefficients. This leaves a concrete distinction between what can be proved from pairwise dot products and what follows from constraints on entire color classes.

## 5. Results and reproduction

| Compressed square-box Sudoku | Recovered rows | Proof rows | Verified missing digits |
|---|---:|---:|---:|
| [Wheel with extra row](focus_wheel.json) | 9 | 8 | 4,042 |
| [Four layers at 17](focus_weave.json) | 544 | 136 | 541,287 |
| [Previous attached obstruction](focus_attached.json) | 1,370 | 666 | 2,696,479 |

All three cases used shuffled blank coordinates and missing palettes. Tight grouping alone fixed zero Boolean values. Refuting activation forces the off assignment in this encoding. We checked the resulting digits against the independently constructed completion. For the two large strips we also rechecked row and column palettes. Box constraints repeat column constraints on the [compiled strip](uniqueness.md). The full padded boards were never materialized. The 2,664-row test was run at network level only.

The [checks](focus_checks.log) also include 200 small networks compared against exhaustive answers, 500 integer matrices, corrupted proof controls and 400 small Sudoku grids with every solution preserved. On 57 archived 9×9 puzzles, pair closure solved 56 and the extra pass made no further deletions. No ordinary-grid speedup or universal polynomial-time solver follows.

Run from the parent research directory with assertions enabled. Omit `--large` for the shorter runs. Only use `--write` to regenerate the saved records.

~~~sh
python -S -m sudoku.focus_checks --large
python -S -m sudoku.focus_strip --large
python -S -m sudoku.conditional --tight --focus < grid.json
~~~

The `--focus` option includes earlier phase and borrowing fallbacks. Defaults are unchanged. Use `balance.strip(*args,deduce=focus.deductions)` for forced values or `deduce=focus.construct` to request a witness. The default weighted stage tries at most 2,500 updates per trial on unresolved blocks of at most ten rows. `focus.solve(rows,bad,budget=...)` overrides that limit, with zero disabling the weighted stage. The much larger theoretical bound applies to `focus_weights.find` on the entire aligned graph. No benchmark ran with that worst-case bound.
