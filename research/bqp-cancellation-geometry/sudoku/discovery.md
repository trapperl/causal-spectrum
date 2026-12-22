# When can a solver always find a hidden counting proof?

[Sudoku solver](combined.py) · [Proof reuse](reuse.py) · [General compiler](pattern_lp.py) · [Limits and a way past them](discovery_limit.md) · [Earlier counterexample](overlap.md)

**Research draft.** A useful inequality can survive the addition of conflicts even when the algorithm that found it stops working. We can guarantee discovery for a precise class of inequalities. Fix the treewidth of a pattern and a cap on its integer weights. One polynomial-size linear program captures the inequalities from **all** such patterns, including ones of unbounded size. Neither the shapes nor the maps into the puzzle need to be supplied.

There is also a negative result. For every fixed width some impossible choices survive all of those inequalities, even alongside the previous global quadratic relaxation. A [companion argument](discovery_limit.md) gives a different polynomial test that handles the exhibited family. These results do not establish a universal solver.

## 1. What changed on actual tests?

The [previous method](overlap.md) connected conflicts belonging to the same shortest odd cycle. In the 169-vertex graph, adding diagonal conflicts fused 26 useful groups into a single class. We changed the question. Can a small proof that worked before still apply somewhere inside the new graph?

Let H be the graph on residues modulo 13 with steps $\pm1,\pm5$. Its independent sets have size at most four. The code reuses the [earlier exact proof](overlap.md) by testing each possible occupied vertex and balancing four pentagons with two edges. It verifies that local proof once. A map f from H into the new graph G need only take edges to edges. It need not preserve missing edges. The inverse image of any independent set is independent, so

$$
\sum_{i\in V(H)} x_{f(i)}\le4
$$

for every selection of nonconflicting resources. Repeated images count with multiplicity. This is essential for soundness of the general method.

* On the shuffled diagonal graph the search found 26 distinct coefficient vectors. Each resource occurred twice. Thus 53 choices would have to appear 106 times, while the 26 inequalities permit at most 104. The test used the **graph**, without compiling a huge grid.
* For an end-to-end test, take two copies of H. Connect each label i in the first copy to i and $i+3$ in the second, modulo 13. Compile nine requests into a standard square-box Sudoku using the [existing construction](weave.py). Each copy permits four choices, so nine is impossible. The inactive switch uniquely fixes the remaining digits. The previous exact counting pass recovered zero digits. The new pass recovered **384,911 of 384,911** on each of two relabellings. Input consisted of blank positions and unordered missing-symbol sets of the compressed strip. The harness alone had the solution.
* With eight requests, both settings work. One can select 0, 2, 4, 6 in the first copy and 1, 8, 10, 12 in the second. The new rule made no deduction.
* Adding three more conflicts within the first copy, $(0,2),(0,3),(1,3)$, produced 262 distinct coefficient vectors. Giving all of them equal weight failed. The weighted pass isolated two sufficient terms. This was a graph control.

[Strip log](reuse_board.log) · [Saved maps](reuse_board.json) · [Graph and compiler checks](reuse_checks.log)

The practical strip pass uses H as a known proof pattern. It receives no coordinates, partition or information about which conflicts were added. It is separate from the general compiler below. The measurements are constructed tests, with no new ordinary 9×9 solve-rate claim.

## 2. Exact statement of the discovery theorem

Let G be an explicit finite simple graph, $x\in[0,1]^{V(G)}$, and fix $k\ge0$, $W\ge1$. For **every** finite simple graph F of treewidth at most k, every map $f:F\to G$ taking edges to edges, and every assignment of weights $a_u\in\{0,\ldots,W\}$, impose

$$
\sum_{u\in V(F)} a_u x_{f(u)}\le \alpha_a(F),\qquad
\alpha_a(F)=\max_{I\text{ independent in } F}\sum_{u\in I}a_u .
$$

Write $P_{k,W}(G)$ for their intersection with the box. These constraints hold on every independent-set indicator by the inverse-image argument. Adding edges to G preserves every old map, so this relaxation can only shrink when conflicts are added.

**Theorem.** This intersection is the projection of an explicitly constructible rational linear system of polynomial size for fixed k and polynomially bounded W. For any rational objective c and target T, one can decide in polynomial bit time whether

$$
\max_{x\in P_{k,W}(G)} c^Tx < T .
$$

If so, a polynomial-size dual certificate of the strict bound exists in the extended system. If the answer is no, a feasible fractional point reaches T. Such a point need not describe a completion. The output is a shared linear proof, which need not expand to a short list of individual patterns.

In particular, the method discovers any strict bound obtainable by a nonnegative combination of these pattern inequalities and the box constraints. It even handles an infinite collection without selecting a maximum pattern size. A fixed finite library is an easier special case. For example, with $k=12,W=1$ the class includes H and certifies all the mapped H covers above. Explicitly constructing the full width-12 system would be impractical. For a fixed H, enumerating its maps and solving the resulting cover LP already suffices in polynomial time.

### Proof, step 1. A finite description of a partial pattern

A tree decomposition uses bags of vertices arranged in a tree. Every edge must occur together in some bag and the bags containing any one vertex must form a connected subtree. Width k permits bags of size at most $b=k+1$.

Build a pattern using an ordered boundary of at most b vertices. Start empty, introduce an isolated boundary vertex, add an edge between two boundary vertices, forget a boundary vertex, or join two independent copies along exactly their equally ordered boundaries. At introduction choose an image in G. An edge requires adjacent images and a join requires matching image lists. Forgetting assigns the vertex its final weight. Interiors of joined copies are disjoint even if some of their images coincide.

These operations produce exactly the required mapped graphs at empty boundary. The boundary sets themselves give a tree decomposition. Conversely root a decomposition, order every bag by one common order, forget and introduce differences between adjacent bags, and duplicate bags for binary joins. Add each edge at a bag containing its ends. Begin and end with empty bags. A vertex is forgotten for the last time towards the root at its unique top boundary exit. Its weight is charged there once.

For a partial pattern with boundary B, define $F(S)$, for $S\subseteq B$, as the maximum weight of an independent set allowed to use only boundary vertices in S. Interior vertices have their final weights. Each selected boundary vertex temporarily receives W. Let

$$
A=F(\varnothing),\qquad p(S)=F(S)-A .
$$

Deleting all selected boundary vertices loses at most $W|S|$. Thus $0\le p(S)\le W|S|$, even with arbitrary degree or an arbitrarily large interior. A state records only the ordered boundary images and the table p. **The unbounded quantity A is never part of the state.**

### Step 2. Exact transitions

Use $F_i=A_i+p_i$ for child tables. Normalize after each operation by subtracting the new empty-set entry.

| Operation | New table at S |
| --- | --- |
| Introduce v | $F_1(S\setminus\{v\})+W\,\mathbf{1}_{v\in S}$ |
| Add edge ij | $\max(F_1(S\setminus\{i\}), F_1(S\setminus\{j\}))$ |
| Forget v with weight a | $\max(F_1(S),F_1(S\cup\{v\})-W+a)$ |
| Join | $\max_{D\subseteq S}(F_1(D)+F_2(D)-W\lvert D\rvert)$ |

Forgetting permits v to be omitted. An optimum in the second term that omits v cannot improve the first term because $a\le W$. Its increment in A is $d=\max(0,p_1(\{v\})-W+a)$. Introduction and edge insertion leave A fixed. Joining adds the two A values.

The join identity is the important point. A feasible joined solution with boundary selection D restricts to two feasible solutions, with D counted twice. This proves one direction. Conversely, optimizers in the children may select different sets $D_1,D_2\subseteq D$. Keep only their intersection on both sides. Deleting vertices preserves independence, and the resulting common boundary has weight at least $W(|D_1|+|D_2|-|D|)$. This proves the reverse direction. It avoids keeping unbounded penalties for boundary choices that perform badly.

### Step 3. Replace infinitely many patterns by linear inequalities

Generate all **reachable** states and transitions by closure from the empty state. There are at most

$$
\sum_{j=0}^b |V(G)|^j (bW+1)^{2^j}
$$

states. For fixed k and polynomial W, even examining all pairs for joins is polynomial. There can be cycles among states.

For a given partial construction define its score as the sum of $a_u x_{f(u)}$ over forgotten vertices minus A. Introduce one variable $y_s$ for each reachable state s. Set $y_{\rm empty}=0$ and require $y_s\le0$. For every transition impose the following inequalities, with t denoting the output.

* Introduction or edge insertion gives $y_t\ge y_s$.
* Forgetting v gives $y_t\ge y_s+a x_{f(v)}-d$.
* Joining gives $y_t\ge y_{s_1}+y_{s_2}$.

Induction on a **finite construction** shows its score is bounded above by the corresponding y. At empty boundary this proves every required pattern inequality.

Conversely, suppose x satisfies every pattern inequality. Any partial construction can be finished by forgetting all remaining vertices at weight zero. That preserves its score, so the score is at most zero. For each reachable state take the supremum of all its construction scores. It is finite because the state is reachable and zero is an upper bound. At the empty state it equals zero by the empty construction. Unary transitions preserve the required inequalities. For joins take independently chosen constructions arbitrarily close to each supremum, make their interiors disjoint and join them. Thus these suprema satisfy the entire system, including transitions in cycles. This proves exact projection.

### Step 4. Complexity and relevance to Sudoku

There are polynomially many inequalities with integer coefficients of polynomial bit length. The standard rational linear programming theorem and duality give the stated decision procedure and certificate bound. See [Aspvall and Stone on Khachiyan's algorithm](https://pages.cs.wisc.edu/~cs787-1/AspvallStone.pdf). [Kolman and Koutecký](https://arxiv.org/abs/1502.05361) give related context on extended formulations for bounded-treewidth constraint systems. The proof above addresses the simultaneous family of mapped patterns. No claim of research priority is intended.

For a guarded group of Sudoku rows, the existing [reduction](overlap.md) provides a conflict graph, nonnegative demands c and target T. If the relaxation cannot reach T, the tested switch setting is impossible. For native grids one can similarly test a placement by adding a singleton demand. The theorem guarantees detection of a strict gap in this specified relaxation. It supplies no guarantee that every unsolvable branch has such a gap. Even an exact independent-set solver on the bucket graph can lose information in a general reduction.

## 3. What the implementation establishes

[pattern_lp.py](pattern_lp.py) implements the finite-state construction. It uses SciPy to propose dual multipliers. Integer verification re-forms the inequalities and checks that the combined coefficients dominate c on nonnegative x and are nonpositive on nonpositive y, with cost strictly below the scaled target. Failure to recover suitable rational multipliers is inconclusive. The polynomial theorem uses exact rational LP, with no performance claim for this numerical search.

On a 5-cycle, width one gives optimum $5/2$. Every mapped forest is bipartite, so assigning one half everywhere is feasible, and summing edge bounds supplies the upper bound. At width two the 5-cycle itself supplies the bound two. The prototype recovered these numerical optima and checked strict bounds below three. Its width-two 7-cycle run generated 9,913 reachable states and 208,782 inequalities. The size illustrates the cost of the generality. The [saved proofs](pattern_proofs.json) replay with standard Python. We also tested each table operation against exhaustive independent-set enumeration on 100 small random pairs of partial graphs.

The main strip solver uses the smaller mapped-H search after its earlier exact counting pass. The prototype caps its search at two million extensions by default. An uncapped call uses budget=None. Uniform coverage is tried first. The optional optimizer can reweight terms. Every accepted map and multiplier is checked with integers. The full pattern compiler and the [block test](block_bound.py) are separate research paths.

~~~sh
export OPENBLAS_NUM_THREADS=1
python -S -m sudoku.reuse_board --replay
python -S -m sudoku.reuse_checks --replay
python -S -m sudoku.reuse_board
python -m sudoku.reuse_checks
~~~

Run from the parent research directory with assertions enabled. The final command needs NumPy and SciPy. The first two replay the saved examples. For strip experiments use mode="counts" for the prior exact rule, mode="reuse" for the mapped-H test or mode="blocks" for the separate walk-based test. The ordinary 9×9 default and Ninefold are unchanged.
