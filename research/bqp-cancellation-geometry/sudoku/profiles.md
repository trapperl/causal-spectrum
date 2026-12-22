# How much of the starting row must we remember?

[Solver](profile_solver.py) · [Replayable example](profile_proof.json) · [Checks](profile_checks.py) · [Results](profile_checks.log) · [Earlier symmetry test](orbit_coordinates.md)

The 36×36 example that defeated a common rotation needs **exactly four** different row patterns in its cyclic coordinates. A single pattern loses information. The program discovers a smallest set of patterns from the clues and reconstructs a solution.

There is a stronger reason to change coordinates again. We give Sudoku instances where the minimum number of whole-row patterns in specified group coordinates grows without bound. The same instances split automatically into two-choice matching problems. Our existing parity solver combines all their choices in polynomial time. The split needs neither a solution nor the group labels.

## 1. Partial symmetry

Start with the [three pair totals](folding.md) of a single occupied band or stack. Here the nonzero totals are one and each axis has a verified cyclic chart of length $r$ without fixed points. The [rotation finder](orbit_coordinates.py) proposes the chart. It must recover every required pair as a member of a complete translation orbit. Write

$$
d=y-x\in A,\qquad e=z-x\in B,\qquad c=z-y=e-d\in C
$$

modulo $r$. Balance gives $|A|=|B|=|C|$. For each starting row $x$, the two pair constraints through $x$ require a bijection $f_x:A\to B$ with $f_x(d)-d\in C$. Call it a profile. Its histogram $h_f(c)$ counts the inputs with difference $c$.

**Necessary condition.** If $n_f$ counts rows using $f$, then

$$
\sum_f n_f=r,\qquad \sum_f n_f h_f(c)=r\quad(c\in C).
$$

Each required difference occurs at exactly $r$ physical pairs $(y,y+c)$. A single profile works precisely when each difference occurs once in it. Indeed for each fixed $d$, the map $x\mapsto x+d$ visits every $y$ once.

**Two-profile obstruction.** If there is no single-profile solution, every profile omits some difference. Suppose two profiles occur $s$ and $r-s$ times. At a difference omitted by the first, $r-s$ divides $r$. At one omitted by the second, $s$ divides $r$. Both are positive proper divisors, hence at most $r/2$. Their sum forces equality. Thus odd periods with no invariant solution need at least three profiles whenever solvable.

**Exact test.** List local bijections by perfect matching. Enumerate multisets satisfying the necessary condition and retain their distinct supports, smallest first. For a support, allow any one of its profiles at each $x$. Each option marks the resources

$$
\{(x+d,f(d)-d):d\in A\}.
$$

Require their XOR to be all ones. Each mark set has $|A|$ different entries. There are precisely $r|C|$ marks in total for $r|C|$ resources, so positive odd coverage everywhere forces coverage exactly once. This verifies the actual positions. Conversely every solution passes both tests. Even though the support test forgets the multiplicities, any solution using a proper subset would already have passed a smaller support. The first success is minimal in the chosen chart. An unfinished earlier test stops minimization.

The search caps both the number of profiles and the number of multisets at 4,096 by default. The latter can reach $\binom{r+p-1}{r}$ for $p$ profiles. This optimization can be expensive. The certificate verifies feasibility by recomputing every pair total. To check minimality, rerun the bounded minimizer or the tiny independent enumeration.

### The 36×36 obstruction revisited

Here $r=5$, $A=B=\{1,2,3,4\}$ and $C=\{0,2,3,4\}$. The 11 legal profiles have seven distinct histograms. Of 3,003 multisets, 64 pass the histogram equations and all use at least four profiles. The first four-profile support works, with at most eight simultaneous parity states.

| Profile | Output offsets in input order 1, 2, 3, 4 | Rows using it |
|---|---|---|
| 0 | 1, 2, 3, 4 | 0 |
| 1 | 1, 4, 2, 3 | 4 |
| 2 | 3, 4, 1, 2 | 1, 3 |
| 3 | 4, 1, 2, 3 | 2 |

For example $x=3,d=2$ selects profile 2, giving $e=4$, hence $y=0,z=2$ modulo five. The symbol index is zero-based here. The decoder restores the physical labels and fills the other bands. Two bits can index the four patterns per row, in addition to storing the chart and pattern definitions. This is a minimum alphabet size in these coordinates, with no claim about arbitrary encodings.

[Independent enumeration](orbit_checks.log) finds 50 reduced tables with four profiles and 30 with five. The minimizer receives none of these. Counts of reduced tables and of full Sudoku completions differ.

## 2. Discovering smaller choices without a rotation

Fix a row $x$ in a balanced table. Put its required boxes on the left and required digits on the right. Join $y$ to $z$ exactly when the box needs that digit. A local assignment is a perfect matching. A row needing several places in one box uses that many identical copies of the box. Require their images in increasing order to avoid counting permutations of the copies. This works with repeated totals confined to the row-box pair and unit positive totals on the other two pairs. The solver tries other axis orders as well.

**Which edges can actually occur?** Find one perfect matching by augmenting paths. If none exists, the problem is impossible. Contract its matched pairs and direct each potential edge from its left endpoint's pair to its right endpoint's pair. A matching gives a permutation of the contracted vertices. Every used edge therefore stays inside a strongly connected component. Conversely, any internal edge lies on a directed cycle, possibly a loop. Take that cycle and the base matching elsewhere to realize the edge. Deleting edges between components is exact. All combinations of component matchings extend locally, though global constraints still remain. Identical copies stay together since their matched images can be exchanged.

This test finds separations that undirected connectivity misses. In the [chain test](profile_checks.py) a one-way edge joins each consecutive pair of 2×2 blocks. The graph is connected, yet its $2^{100}$ local matchings factor into 100 binary choices.

**Exact boundary for linear local matching coordinates.** For a nonempty set of perfect matchings, consider all its edge indicator vectors, taking every perfect matching of the local graph. After the deletion above this set is affine over $\mathbf F_2$ exactly when every supported degree is at most two. Indeed a degree of three or more supplies three matchings using different edges there. Their XOR has three incident ones, impossible in a matching, whereas an affine set is closed under triple XOR. Conversely a graph of maximum degree two with every edge supported consists of isolated matched pairs and even cycles, since a path with a perfect matching has only one. Each cycle has two alternating matchings, independently selectable. This test concerns local indicator vectors before residual constraints or removal of copy permutations. Other representations could give different answers.

**Combining the pieces.** Each possible component matching consumes a set of box-digit pairs. The number consumed over all components is fixed and equals the number demanded by balance. The same odd-coverage argument therefore gives exactness by XOR. A selection recovers the original triples directly. The [earlier solver](trellis.py) now accepts these lists with reconstruction indices. Singleton choices are fixed. Two-choice lists give one binary variable apiece, eliminated simultaneously by Gaussian elimination. Larger lists pass through the shared-state counter.

An independent full-grid route works with four requirement families, one each for cell, row-digit, column-digit and box-digit. Try cell with each of the other three, then row-digit with column-digit. Each placement is determined by its two chosen endpoints. Split their graph as above and discard matchings that repeat a requirement of either remaining family. Exactly $N^2$ selected placements consume $2N^2$ remaining requirements on a side-$N$ grid. Odd coverage is again exact. Every completed grid induces exactly one choice per component and vice versa, so counting and recovering up to two witnesses are sound.

### A sufficient polynomial bound

For an explicit input of length $L$, let $M$ be the largest number of raw perfect matchings in a component, before discarding any that violate remaining requirements. Listing them has polynomial delay. At each prefix keep only branches admitting a perfect matching on the remaining vertices. For consecutive identical copies, restrict the remaining copies of the current group to images above the last choice. Any feasible suffix can be sorted within each group. Between successful leaves the depth-first search crosses polynomially many siblings of polynomial depth, each with a polynomial matching test.

After eliminating binary lists, subtract a reference choice from each remaining list. For any cut let $U,V$ be the spans of the prefix and suffix differences and let $w$ be the largest $\dim(U\cap V)$ over cuts. For target $t$, the prefix keys surviving the suffix test lie in $U\cap(t+V)$, empty or a translate of $U\cap V$. There are at most $2^w$ keys. Equal keys share all continuations. Counts and witness indices take polynomially many bits on explicit grids.

Consequently **polynomial $M$ and logarithmic $w$ in one tried projection and order suffice** for polynomial-time solution and counting with corresponding budgets. Limit unsuccessful projections to the same polynomial budgets. Width can be computed by ranks before running the counter. For binary blocks alone $w=0$, regardless of the number of free bits. This statement applies directly to the matching algorithm, including the full-grid version, independently of the classifier's routing heuristics.

The default limits are 64 raw matchings per component and 4,096 states per layer. Overflow skips a projection. The [classifier](complete.py) uses the new single-band method when existing transformations stall, and the full-grid route on dense boards through side 25 if the ordinary counter exceeds its positive state budget. Complete search remains available.

## 3. An unbounded separation inside Sudoku

**Theorem.** For every $m\ge 1$ there are regular unit pair totals realizable by a Sudoku band for which exactly $2^m$ distinct whole-row profiles are necessary and sufficient in the following translation coordinates. Each row nevertheless splits automatically into independent local cycles of length four. Parity elimination finds a solution in polynomial time, even under independent relabelings.

Let $K=2^m-1$, let $t_0,\ldots,t_{K-1}$ enumerate the nonzero $m$-bit vectors, and give each axis the labels

$$
G=\mathbf F_2^m\times\mathbb Z_K\times\mathbb Z_K,\qquad n=|G|=2^mK^2.
$$

For every $i\in\mathbb Z_K$ and $b\in\{0,t_i\}$ require the following differences, with a unit total at every translated pair.

| Pair | Difference |
|---|---|
| $y-x$ | $(b,i,0)$ |
| $z-x$ | $(b,0,i)$ |
| $z-y$ | $(b,-i,i)$ |

The three choices of $b$ are separate. Using indices $i,j$ in the first two pairs gives last coordinates $(-i,j)$ for the third, forcing $i=j$. For each $x,i$ the graph therefore consists locally of a complete 2×2 block. A bit $s_i(x)$ selects the straight matching or the swap. In the first case both induced $z-y$ differences have vector part zero. In the second both have part $t_i$.

For a fixed $y,i$, there are exactly two contributing rows, differing by $T_i=(t_i,0,0)$. Supplying the two required differences once each is precisely

$$
s_i(x)+s_i(x+T_i)=1\pmod 2.
$$

For each $i$ these pairs partition the $n$ rows. There are exactly $nK/2$ independent bits and $2^{nK/2}$ reduced tables. The matching algorithm recovers the blocks from adjacency alone and solves these equations without being told the coordinates.

A whole-row profile is the map from the first differences to the second, equivalently the vector of all $K$ straight/swap bits. Fix the last two coordinates of $x=(u,v,w)$. Any two distinct $u,u'$ differ by some $t_i$, so the corresponding rows must disagree at index $i$. This forces $2^m$ profiles. For each $i$, pick any bit position where $t_i$ is one and let $s_i(x)$ be the bit of $u$ there. This achieves the bound since it depends only on $u$. The lower bound concerns these whole-row maps. It leaves open other changes of variables.

### Realizing the margins with actual clues

More generally take three axes of size $n$, each pair graph regular of degree $k>0$ with unit demands. Use box side $q=2n-k$ and grid side $q^2$. In a single occupied band reserve offset zero in every row-box intersection for a $q$ by $q$ partial Latin square on digits $1,\ldots,q$. At offsets $c=1,\ldots,q-1$ use $cq+1+((i+j)\bmod q)$ in row $i$, box $j$. These disjoint digit ranges are permutations along both axes.

Each pair graph's complement is regular of degree $n-k$. A positive regular bipartite graph has a perfect matching since counting incident edges gives at least as many neighbors as vertices in every left subset. Repeatedly remove a perfect matching, reducing both degrees by one.

* In the upper-left $n$ by $n$ square leave holes at required row-box pairs. Fill each matching of the complement with a distinct extra digit.
* In the upper-right rectangle use each matching of the row-digit complement in one extra column. In the lower-left use each matching of the box-digit complement in one extra row. Each such column or row uses every original digit once.
* Fill the remaining square by a cyclic Latin square on the extra digits, omitting this step if there are none.

The old rows and boxes contain every extra digit and exactly their unneeded original digits. All extra rows and boxes are complete. The clues are legal since within the band each column lies in one box. Compression therefore recovers exactly the prescribed pair totals. A table fills all remaining holes and the [column shifts](folding.md) extend the band. The construction has polynomial size. In the theorem $k=2K$.

| $m$ | Labels per axis | Local binary choices | Free bits | Peak states after elimination |
|---|---:|---:|---:|---:|
| 2 | 36 | 108 | 54 | 1 |
| 3 | 392 | 2,744 | 1,372 | 1 |

Both tests shuffle each axis separately. For $m=2$ the checks additionally build the occupied band of a side-4,356 grid, recover the margins from it and verify all 287,496 band entries after filling the 216 holes. The other bands follow by the construction. For $m=3$ the test runs solely on the pair totals.

## 4. Evidence and the universal question

[Single-band regression](folding_checks.log) on 2,200 seeded puzzles increases the number decided from 1,586 to 1,676. The additional 90 were feasible. There are 524 abstentions. Those inputs have specially restricted clue locations.

On the [57 archived puzzles](profile_checks.log), compare the two counters separately after singles at a 4,096-state limit per layer. Both finished 47, cell choices alone finished three more, matching choices alone finished one more (case 52, peak 1,335), and neither finished six. The matching pass tries several projections and does additional matching work, so this compares coverage at a common layer cap. The combined classifier already finished all 57 using other methods and still does.

**Why the sufficient condition cannot be universal as stated.** On a blank side-$N$ grid, each of the four tried projections has a complete bipartite component of size $N$ on each side. It represents one row, column, box or digit respectively. Every edge is supported and there are $N!$ raw matchings. The older band construction easily finds a grid. Thus insisting on explicitly listing each such component fails even on an easy family.

A useful next proof target is to replace a large component by a smaller description of its effect on the remaining requirements, with a polynomial-time decoder for one matching. Two partial choices with the same effect can already be shared. A universal proof would have to bound the cost of finding and combining such descriptions, including correctly detecting infeasibility. Neither the present width bound nor the tests establish that for arbitrary Sudoku.

Run from the parent research directory with assertions enabled. The first command checks the saved witness. Its optional flag `--write` regenerates it.

~~~sh
python -S -m sudoku.profile_checks
python -S -m sudoku.orbit_checks
python -S -m sudoku.folding_checks
python -S -m sudoku.complete_checks
~~~
