# From nonlinear groups to a progress theorem

[Experiment and notation](joint.md) · [Discovery](joint.py) · [Nonlinear reduction](joint_slices.py) · [Tests](joint_checks.log)

## 1. What would prove universal progress?

**One-move equivalence.** For explicit generalized Sudoku, polynomial-time decision is equivalent to the existence of a deterministic polynomial-time procedure that, on every completable unfinished grid, fills one blank in a way that leaves at least one completion. The procedure can return anything on an impossible grid. A known polynomial time limit even just on the positive cases suffices, by imposing that clock on all calls.

**Proof.** Start with the given $N\times N$ grid. Keep all earlier entries fixed. Reject a timeout, failure, or malformed move. After at most $N^2$ calls, verify the entire grid against the clues and rules. On a solvable input the invariant holds by induction, so this succeeds. On an impossible input no completed grid can pass verification. Conversely, a polynomial decider can try the $N$ possible symbols for a chosen blank and keep the first extension it accepts. This proves the equivalence.

A version allowing permanent candidate deletions can use the number of live candidates as a decreasing integer potential, initially at most $N^3$. It must preserve a completion on solvable states, bound the total representation size and cost per step polynomially, and ensure that a terminal solvable state yields a grid. A transformation that merely changes coordinates needs a separate bound on how long it takes to get a decreasing step.

This is a precise target with the full difficulty of [generalized Sudoku decision](https://www.cs.purdue.edu/homes/dickeye/games-atlas/catalogue.html). A universal theorem would imply P = NP. It does **not** suffice to show that we can recognize a good move when given a short proof, or that a forced move exists on a particular puzzle family. On an empty grid every digit in each cell is supported by symmetry. Choosing one extendible option suffices even there.

The [family theorem](joint.md#3-the-21-row-case-by-hand) establishes automatic progress on one kind of aligned label problem. Refuting a necessary condition for an activated branch safely rules that branch out. A positive assignment for the region still needs to extend through the original equations. The code checks proposed witnesses. We lack a guarantee that every stalled grid exposes a suitable region, or that one of our searches succeeds on it.

## 2. What the weight update guarantees

Fix the cutoff from [the overlap test](joint.md#2-count-what-remains-after-the-large-groups-overlap). Write $n$ for network rows, $k\ge1$ for labels and $m$ for tracked groups. For each allowed omission count $t$, choose any $\binom td$ keys among the $\binom md$ possible products at each degree $d$, including absent keys. Choose any untracked group $D$, taking the empty group if none exist. Define

$$
a_v=\mathbf1[S_v\text{ is chosen}]-(k-m+t)\mathbf1[v\in D].
$$

The test asks for $w\ge0$ with $a\cdot w>0$ for **every** such choice. Sorting coefficient sums separately by degree, and taking a heaviest $D$, finds the minimum for fixed $t$. Then minimize over $t$. Absent keys cost zero and need only a count. Thus one separation step costs polynomial time, including the bit lengths of binomial coefficients. A nonpositive normal in every coordinate precludes a proof at this cutoff.

**Bounded integer weights.** Suppose some integer solution $u$ has entries in $[0,W]$. Start at all ones. At each failure with $a\cdot w\le0$, replace $w$ by the coordinatewise positive part of $w+a$. Since $a\cdot u\ge1$ and $u\ge0$, each update increases $w\cdot u$ by at least one. Clipping cannot increase the squared norm, and $|a_v|\le k$. After $T\ge1$ updates,

$$
T^2\le (w\cdot u)^2\le (n+Tnk^2)nW^2,
\qquad T\le n^2 W^2(1+k^2).
$$

So polynomially bounded integer weights give polynomial discovery with a sufficient budget. The implementation uses 128 updates per cutoff. A timeout carries no conclusion.

**Unrestricted weights for this test.** There is also a polynomial-size rational linear program, independent of $W$. This is a theoretical alternative to the implementation. Scale all strict inequalities to margin at least one, possible because the family is finite. Let $c_j$ be the weight sum for present key $j$ of degree $d$, and $q_d$ the number of present keys there. Put

$$
r_{dt}=\max(0,\binom td-\binom md+q_d).
$$

The sum of the $r=r_{dt}$ cheapest present coefficients equals

$$
\max_z\left(rz-\sum_j\max(0,z-c_j)\right).
$$

Indeed each selected coefficient contributes at least $z-\max(0,z-c_j)$, and a threshold between the selected and unselected coefficients gives equality, with the obvious extreme thresholds for zero or all entries. Introduce $p_{dtj}\ge0$ with $p_{dtj}\ge z_{dt}-c_j$, and $b\ge0$ at least the weight of every untracked group. Require for every $t$

$$
\sum_d \left(r_{dt}z_{dt}-\sum_j p_{dtj}\right)-(k-m+t)b\ge1.
$$

Each threshold can attain its own maximum and $b$ can take its smallest allowed value. This gives exactly the weight test. There are polynomially many variables and constraints of polynomial bit length, so [rational linear programming](https://www2.isye.gatech.edu/~nemirovs/OPTITR2024.pdf) suffices. The relaxation still forgets which products can be true simultaneously. Section 5 gives a failure even with arbitrary nonnegative real weights.

## 3. Exactly how many shared parities are necessary?

Track all $m$ groups. A group cover with at most $k$ groups is equivalent to

$$
\prod_{i\in S_v} y_i=0\quad\text{for every row }v,
\qquad \sum_i y_i\ge m-k.
$$

Every row has nonempty support. This system is necessary for a coloring and sufficient when all the groups are independent. Make a graph $F$ on the $m$ indicators, joining every pair in any one product. This includes pairs from longer products. Only two-factor products directly forbid a pair of omissions.

**Theorem.** The minimum dimension of a parity space that makes every pair in $F$ have dependent linear parts after substitution equals the minimum vertex cover size $\tau(F)$.

**Proof.** Fixing the individual bits of a vertex cover suffices. Conversely, let $U$ be a space of $c$ parity controls. Dependence means that for every edge $ij$, at least one of $e_i,e_j,e_i+e_j$ lies in $U$. Select $m-c$ coordinate vectors whose images form a basis of $\mathbb F_2^m/U$. No two selected coordinates are adjacent, since their images are nonzero and distinct. Their complement is a cover of size $c$. This proves both directions.

The [original compiler](nonlinear.py) branches on the three possible controls for an uncovered edge, modulo the current controls. Every sufficient extension contains at least one of them. The search to depth $c$ takes at most $O(3^c)$ nodes up to polynomial factors. With coordinate inputs, reduction of a unit vector gives zero or a unit vector, since every pivot equates two bits or pins one. New controls therefore still have support at most two.

Try the $2^c$ control assignments. Within a slice, each variable is a constant or a possibly complemented free bit. In each product all nonconstant factors use the same free bit. Multiplication yields zero, one or a signed bit. Vanishing therefore gives only contradictions, identities or pins. For each remaining bit choose the value giving more omissions among its copies. These choices are independent, so the best slice gives the exact maximum.

Thus $c=O(\log n)$ suffices for polynomial discovery and optimization. This theorem concerns the pairwise criterion used by this compiler. A different representation can do better. For example the counting proof for the stars in the seven-point example handles all overlaps at once.

## 4. Why perfect group discovery alone leaves a hard problem

Take any simple triangle-free graph $H$ of minimum degree at least two. Make its edges the rows. Two rows conflict when the corresponding edges are disjoint. For two compatible rows $ab,ac$, every edge meeting both must contain $a$, since $bc$ is absent. So the discovery pool is exactly a star. Every star is found, every star is independent, and every row belongs to exactly two stars. There is no approximation error.

Choosing at most $k$ groups covering these rows is precisely vertex cover on $H$. This is a special case of the connection studied in [Colorings of complements of line graphs](https://arxiv.org/abs/2003.08255). Here is a direct check of hardness under our restrictions.

Start with a nonempty instance of [vertex cover](https://opendsa-server.cs.vt.edu/OpenDSA/Books/Catalog/html/independentSet_to_vertexCover.html). Replace each edge by a three-edge path with private internal vertices. Fix the selected original vertices. Each path costs one additional vertex, or two if neither endpoint was selected. Adding one original endpoint per uncovered edge would give an original cover, so the optimum increases by exactly the number of original edges. This destroys all triangles. Attach to each original vertex a private four-cycle by a single extra edge. Each cycle costs exactly two more vertices since one may select the attachment point and its opposite. The minimum degree is now at least two. A separate four-cycle adds two to the threshold and makes the disjointness graph connected, as every row on either side conflicts with all rows on the other.

These transformations are polynomial. A proposed cover is easy to check. Hence the selection decision is NP-complete even with the entire list of exact groups supplied. This establishes a limitation of the discovery argument. It gives no lower bound against every possible selection algorithm.

## 5. What the new representation can prove, and where it stops

**A family with hidden pieces.** Let $C$ be the graph on the 16 even subsets of five coordinates, adjacent at symmetric difference of size four. Translation by symmetric difference preserves adjacency. The five generators are the weight-four vectors. The sum of any two distinct generators has weight two, so $C$ is triangle-free. All edges are on squares generated by two generators.

Translate any chosen member of an independent set to the empty set. The other members must be pairs, pairwise intersecting. They lie in a star or a triangle, so at most four more can be chosen. The five weight-four vectors themselves form an independent set. Thus the maximum is five.

The [matrix test](joint.md#4-reapply-the-older-tools-to-the-omitted-groups) finds this bound automatically. After conditioning on one member, the ten remaining candidates form the graph of disjoint pairs of five points. It is 3-regular with adjacency $A$ satisfying $A^2=2I-A+J$ by counting common neighbors. The two possible eigenvalues perpendicular to the constants are $1,-2$. The matrix $9I-2J+4A$ has eigenvalue one on constants and either 13 or one elsewhere. Thus all 16 anchor tests exclude five more members.

Form $H$ from $h$ copies of $C$ in a chain. Join successive copies by $w$ matching edges using the first $w$ even subsets in binary order, where $1\le w\le5$. There are $16h$ vertices and $40h+w(h-1)$ edges. This remains triangle-free. Apply Section 4. Omitting groups now means taking an independent set of $H$. The maximum is exactly $5h$ by the local bound and the five weight-four vectors per copy, which avoid every connector. With $11h-1$ labels we would have to omit at least $5h+1$ groups.

**Automatic recovery for $w\le4$.** Every nontrivial cut of one copy has at least five edges. Indeed let the smaller side have size $1\le s\le8$ and span $e$ edges. Triangle-freeness bounds the sum of internal degrees on each internal edge by $s$. Summing and applying Cauchy–Schwarz gives $4e^2/s\le se$, hence $e\le s^2/4$. The cut has size at least $5s-s^2/2$, which rounds up to at least five throughout this interval.

After removing bridges, the solver takes the minimum degree $d$ of each remaining component and groups vertices inseparable by fewer than $d$ edges. This is an equivalence relation since a cut separating two vertices separates at least one from any third vertex. Unit-capacity flow tests it in polynomial time. Every augmentation sends one unit, and failure exposes a cut given by the vertices reachable in the residual graph.

Here $d=5$. Different copies separate at a junction of size $w$ and no copy splits. Summing the conditioned bounds of five per piece gives the contradiction. This proves a polynomial refutation for the whole family with the implementation size limits lifted. It uses neither the names of the hidden points nor the locations of the junctions.

**An explicit miss at $h=4,w=5$.** There are 175 rows, 64 exact groups, 43 labels and a target of 21 omissions. The maximum is 20. A cut splitting a copy costs at least five, as does any cut separating whole copies. The flow partition therefore returns one piece. The other new tests also miss for precise reasons.

* If all groups are tracked, at $t=21$ there are $\binom{64}2-175$ absent pair products, more than $\binom{21}2$. The relaxed lower bound is zero for any weights. Otherwise the cutoff is at least five, so at most $b=20$ groups are tracked. Use $t=0$ with all $b$ selected. Each residual row lies in two untracked groups. Its total residual weight together with the other residual rows is at most $(64-b)B/2\le(43-b)B$, where $B$ is the heaviest untracked weight.
* For the direct matrix write $s=64,r=21$. After conditioning on any one member, $s\ge56,r=20$. In either case some copy remains intact. On it the character $(-1)^{\mathbf1[1\in S]}$ sums to zero and has local adjacency eigenvalue $-3$ since four generators flip that bit. Extend by zero. Positive definiteness requires $a<(2r-1)/3$. The all-ones direction requires $a>(2s-(2r-1))/(5+30/s)$ because there are at most 15 extra edges. These bounds are incompatible, even for real $a$.
* The product graph has a matching of size 32 by toggling a fixed generator in each copy. Section 3 forces at least 32 controls, beyond the six tried here. For growing chains the same lower bound is $8h$.

This example separates the availability of a short explanation from our ability to discover it. It concerns these specific tests on the activated network. It is neither a counterexample to every project tool nor a claimed lower bound for Sudoku. The [odd-cycle follow-up](odd_layers.md) recovers these pieces even when the links between them have the same cut size as the links isolating individual vertices.
