# Finding groups when every cheap cut ties

[Implementation](odd_layers.py) · [Integration](joint.py) · [Tests](odd_checks.py) · [Results](odd_checks.log) · [Sudoku replay](odd_proof.json) · [Previous obstruction](joint_proof.md#5-what-the-new-representation-can-prove-and-where-it-stops)

The previous method stalled at **five links**. In the scrambled 175-row network, a cheapest cut could isolate one vertex or separate two large pieces. The new pass finds four pieces of 16 without cutting the graph. It refutes 43 labels and constructs a verified assignment with 44. Both results replay through the existing network solver.

The important distinction for the [one-move argument](joint_proof.md#1-what-would-prove-universal-progress) is between proving a bound, constructing an assignment that attains it, and extending that assignment through the original Sudoku. We can now do the first two in polynomial time for two unbounded families of networks. The Sudoku interface still requires a valid reduction or a checked completion. Whether this always gives a safe move remains open.

## 1. Find the pieces using parity

Recall the [group model](joint.md). Network rows require labels. A class of rows with one label must lie in a discovered group. Using at most $k$ labels out of $m$ groups requires omitting at least $m-k$ groups. The graph $H$ connects pairs of groups whose simultaneous omission would uncover a row. Forced groups have already been removed. Every legal omission set is independent in $H$.

The converse holds for our main examples. The original rows are edges of a triangle-free graph of minimum degree at least two, with disjoint edges conflicting. Group discovery gives exactly the stars. Every row belongs to exactly two of them, and omitting an independent set leaves a cover. See the [reduction](joint_proof.md#4-why-perfect-group-discovery-alone-leaves-a-hard-problem). For general inputs, positive proposals must still give a valid template.

**Discovery lemma.** For each edge one can find the union of all shortest odd cycles of the graph containing that edge, in polynomial time, without enumerating those cycles. We call each distinct nonempty vertex union a layer.

Run breadth-first search from each vertex in a doubled graph recording the parity of the walk length. Write $d_i(v,p)$ for the minimum length of a walk from $i$ to $v$ of parity $p$. The minimum $g$ of $d_i(i,1)$ is the shortest odd cycle length. Every closed odd walk contains an odd cycle. If no such cycle exists the pass abstains.

An edge $ij$ is on a shortest odd cycle exactly when $d_i(j,0)=g-1$. In that case add $v$ to its layer precisely when some $p$ satisfies

$$
d_i(v,p)+d_j(v,p)=g-1.
$$

Indeed these walks and the edge give an odd closed walk of length $g$. Repetition of any vertex other than the endpoints of the closed walk would give a shorter odd closed walk. Conversely splitting a shortest cycle at $v$ gives such walks. A shorter walk of the same parity on either side would contradict minimality.

For $m$ vertices and $e$ edges, searches and membership tests cost $O(m(m+e))$ elementary graph operations before deduplication, with at most $e$ candidate layers. Every layer bound below remains sound even if the partition we hoped to find does not exist.

## 2. Combining bounds, including overlap

For each layer $L_i$ obtain an upper bound $c_i$ on the local independent set size. Reuse the [exact matrix and conditioning checks](joint.md#4-reapply-the-older-tools-to-the-omitted-groups). An additional integer check rules out size $t$ whenever the sum of the $t$ smallest degrees exceeds the number of edges. An independent set counts each incident edge only once.

Say $u$ vertices are uncovered and every covered vertex is in at least $r$ layers. For any independent set $I$,

$$
r(|I|-u)\le \sum_i |I\cap L_i|\le\sum_i c_i.
$$

Replace the last sum by a smaller one when several layers cannot be full together. Here full means attaining the certified upper bound. List the local independent sets of size $c_i$ when the number of subsets to try is within budget. Two entries are compatible when they agree on the overlap and their union contains no edge. Join two layers in a new graph $S$ when **no** entries are compatible. Unknown tables contribute no edges. A table proved empty can never be full.

**Second counting lemma.** If $S$ has $b$ vertices and an independent set bound $a$, then

$$
|I|\le u+\left\lfloor\frac{\sum_i c_i-(b-a)}{r}\right\rfloor .
$$

The full layers of $I$ form an independent set of $S$, so at least $b-a$ layers lose at least one each. The original capacity checker applies again, component by component. We also try each component's layers alone with their own $r,u$. This matters when different collections overlap unequally. The proof record stores local bounds and the second set of bounds. Replay reconstructs all layers and incompatible pairs from the input. There is only one additional round.

## 3. Why every junction width works

Use the 16-vertex graph $C$ from the [five-link example](joint_proof.md#5-what-the-new-representation-can-prove-and-where-it-stops). It consists of the even subsets of five coordinates. Moving along an edge toggles four coordinates. The five possible increments sum to zero over the binary field, and any four are independent. A closed walk of odd length uses each increment an odd number of times. Thus the shortest odd cycles have length five and use each increment once.

Every edge's layer inside $C$ is the entire copy. Translate its endpoints to $0,s$. A shortest return path can use the other four increments in any order. Their subset sums exhaust the 16 vertices, and any subset can occur as a prefix.

Take copies along a tree. Between neighboring copies, link any nonempty subset of corresponding positions. The projection onto the tree of the inter-copy steps of a closed walk has even length. Its remaining steps project to a closed walk on $C$. For an odd walk there must be at least five such internal steps. Thus no link between copies participates in a five-cycle. The algorithm recovers exactly the copies, independently of their names, the size of the tree, or the number and locations of links.

Each copy has capacity five by the earlier conditioned square proof. This bound is attained simultaneously. Choose two adjacent vertices of $C$. Their open neighborhoods both have size five and are disjoint independent sets by triangle-freeness. Alternate these neighborhoods across the two sides of the tree. This argument needs common coordinates only for existence. The solver tries every internal neighborhood locally and combines compatible choices by dynamic programming on the discovered tree.

**Theorem.** For $h$ copies the maximum number of omissions is exactly $5h$. Hence the minimum number of labels is $16h-5h=11h$. With size limits lifted the method both discovers the decomposition and constructs the assignment in polynomial time. The tests exercised every width from one to 16 with four copies, including the previously missed five-link case.

## 4. Overlapping directions and the original binary kernel

Take the Cartesian power $C^{\square d}$, $d\ge1$. A step changes one coordinate by one of the five increments. A shortest odd cycle must spend all five steps in one coordinate. The discovered layers are all the coordinate copies of $C$, each vertex belonging to $d$ layers. Summing their bounds gives $|I|\le 5\cdot16^{d-1}$.

Here the layers intersect, so the previous tree construction is unavailable for $d>1$. Assign a binary variable to each vertex and impose the equation that the four values on every square XOR to zero. Use the project's [binary kernel](../bqp_experiment_v5.py) through [affine forms](sudoku.py). Tag an edge by the XOR of its endpoint expressions. Opposite edges of a square have identical tags.

In these powers the tags identify the individual increments exactly. Commuting two different increments gives a square, so all translates of a given edge have the same tag. Translating by the edge's own increment only reverses it. Conversely every square uses its increments in pairs, since there is no nonempty relation on at most four distinct increments. Hence every linear functional on the underlying binary coordinates satisfies all square equations. Such functionals distinguish different increments, so their tags cannot coincide.

For each family of five tags on a layer, assign the four unit vectors of a common four-bit space and their XOR in any order. These assignments respect the unique dependence. Propagate the increments from an arbitrary origin, checking agreement on every revisit. The map is a bijection on each individual layer. Take the inverse image of the five neighbors of zero. This is independent since every edge maps to an edge and the five neighbors are independent. It attains the upper bound. The code also checks the resulting set directly.

**Theorem.** The exact minimum label count for these anonymous conflict networks is $11\cdot16^{d-1}$. Discovery, the upper bound and construction are polynomial in the explicit input size. At $d=2$ the test recovered 32 overlapping layers, proved 175 labels insufficient and constructed 176 on 1,280 rows. It used the group-level entry points directly, beyond the default network size limits.

## 5. A second round of counting that changes the answer

Use the Cartesian square of the Petersen graph $P$. Its vertices in one coordinate are pairs of five points, with disjoint pairs adjacent. Its shortest odd cycles have length five. Through the edge $12,34$ one such cycle is $12,34,15,23,45,12$. Swapping endpoints, interchanging the two elements within each pair, and exchanging the two pairs shows that the union includes every vertex. All edges are equivalent under point permutations. Thus the layer finder gives ten rows and ten columns on the 100 vertices of the square.

A local independent set is a family of intersecting pairs. Four require a star. Two stars intersect. Hence two neighboring parallel layers cannot both take four. Nonadjacent parallel layers have no edges between them. A row and a column may both take stars containing their common vertex. The graph of simultaneous maxima therefore has two components, both copies of $P$. At most eight of the 20 layers can be full.

The first overlap bound was $20\cdot4/2=40$. The second is

$$
\frac{20\cdot4-(20-8)}{2}=34.
$$

This is exact. To see it by hand, distinguish point 0. In row $0i$ use the star at $i$. In row $ij$ with both endpoints nonzero, use the triangle on $0,i,j$. In disjoint rows these choices are disjoint, and every row is independent. There are $4\cdot4+6\cdot3=34$ entries.

The program receives no distinguished point. It proposes full layers from the second graph, lists configurations at capacity or one below, and uses [the original pair filter](partners.py) on the resulting exact-one rows. It commits to an option in a smallest surviving domain, filters again and checks the final result. This greedy construction succeeded on ten shuffles. An unsuccessful commitment cannot refute anything. In the 300-row conflict network the group solver certified that 65 labels are impossible and produced a valid template with 66.

## 6. Recovering a tree or ring automatically

Try all layers together, then all layers of each distinct size separately. For each disjoint partition join layers with at least one edge between them. Check whether this graph is a forest or becomes a forest on deleting one layer. Trying every possible deletion is polynomial. This includes a ring with no identified starting point.

For each choice on the deleted layer, remove inconsistent options elsewhere. On a remaining tree, fix a local option and take the best compatible entry of each child table. Children have no edges between their subtrees, so these choices combine. Induction from the leaves gives the optimum over the supplied options, and maximizing over the deleted layer gives the global optimum. The empty set is always available.

**Cost and soundness.** With $b$ parts, at most $D$ choices per part and bit sets of length $m$, the combination takes $O(bD^3)$ compatibility tests once a forest order is found. One factor $D$ is for the possible deleted layer. With all subsets available this decides the problem whenever the recovered parts have logarithmic size and the graph passes the deletion test, using a sufficient polynomial table budget. The code enumerates all subsets only when $2^{|L|}\le\min(4096,m^2)$. Otherwise it may try neighborhoods for construction. Those abbreviated tables can never certify an upper bound. Replay of a forest proof recalculates the exact tables.

On the product of a five-cycle and $P$, combining the full set of layers gave 18. The five Petersen layers alone gave 17. Trying just the layers of size ten recovered a ring and the program constructed 17. A separate calculation in the test file independently verified the optimum using the supplied coordinates. For a nine-cycle and $P$ the program found and certified 31.

## 7. The remaining proof gap

**Follow-up.** The [rotation solver](rotation.md) now discovers the missing witness and classifies every optimum on this graph. The failure below describes the earlier pass.

Take the Cartesian square of a 17-cycle. There are 34 layers of size 17. Each has capacity eight by the degree sum bound. The global upper bound is 136. The test supplies a matching witness by taking the vertices $(i,j)$ for which

$$
(i+j)\bmod17\in\{0,2,4,6,8,10,12,14\}.
$$

Moving along any edge changes the residue by one in either direction, so the witness is independent. Each residue occurs 17 times. The automatic construction missed it. The layers overlap, the binary fold fails to attain the bound, and the local table would try $\binom{17}8=24{,}310$ subsets, over the 8,192 limit. In general the central binomial coefficient grows exponentially in the cycle length. A better representation might exploit cyclic shifts directly. This is a failure of the current construction pass on the omission graph. The hand-built witness is used only in the test.

The extra search is polynomial, with no guarantee of finding a move on every solvable state. There are at most $e$ layers, at most one second graph, and at most $\min(8192,m^2)$ combinations per local saturation table. Oversized tables are skipped. The pair filter has a separate 1,024-option cap and only deletes or fixes options. The fold uses at most $O(m^4)$ candidate squares, binary elimination and propagation. The capacity tests use polynomially many integer matrix checks of polynomial bit length as in the [previous method](joint.md). These bounds are in the explicit graph size. A universal proof also needs polynomial access to the graph from a grid and a guarantee that the resulting operation preserves some completion. The factor $N^2$ in the one-move theorem cannot supply those missing guarantees.

## 8. Reproduction and scope

Run from the parent research directory. Only use the write flag when regenerating the saved strip proof.

~~~sh
python -S -m sudoku.odd_checks
python -S -m sudoku.joint_checks
python -S -m sudoku.conditional --tight --joint < grid.json
~~~

The optional joint pass tries the new method after the earlier weighted, matrix and cut tests. The original dispatch limited networks to 256 rows and the omission graph search to 128 groups. See the [rotation update](rotation.md) for the current limits. Larger experiments call the indicated graph routines directly. A failed search leaves the problem unresolved.

In the compressed Sudoku test a five-cycle prism with five labels was compiled using the existing generator. The solver rejected the activated alternative, verified the row and column palettes of all 26,335 missing digits and replayed the recorded deduction. The strip construction makes the box conditions duplicate the column requirements. A corrupted bound was rejected. The separate [regression suite](joint_checks.log) preserved the solution sets of 400 small grids and produced no new deletions on the 57 archived ordinary puzzles.
