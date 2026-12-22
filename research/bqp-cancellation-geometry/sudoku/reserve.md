# When do several choices fill a pool together?

[Solver](reserve.py) · [Generators](reserve_family.py) · [Reproduction](reserve_checks.py) · [Results](reserve_checks.log) · [Saved records](reserve_proof.json) · [Nine pools](GlobalCounts.html)

The [earlier product rule](global_counts.md#5-a-proof-that-no-individual-scores-suffice) could detect when a single choice blocked a pool. It stalled when two choices were needed. The useful question is **could every pool simultaneously keep enough space for one small request?** A shortage proves that at least one pool must be blocked. We can name a blocked pool without naming the choices that filled it.

In the earlier example each block has three pools of capacity 18. Four large requests each need nine slots. If every pool saved two slots for a small request, each could take only one large request. Three is less than four. In each of the three blocks at least one pool is therefore blocked. Whichever three we select, one of the 27 small requests has exactly those three alternatives. The active branch is impossible. The implementation now derives this from shuffled equations, then propagates the inactive branch.

## What the solver establishes

| Test | Input to discovery | Result |
|---|---|---|
| Previous two-request case | Signed exact-one equations | 0 fixed with the earlier pass, 240,805 of 240,805 fixed with the new rule |
| Same capacities, compact slot equations | Scrambled Sudoku strip | All 1,617,220 missing digits recovered |
| Several possible completions | Another scrambled Sudoku strip | 222,892 missing digits filled, 59,748 different from the generator |
| Chains with 100 blocks, 100 large requests to fill a pool | Shuffled resource inequalities | One contradiction and one allocation, largest table volume 27 |
| 15 blocks, all triples coupled | Shuffled resource inequalities | 455 equations learned, four combine to contradict each other modulo 3 |
| Nine blocks, no monochromatic triple | Shuffled resource inequalities | Three groups recovered, at most two choices per group |
| Same triple permitted for each color | Shuffled resource inequalities | Initially unknown, [now refuted](attainment.md) |

The large grids use the existing [square-box compiler](unique_family.py). The solver sees hole locations and missing row and column symbols. Within this strip each affected box has the same holes as its affected column. The checks consume each missing symbol exactly once in each row and column. The generator needs a known completion to create clues. Discovery receives no answer key. These are constructed, compressed Sudokus, with the padded cells left implicit. The compact version replaces pairwise slot conflicts with a single exact-one row per slot and one private unused option. It preserves which requests can fit but changes the compiled grid.

The deduction pass can force literals. The separate function `construct` tries to realize an **active** branch, fills slots, propagates and checks every input equation before returning a witness. A witness does not prove any placement is forced. On the 57 archived ordinary grids the whole solver still finishes all 57 and the optional global pass makes zero extra removals.

## 1. Soundness for arbitrary positive charges

Condition on a common activation. Each request must select one of its alternatives. Require distinct signed alternatives across requests and a single resource for each alternative. Parent inequalities proved by [global counting](global_counts.py) give positive charges and capacities $C_j$. Ignoring other terms in a parent only relaxes its bound.

Try each distinct row-minimum charge above the smallest as a threshold. A request is heavy if every charge on it reaches the threshold. The others are light. In pool $j$ reserve $r_j$, the least charge among eligible light alternatives, or zero if none. For heavy rows $U$, take each row's cheapest alternative in that pool and sort these prices. Let $s_j(U)$ count how many fit, cheapest first, within $C_j-r_j$, using zero if this budget is negative. Write $N(U)$ for all eligible pools.

**Shortage lemma.** If

$$
\sum_{j\in N(U)}s_j(U)<|U|,
$$

then in every feasible active assignment at least one pool in $N(U)$ has load from $U$ alone exceeding $C_j-r_j$. Otherwise summing the local upper bounds counts fewer than $|U|$ selected alternatives. That pool cannot also accept a light request. A pool with zero reserve cannot be the witness in a feasible assignment.

Discovery forms connected groups of heavy requests joined by shared pools. If the whole group has enough seats on paper, it uses [matching](tight.py) to find a deficient subset. The seats computed for the larger group upper-bound those for every subset at each pool. Replay recomputes the inequality on the submitted rows and all their destinations. It needs no trust in the search. The chosen shortages use disjoint sets of pools.

**Projection lemma.** Introduce one coordinate per shortage, ranging over its pools. In a feasible assignment select any one blocked pool per coordinate. Consider a light row whose options all lie in these groups and mention only one distinct pool per group touched. The partial tuple selecting all these pools is forbidden. It would leave that request nowhere to go. We omit rows outside these conditions. Every feasible allocation still projects to a tuple avoiding every ban. Thus a contradiction suffices for a deduction. In general a surviving tuple gives only a necessary condition.

## 2. An exact converse on an infinite family

Start with $n$ coordinates with three possible values each and an explicit list of forbidden partial tuples. Each tuple uses distinct coordinates, has length at least three and each coordinate-value pair occurs somewhere in the list. Let $M$ be the larger of two and the largest number of occurrences of any pair. Fix $k\ge2$.

* Give each coordinate three pools of capacity $kM$.
* Give it $3k-2$ heavy requests of charge $M$, each able to choose any of those three pools.
* For each forbidden tuple add a unit request choosing among the pools named by the tuple.

The [generator](reserve_family.py) doubles all charges and capacities when producing exact-one equations. Scaling changes none of the arguments. At the resource interface the only threshold tried is $M$. Each pool can take at most $k-1$ heavy jobs while retaining one spare unit. The connected group has $3k-3$ such seats for $3k-2$ jobs. Discovery therefore recovers each coordinate and exactly the given forbidden tuples up to permutations.

**Lifting lemma.** For any tuple avoiding the bans, send each light request to any eligible pool other than the representative of its coordinate. Such a destination exists by avoidance. Every unselected pool receives at most $M$ light units and can still take at least $k-1$ heavy jobs. The selected pool can take $k$. Hence each block has at least $k+2(k-1)=3k-2$ seats. The heavy jobs share identical destinations within the block, so greedy filling succeeds. This proves equivalence and constructs one allocation. It is a theorem at the resource interface. Recovering that interface from unrestricted Sudoku clues remains a separate problem.

**Why individual scores fail here.** Restrict to ternary bans. In one pool, with probability $1/3$ choose a uniformly random $k$-subset of its heavy jobs alone. Otherwise choose a uniformly random $(k-1)$-subset and include all eligible light jobs with conditional probability $1/2$. Each local selection fits. A heavy job has marginal $(k-2/3)/(3k-2)=1/3$ and each light job also has marginal $1/3$. Every job has three destinations. For any additive job scores the sum of the local maxima dominates the sum of these expectations, which equals the entire demand score. The earlier individual score test cannot separate even infeasible members. The new rule keeps joint information.

On independent heavy incidence bits for one pool the predicate “at least $k$ selected” restricts to AND on any $k$ bits when all others are zero. Its exact multilinear polynomial consequently has a degree-$k$ term for every such subset. The shortage computation avoids explicitly listing those $\binom{3k-2}{k}$ terms. This observation concerns one representation of the predicate only.

## 3. Computing with the recovered coordinates

**Small tables.** Pick a coordinate minimizing the product of domain sizes over itself and its current neighbors. For each neighbor assignment, store one extending value that avoids its incident bans, or forbid that neighbor assignment if none exists. This preserves exactly the projection of the remaining solutions. Reverse the steps to reconstruct a witness. The implementation stops before a step exceeding 4,096 combinations. This bound applies to a single elimination step, not total storage or the number of input bans.

For consecutive ternary relations the initial graph sits inside the graph connecting positions at distance at most two. This graph has a tree of consecutive three-position bags. The greedy rule on equal domains always finds degree at most two. To see this, delete redundant leaf bags until a leaf contains a vertex absent from its neighbor. That vertex has at most two neighbors. A single remaining bag also suffices. Eliminating any degree-two vertex and connecting its neighbors is an edge contraction followed by discarding duplicates. Replacing the two contracted names by one in every bag preserves the connected-bag property and never increases bag size. Lower degrees only need deletion. Thus each step costs at most $3^3=27$ combinations and at most $27n$ combinations are budgeted altogether. The chain tests have $3^{100}$ possible full tuples, with total local volumes 2,655 and 2,658. This gives a polynomial algorithm on the stated family for arbitrarily large $k$ in the explicit request representation.

**Another global count.** If a table would overflow, group the coordinate-value pairs connected by co-occurrence in forbidden tuples of length $t$. Include isolated pairs. In a group of $v$ pairs with $b$ distinct bans, any $h$ selected pairs must satisfy

$$
\binom{h}{t}\le \binom{v}{t}-b.
$$

Every $t$-subset of selected pairs must be unbanned. Bound $h$ also by the number of distinct coordinates represented. Match each coordinate to a seat in one eligible group. A deficient set of coordinates proves impossibility. With all monochromatic triples forbidden the three recovered groups have zero missing triples and capacity two each. The same argument works for any arity.

**Integer fallback.** For each scope of at most four coordinates and at most 81 combinations, [integer projection](invent_integer.py) learns congruences on value indicators from the allowed tuples. The pass checks each congruence on every allowed tuple. It uses [modular elimination](divisor.py) to combine equations of the same modulus and verifies that all variable coefficients vanish while a nonzero constant remains. In the dense test the generator uses triple sums modulo three with one shifted target. The solver receives shuffled requests and pool bounds and discovers the modulus. The [record](reserve_proof.json) saves the row combination and the original example's final step. Reproduction regenerates the parent proofs and local laws from the seeds.

With fixed budgets this extra pass costs polynomial time in the explicit interface. There are at most as many thresholds as rows, and no pool is expanded into more seats than eligible rows. Each elimination adds at most the table budget in new bans. Component counts use integers with at most linear bit length in the number of values. The invariant calculation sees bounded local dimensions and hence bounded moduli. Elimination and certificate checks use polynomially many entries. A budget failure returns unknown unless another test certifies a contradiction.

## 4. What a universal proof would still need

**A pair of counterexamples to using the group capacities alone.** Use $3t$ positions and three colors. For each color forbid every monochromatic $t$-set except one designated set. Take $t\ge3$. For each color the value group is connected, as every pair of positions occurs together in many $t$-sets. Its capacity is exactly $t$. It can use its exceptional set, and any larger set contains at least two different $t$-sets. Filling all positions requires each group to reach its limit.

* If the three exceptional sets partition the positions, coloring each set in its own color works.
* If the three exceptions are the same set, all three groups would have to occupy it simultaneously. That is impossible.

Both yield the same coordinate-to-group incidences and capacities. The original implementation returned unknown on both for $t=3$ and $t=5$. Exhaustive enumeration confirms the two outcomes at $t=3$. For every $t\ge5$, all pairs of coordinates are neighbors, so the first table exceeds the budget. The group matching succeeds and the local arithmetic fallback skips the scopes. This gives an unbounded family missed by the original resource pass. The missing information is **which positions are required when a bound is attained**. The [follow-up](attainment.md) learns these implications for tight groups and resolves both cases.

**Why this matters beyond these examples.** Even perfect discovery of blocked pools leaves arbitrary explicit ternary bans. For example, take a Boolean formula with three distinct variables per clause, each variable occurring in both signs. Interpret coordinate value zero as false and the other two values as true. Forbid exactly the triples falsifying each clause, at most eight per clause. Both signs ensure all values are represented. Every satisfying assignment lifts and every surviving tuple satisfies the formula. The resource construction with $k=2$ has polynomial size. This concerns feasibility of the active branch. The test Sudoku generator itself supplies an inactive completion.

The proven progress is an exact change of variables on a specified family and a polynomial solver for a restricted class after that change. A universal argument would need to handle the remaining arbitrary interactions or find a further representation with a proved progress and cost bound. Neither the 57 grids nor the large compiled tests give that guarantee.

## Reproduce

Run from the parent directory with assertions enabled. The strip tests allocate large in-memory sets. The first command checks the saved records. Add `--write` to regenerate them.

~~~sh
python -S -m sudoku.reserve_checks
python -S -m sudoku.global_checks
node sudoku/check_global.cjs
~~~

The checks include 200 shuffled systems with small exhaustive controls. All 112 feasible projections were lifted to verified resource allocations. On 1,000 additional random resource systems with mixed charges, exhaustive enumeration found 283 feasible and 717 infeasible. The pass refuted 276 of the latter and none of the former. Five damaged versions of the old obstruction proof were rejected. The [optional global pass](composition.py) runs the new deduction after earlier tests stall. The constructive experiment is separate.
