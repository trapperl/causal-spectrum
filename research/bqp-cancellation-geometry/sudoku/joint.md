# Which choices must be considered together?

[Solver](joint.py) · [Nonlinear parity reduction](joint_slices.py) · [Proof route and limits](joint_proof.md) · [Tests](joint_checks.py) · [Results](joint_checks.log) · [Replay records](joint_proofs.json)

**Result.** On the [21-row example](focus_proof.md#5-why-this-cannot-prove-universal-progress), every weighted square test in the previous representation fails. The new pass recovers seven groups of six and 35 groups of three, proves that four labels are impossible, and constructs a valid assignment with five. It receives scrambled option names and pair conflicts. It receives no description of the hidden points, groups or solution.

The proof generalizes to an infinite family. The [second note](joint_proof.md) identifies the remaining obstacle to universal progress. Finding all relevant groups can still leave an NP-complete selection problem.

## 1. How a product suggests a group

As in [the previous method](focus.md), a row is an internal choice variable. Matching conflicts identify a common set of $k$ labels in an aligned region. Adjacent rows must differ. A label class is the set of rows using one label. No two of its rows are adjacent.

Let $x_{ic}$ say that row $i$ takes label $c$. For every nonadjacent pair $i,j$, consider the product $x_{ic}x_{jc}$. If it equals one, every row of that label class must belong to

$$
P=V\setminus(N(i)\cup N(j)).
$$

This is computed once for all labels. When there is a conflict inside $P$, take a row $v$ with the most internal conflicts. The product $x_{ic}x_{jc}x_{vc}$ separates two cases. With $v$ present, the entire class lies in $P\setminus N(v)$. Otherwise it lies in $P\setminus\{v\}$. Keep both possibilities. Include singletons and drop duplicates and subsets of other groups.

**Coverage lemma.** Every possible class is contained in at least one retained group. For a class of size at least two, pick any two members and apply the preceding dichotomy. Removing contained groups preserves coverage. There are at most $n+2\binom n2$ candidates before pruning. Discovery is polynomial, including when a resulting group has unbounded size.

A group can contain internal conflicts. Treating it as usable can only make a covering contradiction harder to find. A proposed positive assignment must pass direct verification. When every retained group is independent, selecting at most $k$ groups covering all rows is equivalent to feasibility. Assign each row to one selected group containing it, giving different selected groups distinct labels.

## 2. Count what remains after the large groups overlap

Try each distinct group size as a cutoff and also zero. Call groups larger than the cutoff tracked groups and let their number be $m$. For a putative solution, associate each nonempty label class with a containing group. Let $y_i=1$ if tracked group $i$ was left out. With $t=\sum y_i$, at most $k-m+t$ untracked groups remain available. Test every integer $t$ from $\max(0,m-k)$ to $m$.

For each row $v$ let $S_v$ be the tracked groups containing it. Its indicator for still needing coverage is precisely

$$
R_v=\prod_{i\in S_v} y_i.
$$

An empty product is one. Give rows nonnegative weights $w_v$ and let $B$ be the maximum weight of an untracked group, or zero if none exist. Feasibility requires

$$
\sum_v w_v R_v\le (k-m+t)B.
$$

Aggregate weights of identical products. Exactly $\binom td$ of all square-free degree-$d$ products equal one. For each degree, add the cheapest $\binom td$ coefficients. There are $\binom md$ possible keys, so count absent keys as zeros by subtraction. Only keys that actually occur are stored. This extends the [earlier count and pair-count calculation](moments.md) to arbitrary product degrees. Sorting independently at different degrees gives a lower bound, since the selected products need not be jointly realizable.

Start with unit weights. If the lower bound is strictly above the available capacity for every $t$, the region is impossible. Otherwise take the worst margin. Add one to rows contributing to that lower bound, subtract $k-m+t$ from members of a heaviest untracked group, and clamp negative weights to zero. Repeat within budget. Replay only needs the cutoff and final integer weights. See the [weight search theorem](joint_proof.md#2-what-the-weight-update-guarantees) for the guarantee and the gap between the algorithm and its practical budget.

## 3. The 21-row case by hand

For explanation, reveal the hidden input. Rows are the pairs of seven points. Disjoint pairs conflict. Two compatible rows $ab,ac$ leave a pool consisting of the entire star at $a$ together with $bc$. The latter conflicts with each $ad$ outside the triangle. It has the most conflicts and the product split recovers exactly the star and triangle. Repetition finds all seven stars and all 35 triangles.

Track the stars. Each row belongs to two, so it remains uncovered exactly when **both** are omitted. If four labels suffice, every possible count of omitted stars fails the same inequality.

| Stars omitted | Rows still uncovered | Remaining labels | Maximum extra coverage |
|---:|---:|---:|---:|
| 3 | 3 | 0 | 0 |
| 4 | 6 | 1 | 3 |
| 5 | 10 | 2 | 6 |
| 6 | 15 | 3 | 9 |
| 7 | 21 | 4 | 12 |

**Family theorem.** Replace seven by any $p\ge6$. The split still finds all stars and triangles. With $p-3$ labels the deficit is $\binom t2-3(t-3)\ge3$ for every $t\ge3$. Fewer labels cannot help. With $p-2$ labels the greedy construction chooses stars until three points remain, then uses their triangle. Indeed on $q\ge4$ remaining points a star covers $q-1$ new rows and a triangle at most three. At a tie the original larger star comes first. With more labels we can leave extras unused. The unrestricted discovery rule therefore decides this family in polynomial time. The implementation has a configurable size cutoff.

The chromatic number and star/triangle structure are classical facts about Kneser graphs and complements of line graphs. See [Daneshpajouh, Meunier and Mizrahi](https://arxiv.org/abs/2003.08255). The project question is how a solver can recover that reasoning from the unnamed conflicts and pass it through the Sudoku compiler.

## 4. Reapply the older tools to the omitted groups

Track all $m$ groups. At least $t=m-k$ must be omitted. A row belonging to one group forbids its omission. A row belonging to exactly two forbids their simultaneous omission. This gives a new graph $H$ on the remaining group indicators. Ignoring higher-degree exclusions here is safe for a refutation. A legal set of omissions would contain an independent set of size $t$ in $H$.

For adjacency $A$ of $H$ consider

$$
M=(2t-1)I-2J+aA,
$$

where $J$ is all ones. On the indicator of any independent set of size $t>0$ the quadratic value is $-t$. Hence positive definiteness rules it out. Reuse the [exact weighted checker](focus_weights.py). A failing direction $v$ gives a necessary half-line for the next multiplier from the sign of $v^TAv$. Binary search is complete over integers from zero to twice the graph size. If this fails, try conditioning on one omitted group. Remove it and all its neighbors and test the target $t-1$. All possible anchors must succeed for a refutation.

If the direct test stalls, use the [previous block finder](focus.py) on this new graph. Delete bridges to relax the constraints. Compute a certified upper bound for each resulting component by binary search on its target. Increasing the target increases only the diagonal for each fixed test, so success is monotone. Sum the bounds. If the sum is below $t$, activation is impossible.

When bridges alone are insufficient, refine each component using its minimum degree $d$. Group vertices that cannot be separated by fewer than $d$ edges, computed by unit-capacity flow. Apply the same sum of bounds to the resulting pieces. On a chain of four hidden 16-vertex graphs this recovered the four pieces with two, three or four links per junction. At five links it failed. The [subsequent odd-cycle pass](odd_layers.md) solves the five-link case and now runs before the parity fallback. [Section 5 of the proof](joint_proof.md#5-what-the-new-representation-can-prove-and-where-it-stops) explains both results.

Finally the [parity pass](joint_slices.py) uses the original [nonlinear compiler](nonlinear.py) on the products $R_v=0$ with all groups tracked. It can prove an upper bound on omissions or return a cover for verification. The [proof note](joint_proof.md) explains exactly when the required parity dimension stays small.

## 5. Tests and scope

| Shuffled compressed Sudoku | Network rows | Labels | Method | Verified blanks | Changed from off completion |
|---|---:|---:|---|---:|---:|
| Seven points | 21 | 4 | Product counts | 28,858 | 0 |
| Seven points | 21 | 5 | Constructed witness | 36,772 | 11,364 |
| Extra asymmetric row | 22 | 4 | Learned weights | 32,187 | 0 |
| Petersen edge choices | 15 | 5 | Square on omitted groups | 26,290 | 0 |
| Clebsch edge choices | 40 | 10 | All 16 conditioned squares | 381,049 | 0 |

Each example stalled under tight grouping. The puzzles are generated by the [existing compiler](uniqueness.md). Inputs are shuffled blank coordinates and missing palettes. The tests checked each row and column palette. Box requirements duplicate column requirements on these strips. The large filled padding was never expanded. In the feasible control the deduction path made no assignment. The separate construction path returned a different valid completion. All five records replayed and all five intentionally corrupted records failed.

In the 22-row network test every unit-weight cutoff failed. Learned weights from zero to three gave a proof. In the six-label Petersen control, greedy selection failed and the original nonlinear solver found an assignment via six shared parities. We tested 250 small networks against exhaustive solution sets, including independent audits of group coverage, all pairwise minimum cuts and the counting bound. There were 20 inconclusive results. We also checked the optimal number of omissions and minimum control dimension on 300 small product systems. Every solution was preserved on 400 small Sudoku grids. On the 57 archived 9×9 puzzles pair closure solved 56 and the additional pass removed no candidates.

Run from the parent research directory. Add `--write` only to regenerate the [saved records](joint_proofs.json).

~~~sh
python -S -m sudoku.joint_checks
python -S -m sudoku.conditional --tight --joint < grid.json
~~~

The optional `--joint` flag includes earlier focus fallbacks. Defaults are unchanged. Use `balance.strip(*args,deduce=joint.deductions)` for forced assignments and `deduce=joint.construct` to request one witness. The new pass tries aligned regions of at most 256 rows, 128 weight updates per cutoff, at most 128 groups for the omitted-graph and parity passes, and at most six parity controls. A miss is inconclusive.
