# Which part of the proof survives more simultaneous choices?

[Starting point](proof_status.md) · [Previous reduction](strip_theorem.md) · [Pair test](joint_exchange.py) · [Replay](joint_exchange_checks.py) · [Output](joint_exchange_checks.log) · [Global solver and proof](strip_kernel.md)

**Result.** Two simultaneous tests refute the archived eleven-vertex example. But on the same Sudoku reduction, no fixed number of pins suffices, even combined with local consistency and the earlier graph square test as specified below. We give an exponential lower bound for a particular adaptive search procedure and a polynomial algorithm that beats the local obstruction on two other infinite families. This is a draft about particular algorithms. P versus NP and P versus BQP remain open here.

## 1. The procedure under review

Use the [doubled three-color encoding](proof_status.md) of a graph $G$. In copies $h=0,1$ put one true variable among $x_{h,v,0},x_{h,v,1},x_{h,v,2}$ per vertex. Each edge $uv$ and color $c$ imposes the two triples

$$x_{h,u,c}+x_{h,v,c}+s_{uvc}=1.$$

The two copies share $s$. A proper coloring used twice gives a witness, and the first copy of any witness colors $G$. By [the strip reduction](strip_theorem.md), these equations occur inside ordinary Sudoku with only two or three candidates per blank. All surviving placement indicators there are literals of these variables. Every source variable is readable at a source edge. The constructions below therefore apply before or after binary contraction.

A **pin** fixes one indicator to zero or one. Keep the original exact-one equations $Ax=b$ and the current pins. Test feasibility over nonnegative reals, then over unrestricted integers, passing every forced zero and one in each direction until stable. Every variable occurs in a positive unit-sum row, so nonnegativity implies the upper bound one. A joint failure excludes the pinned tuple. The local step can restrict tuples and require each surviving tuple to have an extension to any larger tested scope. The scope bound counts all variables held simultaneously. The tests do not re-encode deleted tuples as extra linear inequalities.

**One exchange suffices.** Find the union of the positive supports of all nonnegative real solutions. Fix all coordinates outside it to zero. Any forced one already follows from the zeroes in its row. Suppose the resulting affine space contains an integer point. Its integer points affinely span the whole real space. Indeed, a rational basis for the homogeneous nullspace becomes integral after clearing denominators, and each direction can be added to the integer point. Every integer-forced coordinate is therefore already constant throughout the fractional solutions. This proves stability. Even exchanging all common affine equations adds nothing here, because a fractional point positive on the surviving support has a relative neighborhood in that affine space. Congruence-based deletion of values on nonconstant coordinates is a different rule.

**Verifying the support exactly.** Homogenize the pinned system to $Bz=0$ with $z=(x,t)\ge0$ and scale $t$. Find $z,y$ with

$$Bz=0,\quad w=B^\top y\ge0,\quad z+w\ge\mathbf1.$$

For any nonnegative kernel vector $u$, $w^\top u=0$. So $w_i>0$ proves $u_i=0$ for all such $u$, while $z_i>0$ proves attainability. Scale zero forced means infeasible. Otherwise divide by the positive scale. Existence follows by adding a positive witness for each attainable coordinate. For each unattainable coordinate, the alternative to $Bu=0,u\ge0,u_i\ge1$ gives $B^\top y_i\ge e_i$ by Farkas' lemma. Add these certificates and rescale. The implementation uses SciPy to propose the two vectors, clears denominators and verifies every equality and sign with integers. Failure of reconstruction raises an error. It uses [integer parameterization](arithmetic.py) for the second test. The polynomial-time statement uses polynomial-time LP and integer normal-form algorithms. No worst-case claim about numerical proposal time is needed.

For context, see [Brakensiek et al. on linear and affine relaxation](https://doi.org/10.1137/20M1312745). The scope of this argument is the explicit system just described.

## 2. What changed on the eleven vertices?

Take a cycle $v_0,\ldots,v_4$, indices modulo five. Add $u_i$ adjacent to the two original neighbors of $v_i$, and a hub $h$ adjacent to all $u_i$. The [single-pin witnesses](strip_probes.py) pass despite impossibility. There are 126 indicators and 142 triples. The [new replay](joint_exchange_checks.py) covers $4\binom{126}{2}=31,500$ two-pin assignments in 538 orbits. All 120 permutations used for the reduction are checked against the full system.

| Test | Pair assignments rejected before propagation | True or false literals after closure |
|---|---:|---:|
| Original groups alone | 0 additional | 252 |
| Fractional | 738 | 252 |
| Fractional then integer | 738 + 720 | Contradiction |

The remaining 30,042 joint survivors are local possibilities. [Common support](partners.py) checks both the two alternatives for each bit and the winners of each original triple. Controls include 80 small systems compared with exhaustive search, a divisibility failure and three intentionally incorrect support certificates.

**A direct proof explaining the computation.** Drop the copy index. Pin $h$ to color 0 and $v_0$ to color 1. Then $u_1,u_4$ must have color 2, so $v_2,v_3$ can only use 0 and 1. Their two edge inequalities force both sums to one. Write $a_i=x_{v_i,0}$, so $a_2+a_3=1$. Vertices $v_1,v_4$ have colors 0 or 2, and $u_2,u_3$ have colors 1 or 2.

The two edges from $u_2$ to $v_1,v_3$ imply its weights on 2 and 1 are at most $a_1$ and $a_3$, respectively. Hence $a_1\ge a_2$. Since $v_1v_2$ is an edge, $a_1\le a_3$. Reflection gives $a_3\le a_4\le a_2$. Thus $a_2=a_3=1/2$. More precisely, the inequalities used are tight, so their slack variables vanish in every fractional solution. After transmitting those zeroes, the equalities force halves over the integers, impossible. Rotation and color permutation eliminate every case where a cycle vertex differs from the hub. All five cannot share its color. This explains a sufficient subset of the 720 extra bans independently of the program.

## 3. A width bound in the other direction

The following is a limitation on a specified proof procedure, including global linear tests under local hypotheses. It uses a local extension argument in the spirit of [Atserias, Dawar and Verbitsky](https://arxiv.org/abs/1312.5937) and [Atserias and Dalmau](https://www.cs.upc.edu/~atserias/papers/pcsps-and-width/pcsps-and-width.pdf). The additional step here is to preserve the pinned linear and integer witnesses through the Sudoku wiring.

**Lemma.** Suppose every set of at most $R$ vertices spans fewer than $11/10$ times its size in edges, for nonempty sets. If $8k+2\le R$, there is a nonempty consistent family of partial assignments on all scopes of up to $k$ indicators, passing the joint exchange test. Every member extends to any enlarged scope within budget. This remains true even for a graph with no proper three-coloring.

**Closure.** Start from a set $S$ of vertices and repeat two additions until neither applies.

1. Add any outside vertex with at least two neighbors inside.
2. Add both ends of any outside edge whose ends each have a neighbor inside.

This is closure under implications. In rule 2, if one end has already entered, the other has two neighbors inside by the same premises. Thus the closure $C(S)$ is monotone and independent of order. Each step adds at least $3/2$ edges per new vertex. For $s=|S|\le2k$, any reached size $m\le R$ satisfies $1.5(m-s)<1.1m$ when nonempty. Hence $m<3.75s$ and the next step of at most two vertices cannot jump outside the guaranteed range. Empty seeds have empty closure. Outside the closure each vertex has at most one neighbor inside, and those having one form an independent set.

**Extension.** Every proper coloring of a smaller closure extends to a larger nested closure within the size bound. Peel the new vertices one at a time whenever the total number of neighbors remaining or already in the old closure is at most two. If stuck on $t>0$ vertices of which $b$ touch the old closure, they span at least $(3t-b)/2$ edges. They also span at least $2b$ because the $b$ boundary vertices are independent and each needs two remaining neighbors. The maximum is at least $6t/5$, contradicting sparsity. Reverse the deletion order to color. The empty starting closure is allowed.

**Global witnesses under those local choices.** Associate each vertex indicator with one vertex and each slack with its two endpoints. On a scope take every proper coloring of the closure of these endpoints, in both copies. Restriction and extension follow from the two preceding paragraphs. Outside the closure give each boundary vertex the two colors different from its one colored neighbor, and each other vertex all three. Cycle uniformly through each list in six integer assignments, using identical copies, setting all slacks by subtraction. Their average is nonnegative. Between exterior vertices one endpoint has all three colors, so every edge color sum is at most $1/2+1/3$. On edges meeting the closure, zero or unit average slacks are constant in all six assignments. The same holds for vertex bits. The six integer points and their average therefore survive every exchange. Any local exact-one test is satisfied on a scope containing the corresponding row. For pair closure, allowing the union of a pair and a triple needs at most five indicators. This proves the lemma.

The lemma gives survival, not identical tables on all graphs. A different algorithm could inspect the surviving relations for other patterns.

## 4. Adaptive search can still need exponentially many leaves

Assume also girth greater than 16, meaning no cycle of length at most 16. Let $D$ satisfy $8(D+k)+2\le R$. Consider a tree whose nodes ask individual indicator values adaptively and whose refutations use only the preceding tests at width $k$ under the path assignments. We allow the full path at no charge to the width. Local tuples can be discarded for contradicting a row, failing exchange, lacking extension or having a discarded restriction. There is no sharing between branches, learning inequalities from excluded tuples or extra terminal algorithm. On an impossible board such a tree has at least $2^D$ leaves.

**Why both outcomes can be preserved.** Maintain a colored closure $C$. For a queried vertex or edge, color its outside endpoints $P$ in any proper way consistent with their neighbors in $C$. This extends to the new closure. To see it, repeat the peeling proof with both $C$ and $P$ fixed. If stuck on $t$ vertices, the graph on them and $P$ has at least $6t/5$ edges by the same two counts, now including edges to $P$. For $t\ge22$ this contradicts the density bound. For smaller $t$ use the following sharper count. If $P$ has two vertices they are adjacent, contributing one additional edge. Thus $1.2t+1\ge1.1(t+2)$ for $t\ge12$. If $|P|=1$, $1.2t\ge1.1(t+1)$ for $t\ge11$. In every leftover case there are at most 13 vertices, inducing a forest. Every stuck vertex needs at least two neighbors within that forest. Its leaves could only be in $P$, which is empty, a singleton or an adjacent pair. Such a forest cannot contain any stuck vertex.

If a query has both answers, keep both branches, add its endpoints to the seeds and apply the extension. Otherwise follow the forced answer without enlarging the closure. A vertex outside has at least two available colors. An edge entirely outside has one endpoint with all three and the other with at least two, so any named color can be absent or present. For a crossing edge the only forced slack is zero at the inside endpoint's color. Thus every answer followed for free already holds in all six witnesses, and remains valid after any enlargement. An inside query is already fixed.

Until $D$ genuine splits, the union of the paid seeds and $k$ additional probes involves at most $2(D+k)$ vertices. Section 3 supplies the surviving family under every path so obtained, including all free answers. Therefore refutation cannot end earlier. Suppressing one-child steps leaves a binary tree through depth $D$. This is the usual [Prover–Delayer counting argument](https://www.cs.umd.edu/~gasarch/TOPICS/resolution/proverdelayerphp.pdf) with a specific extension strategy. It gives no lower bound against arbitrary algorithms.

## 5. The hard examples exist

**Sparse negative boards.** For any fixed girth requirement $g$, there are arbitrarily large non-three-colorable graphs of maximum degree six, girth greater than $g$, satisfying the density hypothesis for $R=\lfloor\alpha n\rfloor$ for an absolute $\alpha>0$. Here is a first-moment proof to specify the quantifiers. Pair $6n$ stubs of $n$ vertices uniformly, six at each vertex.

* For a fixed coloring, the sequence of stub colors in a random permutation is an independent sample from its color proportions conditioned on having the prescribed totals. This conditioning costs a polynomial factor by the multinomial formula and Stirling bounds, also when a color is absent. Unconditionally each consecutive pair disagrees with probability at most $2/3$ by the sum of squared proportions. For any fixed $B$, a union bound over colorings and at most $B$ exceptional pairs bounds the probability of any coloring with at most $B$ monochromatic edges by $\operatorname{poly}_B(n)3^n(2/3)^{3n}=\operatorname{poly}_B(n)(8/9)^n$.
* A fixed $t$-set needs $m=\lceil1.1t\rceil$ internal pairs to violate sparsity. Choose their $2m$ stubs and their pairing. For $t\le\alpha n$ and $\alpha$ small, the union bound is at most $\binom{6t}{2m}(2m)^m/(6n-2m)^m\le(Ct/n)^m$. Multiplying by $\binom nt$ gives at most $[C'(t/n)^{0.1}]^t$. Split the sum at $\sqrt n$ and choose $\alpha$ so the large-size base is below $1/2$. The total tends to zero.
* The expected number of cycles through length $g$, including loops and double edges, is bounded in $n$. For each length $j$ there are at most $n^j 6^{2j}$ choices of vertices and stubs and probability at most $(6n-2j)^{-j}$ for the specified pairs. By Markov's inequality some fixed $B=B(g)$ bounds their number with probability at least one half. Simultaneously the first two properties hold for sufficiently large $n$. Delete one edge per short cycle. This preserves sparsity, and a coloring now would have had at most $B$ monochromatic edges. Discard isolated vertices. A linear number of vertices remains since only constantly many edges were removed.

Take $g\ge16$. The number of strip holes is linear in the number of vertices, since degree is bounded and compilation uses linear many ports. Thus the width can be linear in the number of holes, and the specified trees still require exponentially many leaves in that number for sufficiently small linear width. The explicit padded board has polynomially many cells in this parameter. The resulting bound is superpolynomial in the board input length. It is not claimed to be exponential in the full padded length.

**NP-hardness for each fixed width.** Fix $k$ first and take girth greater than $\max(16,8k+2)$. Pick one fixed graph of maximum degree six with that girth and no three-coloring as above. Make it edge-minimal, then delete an edge. Its two terminals have degree at most five and agree in every three-coloring. Any equal assignment extends by permuting colors. The terminals have distance at least $g$ since restoring their edge creates a cycle. The gadget can be found by finite enumeration depending only on $k$.

Reduce arbitrary simple graph three-coloring. Remove isolated vertices. Replace each incidence by its own vertex and connect the two incidence vertices on each old edge. For each old vertex link its successive incidence vertices in a chain of fresh equality gadgets. The maximum degree is $1+5+5=11$. Every new cycle either stays within one gadget or traverses a whole terminal-to-terminal path, since the other edges are a matching. Delete any resulting isolated vertices. Proper three-colorings exist exactly when they did before. High girth implies the density hypothesis on the required fixed-size sets. The [strip theorem](strip_theorem.md) completes the polynomial reduction for this fixed $k$. This does not assert NP-hardness under a linear girth requirement.

## 6. Adding the unconditioned weighted graph square test

The same fixed-width reduction can defeat every positive definite separation matrix of [the earlier graph test](focus_proof.md) on the recovered graph, even with real weights and arbitrary vertex and edge subsets. The obstruction also excludes a nonzero positive semidefinite matrix of that form. This is about the graph before pinning. It does not include pin-dependent semidefinite constraints or higher moments.

Pad degrees privately to 11 by attaching trees, continuing until every original vertex has a full depth-seven neighborhood. For an original vertex take a vector on the padded vertices with entry $(-1/3)^j$ at distance $j\le7$, zero otherwise. Girth greater than 16 guarantees the tree counts for a vertex and along any original edge. With $S=\sum_{i=0}^6(10/9)^i$ the squared norm is $H=1+11S/9$ and the edge dot product is $-2S/3$. On each side of the edge there are $10^i$ points at distances $i,i+1$ for $i=0,\ldots,6$. Since $S>9$, $-2S/3<-H/2$. Append a separate orthogonal coordinate of squared length $4S/3-H>0$ for each vertex and normalize. The Gram matrix is now **positive definite**, with diagonal one and edge entries $-1/2$.

Any proposed weighted matrix supported on the diagonal and edges whose pairing with a three-color Gram matrix must be zero also pairs to zero with this matrix. A nonzero positive semidefinite matrix cannot do that. Restricting the vectors gives the subset statement. Compare [Banks and Trevisan](https://arxiv.org/abs/1907.02539) and [explicit high-girth vectors](https://arxiv.org/abs/2108.12477). The same certificate applies to the sparse degree-six examples in section 5.

Consequently the specific local tests plus this global test can leave an NP-hard decision problem. Two further results show when [a singular matrix recovers an actual coloring](strip_kernel.md) and how to [preserve the vector test under pins](pinned_vectors.md).

## Replay

Run from the parent research directory. Python 3.12 with SciPy 1.17 was used for the proposals.

~~~sh
OPENBLAS_NUM_THREADS=1 python -m sudoku.joint_exchange_checks
~~~

The finite tests check section 2. The asymptotic claims in sections 3–6 are mathematical arguments, not extrapolations from the eleven vertices.
