# Finding hidden groups and choosing how to evaluate them

[Previous parity search](parity_sets.md) · [Combined compiler](block_compiler.py) · [Tests](block_compiler_checks.py) · [Run log](block_compiler_checks.log)

Next · [Compiling reusable functions and decision proofs](reuse_compiler.md)

**Result.** The compiler can recover the finest direct decomposition of a cubic interaction tensor in polynomial time after exact cancellation of its radical. It does not have to guess a change of binary coordinates. Lower-degree interactions may still connect those groups. A second calculation identifies exactly which linear combinations of a group are visible across its boundary.

This gives a polynomial-time guarantee for hidden groups of logarithmic size with a forest of pair interactions, and for the guarded family in section 6. The proof accounts for discovery, rejected options and evaluation. Arbitrary circuits can still have one large inseparable group, wide interactions or a large branching tree.

## 1. Run the combined solver

```python
from block_compiler import solve
from block_compiler_checks import chain

gates, output = chain(10)
answer = solve(gates, output)
print(answer['label'], answer.get('probability'), answer['stats'])
```

Run in this directory with standard Python. Gates use the project's all-zero input convention. The solver returns an exact probability and YES, NO or GAP on success. A resource or representation stop gives UNRESOLVED.

The entry point uses the [quadratic declaration](predictive_compiler.md), including its exact inconsistent-check test. It tries the older nested representation if that declaration exceeds its variable limit. A direct sum suffices when no equations remain. Otherwise a short [adaptive search](joint_compiler.md) can take an easy win. If the attempt stops, its visits stay charged. Use `preview=0` to send every consistent declaration to the new block pass.

## 2. Remove directions that cancel

The problem after declaration is a signed count

$$
Z(P)=\sum_x(-1)^{P(x)},\qquad s=2^{-(h+k)}Z(P),\qquad p=(1-s)/2.
$$

Here $P$ is the [joint Boolean polynomial](joint_compiler.md) of degree at most three, including $k$ check selectors, and $h$ is the number of Hadamards on one path. Work over the binary field. Let $T(u,v,w)=D_uD_vD_wP(0)$ be its alternating trilinear form. The radical consists of directions $u$ with $T(u,v,w)=0$ for every $v,w$.

For a nonzero radical direction, $D_uP$ is affine. Pair the assignments $x,x+u$ using representatives whose chosen pivot bit is zero. A pair cancels unless the affine difference vanishes. On the surviving pairs solve the affine equation when nonconstant, restrict $P$ and multiply by two. A constant difference either cancels everything or simply removes a bit with a factor of two. A free variable also supplies a factor of two. The compiler prioritizes coordinate directions and then uses binary elimination for other directions.

This strictly decreases the number of variables. If only a quadratic remains, the earlier quadratic evaluator finishes. If a single shared parity works, both of its slices are quadratic. Otherwise the remaining $T$ has zero radical. All factorization statements below concern this reduced problem.

## 3. Find the groups without knowing the coordinates

A direct decomposition is a vector space sum $V=V_1\oplus\cdots\oplus V_m$ with no mixed cubic interactions. In other words $T$ vanishes whenever two of its arguments belong to different summands. A change of binary basis can make the original monomial graph look fully connected even when such a split exists.

**First linear system.** Solve for all linear maps $A$ satisfying

$$
T(Ax,y,z)=T(x,Ay,z)=T(x,y,Az).
$$

Call this space $C$. For the coordinate contractions $B_i(x,y)=T(e_i,x,y)$, the matrices $B_i A$ must be symmetric with zero diagonal. Symmetry permits moving $A$ between slots by permuting the arguments. The zero diagonal follows by moving $A$ to the slot other than the two equal arguments. These are homogeneous linear equations in the entries of $A$.

**Why a second linear system suffices.** For $A,B\in C$, move $A$ and $B$ into different slots. The expression $T(ABx,y,z)$ becomes $T(x,Ay,Bz)$ by moving $A$ first. Starting with $T(BAx,y,z)$ and moving $B$ first gives the same expression. The radical is zero, so $AB=BA$. Moving both operators into the same slot now shows $AB\in C$. Thus $C$ is a commutative algebra.

In characteristic two, $(A+B)^2=A^2+B^2$ in this algebra. Hence the projectors $A^2=A$ form a binary vector space. For a basis $A_j$ of $C$, solve the linear system with columns $A_j^2+A_j$ to obtain a basis of all projectors. No enumeration of possible matrices is needed.

**Completeness.** Each projector splits its space into image and kernel. Mixed cubic terms vanish because $A$ can be moved from an image argument to a kernel argument. All projectors commute, so each further split preserves the preceding ones. After splitting by the basis, every projector acts as zero or identity on each surviving piece. Conversely the projection onto any valid direct summand along its complement belongs to $C$. Every direct decomposition must therefore group these pieces. This proves fineness and uniqueness up to order. The code can start separately on visibly disconnected cubic components, since their coordinate projections also belong to $C$.

For $n$ variables, the first system has $n^2$ unknowns and $O(n^3)$ rows. All subsequent matrix multiplications, linear systems and basis changes take polynomial work. Large polynomial costs are possible. The program counts generated first-system rows separately.

## 4. Decide which groups must communicate

Strip the constant sign. For $a,b$ in different summands define

$$
Q(a,b)=P(a+b)+P(a)+P(b).
$$

The mixed third differences vanish, so $Q$ is bilinear across the two groups. It includes quadratic terms produced by the change of coordinates itself. Ignoring this step could give the wrong answer even when the cubic split is perfect.

For group $i$ form the matrix of $Q$ against every other group and compute its rank $r_i$. Choose a basis so only the first $r_i$ coordinates interact outside. Two local assignments give the same external linear function exactly when their difference lies in this matrix's kernel. Thus there are exactly $2^{r_i}$ different external functions before using any further cancellations. Write $z_i$ for the visible bits and $y_i$ for the remaining bits.

The compiler recovers the local polynomial $P_i$ by evaluating on sums of up to three local basis vectors and taking binary differences. The exact count is

$$
Z(P)=\sum_{z_1,\ldots,z_m}
\prod_i M_i(z_i)\prod_{i<j}(-1)^{z_i^T Q_{ij} z_j},
\qquad M_i(z_i)=\sum_{y_i}(-1)^{P_i(z_i,y_i)}.
$$

**Local choice.** The cubic part on internal bits is independent of the external assignment. Per group, the compiler can enumerate a small local table, use quadratic sums, use the seven-candidate rule or search for a small [fixed parity set](parity_sets.md). It reuses the selected parities for every boundary value. A failed search consumes its probes.

**Global choice.** Build the graph of nonzero pair matrices. Repeatedly select a minimum-degree vertex and join all its remaining neighbors before removing it. Each step multiplies the factors that involve the selected vertex and sums out its visible bits. Let $w$ be the maximum sum of ranks for the selected vertex and its then-neighbors. No step needs more than $2^w$ assignments. Disconnected pieces give separate scalar factors. This particular ordering is a heuristic on general graphs.

If the boundary is too wide, the compiler looks for a shared parity inside a group, starting with high-rank groups. A binary linear solve translates the parity back to the original variables and makes it zero on the other groups. The compiler fixes it each way and repeats the analysis. If no such parity exists it can split a bit occurring in many cubic terms. A costly but feasible table plan may also trigger a limited trial of the parity split.

## 5. What the work bound covers

The default limits are 2,048 declared variables, 96 live bits per decomposition, width 12, local parity depth 3, 256 probes per local search and 100,000 units of work. The initial adaptive attempt has a visit cap of the smaller of 8 and one eighth of the budget, rounded down. Its stopping visit counts too. The nested fallback has its own fixed width 12 and a node limit. These are implementation limits. For asymptotic claims, scale the declaration and dimension limits to fit the input and allow enough recursion space.

The work counter records structural operations. These include visits, reductions, decompositions, splits, parity probes, local assignments, quadratic sums, edge entries and elimination assignments. Matrix rows and preview pairings are also recorded separately. Failed attempts consume work. A budget stop can leave a partial ledger, for example if the nested fallback fails before reporting its node count. A unit is not a processor instruction.

For the cubic pass, declaration and the elimination of affine checks take polynomial time in the explicit circuit size. Each charged call involves at most polynomial overhead for binary linear algebra, basis conversion, polynomial substitutions and planning. The variables, masks and degree-three coefficient tables have polynomial size. Factor entries are signed sums over assignments to disjoint sets of eliminated bits, so their products and sums need only polynomially many bits. Each table entry and factor lookup can be handled with polynomial overhead using indexed tables. The probe limits bound the extra parity search (see the [search analysis](parity_sets.md)). With the fixed search limits, the pass costs polynomial overhead per unit, including the work of choosing a representation. A polynomial cap alone only guarantees a timely stop.

**Sufficient condition for completion.** After the reductions, let $b_i$ be the dimension of group $i$, let $E$ be the pair graph, and let $w_j$ be the total visible rank in elimination step $j$. Put

$$
L=\sum_i 2^{b_i},\qquad
D=\sum_{(i,k)\in E}2^{r_i+r_k}+\sum_j 2^{w_j}.
$$

With width at least $\max_i b_i$ and $\max_j w_j$, and at least $L+D$ work remaining at table planning, this pass finishes in $\mathrm{poly}(N)(1+L+D)$ time for explicit input size $N$ and a constant preview limit. Each local group can be enumerated for its share of $L$, and the optional quadratic shortcuts in this case cost no more. The edge and elimination tables cost $D$. When the largest visible rank is at least three and $D$ exceeds eight times the number of live bits, the compiler may first try a lifted parity. The trial gets at most half of $D$ and preserves the full $L+D$ reserve whenever that reserve fits. A failed trial cannot exhaust a feasible direct plan under these hypotheses.

Consequently logarithmic group dimensions and logarithmic planned width suffice for polynomial time. On a forest, minimum degree always finds a leaf or an isolated vertex, so $w_j\le 2\max_i b_i$. This guarantee for the reduced problem survives arbitrary invertible binary changes of coordinates. The discovery argument supplies the groups and the cross ranks without a decomposition as input.

## 6. A family where the compiler changes strategy

The guarded chain in [the checks](block_compiler_checks.py) has $n\ge2$ links. Prepare uniform bits $x_1,\ldots,x_n,y_1,\ldots,y_n,g$ and mix the data bits by any invertible CNOT network. Use $x,y$ for the resulting labels. The tests use a seeded network of $8n$ CNOTs. Set $x_{n+1}=0$. At link $i$ compute

$$
q_i=x_i y_i+x_{i+1}.
$$

Toggle the output by $gq_i$ times a fresh fair bit and uncompute the scratch wires. Optionally complement the output at the end. The compiler receives only the gates and the output index.

**Independent answer.** If $g=0$, the original output is always zero. If $g=1$, a single failed equation makes the output fair. To pass every equation, choose $x_1$ and all $y_i$, then propagate $x_{i+1}=x_i y_i$. Only the choice with all these free bits one violates the last equation. The output sign, including a possible complement, is therefore

$$
s=\pm\frac12\left(1+\frac{2^{n+1}-1}{2^{2n}}\right).
$$

Both labels lie on the promised sides, since $|s|>1/2$.

**Why the algorithm finds the split.** The private fair bits give one check per link. The two path labels coincide by the final data equalities and invertibility of the mixing. The two copies of each product alias coincide by their defining equations. Absorb the linear term $x_{i+1}$ into the alias to call it $a_i=q_i$. The remaining equations are $a_i+q_i=0$ and $ga_i=0$. Their quadratic parts are independent in these coordinates. Equation row operations just change the basis of the multiplier bits $t_i,u_i$. Up to that change of variables and the output sign the joint polynomial is

$$
P=\sum_i t_i(a_i+x_i y_i+x_{i+1}) + g\sum_i u_i a_i.
$$

Its cubic tensor has $n$ three-dimensional pieces and one piece on $g,u,a$. Each triple has zero radical. The guard piece also has zero radical because contraction by the guard gives the full-rank pairing of $u$ with $a$, and contraction by any nonzero direction in $u,a$ couples to the guard.

The guard piece is indecomposable. Its tensor vanishes on the kernel of $g$. If it split into two nonzero pieces, choose a vector with $g=1$ in one piece. Correct any three vectors from the other piece into the kernel by adding multiples of this one vector. Mixed terms vanish, and the repeated vector contributes zero by alternation. The tensor on the other piece would vanish identically, contradicting zero radical. A triple is indecomposable by dimension.

Furthermore $g$ is the only parity that removes the cubic part of the guard piece. For another nonzero parity independent of $g$, its kernel contains a vector with $g=1$. The intersection with $g=0$ is a hyperplane in the $2n$ pairing coordinates. Restricting the pairing to a hyperplane drops rank by at most two, leaving positive rank for $n\ge2$. Two directions in that intersection and the vector with $g=1$ still give a nonzero triple.

The guard piece has external rank $n$ through the pairs $a_i t_i$. Each triple has rank at most three. Thus for $n>6$ with width six and preview off, the initial plan is too wide, the guard piece is examined first, and the lifted parity must be $g$. This uses neither a supplied name for the guard nor a guess over all parities.

* At $g=0$, summing the $a_i$ forces every $t_i=0$. The $u_i$ are free.
* At $g=1$, summing the $u_i$ forces every $a_i=0$. The remaining phase is $\sum_i t_i x_i y_i+\sum_{i<n} t_i x_{i+1}$.

These reductions also work when the compiler chooses a different basis for the affine pairings. At zero, as long as any multiplier directions $t$ remain, the independent products $x_i y_i$ force every radical direction to have zero $t$ component. Its derivative is a linear form in the remaining $t$ alone. Pairing therefore restricts $t$ or removes a free direction. The $a$ directions supply the full dual of the surviving $t$ space at each step. Equivalently, keep redundant coordinates for the removed directions, on which the restricted polynomial is constant. At one, replacing $u$ by $u+t$ separates a nonsingular quadratic pairing on the radical from the triple chain. Eliminating a radical direction removes a pair there. Indeed, take a partner pairing to one and use their orthogonal complement in the radical. Any choice of representatives on the surviving affine constraint gives the same phase since the paired difference is zero there. This leaves the chain unchanged up to coordinates and an overall scalar.

The remaining graph is a path of triples. Each communicates through at most two bits, so every elimination step uses at most $2^4=16$ assignments. Section 5 now applies. With scaled dimension and work limits, this proves polynomial time for the entire family, including the cost of uncovering the groups. The finitely many smaller lengths can also be evaluated at bounded cost. The defaults are finite and do not cover arbitrarily large instances.

For comparison, setting $g,a,u$ to zero leaves $n$ disjoint cubic triples plus quadratic terms. Any fixed list of parities eliminating the whole cubic part must also eliminate it on this subspace. The [fixed-list bound](joint_compiler.md) gives at least $n/2$ parities. Changing strategy after one split avoids enumerating those simultaneous assignments.

## 7. Verification and limits

Run `python block_compiler_checks.py` with assertions enabled. The [recorded run](block_compiler_checks.log) includes the following checks.

* Both the combined solver and the version with preview disabled matched the exact probability from direct simulation on all 1,650 earlier inputs. The combined solver used 951 direct sums, 170 inconsistent declarations, 519 adaptive results and 10 block results. The nested route retained both archived 22-test answers.
* Enumeration verified 280 random signed counts. The decomposition checks covered 54 mixed direct sums with lower-degree interactions and 20 mixed irreducible forms. A forced abandoned trial consumed work and the subsequent table calculation still returned the exact result. Small budget and dimension limits produced UNRESOLVED.
* Both signs were checked against the formula at lengths 2, 3, 4, 6, 8, 10, 12, 16 and 18. Lengths through four were also checked by simulation and a separate sign calculation. At ten links the previous joint planner reached its evaluation cap. This comparison concerns that planner alone.
* At 18 links and 323 gates, the initial plan had width 22. The largest executed elimination step had width four. The block run counted 705 work units and generated 258,501 matrix rows. The default combined run counted 714 units. The 16 assignments per step exclude discovery and local tables.
* Median times over three trials for the 1,650 inputs were 0.7160 seconds for the earlier adaptive solver, 0.8522 seconds with preview off and 0.7762 seconds combined. These machine-dependent measurements show overhead on the small panel.

The remaining gap is a bound on the **total** work across representation changes for arbitrary promised circuits. A large irreducible tensor may resist the local rules. A dense graph may require a large table even for small groups. Repeated cuts may create exponentially many subproblems. The discovery theorem alone rules out none of these possibilities.
