# Can the global matrix be recomputed after fixing choices?

[Width and branching argument](joint_exchange.md) · [Kernel solver](strip_kernel.md) · [Exact constants](pinned_vectors.py) · [Output](pinned_vectors.log)

**Yes, but a fixed number of pinned choices still leaves an NP-hard class even with the graph vector test below.** This strengthens the unconditioned result. The key is to preserve exactly the required dot products while transitioning from actual colors around a set of pins to a vector solution far away.

## 1. What is being tested

Use the doubled graph encoding in [the preceding proof](joint_exchange.md). Assign each graph vertex a unit vector $V_v$, with dot product $-1/2$ on every edge. Use a reference triangle $p_0,p_1,p_2$ of unit vectors at angles $0,120,240$ degrees. An edge has third-color vector $V_{uv}=-V_u-V_v$, automatically of norm one. For an indicator of color $c$ at a vertex or edge with vector $V$, impose

$$V\cdot p_c=(3b-1)/2$$

when it is pinned to $b\in\{0,1\}$. Use the same vectors in the two copies. This shared assignment suffices for the obstruction and is sound for deciding graph colorability, since an actual coloring can always be duplicated. Under arbitrary pins in two genuinely different copies, requiring identical copies could be too strong for preserving all witnesses. The obstruction below supplies identical copies anyway.

We can **also** supply unit vectors for the Boolean indicators themselves, summing to zero in each positive triple. Take an even-dimensional space and let $Q$ rotate by $120$ degrees in every orthogonal coordinate plane, starting with the reference plane. Use $Q^{-c}V$ for a color indicator, so a pinned true indicator equals $p_0$ and a pinned false one has dot product $-1/2$ with $p_0$. The three colors sum to zero because $I+Q+Q^2=0$. Each edge triple sums to zero by the definition of $V_{uv}$. For soundness as a standalone relaxation of a Boolean exact-one solution, use a common true vector and the two remaining triangle vectors for its false values only if a consistent assignment of those vectors exists. Here such consistency is guaranteed by an actual graph coloring via the rotation above. We make no such claim for arbitrary Boolean systems.

The graph constraints are a semidefinite feasibility test on a Gram matrix. This argument gives explicit feasible points, avoiding any numerical SDP assumptions. It does not impose nonnegative pair probabilities, the full moment hierarchy, consistency of Gram entries across separate probes, or arbitrary consistency of unpinned inner products with integer points. In fact the single-coordinate fractional values can be shared, as shown below.

## 2. A colored core and a free exterior

Assume maximum degree at most 11, girth greater than 130, and that every nonempty set of at most $R$ vertices spans fewer than $(257/256)$ times its size in edges. Take $516k+128\le R$.

For a scope of at most $k$ indicators start with its incident vertices, at most $2k$. Close under **every simple path of length at most 129 joining two distinct vertices already included**. Add the internal vertices. One can add just subpaths whose interiors are outside. This is a monotone closure operator containing the earlier short-path rules. For the second short-path rule a triangle through the same inside vertex is excluded by girth.

Each addition of $q$ new vertices adds at least $q+1$ edges, with $1\le q\le128$. Thus with $s$ seeds the size $m$ satisfies

$$\frac{258}{256}(m-s)\le e(C)<\frac{257}{256}m,\qquad m<258s$$

for nonempty closures. As in the [width proof](joint_exchange.md), the extra 128 in the budget prevents a step from jumping over the range of sparsity. Empty seeds have empty closure. The same peeling proof gives extension between nested closures since $257/256<6/5$. In particular, any proper coloring of the smaller closure extends to the larger one.

Let $C$ be this closure with a proper coloring. The vertices at distance 1 through 64 form disjoint trees attached to single vertices of $C$. More explicitly, each has one shortest path to the core, and every edge within this neighborhood but outside the core joins a child to its parent. Two different paths to the core, or an extra edge, would give either a cycle of length at most 129 or a path of length at most 129 between core vertices with an exterior interior. The first contradicts girth and the second contradicts closure. Multiple branches at one root are fine. All distances above 64, including infinity, are treated as level 64. Edges whose two ends are at level 64 need no tree property.

## 3. Join the two representations

Let $W$ first be the graph Gram matrix of [section 6](joint_exchange.md#6-adding-the-unconditioned-weighted-graph-square-test), built from depth-seven trees and private orthogonal coordinates. In particular it is a unit-diagonal Gram matrix with edge entries $-1/2$ and

$$W\succeq\eta I,\qquad \eta=1-\frac{1+11S/9}{4S/3}
=\frac{217031}{31302186},\qquad S=\sum_{i=0}^6(10/9)^i.$$

Use $t=j/64$ at level $j$ and set $a_j=(1-t^2)/(1+t^2)$, $b_j=2t/(1+t^2)$. Thus $a_j^2+b_j^2=1$. Level zero uses only the core and level 64 only the exterior.

Change **only** the entries of $W$ on edges between levels 63 and 64, in both directions, to $-1/(2b_{63})=-8065/16128$. This shifts an entry by $-1/16128$. With at most eleven such entries per row the symmetric perturbation has norm at most $11/16128<\eta$ by the absolute row sum bound. The new matrix is still positive definite and has a unit vector realization $w_v$.

In a separate orthogonal space assign $u_v=p_c$ to every core vertex colored $c$. At edges from level $j$ to $j+1$ for $j=0,\ldots,62$, require the child to have dot product

$$\rho_j=\frac{-1+b_jb_{j+1}}{2a_ja_{j+1}}$$

with its parent. All 63 rational numbers lie in $[-1,1]$ by [exact finite calculation](pinned_vectors.py). For an analytic check use $t=j/64$ and $t'=(j+1)/64$. Then $1-a_ja_{j+1}-b_jb_{j+1}=2(t'-t)^2/((1+t^2)(1+t'^2))$, at most $a_ja_{j+1}$ since $(1-t^2)(1-t'^2)\ge 2/64^2$. This bounds $\rho_j$ between $-1$ and $-1/2$. Assign $\rho_j u_{\rm parent}+\sqrt{1-\rho_j^2}\,e$ using a fresh unit vector $e$ orthogonal to the entire reference plane and all previously used directions per child. The forest property makes the assignments simultaneous. At level 64 take any unit $u$.

Finally set

$$V_v=a_j u_v\oplus b_j w_v.$$

Every vector is unit. Within the core the actual colors give the required dot product. On interior tree edges the definition of $\rho_j$ gives that product. Across the last transition $a_{64}=0$ and the adjusted entry gives $b_{63}(-1/(2b_{63}))=-1/2$. Beyond it only the exterior matrix is used. All pinned vertices and both endpoints of all pinned edges are in the colored core. Every pin is therefore honored **exactly**. The empty core uses just the exterior matrix.

## 4. The vector and fractional witnesses can agree

One can require the same fractional value $x_c=(1+2V\cdot p_c)/3$ in the linear system for every vertex and third-color vector. This is stronger than checking the two relaxations separately. The three values sum to one since the reference triangle sums to zero. The edge equations follow from $V_{uv}=-V_u-V_v$.

For a vertex at level $j<64$ the projection to the reference plane equals $\lambda_j p_c$ for its root color $c$, with $\lambda_j=a_j\prod_{i<j}\rho_i$. The sequence starts at $1,-1/2$, alternates in sign and strictly decreases in magnitude until it becomes zero at level 64. For a parent-child edge the third-color projection is $-(\lambda_j+\lambda_{j+1})p_c$. At the root transition this is $-p_c/2$. At later transitions its magnitude is strictly below $1/2$. Thus outside the core all projected coordinates lie strictly between zero and one except the exact zeroes at the excluded color on boundary vertices and crossing-edge slacks. Inside the core they are actual colors.

The six integer points in the [extension proof](joint_exchange.md) share all those boundary zeroes and all core values. A coordinate forced to zero or one in the coupled vector and fractional system must be one of these constant coordinates. Conversely, any coordinate constant over all unrestricted integer solutions after imposing these values is constant over their full rational affine space by the spanning argument. That space contains this fractional solution. Hence transmitting forced constants in both directions still cannot refute these assignments. The six points need not average to this particular fractional solution.

## 5. Consequences and boundaries

* Under any fixed pin width $k$, choose girth greater than $\max(130,516k+128)$. The [bounded-degree equality-gadget reduction](joint_exchange.md#5-the-hard-examples-exist) has maximum degree 11 and satisfies local sparsity because each tested vertex set is a forest. Thus the collection on which local consistency, pinned fractional/integer exchange and these independently recomputed vector tests all leave survivors is NP-hard for decision. This does not claim that the tables contain no useful information.
* The degree-six construction there also works with exponent $1/256$ replacing $0.1$ in the sparsity union bound, and a correspondingly smaller constant $\alpha>0$. It supplies impossible graphs surviving even linear pin width. This is an asymptotic statement with no useful small-size threshold promised.
* For adaptive indicator queries the earlier strategy works with $516(D+k)+128\le R$. Free answers involve already colored positions, an exterior vertex excluded from its colored neighbor's color, or a zero slack at the colored endpoint's color. The dot-product rules satisfy the latter two automatically. Thus the same exponential leaf bound holds even allowing this independent vector test under the path and each extra local probe. Cross-branch sharing and propagating derived inequalities or Gram entries between probes are outside this argument.

Run the finite scalar checks with the following command from the parent research directory. These verify the coefficients and perturbation margin. They do not constitute a computational proof of the asymptotic claims.

~~~sh
python -S -m sudoku.pinned_vectors
~~~
