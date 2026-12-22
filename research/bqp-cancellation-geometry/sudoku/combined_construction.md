# Construction of the impossible strips and the common local tables

[Combined theorem](combined_bound.md) · [Algebraic reuse](combined_algebra.md) · [Earlier masking construction](shared_hardness.md)

**Construction lemma.** For all sufficiently large $m$ the system below is impossible. On the resulting strip there are consistent nonnegative laws $\mu$ through $12m$ placement bits. The event moment matrix through degree $6m$ is PSD. For every positive pin $P$ through $2m$ bits, the conditional laws pass the joint feasibility test in [the theorem](combined_bound.md), including any units and width-$m$ bans holding with conditional probability one.

The construction has two layers. The inner one supplies a second, ternary denominator and an algebraic obstruction. The outer one hides which equations would contradict one another. All alphabets are fixed. No list of all possible values of a large star is written to the board.

## 1. The inner system

Take the nearest-neighbor torus on $(\mathbb Z/m)^3$ and orient each positive coordinate edge forward. Each vertex has six incident edges. Use two sets of edge variables, one with values in $\mathbb F_2$ and one in $\mathbb F_3$. Let $b$ be one at the origin and zero elsewhere. Use a switch $s\in\{0,1\}$ and require

$$
D_2 y^{(2)}=(1-s)b,\qquad D_3 y^{(3)}=s b ,
$$

where $D_q$ is outgoing minus incoming incidence over the indicated field. One system always has total demand one. The left side has total zero by cancellation. This proves impossibility. The switch is an inner variable, not an exposed final placement.

Encode this constant-arity system by positive Boolean exact-one triples, calling the resulting system $J$. Use a one-hot list per edge and one legal-tuple list per vertex and field, including the switch in the relation if needed. Equate each coordinate's value flags to sums of the corresponding tuple flags. Use $E(F,F,T)$ for constants, $E(a,\bar a,F)$ for complement and $E(a,b,\bar u)$ for a disjoint sum $u=a+b$, combining sums in trees. The [prior encoding](../joint_counting_proof.md) gives the details. All lists have bounded length. Thus $J$ has $O(m^3)$ bits, triples and occurrences.

Keep the auxiliary variables of different vertex equations separate. Use one fixed owner endpoint for each edge flag and its complement. For each inner triple $j$, let $A_j$ contain the owners of its at most three bit evaluations and the vertex whose equation certifies this triple, if any. The encoding can use $|A_j|\le a=4$. Normalization or complement rules for global constants, the switch and edge flags need no extra vertex. If two networks use the same geometric site count it only once. The inactive network uses a fixed all-zero flow.

Each bit of $J$ can be evaluated from the switch and at most one vertex star, meaning the incident edge values at that vertex. Edge bits may use either endpoint, fixed once. Use any fixed default for internal tuple data at a vertex violating its equation. Always read edge flags from the actual edge value. Each triple holds whenever the vertices used in its construction have correct divergence. This assertion is local, including when the other vertices are inconsistent.

### Local laws with denominators that are powers of three

For any set of fewer than $m^2/6$ deleted vertices there is a remaining component with more than half the original vertices. To prove it, pick independent uniform endpoints and route from the first to the second by advancing cyclically along the three axes in order. For each segment the two unchanged coordinates are jointly uniform. The probability that its whole coordinate line meets a deleted vertex is at most the number deleted divided by $m^2$. With probability greater than one half the routed path survives. The probability of endpoints in the same remaining component is the sum of squared component fractions, at most the largest fraction. The large component is unique and shrinks monotonically under further deletions. This is the [earlier network argument](shared.md#41-a-connected-region-after-small-deletions) on the plain torus.

Set $s=1$ and all binary edges to zero. For a small set of queried ternary stars $A$, choose any vertex $v$ in the large component after deleting $A$. Sample uniformly from

$$
D_3 y^{(3)}=b-e_v .
$$

The right side is balanced, so one can assign non-tree edges freely and solve a spanning tree from its leaves. Return only the queried stars. Changing $v$ within the component translates the flow by a signed path avoiding $A$, preserving the observed values and giving a bijection. Nested sets therefore give consistent projections. Every queried divergence is correct. All probabilities have denominators powers of three by uniform sampling on an affine field space.

Evaluate local inner bits on these views. We need at most $O(m)$ stars at once, below $m^2/6$ for large $m$. One may explicitly include the vertex owning each triple used and one fixed owner per variable read. A fixed constant times $m$ extra vertices makes no difference. No global assignment of $J$ is assumed.

## 2. The outer system over the binary field

For each Boolean variable $X$ of $J$, create $L=40m+1$ fresh binary shares and represent $X$ by their sum modulo two. Use the same shares for every occurrence, including the variables that play the roles of inner constants. Constants for the new outer gate encoding are separate. For each triple with entries $X,Y,Z$, enforce

$$
X+Y+Z=1,\qquad XY=XZ=YZ=0
$$

over $\mathbb F_2$. These equations are equivalent to Boolean exact-one, even with repeated positions. Expand the sums and products of shares. Each of the four equations is a sum of $O(m^2)$ terms required to vanish. Keep constant terms, repeated terms and positions as necessary. Each term reads at most two shares.

For each equation separately take a complete graph with one vertex per term, adding zero terms to reach at least $40m+1$ vertices. Introduce binary edge values $y$ unique to that graph. At each vertex $v$ impose

$$
(Dy)_v=c_v,
$$

where $c_v$ is its term. A star reads the incident edges and the term's shares. In characteristic two signs on edges are immaterial. Summation enforces the required identity. Conversely, balanced demands admit flows by the spanning-tree argument. All integer coefficients used in this description concern field operations, with Boolean gates enforcing them.

**Size correction to the fixed-width construction.** Evaluate each star by a chain of binary XOR gates, at most one binary product and a final equality check. Enforce each gate by its constant-size truth table and the exact-one encoding of section 1. Auxiliary variables of each chain are local to that star. Give each star a private final Boolean check bit, pinned true, so failures away from a selected set do not redefine any shared wire. The cost per clique with $p$ vertices is $O(p^2)$, since each edge is read twice. Explicit enumeration of all complete star assignments would be exponential and is not used. The deterministic assignment of gate bits is defined from the inputs even when the final check fails.

The resulting positive triple system has $O(m^3 m^4)=O(m^7)$ total occurrences. Compile it by the [three-symbol strip reduction](strip_theorem.md) keeping the outside clues. All candidate placements are copies or complements of source bits, or constants, in the binary contraction. Every ternary requirement becomes a source triple, up to copies. A placement can therefore be evaluated on one outer owner star. Edge and share bits use one fixed incident owner, with unused bits omitted. Shared values are read consistently from all their uses. Fix one owner even for a raw share that occurs in many cliques. Choose an occurrence that reads it. A shared edge uses one endpoint that reads it. Every nonconstant placement now has an owner star and hence an owner clique and an inner triple $j$. Keep the **whole** triple $j$ for support arguments, even if the value itself needs only one bit. Global outer constants can use a separate constant template.

For the pushforward it suffices that each individual rule holds with probability one when its bits are observed. For a rule from a gate we can temporarily include the star of that gate along with the fixed read owners of the at most three bits, check the rule and project back. Projection consistency is proved in section 3. This argument needs only four stars per single rule. The binary wire identities and clause-cell table transfer the rules to the strip. For a larger observed tuple the marginal on each rule is unchanged. The wiring has linear size in occurrences. The box side is $O(m^7)$ and the full explicit grid has $O(m^{28})$ entries. A completed grid would give balanced outer demands and then a solution of $J$, which is impossible.

## 3. The common real tables

For a set $A$ of at most $12m$ outer stars, take independent fair shares and, in every clique, uniformly sample the incident edges subject to the equations at the requested stars only. One may sample all clique edges and forget the rest. Each selected vertex has its own pivot edge to a vertex outside $A$. Thus the row equations are independent and have a constant number of solutions for each share assignment. When adding more stars, every new vertex still has a pivot to the new exterior, disjoint from the previously exposed edges. The projections are exactly consistent. Every locally legal complete view has positive mass, including every assignment to the read shares that is consistent across occurrences.

Push these laws to placement coordinates by their fixed owners. This defines $\mu$. Every input rule holds whenever observed. Widths used below leave space to observe a rule together with an event. For example the union of a $2m$-coordinate pin and a $6m$-coordinate table uses at most $8m$ owners.

### A simultaneous Gram representation

Condition for this argument on all shares, without requiring their totals to solve the inner problem. Each function of at most $6m$ owners now depends on edges incident to a set $A$ of at most $6m$ vertices. Extend to all such edge values and expand in binary characters $\chi_a(y)=(-1)^{a\cdot y}$. The support of $a$ is covered by $A$, meaning every edge of that support meets $A$.

For labels with covers $A,B$, the joint expectation of the product is zero unless $a+b=D^\top f$ for a potential supported on $A\cup B$. In the latter case it equals $(-1)^{f\cdot c}$. This follows by averaging over the kernel of the selected rows. A character nonconstant on the kernel cancels in pairs, and those constant on it are exactly the row space, by rank and nullity.

If the difference is a gradient at all, a potential is constant off $A\cup B$ in each clique, since every edge there has zero difference. Subtract that constant on each clique. This gives the unique potential zero on its exterior. For three covers an exterior vertex still exists in every clique since $18m<40m+1$. Hence these normalized differences add exactly, by evaluating the constants at that common vertex.

Give each coset modulo gradients a separate unit vector. For each coset that has a label with a cover of size at most $6m$, pick one such label and cover as anchor. Only these cosets occur. Multiply its unit vector by the sign of the normalized potential from the anchor to each label. The inner products are the required character expectations. Linearly combine for the event functions and average the Gram matrices over the fair shares. This proves PSD for the **whole** event matrix. For conditioning on a positive event, multiply the functions by its indicator and divide the Gram matrix by its probability. All tested products fit the stated budget, including $2m$ initial pins plus $3m$ further coordinates on each side.

## 4. Signed integer tables for every positive pin

Let $P$ be a positive assignment on at most $2m$ coordinates and $Q$ any positive further assignment of at most $m$ under that conditioning. Choose one complete positive view $V$ of their at most $3m$ outer owner stars realizing both. Refining to this view is important. An arbitrary event need not have a dyadic conditional probability table.

**First family.** Use the outer law conditioned on the complete view $V$, through $3m$ further output bits. All remaining shares are free and unseen edge extensions have constant power-of-two multiplicity by the pivot argument. Thus denominators are powers of two. The tables have total one and their support is contained in the conditional support given $P,Q$.

**Second family.** Keep the shares and edges fixed by $V$. For each inner bit at most $6m$ shares have been exposed. Set all its other shares to zero except one unexposed share chosen once for this bit. Set that share to give the desired inner value. In each clique keep every edge incident to the exposed stars. The remaining vertices form a nonempty complete graph. Choose a fixed spanning tree there, zero the other free edges and solve from the leaves. If the assigned inner triple is valid, each of its four clique totals is balanced and the root equation holds too. The exposed demands remain correct because all the shares they read were fixed by $V$.

**Support under a fixed refinement.** For a requested set $B$ of at most $3m$ placements, include the full triple of the owner clique for each of them. Evaluate those triples on the union of their inner sets $A_j$, of size at most $3am<m^2/6$ for large $m$. All these triples hold. Each occurrence of a shared bit gives the same value since the same inner data, fixed share index and fixed view are used throughout.

In every clique with a requested owner, **all** rows now hold by the balanced residual-tree construction. In every other clique only the previously exposed rows of $V$ need hold. Take the union of the outer stars of $V$ and of the requested owners. These at most $6m$ stars have a consistent legal view and hence positive mass by section 3. It agrees with $V$ and gives the requested placement values. This proves conditional support even for shared bits. An invalid residual root in an unrequested clique has no effect. The argument needs no assumption that correct values of individual shares certify their owners. Projection consistency follows from the inner laws and fixed functions. Denominators are powers of three.

**Combine.** Clear the two denominators uniformly across their finitely many tables, giving integer arrays of total masses $2^a$ and $3^b$. Choose integers $u,v$ with $u2^a+v3^b=1$. Take the same linear combination on every scope. This gives signed integer entries, mass one, consistency under marginalization and all the required zeros. Negative entries are permitted. Any width-$m$ ban or unit violated with probability zero given $P$ remains respected under $Q$ and both refinements. The construction works separately for each further positive event, including the empty event. This proves the construction lemma. $\square$

For the algebraic argument it matters that the deterministic functions in the second family are also defined on **arbitrary** inner data. On a defective clique use the very same leaf computation, leaving the last equation unchecked. For each requested set within the stated budget, validity of its full owner triples suffices for positive support together with $V$. This implication works pointwise for either active network, without a probability law on the inner inputs. This local statement does not require the inner assignment to be globally valid.
