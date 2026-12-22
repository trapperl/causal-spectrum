# A connected family where independence and translation reductions stop together

**Conclusion.** The [joint-pattern solver at 52e5a11](joint_pattern.py) takes exponentially many quadratic-sum calls on explicit promised YES and NO circuits. The obstruction persists if one alternates its two structural moves, uses an individual requested parity, or first changes affine coordinates. The residual already admits neither move. Conditioning first gives a different polynomial-time decision certificate for the entire family. Thus the negative result addresses specific rules and the positive result explains why conditioning changes their power.

## Gate family and promise

Take two cliques of size k ≥ 3 that share just one vertex. Use one independent fair seed x_i per vertex and a distinct fair payload c_e per edge. In each clique, for each edge e={i,j}, use two Toffolis: write x_i x_j into a fresh zero helper, then toggle that clique's accumulator by the helper times c_e. Both accumulators start at zero. Return their NAND for the YES family and their AND for the NO family. There are h=k(k−1) edges overall, 2k−1+h fair seeds and 2k+1+3h gates for the NAND. The AND omits the last X.

Conditional on the vertex bits, an accumulator is zero when no edge has both endpoints set. Otherwise it is a fair parity. The two conditional parities use disjoint payloads. The AND probability is consequently at most 1/4 and NAND at least 3/4. This is independent of the clique size.

There is also an exact independent check. Each clique has at most one occupied vertex with probability u=(k+1)/2^k. Both satisfy that property with probability v=(k²+1)/2^{2k−1}: if the common vertex is zero, each side has k choices; if it is one, both sides are forced. Therefore

$$
p_{\rm NAND}=1-\tfrac14(1-2u+v).
$$

## Where the current implementation spends its time

The compiler introduces one name per edge, with consistency equation C_e = y_e+x_i x_j=0 over the binary field. The two guard polynomials are sums of y_e c_e over their respective cliques. Together with all consistency equations they are linearly independent as polynomials: each guard has private quadratic monomials and each equation has its own linear name term.

A constant translation of the check vector must lie in every polar kernel. For C_e its direction must have zero x_i and x_j coordinates. For each guard, the disjoint pairs y_e,c_e force all its y and c directions to vanish. Every variable is covered, so the common kernel is zero. The shift quotient removes nothing.

The component test joins each y_e to both endpoints by its consistency equation and to c_e by its guard monomial. Each clique is connected and the cliques share a vertex, so all h names belong to one component. At fixed inverse precision D=4, the local work bound is 4·2^h and the global work bound is 2^{h+2}. The code breaks the tie in favor of the global route. It enumerates every mask and skips the single known zero-mask moment. This gives **exactly 2^{h+2}−1 quadratic-sum calls** for either output polarity. The gate count is linear in h, and the binary gate-list encoding is O(h log h), so the work is superpolynomial in encoded input length.

At k=3 and 4 the measured call counts were 255 and 16,383 and the NAND probabilities were 59/64 and 447/512. At k=32 the structural checks found all 992 names in one component of the 3,041-gate NAND circuit; the formula gives 2^994−1 calls. The large exponential computation was not run.

## Why splitting first, or changing affine basis, still leaves one problem

The two moves analyzed here are (1) quotienting translations of uniform input variables that induce a constant vector of output and check flips and (2) factoring a signed moment over independent variable groups, with the name equations local to individual groups and the queried phase additive across groups. Allow either order, repeated applications within resulting components, and invertible affine changes of the uniform variables. Allow invertible row operations on the consistency equations and addition of such equations to the queried phase. These operations are on an unconditioned residual; assigning values to a subset of variables is an additional operation.

Grant a stronger start: choose any nonzero parity of the two accumulators, and discard every unused name, payload and seed. Its active graph H is one clique or the connected union of both. Write P = Σ_e y_e c_e on its edges. The kernel computation above still forces all active directions to vanish. It is invariant under invertible changes of basis and check-row operations.

For factorization, suppose the active variable direction space decomposes as A ⊕ B in some affine coordinates. A true split of the equations into local rows forces all their mixed polar forms to vanish on A × B. This applies to the original C_e as well, since polar forms add under row operations. On edge {i,j} the mixed form is

$$
a_i b_j+a_j b_i=0\quad\text{for all }a\in A,\ b\in B.
$$

The projections of A and B onto the two vertex coordinates together span the full two-dimensional plane. If both projections were nonzero and all cross determinants vanished, both would lie on the same line. Thus one side carries the entire edge plane and the other has zero projection. Adjacent edges must choose the same side because they share a vertex. By connectivity all vertex projections belong to A after possibly exchanging sides.

Every nonzero linear combination of the consistency equations now has nonzero polar form restricted to A. Indeed the edge monomials are distinct and A projects onto the entire vertex space. Consequently no nonzero consistency row can be local to B alone. If a local row basis exists, it is all local to A. Varying b in B therefore leaves every original equation unchanged. Its vertex component is zero, so its y_e coordinates must vanish as well. The queried phase has mixed form Σ_e a_{y_e} b_{c_e}. A projects onto every name assignment as B has no name component. Additivity of P forces b_{c_e}=0 on every edge. Adding consistency equations to P leaves this mixed-form test unchanged. Hence B is zero. No nontrivial split exists.

This reasoning applies to any connected simple active graph with at least one edge. In the two-clique construction every nonempty parity query retains at least k(k−1)/2 names. Thus even the stronger alternation stops before reducing this connected core; the two rules cannot obtain a polynomial bound on the existing mask enumeration. This is not a lower bound on all methods of computing a quadratic or cubic sum, nor on arbitrary search trees that condition, partially expand, identify isomorphic branches or use different terminal evaluations.

## Removing the names does not reveal a hidden affine split

Substitute all definitions exactly. On the active physical seeds the parity is the cubic T=Σ_{ij}x_i x_j c_{ij}. To split T additively across complementary directions A and B would require all third differences with one direction from A, one from B and an arbitrary third direction to vanish. Take the third direction to be the individual payload axis c_{ij}. The resulting constant is the same cross determinant a_i b_j + a_j b_i. By the connected-edge argument all vertex directions must be carried by A. Thus b in B is pure payload. Taking the third direction on the vertices yields the alternating form on vertex directions with entries b_{c_{ij}}. Since A projects onto all vertex directions and distinct edges have distinct entries, all these entries must vanish. B is zero. A constant first difference is also impossible in any nonzero active direction: testing third differences against a payload axis and arbitrary vertex axes first forces the direction's endpoint coordinates to vanish, and testing against two vertex axes then kills its payload coordinates. These statements persist under affine reparametrization. They concern an additive split of the phase across independent affine input coordinates.

## A polynomial gate certificate using conditional independence

The [conditional parity certificate](conditional_parity_certificate.py) takes the native gates and measured wire. It uses the polynomial gate compiler but never enumerates name masks. From the original fair seeds, exclude all variables appearing in a consistency equation and all variables shared by two guards. In each guard seek a set of remaining private seeds that meets every monomial in **exactly one** variable. A constant term disqualifies the guard. For each linear or quadratic monomial, the required selection is a binary linear equation with right side one. On terms of size at most two, odd intersection is exactly one intersection. Gaussian elimination finds a selection or certifies that this test cannot supply one. A zero guard makes the conjunction false exactly.

Condition on all original seeds outside the selected sets. The consistent names depend only on those fixed seeds, by the compiler's triangular definitions. Each qualifying guard is a homogeneous linear parity of its private, still independent, fair bits. It is either identically zero or fair. If s guards qualify, all being one has probability at most 2^{−s} for every conditioning assignment. Averaging preserves the bound, and requiring any remaining guards only lowers the probability. The solver uses a binary linear system per guard; it does not enumerate conditioning assignments. This proves polynomial total cost on the compiler's fair-coin gate domain. The returned interval may be inconclusive outside the certified class.

Both guards of the graph family qualify for all k, giving [3/4,1] for NAND and [0,1/4] for AND. This demonstrates the difference between an unconditional split and a conditional split with a uniform bound. It does not establish that every promised circuit has a useful conditional split. For comparison the previous Round 75 portfolio also gave the exact YES probability via reduced min-fill at k=3 and 4.

## Reproduce

Run the [structural checks](connected_parity_barrier_checks.py) with Python 3. They count actual calls for both labels at k=3,4, independently simulate the k=3 circuits, verify the probability formula by enumerating vertex assignments through k=8, and check the ranks, components and conditional gate certificates through k=32. Controls include shared payloads, a constant offset and incompatible private-coordinate equations.
