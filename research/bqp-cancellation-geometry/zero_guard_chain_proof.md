# Distant quadratic couplings activated by a zero on a path

The [pinned-coordinate theorem](pinned_quadratic_proof.md) ended with an obstruction. At private frequency zero, a product of adjacent input bits forbids 11 but does not fix either bit. Here we solve the proposed path family with one arbitrarily routed quadratic pair per guard. The readout graph can have unbounded degree, distance and crossing count. The proof uses both the equal-product constraint on *two interfering copies* and cancellation when a neighboring product certifies a zero.

## Theorem and scope

Use path inputs a₀,…,aₘ and one private input xₚ per link p=0,…,m−1. Write U and V for their respective Fourier frequencies. The first path phase and measured Boolean readout are

    f(a,x) = Σₚ xₚ aₚ aₚ₊₁,
    J(U,V) = Σ_{p with a destination} (1+Vₚ) Uₚ U_{q(p)}.

Every source has zero or one destination, anywhere in 0,…,m. Destinations may repeat. Self-destinations and both orientations of the same unordered pair are allowed. Sums inside signs are binary. As in the previous note, use F=bd+f, shift e_b and derivative R=D+J in the verified two-phase layout, for example G=B(D+J). A constant in R or an affine output complement is also allowed. The bd amplitude sign cancels D in the shifted overlap. Thus before complementing, p=Pr[J=1] under the squared normalized Walsh law of f.

**For every destination pattern in this family, a deterministic classical algorithm returns an interval of radius at most ε for p in time polynomial in input size L and 1/ε. At fixed precision sufficient for the usual decision promise it returns the exact probability on every promised input.** The approximation route is used only when its interval lies inside the promise gap. This is an arithmetic and bit-complexity bound, with large worst-case constants. It applies to this gate family.

The gate reader extracts F,G and computes the measured derivative as in the earlier work. It verifies the isolated bd pair, and checks that the remaining cubic triples form a path meeting pairwise in single articulation wires. In each of the two path orientations, each end triangle gives at most two choices for its exterior vertex. A single triangle has six orderings. The reader reconstructs all zero-controlled terms from monomials containing a private axis, then matches the *whole* derivative, including cancellations of repeated quadratic pairs. No path order, list of destinations, matching, or cover is supplied to the gate solver. [Solver](zero_guard_chain.py)

## The exact calculation when a few wires meet all pairs

Put gₚ(a)=aₚaₚ₊₁ and N=m+1. Measuring the private frequencies can be represented by drawing a uniformly and setting v=g(a). Conditional on v, the vertex state immediately before its Walsh transform is the normalized uniform superposition on the fiber {a:g(a)=v}. This follows by summing the private inputs and using Parseval. In particular, if a vertex value is fixed on the entire fiber, its frequency is an independent fair bit conditional on v, for either fixed value zero or one. Several fixed coordinates give jointly independent fair frequencies. The unfixed coordinates generally retain interference. For one zero edge the unnormalized transform of the indicator of 00,01,10 is (3,1,1,−1).

Write M=1−2p. For an affine frequency sign k(v)+u·d(v), summing all u imposes b=a+d(g(a)) on the second input copy. The resulting sign mean is exactly

    E_a [ (−1)^k(v) · 1{g(b)=g(a)} ],      v=g(a).

Use a vertex cover C of the simple readout graph, ignoring self-loops, and c=|C|. Fix its frequency bits U_C=z. Every term left is affine in U outside C. Expand the indicator for the fixed value as 2^(−c) Σ_λ (−1)^(λ·z+λ·U_C). Here λ ranges over binary vectors supported on C. Additionally enumerate wₚ=gₚ(a) for each active source p in C, enforcing this local equality when counting a. There are at most c such guards. The w labels partition the sum and introduce no new normalization.

For fixed z,λ,w each source in C has known coefficient 1+wₚ. A destination also in C contributes a known constant sign; a destination outside C adds a known flip to its b bit. A source p outside C has either a self-loop or its destination in C, so its remaining flip depends only on aₚ and aₚ₊₁. On C the displacement is λ itself. This gives local maps

    bₚ = aₚ + fixedₚ + localₚ(1+aₚaₚ₊₁),

with a zero local coefficient at vertex m. The fixed and local coefficients are determined by the enumerated labels. The exact cell count tests aₚaₚ₊₁=bₚbₚ₊₁ at every link. If the left product vanishes, precisely the three right endpoint pairs 00,01,10 are legal. The transfer keeps (aₚ,bₚ,aₚ₊₁), tests each next input bit and its determined b, and counts extendible prefixes. The final step uses no additional random bit. Sum the signed counts with denominator 2^(N+c). There are at most 2^(3c) cells, each taking polynomial time with integer counters of O(N) bits. This retains the normalization across the entire chain.

## Cancellation when many pairs have distinct endpoints

Choose a greedy maximal matching of k non-loop readout edges. Its 2k endpoints form a cover because an uncovered edge could be added. A second consequence of the same matching will bound |M| even when exact cover enumeration is too large.

**Packing.** Orient each matched edge from its source p and denote the other endpoint q. If both orientations occur take the smaller source as p. Discard p outside 2≤p≤m−2, losing at most three edges. Among the endpoints of any t remaining matched edges the simple graph has at most 2t edges, since each vertex can send at most one. After subtracting the t matched edges there are at most t cross edges. The graph of conflicts between matching pairs therefore has average degree at most two on *every induced subgraph*. Repeatedly choose a minimum-degree pair and discard it and its conflicts. This leaves an induced matching of at least (k−3)/3 pairs.

For each retained pair use a local event in the independent input bits:

- Set aₚ=0 and aₚ₊₁=aₚ₊₂=1. The private outcomes then give Vₚ=0 and Vₚ₊₁=1. **Every** assignment on this fiber has aₚ=0, since it must have aₚ₊₁=1.
- Set a_q and one path neighbor to one, using a neighbor different from p. Such a neighbor exists with the selected interior p. If the reverse orientation occurs, use q+1, which exists and differs from p by the choice of orientation. This fixes a_q=1 on the fiber and deactivates the reverse guard. The net coefficient of UₚU_q is one.

At most five input bits are prescribed consistently, so the event has probability at least 1/32. To make the events independent, greedily retain disjoint input supports. Each site occurs in at most six candidate supports: at most three from distinct source windows and three from distinct destination windows. Retaining one support discards at most thirty candidates counting itself. Thus the number h retained satisfies h≥(k−3)/90 whenever k≥3. The code records the actual supports, which often give a stronger estimate.

**Bias.** Draw a first and sample U conditional only on v=g(a). For all successful retained events the corresponding endpoint frequencies are independent fair bits conditional on v, also independent of the unselected frequencies. One may use a to select the successful pairs because the conditional law of U in this procedure depends only on v. Fix all unselected frequencies. The selected pairs form an induced matching, so the restricted sign on each successful pair has exponent xy+αx+βy, up to a constant. The mean has absolute value exactly 1/2 for every α,β. Hence the conditional absolute mean is at most 2^(−number of successes). The independent input events, with probabilities θₑ, give

    |M| ≤ ∏ₑ (1−θₑ/2) ≤ (63/64)^h.

Nothing is discarded just because one endpoint happens to be zero in the sampled a. The argument requires that the measured v force that zero on its *whole* fiber. Additional single-variable frequency terms and the constant signs caused by other wires do not affect the pairwise magnitude bound.

## Why the two cases cover all placements

Choose a sign tolerance δ=2^(−q) for q≥1. If the product bound is at most δ, return the probability interval [(1−bound)/2,(1+bound)/2]. Otherwise the packing inequality implies

    k < 3 + 90 log(1/δ) / log(64/63).

Use the exact transfer with c≤2k (redundant vertices may be removed). Its cost is polynomial in L and 1/δ. Arithmetic in the product bound is dyadic and uses O(m) bits. The signed cell sum uses O(m+c) bits. For requested probability radius ε choose q to give δ/2≤ε. With the default δ=1/8 the approximate interval is strictly inside (1/3,2/3), proving the exact-on-promised statement. There is no random sampling and no pseudorandom-generator step. This asymptotic dichotomy does not imply quick exact evaluations at intermediate matching sizes.

As a practical option the implementation also prices a conventional finite-window transfer on triples (aᵢ,bᵢ,Uᵢ) against the cover exponent. Directly expanding the two amplitudes gives normalization 2^(−2N), the equal-product constraints, and local signs from (a+b)·U and J(U,g(a)). If the maximum physical span of any term is W, the last W triples suffice; the work is O(8^(W+1) poly(L)). This option is used only when its exponent is at most the exact-cover exponent up to an additive constant. Bounded-window contraction and complementary affine summation already appear in the project. The additional guarantee here comes from the zero-fiber witness packing and the exact cover transfer for arbitrary destinations. [Earlier chain proof](chain_cancellation_proof.md)

## Promised and gap examples

For an endpoint hub set q(p)=0 at every p=1,…,m−1, with source zero absent. All distances up to m−1 occur, and J=U₀ L with L=Σₚ₌₁^{m−1}(1+Vₚ)Uₚ. The identity for a product of Boolean bits gives

    p = [1−M(U₀)−M(L)+M(U₀+L)]/4,

where M(H) denotes the sign mean for H. M(U₀)=1/2 because flipping a₀ preserves all products exactly when a₁=0. For M(L) and M(U₀+L), b_m=a_m and bₚ=aₚ+1+aₚaₚ₊₁ for 1≤p<m. Only b₀ differs, being a₀ or its complement. Once the tail is fixed and passes its internal constraints, the two counts over a₀ differ only when a₁=b₁=1. If both are zero they agree; if unequal each count is one. If both are one, the unflipped count exceeds the flipped one by two. The tail must then be all ones: b₁=a₁=1 forces a₂=1 when m>1, the first tail constraint forces b₂=1, and the argument repeats. The all-ones tail works. Therefore M(L)−M(U₀+L)=2^(−m) and

    p_m = 1/8 − 2^(−m−2).

Each size is promised NO and its complement is YES. For the opposite hub q(p)=m at every p, the last link includes the exact shared cubic from the previous obstruction. The simple bound p≤Pr(U_m=1)=1/4 gives a promise for every size and the cover transfer gives the exact value. At four links it gives 15/128. At v=0 none of the positive private guards pins a path vertex, so the earlier positive-guard certificate on the natural chain partition cannot justify those distant quadratic terms.

For a contrasting placement with m=4096, send sources 2,6,10,…,2042 to p+2048, leaving the rest absent. There are 511 disjoint pinning witnesses of probability 1/32. The 57,347-gate input (8,195 data wires) produced an interval of radius (63/64)^511/2, about 0.000159965, centered at 1/2. It is a certified gap input. No exact value or extra promised decision is inferred from this example.

## Checks and limits

The [checks](zero_guard_chain_checks.py) compare the exact cover transfer with full conditional-fiber Walsh transforms on 232 small patterns, including all placements through three links and random placements through seven, with skipped sources, loops, and reverse pairs. Sixteen separate gate/statevector comparisons include wire relabelings, phase constants in the readout, and final complements. Five hundred eleven witnesses on the long-distance example and the 128-link left-hub result were exercised through the gate reader. The solver returned the exact hub formula on 259 data wires. Run `python zero_guard_chain_checks.py` in this directory.

This result is for the stated squared-Walsh path law and a single pair per zero guard, with one endpoint tied to that guard's left vertex. A sum in which one guard controls an arbitrary dense quadratic form, or two endpoints are independently routed for each guard, need not satisfy either the sparse conflict count or the local transfer rule. The proof does not cover general two-phase layouts or arbitrary promised quantum circuits.
