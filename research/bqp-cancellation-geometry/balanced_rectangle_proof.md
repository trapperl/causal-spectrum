# A limit on descent by splitting the fair seed bits

**Theorem.** There is an explicit sequence of promised YES circuits with N independent fair bits and 5N+2 native gates such that a cover certifying more than one third of the probability by individually accepting balanced rectangles needs at least 2^{Ω(√N)} rectangles. Each rectangle may choose its own partition and arbitrary Boolean tests on either side. Overlap and perfect knowledge of the gates are allowed. A signed pointwise lower certificate built from bounded real products on these splits also needs total absolute coefficient weight 2^{Ω(√N)}. The same gates admit a deterministic polynomial-time decision by the project's quadratic-sum routine.

A balanced partition puts between N/3 and 2N/3 of the original fair bits on each side. A rectangle on L|R is a set A × B, where membership in A depends only on L and membership in B only on R. A pure accepting rectangle contains only seeds with output one. This models a solver that produces explicit accepting leaves of this form and pays for each leaf it produces. The leaf count imposes no such cost on a symbolic algorithm that sums them implicitly. The signed result has its own weight hypothesis.

## The circuit

Take an odd side length k ≥ 7 and N = k². Place fair seed bits on a k by k torus. For s in {1,2}, let E_s join each vertex to its forward horizontal and vertical neighbors at distance s, with wraparound. Define

$$
Q_s(x)=\bigoplus_{uv\in E_s}x_u x_v,\qquad f(x)=1-Q_1(x)Q_2(x).
$$

The two edge sets are disjoint. Each has 2N undirected edges. Apply N Hadamards, then one CCX per edge to its initially zero accumulator, then CCX and X into a fresh output. Distinct seeds retain distinct orthogonal labels, so the probability p of one is the ordinary uniform mean of f. The gate lists can be generated deterministically in polynomial time.

## A rank bound valid for every balanced split

For each of Q₁, Q₂, Q₁+Q₂ (addition modulo two), form the binary crossing matrix M whose rows and columns are vertices on opposite sides of the split. An entry is one precisely when its edge crosses. For a torus with steps of length one there are at least 2k/3 crossing edges. If at least k/3 rows contain both colors, each of these cyclic rows has at least two crossings. Otherwise there must be a pure row of each color, since mixed rows alone occupy fewer than N/3 vertices. Every column then has at least two crossings. The step-two torus is a relabeling of the step-one torus since k is odd. The union retains all step-one crossings.

The maximum degree in the union is eight. If M has binary rank d, select d rows spanning its rows. Their combined support contains every nonzero column and has size at most 8d. Each column has at most eight ones. Counting crossings gives 64d ≥ 2k/3, hence d ≥ k/96. This works for each form even if every certificate term chooses a different split.

## What a product can detect

Use uniform probability and let χ = (−1)^Q. Write the cross term as uᵀMv over the binary field. The other terms of Q merely change signs within rows or columns. If the side sizes are a,b, the unnormalized sign matrix has spectral norm 2^{(a+b−d)/2}. Indeed, rows of its cross-term matrix have inner product 2^b when their images under Mᵀ coincide and zero otherwise. Each such row class has size 2^{a−d}. Local sign flips preserve the norm. Thus for arbitrary real local functions g and h,

$$
|\mathbb E[\chi g(u)h(v)]|\le 2^{-d/2}\,\|g\|_{2,U}\,\|h\|_{2,U}.
$$

For an indicator of a rectangle of mass μ the right side is 2^{−d/2}√μ. Set δ = 2^{−k/192} for balanced splits. This uses the spectral proof of inner-product rectangle discrepancy. [Background on Lindsey's lemma](https://cs-people.bu.edu/mbun/courses/591_F19/notes/lec5.pdf)

Write J for the rejecting indicator, so 4J = 1 − χ₁ − χ₂ + χ₁χ₂. The unconditional phase means satisfy the sharper bound 2^{−k/2}. To see this, split row zero from its complement. For Q₁ and the union, restrict the crossing matrix to columns in row one. The resulting k by k matrix is the identity. For Q₂ use row two. The spectral inequality applies to unbalanced splits too. Consequently

$$
\left|p-\tfrac34\right|\le\tfrac34\,2^{-k/2}.
$$

In particular p ≥ 2/3 and the rejecting mass q = 1−p exceeds 1/8 for k ≥ 7.

**Accepting leaves.** On a pure accepting rectangle T we have J = 0. Integrating the four-term identity there gives μ(T) ≤ 3δ√μ(T), hence μ(T) ≤ 9δ². By the union bound, covering mass strictly greater than 1/3 requires strictly more than 2^{k/96}/27 leaves. This is superpolynomial in the gate list encoding length O(N log N). No polynomial initial credit can pay even one unit for each explicitly produced leaf.

**Signed certificates.** Let H be a sum of coefficients times products of two local real functions bounded by one in absolute value. Each product t may have its own balanced partition. Require H ≤ f pointwise and E H > 1/3. Let W be the sum of absolute coefficients. For each t the difference between its uniform and rejecting conditional means is

$$
\mathbb E[t\mid J=1]-\mathbb E[t]=
\frac{\mathbb E[(4J-1)t]-\mathbb E[4J-1]\mathbb E[t]}{4q}.
$$

The three phase bounds put the absolute numerator at most 6δ. Since q > 1/8, the absolute difference is at most 12δ. On rejecting seeds H ≤ 0, hence W > 1/(36δ). This includes signed sums of rectangles with arbitrarily complicated local functions. Polynomial bit length of a coefficient does not bound its absolute value.

## A descent rule that succeeds on these gates

Read the two accumulator targets in the specified layout, collecting their seed-pair monomials modulo two. The exact mean of f requires three quadratic sign sums by the identity for J. The [existing quadratic-sum routine](cancellation_geometry_v16.py) eliminates two variables in one step. Summing over one of a coupled pair pins its partner to an affine expression in the remaining variables. Substitution preserves quadratic degree and produces a single residual with a known scale. With no pairs left the constant or linear sum is immediate. Across the three sums at most 3 floor(N/2) pair eliminations occur. A quadratic has O(N²) monomials, masks have O(N) bits, and scales and sum values have O(N) bits. Discovery, substitution, and exact recombination therefore have polynomial total bit cost. This argument works for arbitrary edge lists in the two-accumulator NAND layout. It requires no torus recognition or search for a favorable partition.

The prior [phase lower bound](yes_phase_certificate_proof.md) limited degree in the original seed coordinates. These products allow unbounded degree separately on each side. Conversely, a quadratic phase that spans the split can be one of the three global terms in the direct solution. The two obstructions constrain different models. A universal descent theorem for combinations of the tools remains open.

## Verification

Run the [exact checks](balanced_rectangle_checks.py) with Python 3 in this directory. They validate the gate reader on small native gate lists against a full statevector, exhaust all rectangles on selected small splits, and compute exact probabilities for four torus sizes. The proof supplies the all-size and all-split bounds.
