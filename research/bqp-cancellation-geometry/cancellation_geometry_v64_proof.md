# Round 64 — Allowing measured directions to interact

Round 63 required the input phase to be affine along the directions seen by the output. This round allows a quadratic phase along those directions. The 3-bit obstruction now has an exact explanation, and the same method handles an unbounded number of simultaneous pair interactions.

## Projected distribution

Use the same verified two-phase gate layout and the same two signed branch expectations as in [Round 63](cancellation_geometry_v63_proof.md). On a branch let F be the cubic-or-lower phase and H the quadratic-or-lower readout. Let the independent masks a_i span the essential space W through which H factors. Write the readout in these parity coordinates as h. The new test asks whether every third derivative of F along W vanishes. It suffices to compute the affine polynomials D_b D_a F on basis pairs and check that each slope annihilates W. This is a polynomial, basis-independent test.

Choose a uniform representative x of a coset of W by setting its basis-pivot coordinates to zero and randomizing the rest. On this coset write

    F(x + Σ u_i a_i) = c(x) + l(x)·u + Σ_{i<j} M_ij(x) u_i u_j.

The l_i are first derivatives at x of degree at most two. The entries of the symmetric, zero-diagonal polar matrix M are mixed second derivatives of degree at most one. For a fixed coset let q(u) be its purely quadratic sum. On ker M, q is linear because its polarization vanishes there. Solve s·v=q(v) on a basis of ker M. For uniform k-bit r the exact projected frequency has the conditional law

    y = l(x) + s(x) + M(x) r.

To verify this formula, condition on x and take any parity moment at v. The average sign of the difference of the coset phase in direction v is zero when Mv is nonzero, by cancellation of a nonconstant linear sign in u. Otherwise it equals the sign of l·v+q(v). These are exactly the moments of the displayed sampler. Averaging over x gives the original projected Fourier moments by the Walsh autocorrelation identity. Equality of all moments determines the entire distribution. This is the usual flat affine support of a quadratic Walsh spectrum applied conditionally to the measured subspace.

The shift s matters. On a triangle q=ab+ac+bc, the vector 111 is in the radical and q(111)=1. With l=0 the spectrum therefore has odd parity, whereas Mr alone always has even parity.

## Three computational guarantees

* **Randomized promised decision.** If both branches pass the third-derivative test, the sampler and gate-level decision are polynomial time. The implementation samples branch signs independently and uses the Round 60 probability formula. Pairing independent branch signs produces independent numbers in [0,1] with mean equal to the output probability. Under the 1/3 versus 2/3 promise, Hoeffding's one-sided bound is exp(−N/18) for N draws per branch, below 3% at the default N=64. Sampling the projected distribution is exact; estimating its mean introduces sampling error. This is a randomized guarantee.
* **Deterministic promised decision in two cases.** If the union of interaction edges over x is bipartite in the discovered basis, s=0 always works: for the two parts q(v)=v_Lᵀ B v_R, and B v_R=0 on the radical. Thus every sampled bit is a polynomial of degree at most two in x and r, and h(y) has degree at most four. Alternatively, condition on a basis for the linear slopes of M. Within each cell M and s are constant and the same degree bound holds after affine substitution. If the slope rank is O(log n), there are polynomially many equally weighted cells. In either case Viola's fixed-degree generator gives a deterministic polynomial-time constant-error approximation by seed enumeration, sufficient for the BQP decision gap. This implication uses an existing theorem. The generator is not implemented here. Bipartiteness in the chosen basis is sufficient and can be lost under a change of basis. [Viola's theorem](https://eccc.weizmann.ac.il/eccc-reports/2007/TR07-132/index.html)
* **Exact Python route.** The implementation uses the bipartite case or up to n cells, and computes a polynomial's bias exactly when its degree is at most two or its verified elimination width is at most six. It then uses the preceding exact solver as fallback when needed. No generator or random sampling contributed to the exact results below. The separately callable sample_decision implements the randomized route.

## Families and checks

For the former obstruction F=abt with readout H=ab, conditioning on t gives two equally likely cases. With t=0 the measured pair is 00. With t=1 it is uniform on four outcomes. Consequently the product is one with probability 1/8 and its signed expectation is **3/4**.

For a growing gate family, use F=Σ t_i a_i b_i + z(a_1+b_1) as the first phase and G=z Σ a_i b_i as the second, with final output along z. In the common-switch family all t_i=t. At t=0 the two branches have opposite signs, and at t=1 the projected frequencies are uniform in both branches. Their sign difference averaged over t is one. This gives full gate probability 1/4, or 3/4 after the final output flip. With m independent switches the other m−1 blocks each contribute sign bias 3/4, so the gate probability is 1/2−(3/4)^(m−1)/4 or its complement. This second family moves inside the promise gap as m grows and is an exact-probability stress test.

| Common-switch circuit | Pairs | Round 63 at zero fallback cap | Round 64 exact per label | Table entries per label |
| ---: | ---: | --- | --- | ---: |
| 4 wires | 1 | Declined on tested label | 1/4 and 3/4 | 28 |
| 8 wires | 3 | Declined on tested label | 1/4 and 3/4 | 76 |
| 26 wires | 12 | Declined on tested label | 1/4 and 3/4 | 292 |
| 98 wires | 48 | Not run | 1/4 and 3/4 | 1,156 |

Counts measure table entries processed across both branches, excluding polynomial extraction and planning overhead. The 145-wire independent-switch circuit processed 1,344 entries per label. Twelve dense coordinate rewrites of the common-switch circuit (6, 12 and 20 wires) returned the exact probabilities on the new route. Small results were checked independently with statevectors and large results against the family formulas.

All 120 additional random small gate lists matched independent exact statevector probabilities with the full solver. In 64 of 120 separate random projected-law checks the quadratic test passed; each entire distribution matched exhaustive Walsh evaluation. The other 56 failed the criterion. Six independently switched triangles also exercised the general sampler where the implementation's deterministic chart rule declined. Conditioning on each switch gave the predicted parity on all 128 sampled assignments. A cubic phase with all three interacting directions measured fails the test. The failing example itself is small enough to solve directly. The argument gives no general bound when cubic interactions remain inside the measured space.

[Python solver and sampler](cancellation_geometry_v64.py) · [Checks](cancellation_geometry_v64_checks.py) · [Raw results](cancellation_geometry_v64_results.jsonl)

Run `OPENBLAS_NUM_THREADS=1 python cancellation_geometry_v64_checks.py` from this directory.
