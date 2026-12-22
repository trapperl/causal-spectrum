# Round 66 — Finding the cancellation across a complete graph

Round 65 derived the answer for fully connected readouts by hand. Its width-six certificate declined at four, six and eight independently switched triangles. The new code recovers a parity on each hidden block, sums local signs conditioned on that parity and eliminates every block on all three inputs. A second rule handles complete graphs even when both conditional sums survive. A magnitude bound explains which larger gate tests can contribute to the P versus BQP question.

## Which variables get summed first?

Start with Round 65's doubled phase and exact radical reduction. Its residual sign sum is multiplied by scale/2^(2n). The center of the residual cubic tensor splits the variables into blocks. In this chart all inter-block terms are quadratic. For one block with coordinates u, each outside variable multiplies a linear form in u. Take a basis L of these forms. For each possible boundary label b compute the integer

    T(b) = Σ_{u: Lu=b} (−1)^local(u).

The local polynomial includes every nonconstant term wholly inside the block. The global constant stays outside. The cross-block sign depends on u only through b, so replacing the block by T is exact by distributivity. Summing over the directions in ker L first is the variable choice the previous solver missed. These are signed sums; a zero bin can contain many assignments.

If the table vanishes identically, the global sum is zero. If one bin survives, multiply by that signed weight and substitute any representative of that bin into the cross terms. The implementation can fix several blocks simultaneously. It drops their already-counted local terms and evaluates each cross term exactly once. It recomputes the boundaries of remaining blocks, allowing further cancellation. Tables are formed directly for blocks up to six bits; unresolved cases retain Round 65's fallback. The polynomial bound for this certificate includes decomposition and local table construction. The operation counts below describe only local assignments. Related prior tools include Round 18's Fourier interfaces and Round 51's cubic tensor decomposition. For general sum-product background see [Kschischang, Frey and Loeliger](https://web.mit.edu/~6.962/www/www_fall_2000/chanal/factor.pdf).

## The triangle family

The frequency readout is Σ_i(A_i B_i + C_i D_i) + Q(A), with Q describing any graph on the A bits. In one block D=0. The joint masses of (A,B) in order 00,01,10,11 are (5,1,1,1)/8. Summing over B with the local sign leaves weights (3/4,0). Consequently every nonzero-A contribution vanishes before Q is evaluated.

The code finds the analogous cancellation from the cubic polynomial. To see it algebraically, write the input triangle variables as p=a+c, q=b+c, so the phase is t(pq+c). Use primed variables for the second copy in the doubled expression. Summing over the unused input d sets D=0. The c variables enforce t=t'=A+B+C. Summation over B enforces A=q+q'. The resulting five-bit block has phase

    t(pq+p'q') + (q+q')(p+p')

and the surviving inter-block term is Q(q+q'). At fixed q+q'=0 the local sign sum is 12; at q+q'=1 it is zero. With the original normalization these give 3/4 and zero. Thus this example has one boundary parity even when each site is connected to all other sites. The cubic part is the same five-bit tensor as in Round 65. Adding Q on the exposed boundary parities leaves its center blocks intact in this chart. As in Round 65 the radical coset sums are intrinsic up to affine parametrization; invertible mixing can change block coordinates and signed labels while preserving the cancellation. The tests below used the regular solver without supplying p, q, any triangle labels, or a proposed elimination order.

| Triangles | Previous width certificate | New local assignments | Exact signed branch expectation |
| ---: | --- | ---: | ---: |
| 4 | Declined | 128 | 81/256 |
| 6 | Declined | 192 | 729/4096 |
| 8 | Declined | 256 | 6561/65536 |
| 12 | Not rerun | 384 | (3/4)^12 |

Four independently seeded dense rewrites of each of the first three cases gave the same answers. Every block had two conditional bins with absolute weights 12 and zero. No global table was needed. Separately, 12 gate-only runs (2, 4 or 6 triangles, natural or dense coordinates, both output flips) matched the analytic probabilities 1/2 − (3/4)^(m−1)/4 and its complement. The smallest gate cases also matched statevectors. The gate selector shifts both frequencies in the first triangle on its second branch. These gate probabilities differ from the signed branch expectations in the table.

## When neither bin vanishes

Adding Σ B_i to the readout gives local weights 1/2 and 1/4. If every block exposes one bit and each pair of blocks is coupled, its cross sign is (−1)^(j(j−1)/2), where j is the number of active boundary bits. Over the binary field the unique nonzero coupling between two one-dimensional interfaces is their product. Thus four accumulated signed integer weights indexed by j modulo four suffice, even for site-dependent local tables. Update residue r by T(0) times its previous weight plus T(1) times the previous weight for r−1. The resulting signs by residue are +,+,−,−. Natural and dense six-block inputs gave the exact negative branch expectation −73/4096. The modified cases at two and four blocks also matched independent binomial formulas. One missing edge invalidates this complete-graph test; the new exact certificate correctly declined that control.

## Decision relevance and a stopping rule

For *any* inter-block sign pattern in the decomposition, the absolute unnormalized sum is at most the product of the sums of absolute local weights, by the triangle inequality. Multiply by the radical-reduction scale and the original normalization. The implemented bias_bound needs neither singleton bins nor a complete graph.

Here each block contributes absolute weight at most 3/4, both with and without the B_i perturbation. Shifting any A or B frequency in the measurement changes signs or exchanges the role of the two conditional cases and preserves that bound: when the coefficient of B is A the local absolute weights are (3/4,0); when it is A+1 they are (1/2,1/4). Arbitrary signs depending only on the A's leave the bound valid. For the gate family whose two branches are related by such shifts, each branch has absolute bias at most (3/4)^m. Therefore

    |Pr(output=1) − 1/2| ≤ (3/4)^m / 2.

For m≥4 the upper bound is strictly below 1/6. This entire shifted-gate family lies inside the 1/3-to-2/3 promise gap at those sizes, even for graphs whose exact contraction remains unresolved. On the six-block, one-missing-edge control the computed interval was [3367/8192, 4825/8192]. This is a family-specific exclusion, not a decision algorithm for arbitrary promised circuits. The distinct 121-wire promised construction in Round 65 used a different local readout.

Of 160 additional random small signed-block tests, the rule accepted 89, all matching exhaustive sums, and declined 71. Accepted cases included 65 exact zeros and four negative expectations. For future promise-decision experiments, a useful candidate must preserve enough aggregate bias to permit an output outside the gap.

[Solver and bound](cancellation_geometry_v66.py) · [Checks](cancellation_geometry_v66_checks.py) · [Raw results](cancellation_geometry_v66_results.jsonl)

Run `OPENBLAS_NUM_THREADS=1 python cancellation_geometry_v66_checks.py` from this directory.
