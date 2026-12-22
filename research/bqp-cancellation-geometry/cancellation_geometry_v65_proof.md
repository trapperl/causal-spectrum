# Round 65 — Exact cancellation for independently switched triangles

The specific six-triangle branch where Round 64 used a sampler has signed expectation 729/4096. We computed it exactly in the original coordinates and after dense invertible coordinate changes. The solver receives no switch labels or proposed blocks. There is also a growing gate family with both promised answers.

## One cubic polynomial for the measured expectation

Write F for a branch phase on n bits, H for its readout and A(w) for the normalized Walsh amplitude of the sign of F. Expanding the square gives

    E = Σ_w A(w)² (−1)^H(w)
      = 2^(−2n) Σ_{x,y,w} (−1)^[F(x)+F(y)+H(w)+(x+y)·w].

The polynomial in brackets is cubic or lower. The normalizer is 2^(2n), even though the sum ranges over three n-bit registers. The implementation builds polynomial coefficients. It never builds the table of 2^(3n) summands. Representing quantum calculations as cubic sign sums is established; this round applies the project's existing reduction and decomposition tools to this particular expectation. [Montanaro, Quantum circuits and low-degree polynomials over F₂](https://arxiv.org/abs/1607.08473)

Round 21 finds the radical of the trilinear part and sums exactly over directions that enter at most quadratically. Round 50 repeats this reduction, tracking the integer scale. When needed, Round 51 finds the central idempotents of the remaining cubic tensor to recover independent variable spaces. The full polynomial, including the linear and quadratic terms, is rewritten and checked. Mixed lower-degree terms can still couple the recovered spaces. The solver accepts an exact quadratic sum or a verified variable-elimination order with table width at most six. Otherwise earlier solvers remain available. Both discovery and every accepted evaluation on this new route take polynomial time at the fixed width. Finding such a certificate on an arbitrary input is not guaranteed.

## Why this handles any number of independent copies

One archived block has input phase t(ab+ac+bc) and readout AB+CD on Fourier coordinates. The unused input d forces D=0. For t=0 the three frequencies ABC are zero. For t=1 they are uniform on the four odd-parity triples. Thus Pr(AB=1)=1/8 and the signed expectation is 3/4. Independent blocks multiply, giving (3/4)^m for m blocks. This is a branch expectation, not a gate acceptance probability.

There is also an algorithmic all-size bound under invertible binary mixing with the dual change on frequencies. The doubled polynomial transforms by an invertible linear substitution of the three registers. To see why reducing the radical respects that substitution, group assignments by cosets of the cubic radical. On each coset the remaining sum is quadratic, with the same polar matrix across cosets. It vanishes off an affine set of cosets and has the same magnitude on all surviving cosets. Its sign on this affine space is intrinsic. Round 21's coordinate eliminations compute that sign polynomial up to its affine parametrization. Repeating the operation commutes with independent products, since each coset sum factors and the surviving set is a product.

In a one-block chart the final residual has five variables and scale 64. Its quadratic part is (x₀+x₂)(x₁+x₃) and its cubic part is x₄(x₀x₁+x₂x₃). The one-block check verifies that its cubic radical is zero and its tensor center is one-dimensional. On a direct sum of these nondegenerate tensors any central map preserves each block: evaluating the defining center identity on arguments in two different blocks forces every off-diagonal image into a zero radical. The joint center thus consists of independent block scalars. Round 51 recovers the five-dimensional blocks by their idempotents even after mixing. After this change of basis the sign polynomial still factors, so no table ever needs more than five block variables. This establishes an exact polynomial-time calculation for this family in every such basis. It does not give a linear end-to-end runtime bound.

| Triangles | Branch bits | Table entries in original coordinates |
| ---: | ---: | ---: |
| 1 | 5 | 46 |
| 2 | 10 | 92 |
| 6 | 30 | 276 |
| 12 | 60 | 552 |
| 24 | 120 | 1,104 |

All 12 dense rewrites (four per size at 2, 4 and 6 triangles) matched the formula. All four six-triangle rewrites exposed six five-variable blocks and used 260–308 table entries. Round 64's full solver declined the original six-triangle case and all four rewrites when exponential fallback was disabled. Counts exclude polynomial setup.

## Promised decisions and independent checks

For the gate test, add AC to each block's readout. Its sign is always positive on the occupied outcomes: A(B+C)=0 at 000 and on every odd triple. A selector z shifts A and B of the first block by one on the other branch. That changes the readout by A+B+C+1, whose sign averages to zero because the triangle switch is fair. The two branch expectations are one and zero. The Round 60 gate formula gives exactly 1/4, or 3/4 after flipping the output. This holds at every size. The solver returned both labels through 24 triangles (121 data wires), using one quadratic sum in the largest gate test. Small cases also matched exact statevector simulation. The gate test and archived branch use different readouts.

All 128 random small gate probabilities matched statevector simulation with fallback enabled. In separate branch checks the new certificate alone succeeded on 88 of 128 and declined 40; earlier exact routes matched the Walsh reference on those 40. The fully measured cubic F=abc, H=ab+c also gave exact signed expectation 1/2 even though it fails Round 64's quadratic-coset criterion.

## A boundary with a known answer

Add pair couplings A_i A_j to the archived readout. Summing over B at fixed A makes the local signed contribution zero when A=1: both B values then have mass 1/8 with opposite signs. When A=0 they have total mass 3/4. Hence only the all-zero A assignment contributes. Every added A_i A_j vanishes there, preserving (3/4)^m regardless of the chosen edges.

The new certificate handled path couplings at m=4,6,8 and declined all three complete graphs at the same sizes. The distinction belongs to the current discovery and width rule. The cancellation above already gives a polynomial calculation for these particular complete graphs. Discovering the vanishing conditional contributions from the gates, especially under coordinate changes, is a concrete next target.

[Solver](cancellation_geometry_v65.py) · [Checks](cancellation_geometry_v65_checks.py) · [Raw results](cancellation_geometry_v65_results.jsonl)

Run `OPENBLAS_NUM_THREADS=1 python cancellation_geometry_v65_checks.py` from this directory.
