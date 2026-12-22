# Round 62 — Choosing hidden parity pairs from the readout

On the shared-mask family that stopped Round 61, the gate-only solver now discovers all the necessary pairs. Both promised answers take polynomial time throughout this family in its shared-mask coordinates. Scrambling the coordinates preserves the probability but often defeats discovery.

## Selection and certificate

Recover the two cubic branch phases and the quadratic frequency readout by the existing gate solver. On each branch first substitute its known affine support equations. Write A for the symmetric zero-diagonal binary matrix of the remaining readout H. For each quadratic term ij, the corresponding entry A_ij is one. Take the parity masks u and v from rows i and j of A. Test the exact joint probability of their four outcomes by the Round 61 marginal routine. The program tries pairs with the smallest combined row weight first, breaking ties by wire indices.

Suppose the pattern (a,b) never occurs. Over the Boolean field its indicator is (1+u·w+a)(1+v·w+b). Adding that indicator to H leaves H unchanged at every occupied frequency. Its quadratic part has polar matrix uvᵀ+vuᵀ. After addition, rows and columns i and j vanish. In the order i,j,others the leading 2 by 2 block of A is invertible, and the remaining block after the update is its Schur complement. Thus the rank falls by exactly two. Recompute rows after each success. If no candidate passes, keep all successful reductions and use the existing certified routes.

This discovery pass performs at most floor(n/2) successful steps and one unsuccessful scan. Each scan proposes at most n(n−1)/2 pairs and each query needs at most three exact quadratic sums of derivatives of a cubic phase. That is a polynomial bound for discovery even on failure. The complete solver may still use exponential enumeration when the cap permits it.

## Why the shared mask becomes visible

For the hard branch the readout is the sum modulo two of (B_i+X)(C_i+X). The polar row at B_i is C_i+X and the row at C_i is B_i+X. Their joint 11 outcome is impossible by the family construction in [Round 61](cancellation_geometry_v61_proof.md). Adding their product removes that block exactly. With two or more blocks the shared row is longer than either of the block rows, so the prescribed ordering prefers a block edge. In the final triangle all edges span the same two parities, possibly in a different basis. The forbidden-corner indicator is the same Boolean function in that basis. This proves termination with m reductions at every size. The other branch costs one sum by Round 61's analysis. The total is 3m+1 for one output probability. Counts exclude the polynomial cost of gate processing and matrix operations.

| Data wires | Hidden pairs | Quadratic sums executed per output |
| ---: | ---: | ---: |
| 9 | 2 | 7 |
| 25 | 6 | 19 |
| 97 | 24 | 73 |
| 193 | 48 | 145 |

Both labels were tested at every recorded size. The exact acceptance probabilities were (1+2^(-m))/4 and its complement. Small 9-wire results also matched independent statevector simulation.

## Coordinate sensitivity

Apply 3(n−1) seeded invertible binary shears to the unmeasured coordinates, transforming the two gate phases dually. Neither the answer nor the existence of the hidden constraints changes. Only the transformed gates and output wire go to the solver. A pass here means a complete exact answer with exponential enumeration disabled.

| Wires | Rewrites | Round 61 passes | Round 62 passes |
| ---: | ---: | ---: | ---: |
| 9 | 12 | 0 | 5 |
| 17 | 12 | 0 | 1 |
| 25 | 12 | 0 | 1 |

Every one of the 36 rewrites returned the correct exact probability with fallback enabled. All 112 additional small random circuits matched statevector simulation. Four translated small spectra exercised all four possible missing corners and directly checked equality on each occupied outcome. The Round 61 suite reproduced its archived output with the new reducer disabled. These seeded comparisons measure the two implementations on this family; they do not give an asymptotic success rate. A basis-independent discovery rule for arbitrary rewrites remains open here.

[Solver](cancellation_geometry_v62.py) · [Reproduction script](cancellation_geometry_v62_checks.py) · [Raw results](cancellation_geometry_v62_results.jsonl)

Run `OPENBLAS_NUM_THREADS=1 python cancellation_geometry_v62_checks.py` from this directory.
