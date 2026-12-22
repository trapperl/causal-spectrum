# Combining backward histories using the zero input

For a zero-input native H, X, CX, CCX circuit with one measured bit, write E for the expectation of its output Z. Its acceptance probability is (1−E)/2. The algorithm below either returns this exact fraction or reports that a specified work budget was exceeded. The public decision entry uses it after the earlier certificates leave a promised circuit undecided.

## An exact sum with affine endpoint equations

Compile classical gates into H-conjugated diagonal gates as in the earlier signed-history lemma. Propagate the measured word backwards in the real X-before-Z convention. For each CCZ introduce three bits t giving the increment in the Z mask. If a is its local X mask, the integer weight W(a,t) is twice the Fourier coefficient of the derivative of the local cubic. Explicitly, for f(y)=y₁y₂y₃,

    W(a,t) = (1/4) ∑_y (−1)^[f(y+a)+f(y)+t·y].

For a=0 this is 2 at t=0 and zero elsewhere. For a≠0 it is zero when a·t=1, +1 when t=0, and (−1)^(1+|t|) for the remaining t. Indeed f(y+a)+f(y) is one at precisely 111 and 111+a. Each gate thus uses the same denominator 2, even on a zero-shift branch.

All X and Z labels are affine in the history bits. At H, exchange X and Z and add their product to a common sign exponent Q. At CZ, add the opposite X bits to the Z bits and add the product of the X bits to Q. At Z add its X bit to Q. At CCZ add t to Z and multiply the weight by W. Thus Q is quadratic. A word at the input has expectation one if its X mask vanishes, zero otherwise. With T compiled CCZ gates the exact identity is

    E = 2^(−T) ∑_{t : X_input(t)=0} (−1)^Q(t) ∏_j W(a_j(t),t_j).

This uses one set of endpoint equations for the entire circuit. Histories reaching the same word retain their signed multiplicities.

## What the solver can discover within a polynomial budget

1. Solve the endpoint equations over the binary field. Project the current affine space onto the six forms of every CCZ. At most 64 local values occur. Impose all affine equations satisfied by the nonzero local entries. These remove only zero-weight histories. Recompute the affine space after adding the constraints.
2. Interpolate the sign bit of each local table, choosing zero sign at its zero entries. Move terms of degree at most two into Q. Compute all translations preserving the residual signed table and express the table on a basis of linear forms perpendicular to those translations. Constant weights become scalars.
3. Let K be the common kernel of all remaining table forms. Compute the radical R of the polar bilinear form of Q restricted to K by binary elimination. For v in R, the sign difference D_v Q is affine and constant on each K-coset. Whenever that difference is one, translation by v pairs equal weights of opposite sign. Retain just the cosets satisfying D_v Q=0 for a basis of R. These are simultaneous constraints: all the translations used stay inside each K-coset. An inconsistency means E=0. Repeat after each dimension drop.
4. Split independent components of the signed expression. On a component whose remaining table forms have joint rank r, assign those forms, keep their weights, and sum the quadratic sign on each affine fiber by the existing exact Gauss routine. This visits at most 2^r fibers, regardless of the number of original histories. If that exceeds budget B, use signed table elimination in the current free-coordinate basis. Build the order by the existing deterministic minimum-fill rule and enforce a maximum bag size of floor(log₂ B), including the eliminated bit. If neither route fits, abstain. A known zero component suffices whenever it is encountered.

There are at most 3T strict dimension drops. Chart changes, local truth tables, radical computation and order discovery cost polynomial time in the native input size L. There are O(L) components. Each admitted fiber costs poly(L) and each admitted elimination bag has at most B entries. Intermediate integers have O(L) bits up to constants: every unnormalized summand is a product of at most T weights bounded by 2, and there are at most 2^(3T) assignments. A partial bucket represents the sum over the eliminated coordinates of its own subset of original factors and signs. Thus the pass runs in poly(L,B) bit operations, including the cost of discovering the simplifications. A polynomial B gives an exact polynomial-time algorithm on the class for which each reached component passes either check. The theorem does not assert that all components pass.

## Four feasible shifts at each of arbitrarily many gates

Prepare c and m pairs (aᵢ,bᵢ) in the plus state. Apply the m phases c aᵢ bᵢ, apply H on all pair wires, repeat the phases, and apply H to c before measuring it. Each phase is a native Toffoli conjugated by H. Working backwards, the later bank has shift (1,0,0). Its two free increments uᵢ,vᵢ have signed coefficient (−1)^(uᵢvᵢ)/2. Across the middle H layer the earlier bank sees shifts (1,uᵢ,vᵢ). Each of the 4^m joint choices occurs. The initial H gates force the increments on aᵢ,bᵢ at the earlier bank to zero. Orthogonality to its shift forces its c increment to zero as well. Every earlier gate therefore contributes +1/2 for all four feasible shifts. The residual nonlinear rank is zero. Each site's signed numerator sums to 2, giving E=2^(−m). This shows a strict improvement on splitting whenever a shift varies. The resulting probability lies inside the promise gap for m≥2.

## A promised family needing exponentially many flat affine cells

Change only the earlier bank to phases dᵢ aᵢ bᵢ, each using a private plus wire dᵢ. Append a Toffoli into a fresh output controlled by c and a fresh independent plus bit. Optionally flip that output. In the backward sum the fair guard leaves two sectors h=0,1 with common coefficient 1/2. The first measures identity on c and the second measures Z. In sector h=1 all input constraints and nonzero-support affine equations leave the 2m bits (uᵢ,vᵢ) free. At the earlier bank every increment is now zero, and the local X shift is (0,uᵢ,vᵢ). Its integer weight is 2 at 00 and 1 otherwise. At the later bank the signed integer weight is (−1)^(uᵢvᵢ). Consequently each site's signed numerator sums to 2+1+1−1=3, and the probability of the guarded output is

    p = [1 − (3/4)^m]/4, or 1−p after the flip.

Both polarities satisfy the promise for every m≥1. In the gate-derived free coordinates the site factors touch only (h,uᵢ,vᵢ). Eliminating the private pair of each site costs at most eight entries per bag. The minimum-fill order does so: a private coordinate has degree two or less and no missing neighbor edges, and the common h cannot be preferred while it costs more. Thus this pass prices the whole promised family exactly at budget eight.

Now require a flat partition into affine cells on each of which the magnitude of the individual signed history is constant. Even allowing arbitrary quadratic signs, such a partition needs at least (3/2)^m cells. Restrict its cells to the affine h=1 sector and valid input chart. The smallest magnitude occurs on exactly S = ({01,10,11})^m. A cell intersecting S must stay inside S. Its projection to each pair is affine and avoids 00, so has at most two points. Even coupled across sites, the cell contains at most 2^m points of S. Covering the 3^m points proves the bound. This is a linear-size native circuit family. The bound applies to reproducing individual magnitudes on affine cells. The eight-entry elimination computes the same total without such a partition. The decision promise alone also allows a coarser answer.

## Where the current exact pass still abstains

In the private-bank construction insert CZ(dᵢ,aⱼ) for all i≠j after the earlier phases and before the middle H layer. Put ℓᵢ = XOR of uⱼ for j≠i. The backward rules add this form to the dᵢ Z label with no sign, since dᵢ has zero X shift. The all-plus input now fixes the dᵢ increment to ℓᵢ at the earlier gate. Its table equals 1 when (uᵢ,vᵢ)≠00, and otherwise equals 2 if ℓᵢ=0 and 0 if ℓᵢ=1. The later table on (h,uᵢ,vᵢ) is 2 at 000, is (−1)^(uᵢvᵢ) when h=1, and vanishes elsewhere. These are all the nonconstant weights.

For m≥2 each table's local support spans its three-dimensional affine space: for the later table take the h=1 plane and the origin, and for the earlier table only one point is missing. Both have a unique largest magnitude, so every translation preserving the table is trivial. Their joint residual rank is 2m+1, and all variables belong to one component through h. There are no remaining kernel directions for the signed-pair step. In the implementation's chart the guard increment h and later pair increments precede the earlier determined increments, so highest-pivot elimination leaves exactly h,uᵢ,vᵢ as its physical free coordinates. Each earlier table uses m+1 of those coordinates. The rank and bag checks both fail once B < 2^(m+1). The native description grows as O(m² log(m+1)), so any fixed polynomial cap eventually fails on this exact pass.

The probability is unchanged. In the h=1 sector, fix all u. If uᵢ=1, toggling vᵢ flips the later sign, preserves the earlier table at that site, and leaves all other tables unchanged. These terms cancel. For all u zero, all ℓ vanish and the remaining sum is 3^m. This gives the same p above. The full portfolio already decides the guarded family from the independent fair control. The missing operation in the exact pass is visible here: a translation may preserve the weights and reverse the sign only *after fixing a condition*, even when the unconditional translation kernel is trivial.

## An archived case on which the public decision changes

Start at zero and run just the last 45 native gates of the 94-gate source in combined_lift_witness.json (Python slice source_gates[49:]), measuring its original output. This is a standalone circuit. The preceding dispatcher returns [0,1] for it and for its output flip. The new pass returns exactly 3/4 and 1/4 respectively; the independent sparse statevector gives the same probabilities. For the 45-gate circuit it makes six rounds of constraints, reaches maximum residual component rank three, and evaluates five nonzero-weight quadratic fibers across the components. The complete 94-gate source, its 163-gate lift, and the archived 200/201-gate collective swaps still give UNRESOLVED at the public default. The swaps have true probabilities 21/64 and 43/64.

Run `OPENBLAS_NUM_THREADS=1 python input_diagonal_groups_checks.py` and `OPENBLAS_NUM_THREADS=1 python affine_trace_groups_checks.py --portfolio` in this directory. [Solver](input_diagonal_groups.py) · [Checks and native circuit generators](input_diagonal_groups_checks.py) · [Earlier signed-history lemma](diagonal_history_proof.md)

The later [all-cuts theorem](sparse_history_cuts_proof.md) combines this pass with sparse forward simulation, resolves the bare 94-gate case, and proves that every time cut can exceed polynomial caps on a promised family.
