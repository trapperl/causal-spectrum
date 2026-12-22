# Recovering shared quadratic readouts from the gates

The [bounded fan-out theorem](multiple_zero_guards_proof.md) lets each guard switch a fixed number of arbitrary pairs of frequency bits. Its counterexample gives two adjacent guards the same large matching. Here both the number of guards and the number of pairs controlled by each may grow. The new hypothesis concerns how many independent patterns those guards use. There are two versions, including one in which every pattern is hidden by guard-specific changes.

## Theorem

Use the same verified two-phase gate layout, clean oracles, degree bounds, isolated selector pair and single selector shift as in the preceding theorem. In the path coordinates the first phase, apart from the selector pair, is

    f(a,x) = Σₚ xₚ gₚ(a),       gₚ(a) = aₚ aₚ₊₁.

There are m guards and n=m+1 vertex bits. Write (U,V) for the vertex and private frequencies under the squared Walsh distribution of f. The reconstructed readout, up to an output complement, is

    J(U,V) = Σₚ (1+Vₚ) Qₚ(U),       P = Pr[J=1].

All polynomial expressions other than probabilities and real signs in this note are over the binary field. A row qₚ lists the distinct non-loop monomials of Qₚ after cancellation. Its weight counts pairs. Every row may also contain arbitrary linear terms from loops.

Fix a positive integer D. Either of the following conditions suffices, in any valid path chart.

1. **Logarithmic rank of dense rows.** The span of the actual rows of weight greater than D has dimension at most K log₂(L+2), for fixed K and gate-list length L (number of gate and operand entries). Light rows can be independent and arbitrarily numerous.
2. **A fixed number of hidden forms with errors in every row.** There is a binary subspace T of dimension at most a fixed H such that every qₚ differs from some element of T in at most D pairs. Neither T nor the choices of elements or errors are supplied. The actual rows can all be independent.

In either case a deterministic classical algorithm given the gates estimates P to additive ε in time polynomial in L and 1/ε. In particular it decides the promised P≤1/3 versus P≥2/3 problem in polynomial time. Constants in the polynomial depend on the fixed structural parameters. Pair distances, readout degrees, number of guards using a form, and the ranks of the individual quadratic forms are unrestricted.

## Recovering a useful decomposition

Try each verified path chart of the first phase, read the private-frequency monomials of the second-phase derivative, and reconstruct the whole derivative including the unguarded terms. This is the existing gate recognition procedure with its per-row cap lifted to the total possible monomial count. It requires only polynomially many gate operations and a constant number of orientations and endpoint choices per candidate layout. The following steps use actual monomial lists recovered this way.

Keep a dictionary of selected rows and its binary span. With j selected rows, inspect all 2ʲ combinations. If one differs from the current row by at most the search radius, record that combination and the difference. Otherwise insert the current row itself and record zero difference. Loops go directly into the residual. An inserted row is independent of the previous dictionary.

For condition 1 use radius D. Every inserted row has weight greater than D, so there are at most K log₂(L+2) insertions. The resulting residual has at most D non-loop pairs per guard.

For condition 2 use radius (j+1)D. To prove discovery, choose, only for this argument, an underlying element tₚ of T within D of each row. The underlying elements of the inserted rows are independent by induction. If tₚ were in their span, XOR the corresponding selected *observed* rows. Its distance from qₚ would be at most D for the new row plus at most jD for the selected rows. The search would find a combination within its radius. Thus insertion requires a new independent element of T. There are at most H insertions and the final residual has at most (H+1)D non-loop pairs per guard. This proves recovery of a sufficient decomposition even when the original templates are nonunique. For a strict separation, let each guard control the same growing matching plus a distinct extra pair outside that matching. Each extra pair occurs in just one row, so all these dense rows are linearly independent. Condition 2 holds with H=D=1 at every size.

In both cases we have found, and can verify from the gates,

    Qₚ = Sₚ + Σⱼ cₚⱼ Bⱼ,       η(v) = Σₚ (1+vₚ)cₚ.

Write h for the dictionary size and d for the residual non-loop cap. Thus h=O(log L) and d is constant. The rest of the proof also applies to any verified decomposition satisfying these two bounds. In the code, cap controls D, log_factor controls the first search budget, and a positive hidden_forms enables the second search with that fixed H. Every accepted search gives an explicit decomposition.

## Keeping correlated guards in the calculation

Sample a uniformly and set V=g(a). Conditional on v, the vertex state before the Walsh transform is uniform on the fiber of g over v. This follows by summing the private-variable Walsh characters in f. Any input coordinates fixed throughout that fiber give independent fair frequency bits, independent also of the other frequencies. For a prescribed shift w, expansion of both Walsh amplitudes and character orthogonality give

    E[1{η(V)=s} (−1)^(w·U)] = Prₐ[η(g(a))=s and g(a)=g(a+w)].

The same identity holds with w depending on v by first fixing v. For each possible s fix the quadratic Q=Σⱼ sⱼBⱼ. Estimate the *unnormalized* sign contribution with indicator 1{η(V)=s}. The sum of these contributions equals 1−2P. Set a target sign error δ and a per-label tolerance τ=δ/2ʰ. In particular no division by the probability of a rare label is needed.

Take a maximal matching of the non-loop edges of the sparse residual and let its size be k. Apply the switch construction in the bounded fan-out proof to the residual. It packs independent physical regions, with at least (k−4d)/(90d(4d−3)) regions for k>4d. Each region succeeds with probability θ≥1/512. For each fixed Q, its cross coefficients merely add a fixed matrix to the cross coefficients on successful pairs. The matrix still has the form A+diag(switch bits). The previous random-diagonal bound is uniform in A and in all linear terms. More explicitly, condition on the sampled physical input a, take the absolute conditional sign mean using the fair pinned frequencies, and bound it by the nonnegative rank envelope for this *fixed* Q. The label is determined by a. Dropping its indicator from this envelope gives the original switch product bound B=∏(1−θ/8) for each unnormalized contribution. This step does not require switch bits to remain fair after conditioning on a particular label.

If B≤τ, the whole sign mean has magnitude at most 2ʰB. Otherwise k=O_d(1+log(1/τ)). The matching endpoints give a residual vertex cover C with c≤2k. Loops outside C contribute only linear terms.

## How a high-rank fixed quadratic cancels

Fix a label. Pair path sites as (0,1),(2,3),… and set aside the last vertex if unpaired. Let E consist of the paired vertices outside C. Let r be the binary rank of the alternating polar matrix of Q restricted to E. This rank concerns the quadratic function on vertex bits and is distinct from h, the number of independent guard patterns.

**Pinning bound.** The magnitude of the unnormalized sign contribution of this label, including its sparse residual, is at most (1023/1024)ʳ.

Each physical pair is 11 with probability 1/4, independently over pairs. A successful pair has measured edge product one, so both coordinates are fixed on the entire fiber. Couple this experiment to independent vertex selections for a row list and a column list. Independently include each vertex in each list with probability q=1/16. On a physical pair there are four flags. The probability at least one is set is 1−(1−q)⁴≤1/4. Declare the pair successful whenever any flag is set and top up its success probability to 1/4 on the all-zero flag outcome. On failure choose the physical pair uniformly among 00, 01, 10. Independently repeating this construction preserves the uniform physical input law and the independent flag law. Both lists, restricted to E, lie in pinned coordinates.

Given this coupling, sample U from its conditional law given v only. On the union of the selected lists the bits are independent fair, even after fixing the remaining U bits. The residual has no quadratic edges inside E. The full quadratic polar matrix on the union therefore contains the row-by-column submatrix of the static polar. This remains true when the lists overlap. The absolute uniform mean of a quadratic sign is either zero or 2 to the power minus half its polar rank, by squaring the mean and averaging over translations. Thus the conditional bound is at most 2 to the power minus half the submatrix rank. We can drop the label indicator after this nonnegative bound has been obtained.

For any matrix of rank r, start with r independent rows. The number t retained from them is binomial (r,q). For those retained rows choose t independent columns. The independent column flags retain a binomial (t,q) number of these columns. The sampled submatrix has at least that rank. Averaging twice gives

    E[2^(−rank(sample)/2)] ≤ (1−q²(1−1/√2))ʳ ≤ (1023/1024)ʳ.

This proves the bound with a rational constant used by the solver. If the bound is ≤τ, record zero for this label and charge the bound as its error.

## How a low-rank fixed quadratic is evaluated

Otherwise r=O(1+log(1/τ)). Deleting a row and column costs at most two in rank, so the full polar rank R≤r+2(c+1) also has this bound. Expand (−1)^Q in normalized Walsh characters. Its support is an affine translate of the polar row space, with 2ᴿ characters. Indeed, translation by any radical vector d requires a nonzero coefficient at w to satisfy w·d=Q(d)+Q(0). These equations are consistent since the right side is linear on the radical. Squaring the Walsh coefficient shows that on this affine space its magnitude is 2^(−R/2). Gaussian elimination finds one origin and a basis, and ordinary quadratic Gauss elimination gives the signed coefficients exactly.

For one frequency w, fix U on the cover to z. The residual readout becomes K(z,v)+U·H(z,v) with H zero on the cover. Expand the cover indicator in characters λ supported on C. The contribution for w is

    Σ_{λ⊆C} E_{a,z} [(−1)^(λ·z+K(z,g(a))) 1{g(a)=g(b)} 1{η(g(a))=s}],
    b = a + w + λ + H(z,g(a)).

The average is over uniform a and z. Each equality indicator is exactly a sign average obtained by taking a dot product of its mismatch with fresh independent uniform bits. The first dot product has degree at most seven since H after substitution has degree at most three. The second has degree at most three. Every evaluation of this sign costs polynomial time. Viola's fixed-degree generator therefore estimates each uniform sign mean deterministically in time polynomial in L and the inverse target error. Use error τ/2^(c+R) for each term; there are 2ᶜ terms per frequency and the sum of the absolute Walsh coefficients is at most 2ᴿ. This gives the required error τ for the label. [Viola, Theorem 2](https://www.cs.columbia.edu/~viola/papers/d.pdf)

If the residual is empty, every frequency contribution is the shift-and-label probability above. A two-state path count augmented by the current h-bit label computes it exactly in O(m 2ʰ) updates with O(m)-bit weights. No generator is needed on this branch. In general 2ʰ is polynomial in L and 2ᶜ and 2ᴿ are polynomial in 2ʰ/δ. Summing the budgets and converting the sign to P proves the theorem. The default sign tolerance 1/8 gives a probability interval of width at most 1/8, enough to distinguish the two promised cases. The constants in the general deterministic evaluation can be very large.

## Exact answer to the earlier counterexample

Give two adjacent guards the same matching of k remote pairs and no other readout. The active label is Vₚ+Vₚ₊₁=aₚ₊₁(aₚ+aₚ₊₂), which is one with probability 1/4. Suppose the 2k matching endpoints are interior path sites at pairwise distance at least three, with their path neighbors disjoint from the three inputs of this label. For any subset of those endpoints, flipping it preserves g(a) precisely when every path neighbor of a flipped site is zero. These neighborhoods are disjoint. The character identity above then gives joint character means which factor over endpoints and factor from the label. By Fourier inversion the endpoint frequencies are independent Bernoulli(3/8) bits, independent of the label. Each matched product has sign mean 1−2(3/8)²=23/32. Hence

    Pₖ = (1−(23/32)ᵏ)/8.

The earlier argument gave only P≤1/4. This formula approaches 1/8 from below. The general theorem covers the same two guards for arbitrary matching placement; the closed form uses the stated separation.

## Reproduction and the remaining question

Run the following from this directory with Python 3.

    python shared_guard_forms_checks.py
    python multiple_zero_guards_checks.py

The new checks compare 48 small readouts with complete, independently transformed fibers, exercise all 128 sign spectra on three variables, check 64 four-vertex polar matrices, and compare four relabelled gates and complement cases with statevector simulation. A one-template test recovers a decomposition for 37 linearly independent perturbed rows. Gate inputs for separated matchings give the exact formula at k=2, 8 and 64. With 32 guards controlling 72 pairs each, a separate three-parity calculation verifies P=130561/1048576. A decoded 5,000-vertex scrambled-path quadratic gives a certified interval inside [0.12122,0.12878]. A separate 500-tile residual coupled to a dense background gives an interval inside [0.47995,0.52005]. Neither large run enumerates the general degree-seven generator. [Solver](shared_guard_forms.py) · [Checks](shared_guard_forms_checks.py)

The next open step in this argument is discovery when the unknown template dimension grows as log L and every row has a fixed number of errors. The recovery radius can then grow to order D log L, while the residual-switch proof needs a fixed cap for its polynomial bound. A supplied decomposition with fixed residual cap already suffices. Recovering such a decomposition, or evaluating the larger residual at polynomial cost, would remove this remaining distinction. The theorem concerns the stated path phase and readout layout. General bounded-error quantum circuits remain outside its scope.
