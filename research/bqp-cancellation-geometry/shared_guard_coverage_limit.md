# A coverage limit for the shared-form theorem

The [shared-form algorithm](shared_guard_forms_proof.md) uses a dictionary of quadratic patterns. At gate-list length L it can sum over all labels if the dictionary has O(log L) generators and each guard has at most a fixed number D of residual pairs. Could this condition hold for every *promised* readout after all? The following construction rules that out, even if an optimal dictionary is supplied for free.

## Proposition

For every integer t≥1 there is a gate list of length O(t²) in the project's path layout with acceptance probability at most 1/4. For every D<t, any representation of its guard rows by shared quadratic forms and at most D residual non-loop pairs per row needs at least t shared forms. Complementing the output gives the same lower bound on a promised YES instance.

**Construction.** Use the path with edges p=0,…,m−1 for m=t²+2. Its vertex frequencies are U₀,…,Uₘ. Partition the t² interior sites 1,…,t² into t blocks B₁,…,Bₜ of size t. For each p=1,…,t, give interior guard p the row

    Qₚ(U) = U₀ Σ_{j∈Bₚ} Uⱼ.

Other rows vanish. Use the existing gate layout for J=Σₚ(1+Vₚ)Qₚ(U). The path takes O(t²) constant-degree monomials and the entire readout takes O(t²) more. Compiling each monomial with a constant number of gates gives the length bound.

**Lower bound.** Each of the t nonzero rows contains t pairs, and no pair occurs in two rows. The binary sum of any s distinct rows therefore has exactly st pairs. Change at most D pairs in each of the s rows. The sum changes in at most sD positions and still has at least s(t−D)>0 pairs. Consequently the perturbed t rows remain linearly independent for every choice of corrections. They cannot lie in a dictionary span of dimension less than t. Since log L=O(log t), the gap exceeds every fixed logarithmic budget as t grows. The same argument works with arbitrary residual loops by projecting onto non-loop coefficients.

This lower bound survives the chart choices of the project's gate reader. Reversing the path only permutes labels. Every nonempty guard is internal and every leaf in a block is a shared axis of neighboring path triples, so these roles are fixed. Interchanging the left endpoint with the first private axis would place two private axes in each guarded cubic readout term. Such a chart fails the exact readout check. The ambiguous right endpoint is unused. The claim concerns direct representations of these gates in the supported layout.

**Decision.** The readout J has a common factor U₀, so Pr[J=1]≤Pr[U₀=1]. In the squared Walsh law of the path phase, E[(−1)^U₀] equals the probability, for uniform a, that flipping a₀ preserves every adjacent product gₚ(a)=aₚaₚ₊₁. This is the shift identity obtained by summing the vertex Fourier characters. Only g₀ can change, and it is preserved exactly when a₁=0. Hence E[(−1)^U₀]=1/2 and Pr[U₀=1]=1/4. The complemented readout has probability at least 3/4. A single frequency marginal thus certifies both promises regardless of how large the dictionary would be.

## Implication for the broader proof

This disproves universal coverage by the shared-form sufficient condition, including its version with an unspecified optimal dictionary. It gives no lower bound for other algorithms, for an equivalent re-encoding of the decision problem, or for the project's combined solver. In fact, the endpoint calculation explicitly decides these examples.

For a claim spanning all bounded-error quantum computations, a sufficient milestone would be a uniform deterministic polynomial-time algorithm for arbitrary promised quantum-circuit acceptance. A uniform, promise-preserving polynomial-time reduction to an already solved class would also suffice. Either approach needs one polynomial bound on the entire computation, including discovery and conversion. Listing additional families with separate bounds does not supply that statement. [Watrous, *Quantum Computational Complexity*, section on BQP](https://cs.uwaterloo.ca/~watrous/Papers/QuantumComputationalComplexity.pdf)

There is an additional diagnostic for a proposed reduction into this specific path model. The project already has a polynomial-time randomized sampler for this first-phase distribution and hence a bounded-error randomized decision algorithm for any efficiently evaluated readout under the usual gap. A uniform deterministic reduction from general promised quantum-circuit acceptance to these readouts would therefore already give a randomized classical simulation of bounded-error quantum decision. Transferring a general circuit into this layout is itself a substantive open step. [Path sampling argument](multiple_zero_guards_proof.md)
