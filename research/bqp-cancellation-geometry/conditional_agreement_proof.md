# Finding when two computations must agree

The [previous comparison circuits](late_readout_proof.md) compute two bits A and B on the same input and measure their XOR. Both 10- and 12-bit examples and their complements were unresolved. The new gate pass discovers two necessary equations for disagreement in each example. It returns an acceptance interval of [0, 1/4], or [3/4, 1] for the complement. Neither the positions of the top bits nor the meanings of the two computations are inputs to the solver.

## A polynomial-time certificate

Start with distinct Hadamards on zero bits and a classical reversible circuit of X, CX and CCX gates. Denote its measured bit by f. Absorb the maximal initial permutation acting wholly on the fair register. The resulting register is jointly uniform. The coordinates in a certificate refer to that point. Then take the measured bit's backward classical gate cone.

Replay the gates symbolically. Represent each wire as an XOR of a constant, seed variables and symbols for products. To multiply two expressions, handle zero, one, equal factors and complementary factors directly. Otherwise reuse or create a symbol indexed by the unordered pair of operand expressions. Identical products therefore have the same symbol within one replay. Never expand a product into monomials. This representation can miss identities between differently written expressions. Every equality that it reports holds on every assignment, by induction on the gates.

In the unrestricted replay, collect each nonconstant affine form appearing as a Toffoli control. A complemented control supplies the same pair of complementary conditions. For every collected nonzero linear part h and both values v, eliminate one seed using h = v and replay the circuit. If the measured bit reduces to a constant b, an input with output 1−b must satisfy h = 1−v. Keep separate systems of necessary equations for output zero and output one. This tests individual conditions even when the total number of joint guard patterns is exponential.

**Theorem.** Let S₀ and S₁ be the affine solution sets obtained this way and μ their mass under the uniform register. Then

    1 − μ(S₀) ≤ Pr[f = 1] ≤ μ(S₁).

The pointwise implication above proves the bounds. A consistent system of rank r has mass 2^(−r) by Gaussian elimination. An inconsistent system has mass zero. The tests may share inputs or be linearly dependent. A single necessary nonconstant equation bounds the corresponding outcome by 1/2 and thus excludes one side of a 1/3 versus 2/3 promise. Two independent equations bound that outcome by 1/4 even without the promise.

For L gates there are at most 2L collected linear parts and at most 1+4L replays. Each replay visits at most L gates and interns at most L product symbols. Each operand mask and equation has O(L) bits after compacting the wire labels. Storing all the product keys and the affine bases takes polynomial space. The O(L²) gate visits, dictionary operations on polynomial-size keys, and binary elimination take deterministic polynomial bit work (even a linear scan of stored product keys suffices). This bound covers discovering the conditions and verifying them. The gate pass can be called independently; the integrated solver also tries it when its previous live-average routes abstain.

Earlier [branch disagreement](aligned_branch_proof.md) used an alignment between Fourier distributions, and the [previous live-average route](late_readout_proof.md) used exact remaining functions or separately priced marginals. This certificate instead derives necessary equations on the fair register from whole-output identities under gate conditions. With a later interfering Hadamard it declines.

## An all-size class with arbitrary earlier computations

Suppose two bits u and v hold arbitrary earlier computations. Give them a sequence of common updates of the form

    u ← u XOR g(u XOR z),     v ← v XOR g(v XOR z).

Here g is a common selector and z a common replacement. If g = 1, both new values simplify to z regardless of their earlier expressions. Subsequent matched updates preserve symbolic equality whenever they use identical selector and replacement expressions in the two copies. For two copies with private scratch, CX into fresh targets and CCX implement the displayed update. More generally, the local gate algebra only needs to reproduce these cancellations in each restricted replay. The earlier computations can have arbitrary degree.

Suppose candidate stages have affine selectors whose linear parts have rank r. Assume the shared expressions are identically represented as above on each tested restriction, the selectors are collected in the first replay, and the observable is the final difference or its complement. Disagreement requires every candidate selector to be zero. The procedure therefore bounds its mass by 2^(−r), or zero when the required affine values conflict. There is no need to reconstruct a comparator or enumerate the possible earlier states. A check uses seven dense, overlapping affine selectors of rank three, with offsets and a shared replacement bit. It recovers the sharp upper bound 1/8. Adding a contradictory necessary equation gives the exact answer zero.

In the comparison example the registers scan from least to most significant. At position i the selector is xᵢ XOR yᵢ, and the replacement is yᵢ. Arbitrarily permuting the low m−2 bits of y leaves the two top stages common. Selecting either top stage makes the two running answers identical, and all more significant stages preserve equality. The symbolic replay proves this using just the CX gates and the controlled toggle. The two necessary equations are xᵢ = yᵢ for i = m−2 and m−1. They concern disjoint fair pairs and have rank two. This holds at every word size in the construction and for every reversible middle circuit acting on the low bits of y. The initial scramble may be any reversible permutation of the joint fair register.

| Word width | Earlier integrated entry | Current integrated entry | Independently known acceptance, unflipped |
|---|---|---|---|
| 10 | Unresolved in both polarities | NO and YES | 8405/131072 |
| 12 | Unresolved in both polarities | NO and YES | 19275/262144 |

The gate pass recovered the actual two equations on word widths 5, 10, 12, 32, 64 and 128. These checks illustrate the rank proof; the all-size claim comes from the update identity.

## Two boundaries of the result

**Some rare events impose no affine equation.** On n ≥ 5 independent fair bits, consider acceptance on Hamming weight at most one. Its probability is (n+1)/2^n ≤ 1/4. Its support contains zero and every unit vector, so its affine hull is the whole space. Its complement also spans the space, since it contains strictly more than half the inputs. No affine hyperplane restriction can force either output. This rules out universal coverage by the necessary-equation argument even if every input parity could be tried. It is a limit on this pass. A direct counter with states zero, one and at least two handles the family.

**The comparison family has an additional statistical bound.** Even if the permutation changes all bits of y, the unflipped disagreement probability is at most 1/2, which still excludes promised YES. In fact, if the permutation fixes the top r bits, split y into blocks of size s = 2^(m−r). For a fixed y, exactly |π(y)−y| of the 2^m uniform thresholds x distinguish the two keys. Within each block let c be its midpoint. The mean displacement is at most the mean of |π(y)−c| + |y−c|, at most s/2 because π preserves the uniform block. Dividing by 2^m gives the sharper 2^(−r−1) bound. When s ≥ 2, flipping the highest free bit attains equality. This argument assumes a common independent uniform threshold and a permutation within blocks. The implemented gate pass uses the affine conditions it can verify and does not infer the threshold representation in general.

## Reproduction

Run `python conditional_agreement_checks.py` and `python late_readout_checks.py --portfolio` in this directory. The checks compare 180 random gate lists to an independent statevector result, verify every reported equation on every seed assignment in those small circuits, exercise dependent and inconsistent constraints, and reproduce the earlier and current portfolio results. [Implementation](conditional_agreement.py) · [Checks](conditional_agreement_checks.py)

The [shared-threshold recognition theorem and reduction](shared_threshold_proof.md) implement the independent-word test, sharpen the protected-high-bit bound, and show how arbitrary quantum source circuits enter when key preparation is unrestricted.
