# Which global measurements can change a promised decision?

Research note · 11 December 2026 · [Prior squared-count investigation](parity_moment_proof.md)

**Main finding.** A sharp test identifies every individually indispensable Pauli expectation of a centered suffix. Individually dispensable terms can be essential together. For an anticommuting expansion there is a minimum-size rule, including against deterministic adaptive queries. For arbitrary gates, finding the unique sufficient Pauli can already encode the original decision problem, even when there are only two candidate parities.

## 1. The boundary question

Fix a cut of a circuit. Leave the already used wires in an arbitrary density matrix ρ, with all fresh wires in zero. For the suffix V and output o, let

    F = ⟨0_fresh| V† Z_o V |0_fresh⟩,    μ = Tr(Fρ) = 1−2p.

F is a Hermitian contraction. NO means μ ≥ γ and YES means μ ≤ −γ, with γ=1/3. An individual question asks for the exact mean of one Hermitian Pauli string, possibly touching every wire. A set is sufficient if two boundary states with identical answers cannot have opposite promised labels. Unpromised states need no label. This definition allows arbitrary postprocessing.

The universal boundary test is stronger than solving one known preparation. The solver reads both halves of the actual circuit. The necessity results in sections 2–5 concern information at a fixed boundary. Section 6 separately addresses the cost of reading the gates.

## 2. One term versus a whole set

Write F=Σ a_P P in the orthogonal Hermitian Pauli basis, with a_P=Tr(PF)/D in dimension D. First assume a_I=0.

**Individual criterion.** A single term P is indispensable with all other Pauli expectations fixed exactly when |a_P| ≥ γ. If it is smaller, changing its mean changes μ by at most 2|a_P|, below the distance between the promise regions. Conversely the states (I±P)/D agree on every other Pauli and give opposite means ±a_P. They are valid density matrices. At most nine terms can pass the test since Σ a_P²=Tr(F²)/D ≤1. For real H/X/CX/CCX circuits the coefficients are dyadic, so equality at 1/3 is impossible and the bound is eight.

This does not license discarding all smaller terms. For example F=(Z₁+Z₂+Z₃+Z₄)/4 has no individually indispensable term. All zeros and all ones give opposite deterministic answers. A uniformly selected output bit implements this example.

**A general joint test.** For a proposed fixed set S, include identity in its real span W. If some B in W satisfies ||F−B||_op < γ, the sign of Tr(Bρ) decides the promise. The strict inequality is essential. If a Pauli R satisfies RFR=−F, this test is also necessary.

To see necessity, let δ be the distance to W in operator norm. For δ>0 the dual norm formula gives a Hermitian H orthogonal to W, of trace norm one, with Tr(FH)=δ. This follows by separating the open radius-δ ball about F from W and normalizing the separating functional in the dual trace norm. Replace H by (H−RHR)/2. Its value is unchanged, and orthogonality holds because conjugation by R preserves every Pauli line. Its trace norm remains one by optimality. The positive and negative parts have trace 1/2 and are exchanged by R. Twice these parts give states agreeing on S with respective signed means δ and −δ. Thus δ ≥ γ precludes any winner rule based solely on S. This characterization alone has no polynomial cost guarantee.

## 3. Sharp efficient selection for anticommuting terms

Suppose F is centered and its distinct nonzero Pauli terms anticommute pairwise. For any real c, (Σ c_i P_i)² = (Σ c_i²)I. Hence the vector of their means has Euclidean norm at most one. Every vector x in this ball occurs, using the state (I+Σ x_i P_i)/D. All other nonidentity Pauli means in this state vanish.

For retained indices S let τ² be the sum of squares of the omitted coefficients. Then

    S suffices for every promised boundary state  ⇔  τ² < 1/9.

The omitted operator has norm τ. For necessity, when τ≥1/3 take the two states just described with vectors ±a_omitted/τ, zero on S. They agree on every retained question and give signed means ±τ. Sort the coefficients by absolute size. Keep the fewest leading coefficients that make the remaining energy strictly less than 1/9. This gives a minimum count. It need not give a unique minimizing set.

Even a deterministic adaptive selector allowed to query arbitrary Pauli strings cannot improve this worst-case count in the boundary model. Follow answers zero on every nonidentity and one on identity. With fewer queries, the still unasked coefficients have norm at least γ. The same two states realize the whole transcript and require opposite decisions. A query outside the displayed support does not help on this transcript.

After obtaining the actual retained means x_i, the **sharp interval** for the signed answer is

    Σ_retained a_i x_i  ±  τ sqrt(1−Σ_retained x_i²).

Cauchy–Schwarz gives containment and the ball construction attains both endpoints. The code compares squared rational quantities to the promise endpoints and rounds interval endpoints outward. It does not infer a label inside the gap.

The single-term rule in section 2 applies even to commuting terms. The anticommuting rule cannot be used on commuting terms. The additional isolated_choice test handles a single indispensable term with sum of absolute remaining coefficients below γ.

## 4. How the program discovers a cut and an actual answer

The program pulls Z_o backward in the real X^x Z^z basis with the project's local rotations. Real symmetric signs contain only Hermitian words. At first use it contracts the corresponding fresh zero input. Equal words merge. At each reached cut it tries the anticommuting test, then computes only the selected expectations through the prefix. Gates disjoint from every current term are skipped. A second, optional pass permits exact evaluation with no omissions. The general joint test in section 2 is analytical. The implementation does not run a large matrix optimizer.

With suffix and prefix caps B and C, the sweep reaches at most L+1 cuts per pass. A primitive gate gives a constant expansion per retained word. Each reached cut costs at most O(B²) commutation tests, sorting and at most B prefix evaluations of at most L gates on at most C retained terms. Merging, failed attempts and exact dyadic arithmetic all cost polynomially many bit operations in L, active wire count, B and C. Compaction occurs first. Polynomial caps give polynomial runtime with possible abstention. The test must first expose the suffix terms. Saving prefix queries does not imply every suffix can be exposed cheaply.

**Previous misses.** The always-active 139/140-gate examples from the earlier count test yield probabilities 0 and 1. The new code follows a single joint parity through the controlled exchanges. At most four suffix terms were retained at any cut in these tests and the larger 1,063/1,064-gate controls. These are exact parity reductions, distinct from the pruning test below.

### A genuinely inexact decision

The generator uses an r-wire code with parity P=Z₀…Z_(r−1), a disjoint source output s and m−1 extra wires, with m a power of two at least four. Define on the source and extras

    Q₀ = Z_s,     Q_j = X_s Z₁…Z_(j−1) X_j    for 1 ≤ j < m.

At the data cut the suffix sign is

    F = P/2 + Σ_j X₀ Q_j /(2m).

The X₀ acts on the code. All m+1 terms anticommute. A fair address chooses P half the time and one of the other words uniformly otherwise. A flag opened and closed by H tests the selected word by controlled flips and signs. H–CCX–H realizes the controlled signs with two controls. The address and conjunction scratch remain present, so orthogonal labels give the stated average on arbitrary coherent data. In the automatically selected cut the flag has already been opened, adding a common X_flag factor with expectation one. No cut or code mask is given to the solver.

The sum of omitted magnitudes is 1/2, which fails the simple absolute-sum bound. Their joint norm is 1/(2√m), strictly less than 1/3. P is individually indispensable and alone suffices. At fixed m the count of terms stays bounded as r grows. More generally the address has 1+log₂ m bits. Finished address ladders are contracted when the sweep crosses their first use. At most one ladder of log₂ m bits is partly present. For fixed address and live ladder labels the controlled word on flag and data has a single Pauli image of the flag X. Expanding the diagonal controls costs at most (2m²)² terms by expanding each label projector separately. Clifford basis changes and fresh contractions preserve a polynomial bound. This is an intentionally loose bound.

The code's first bit starts in |0⟩ with probability 7/8 and |+⟩ with probability 1/8, using a controlled swap with three fair controls combined by AND. The other code bits are fair in the plus state and control CNOTs onto the first. An optional flip f on the first bit sets ⟨P⟩=(−1)^f 7/8 and leaves ⟨X₀⟩=1/8. In the computational basis every proper subset of the code has the same distribution under both flips. The extras form a GHZ state, so each Q_j with j>0 has zero mean. The exact acceptance is

    p = [1 − (−1)^f 7/16 − (1−2p_source)/(16m)] / 2.

The source may be an arbitrary quantum circuit. Its probability genuinely changes p. It cannot reverse the label. The retained query never needs to simulate the source. For the actual inputs both labels are promised even at m=4, since |μ| ≥ 7/16−1/64 > 1/3. The program's interval uses only the retained expectation and the joint error theorem, without assuming this preparation formula.

A test source XORs t disjoint two-bit ANDs into one bit after fair preparation. Continuing the full exact Pauli sweep without pruning would expose 4^t terms just before those Toffolis, counting the constant. This is a statement about that expansion. The generator's test source also has a direct product formula. The checks explicitly counted through t=5. The t=32 case used the proof and the pruned algorithm.

## 5. A limit even with full knowledge of the suffix

Use a free accumulator z and t pairs of boundary bits. Apply t Toffolis to read z XOR Σ x_i y_i over the binary field. The sign F is traceless and conjugation by X_z negates it. Each two-bit sign has four Pauli coefficients of absolute value 1/2, so F has N=4^t equal-magnitude terms. At least 8N/9 terms are necessary for a fixed Pauli summary. Indeed omitting M terms gives normalized squared Hilbert–Schmidt error at least M/N for any linear estimator on the retained span. Operator norm dominates that normalized norm. Apply section 2, which also excludes nonlinear postprocessing of an inadequate fixed summary. More precisely M/N must be strictly below 1/9.

An adaptive lower bound follows without norm duality. Follow the all-zero nonidentity transcript for at most 2^t questions, t≥2. Let T be the queried part of F, with q distinct queried support terms, and put R=F−T. Since ||R|| ≤ 1+q/2^t ≤ 2, the states (I±R/2)/D are positive, normalized and agree on every answer. Their signed means are ±(1−q/4^t)/2, of magnitude at least 3/8. The checks verify examples for t=2 through 5. The states are diagonal. The lower bound is on individual Pauli means at this boundary. The single nonlinear parity of products itself describes the answer succinctly.

## 6. The cost of identifying the right term from arbitrary gates

Take any promised source of acceptance p. Compute the majority of three independent copies with three Toffolis XORing the pairwise products. Its probability q=3p²−2p³ is at most 7/27 for NO and at least 20/27 for YES. On two disjoint free registers let P and Q be their respective Z parities. Use the majority bit to select P when one and Q when zero, writing the chosen parity into a fresh output. All labels and source work are retained. The compressed sign is exactly

    F = q P + (1−q) Q.

Both deterministic labels are possible regardless of the source by setting the parities equal. Exactly one Pauli is indispensable and that same one suffices. Its coefficient is at least 20/27, while the other coefficient is at most 7/27 < 1/3. Even if the solver is given the two candidate names and guaranteed this layout, identifying which single Pauli suffices decides the original source. With P's bit fixed to one and Q's to zero, acceptance equals q.

Thus a deterministic polynomial-time gate procedure that always finds the unique decisive Pauli on this family would already decide general promised quantum acceptance. This is a reduction, not a proof of impossibility. It isolates the cost of discovering which coefficient dominates. The reduced operator has only two terms even when computing those coefficients from the source gates is hard. The code checks sources of acceptance 1/4 and 3/4 with parity widths 1, 5 and 17.

## Reproduction and scope

Place decisive_paulis.py and decisive_paulis_checks.py in the research directory at dc9b618 (source revision `dc9b6189f7`, [snapshot](README.md)). Run `python decisive_paulis_checks.py`. The included log records the seeded comparisons. On 200 small random inputs 180 exact fallbacks succeeded, one used pruning and 19 abstained. All returned intervals contained the reference. These data do not establish typical coverage. The 779/780-gate cases have algebraic checks and small statevector controls, not 188-wire statevector comparisons.

Background includes [Wehner and Winter on anticommuting observables](https://arxiv.org/abs/0710.1185), [Watrous on quantum state discrimination](https://cs.uwaterloo.ca/~watrous/TQI/) and the project's [prefix interface](prefix_interface_proof.md) and [adaptive Pauli-query audit](induction_measure_proof.md). No novelty claim is made.

**Next proof question.** When the two candidate parities agree on the actual prefix, their unknown selector is irrelevant. Can the solver bound the probability of disagreement from the prefix gates cheaply enough to skip a hard selector while accounting for all such tests? When they always disagree the reduction above remains intact.
