# One output identity, and a polynomial test for an unknown conservation law

## The quantity every route must compute

Write a circuit as U=BA, cut between two primitive gates. Let ρ be its input state and Z the measured wire's Pauli Z. The same scalar at every cut gives the acceptance probability:

$$p=\frac{1-\operatorname{Tr}[(A\rho A^\dagger)(B^\dagger Z B)]}{2}.$$

This is the Born rule and cyclicity of trace. The [project inventory](tool_inventory.md) already identified the common sign 1−2p. The cut identity specifies which two objects can be calculated independently and how to combine them. When the cut is coherent, their off-diagonal matrix entries can contribute.

| Project route | What it does to the identity |
|---|---|
| Statevector, tensor contractions, signed path sums | Expand the trace in basis states or path labels and perform the sums in different orders, retaining their normalization. |
| Pauli propagation, symbolic observables | Expand the backward operator in a basis in which many coefficients may vanish or combine. |
| Parity sectors, Fourier marginals, guarded forms | In a verified layout, split the expectation into sectors and evaluate or bound their unnormalized contributions. |
| Conserved distributions | Represent the forward state by an operator determining it, and transport that operator through the gates. |

A formula valid on every input does not provide a uniform polynomial bound on the cost of evaluating its trace. Below are a discovery theorem, an exact evaluation rule, and an explicit obstruction to one expansion of the formula.

## Discovering the quantity directly from the gates

A *charge* here means a Hermitian observable Q with UQU†=Q. Its expectation on any input is preserved. Its Pauli weight along a circuit is the maximum number of occupied wires in any nonzero Pauli term at any primitive-gate boundary. This refers to the **sum** after cancellation.

**Theorem 1.** Fix w≥1. For an explicitly supplied circuit over the project's H, X, CX and CCX gates, deterministic polynomial time suffices to recover a basis for **all sums of one-wire X, Y and Z operators** that are conserved by the whole circuit and whose intermediate Pauli weight never exceeds w. The coefficients and the local axes are unknown. Identity can be added freely.

Start with 3n independent candidates. Retain both the initial expression and its current conjugate for every basis vector. Conjugate by the next gate using the exact rational Pauli transition already used by Round 75. For every resulting word heavier than w, impose one linear equation requiring its coefficient to vanish. Take the joint kernel by Gaussian elimination, making the same basis changes on the initial and transported expressions. This allows the heavy coefficients of different candidate terms to cancel. After the final gate impose equality between the transported and initial expressions, again coefficient by coefficient.

Induction shows that after each gate the remaining columns span exactly the combinations that stayed within the weight bound so far. The last equations are precisely conservation. The implementation handles Y by using real words XˣZᶻ with an extra factor i in the odd transpose-parity sector. Real orthogonal conjugation preserves those two sectors.

There are at most Σⱼ₌₀ʷ 3ʲ binom(n,j) retained words. One three-wire gate can add at most three sites and a constant number of terms per input word. There are at most 3n columns. For bit complexity, imagine projecting each of the original columns to weight w after each step and recording every discarded coefficient as a homogeneous equation. These projected matrices have dyadic entries with O(L+log n) bits for L gates: projection is nonexpansive in the orthonormal Pauli basis, and each exact local conjugation adds at most a constant to the denominator exponent. The incremental kernel computation uses free-coordinate bases in the original 3n unknowns. Its coefficients are ratios of polynomial-size minors of this same linear system. The transported columns are linear combinations of the projected ones, giving polynomial bit sizes throughout.

**A decision from a learned charge.** For a diagonal charge Σ cᵢZᵢ with cₒ≠0, compute its input expectation μ. If the other wires contribute at most R=Σᵢ≠ₒ |cᵢ| in absolute value, the final expectation z of the measured Z must satisfy |μ−cₒz|≤R. Convert this into an interval for p=(1−z)/2. The executable learns a diagonal basis after an initial product Hadamard layer, computes μ from that preparation, and intersects the basis-vector bounds. Some circuits have conserved quantities that give no decision by this test.

For example, take the reversible permutation that exchanges (1,1,0) with (0,0,1), leaving all other triples fixed, then swap the first two wires. Ordinary Hamming weight changes. At w=2 the discovered traceless one-site charge space has dimension one and is spanned by Z₀+Z₁+2Z₂. Equivalently the classical quantity x₀+x₁+2x₂ is preserved. Prepare the first two wires in |+⟩ and the third in |0⟩. The input expectation is 2, and the other two wires can contribute at most 2, so p₂≤1/2: this certifies NO on the promise. The exact probability is 1/4, independently checked from the gates.

## Evaluating the trace by meeting in the middle

**Theorem 2.** Fix w. Start from a computational basis input. Set $K=\sum_i(-1)^{x_i}Z_i$, where x is the input string. The input is the unique top eigenstate of K. Alternatively, the [verified independent AND preparation](conserved_weight_proof.md) yields a mixed data state with K=Σᵢ Zᵢ once the untouched helpers are traced out. In both cases the state is proportional to exp(βK), allowing β→∞ for the pure input. For the mixed input β=(log 3)/2, so the single-site polarization tanh β is 1/2. The pure input has polarization 1.

Propagate K forward and the measured Z backward with exact Pauli algebra. Search all cuts. A cut qualifies when both transports up to the cut have stayed within weight w, and the forward K there is a sum of unit one-site axes, one per active wire. Verify the latter by collecting local X and Z coefficients and checking the squared length of each pair is one. All the circuits and input states here are real. A one-site Y term in this transported K is therefore absent.

Functional calculus gives the forward state at such a cut exactly: it is a product with Bloch vector tanh(β) times each local axis. For every word of the backward operator, multiply its one-wire expectations in that product and then sum with its Pauli coefficient. This is the trace above. The entire search and the evaluation take polynomial time for fixed w by the same word and bit bounds. If any cut satisfies the stated conditions, the scan reaches a qualifying cut and returns its exact value. With w equal to the active wire count the initial cut always works, giving a single exact algorithm for arbitrary supported circuits with an exponential worst-case expansion.

This also recovers the earlier Hamming-weight theorem. At boundaries of its verified constant-size conservative blocks, K=Σ Zᵢ is unchanged. Within a block of b gates only its at most 3b touched wires can enter an interaction. Thus a fixed weight bound suffices, even without finding the old block partition.

**Gate checks.** On the original 60-wire witness the learner found Σ Zᵢ as the unique traceless one-site charge within w=2 on the twenty data wires of the mixing circuit. The cut evaluator gave p=1/4. A second test changes the local axes of that circuit: apply H on data sites congruent to 1 modulo 4 and X on sites congruent to 2 modulo 4, and conjugate each controlled swap by the corresponding local basis changes. A final Toffoli has controls 1 and 3 and target 2. The learner again finds a one-dimensional space on the mixing stage, now with X on the first set of sites and negative Z on the second. This example uses a known change of basis in its construction; the algorithms receive only gates.

On this 785-gate circuit the forward state and backward observable meet after gate 784. At the cut, the two controls have Z-basis probabilities 1/2 and 1/4, and the target has probability 3/4, independently. The last gate therefore gives (7/8)(3/4)+(1/8)(1/4)=11/16, a promised YES. The old classical weight checker declines this gate list. Backward propagation alone exceeds weight three and the terminal transported charge has nonlocal terms. This example demonstrates the benefit of combining the two sides under the stated representation budget; it was not benchmarked as a new miss of the full archived portfolio.

## Why the universal formula still needs other representations

For any m≥1 prepare independent fair bits r,s and a₁,…,aₘ by Hadamards. Compute f=r AND s, and copy it to m initially zero bits bⱼ. Start target t at zero. For each j apply CCX(aⱼ,bⱼ,t). Conditional on f=0 the target stays zero. Conditional on f=1 it is the parity of m fair bits. Thus **p=1/8 for all m**. Every switch can fire on populated inputs. There are 3m+3 gates.

For a bank of k such Toffolis, conjugation sends Zₜ to

$$Z_t\prod_{j=1}^k \frac{I+Z_{a_j}+Z_{b_j}-Z_{a_j}Z_{b_j}}{2}.$$

The pairs of control wires are disjoint as operators. Hence the expansion has exactly 4ᵏ distinct nonzero words despite the prepared copies being perfectly correlated. After k switches, the forward pure-input K contains this entire contribution from Zₜ, untouched by preparation. Its other initial summands commuted with Xₜ before the switches and still do, since every switch commutes with Xₜ. They cannot cancel any of these terms, which anticommute with Xₜ. From the output side the remaining m−k switches give 4ᵐ⁻ᵏ words. At any cut inside the bank at least one side therefore has at least 4^ceil(m/2) terms. For an earlier cut backward propagation already traverses the full bank. The special independent-AND product parser does not fit this preparation.

This is an exponential lower bound for **explicit word-by-word transport of these two operators**, even if every possible meeting cut is allowed. The conserved flag gives an inexpensive alternative inside the same trace identity. The archived Round 69 forced-sector solver certified NO on the 80-switch instance. Exploiting preparation support or keeping the displayed product factored can change the cost completely.

## Reproduction and context

Run the following from the research directory; the independent matrix checks use SymPy.

    OPENBLAS_NUM_THREADS=1 python transported_charge_checks.py
    OPENBLAS_NUM_THREADS=1 python conserved_weight_checks.py check

Eight comparisons against exact full matrices checked the dimension and basis of the recovered invariant space, including Y axes. Forty unrestricted small circuit inputs and eight small changed-basis circuits matched independent statevectors. Tests also check the exact expansion counts for m through 5, the unequal-weight example and both larger demonstrations. [Gate algorithms](transported_charge.py) · [Checks and circuit generators](transported_charge_checks.py)

Pauli propagation is an established technique, and linear-algebraic recovery of operators from stationarity has precedents. The claims here concern exact discovery from the supplied gate list within a specified trajectory class, and the two-sided decision rule for this project. [Pauli propagation overview](https://pennylane.ai/demos/tutorial_classical_expval_estimation) · [Bairey, Arad and Lindner, *Learning a Local Hamiltonian from Local Measurements*](https://doi.org/10.1103/PhysRevLett.122.020504)
