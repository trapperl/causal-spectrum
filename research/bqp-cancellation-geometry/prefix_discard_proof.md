# What prefix probabilities certify about discarding gates

A deterministic polynomial-time rule can find and omit controlled gates with a certified total probability error strictly below 1/8. It can also abstain. There are three different claims here: a sound sufficient rule, an infinite-family lower bound for a stronger norm-based summary, and a reduction from arbitrary promised circuits to deciding whether a single specified deletion is safe.

The [reachable-readout method](reachable_readout_proof.md) tests exact agreement on an enclosure of the prefix support. The [boundary spectrum method](prefix_interface_proof.md) can bound operator-norm error uniformly over arbitrary boundary states and already proves a hardness result for uniform input dependence. The [exact sparse-state barrier](dual_width_barrier_proof.md) does not establish an approximation lower bound. Here both the error and the lower bound concern the actual prefix on the specified zero input.

## A computable positive rule and its budget

Scan the circuit backwards. For a candidate CX or CCX let r be the probability, immediately before the gate in the **original** circuit, that all its controls are one. Use the earlier gates in the backward causal cone of that test. Compress wire labels and use the existing capped exact statevector routine, adding a fresh conjunction wire for a pair of controls. An overflow leaves the gate in place.

* If the retained suffix consists of classical reversible gates, charge r for omitting the gate. Its pulled-back acceptance effect is diagonal. The diagonal changes only on the active-control event, by at most one there. This remains true for coherent or entangled prefixes.
* For an arbitrary retained suffix, charge at most min(1, 2√r), rounded upwards. On the pure full prefix state ψ the controlled flip U satisfies ‖(U−I)ψ‖ ≤ 2√r because U is the identity on the complementary control sector. The trace distance of the two pure states is at most that vector distance, and it bounds every later event probability. Purifying spectator wires gives the same conclusion for mixed live inputs. The code rounds the square-root bound upwards on a rational grid then caps it at one.

The classical charge can be unsafe with a later Hadamard. In a four-bit, two-iteration Grover search for the all-ones string, the first marked phase toggle has active mass 1/16. Deleting it changes the measured success probability from 3721/4096 to 121/256, an error of 1785/4096. The checks implement the toggle as a single CCX on a minus-state target and verify all three probabilities.

Omit a gate only if the sum including its charge stays strictly below 1/8. The two circuits compared in each step have exactly the original prefix and the same already-edited suffix. Thus the ordinary triangle inequality bounds the original-to-final difference by the sum of recorded charges. Correlated omissions are allowed. If the residual can be evaluated exactly within the cap, return its probability plus or minus the sum, clipped to [0,1]. Otherwise report [0,1] and retain the certified omissions separately. An exact residual estimate within 1/8 distinguishes the two original promise classes by testing against 1/2.

For L gates there are at most L prefix queries and one residual query, each with at most O(L) gates. With state cap B a gate processes at most B occupied basis labels and creates at most 2B candidate labels. Labels and the unnormalized integer weights have O(L) bits after compaction; the exact probabilities are dyadic with O(L) bits. The rounded coherent charges share a single denominator 1024(L+1). Causal scans, sorting, integer square roots and additions therefore take deterministic polynomial bit work for any fixed polynomial B. This is an opt-in analysis entry. It returns its residual gate list, the charges, and its decision interval.

**All-size example.** Toggle an output with each of t separate conjunctions of k = ceil(log₂(16t)) fair bits, constructed on disjoint scratch. Each final toggle has r = 2^(−k). The backward scan encounters them first with a classical suffix. Their total charge is at most 1/16. The cone for each control uses at most 2^k ≤ 32t basis states. After dropping the toggles the output is constant, possibly complemented, and both polarities are decided in polynomial time. Additional accepted edits to the now-irrelevant controls stay inside the strict global budget.

## An infinite family where activity and sparse norm checks fail

Prepare four independent maximally mixed m-qubit data registers by making Bell pairs with spectator wires. Perform two independent standard swap tests, one on each pair of registers. Each test prepares a plus flag, applies one controlled swap per matched pair of physical wires, and reads the flag after H. Measure the Boolean OR of the flags, optionally complemented. The circuit has O(m) gates and wires. [Standard mixed-state swap test](https://www.nature.com/articles/s41534-022-00578-4)

Writing S for whole-register exchange, the effect of flag zero on the two input registers is (I+S)/2. The normalized trace of S is 2^(−m), since exactly 2^m of the 4^m basis pairs coincide. Hence the exact OR probability is

    p = 1 − (1+2^(−m))²/4.

For m ≥ 3 the OR is promised YES and its complement is promised NO. At m = 3, p = 175/256. The formula provides a short exact decision for the whole family.

**Failure of the implemented activity rule.** Each Bell-preparation CX has active mass 1/2. In each swap test the joint computational-basis distribution of its flag and data is uniform during its reversible swap bank. Therefore each CX and CCX in the implementation of the controlled exchange has mass 1/2 and 1/4 respectively. Each final OR control has mass s = (1−2^(−m))/2, and the final two-control mass is s² > 1/8 for m ≥ 3. Thus even an oracle supplying exact masses cannot authorize a single omission by this rule. Its remaining exact cone contains the Bell preparations, which reach 2^(4m) populated basis labels. Every polynomial state cap eventually forces this particular decision procedure to abstain. This claim does not concern every project solver.

**Failure of prefix-weighted norm accuracy.** Consider the cut on the four data registers before the two tests, with the flags and output initialized and compressed out. The spectators never enter the suffix. The live state ρ is exactly maximally mixed and has full support. The true acceptance effect there is

    E = (3I − S₁ − S₂ − S₁S₂)/4.

Suppose a backward method represents this effect at that cut by F and certifies error through the prefix-weighted root-mean-square norm ‖E−F‖ρ = sqrt(Tr[ρ(E−F)†(E−F)]). This bounds the absolute expectation error by Cauchy–Schwarz. If every later gate replacement charges its local residual in this norm on its own exact prefix, the total of those charges must be at least ‖E−F‖ρ: pull each residual back to the cut and use the triangle inequality. Unitary pullback preserves these norms when the prefix state is transported with it. Taking a matrix element on initialized scratch can only reduce the norm, as follows by projecting the output vector onto that scratch state. Thus distributing the error across many later steps cannot evade the bound at a represented cut.

Put both left swap operands on one side and both right operands on the other. Allow F to be **any** sum of K products of an arbitrary operator on each side, even selected with full knowledge of ρ. This includes K Pauli words, permits unrestricted coefficients, and applies to a tensor representation with bond dimension K across this partition. Let D = 4^m and M = (D−1)². Then

    ‖E−F‖ρ ≥ sqrt(max(0, M−K)) / (4D).

To see this, use the Hermitian Pauli basis on each register, orthonormal for the normalized trace inner product. A swap is 2^(−m) times the sum of P ⊗ P over all D Pauli words, by multiplying the one-qubit exchange identities. Project each side's operator space onto pairs of Pauli words that are nonidentity on both of its registers. The identity and single-swap terms vanish. The coefficient matrix for the remaining term is −I_M/(4D). A sum of K products gives a matrix of rank at most K, also after projection. On at least M−K orthonormal null directions of that matrix the residual still has length 1/(4D) per direction. Sum their squared lengths. The coefficient Frobenius norm is exactly the prefix norm because ρ is maximally mixed. Complementing E only changes the sign of this projected matrix.

Consequently error strictly below 1/8 requires K > (D−1)² − D²/4, exponential in m. As an example, at width three it requires at least 2,946 products across the specified partition. This is a barrier even to the *best* such approximation, not a failure of a particular search heuristic.

There is nevertheless a zero-error discard for the **signed expectation** on this very prefix: every nonidentity Pauli has trace zero. Compute the identity coefficient using the exchange trace above, without listing the Pauli expansion. The large norm measures fluctuations which cancel in the mean. This distinguishes the obstruction from a lower bound on signed-error certificates, alternative cuts or tensor orderings, or circuit rewrites that evaluate whole swap tests.

## A single signed-error test already embeds the general decision problem

Take any source circuit with acceptance p on the specified input. Prepare an independent event T of probability 1/4 using two fair bits. With clean scratch compute both T and its complement. Copy the source flag into a fresh measured bit on the sector T = 0 by a Toffoli. The **final gate** toggles that same measured bit on the source flag and T = 1. The two sectors partition all inputs, so the original wrapped circuit accepts with probability exactly p and preserves its promise, even for an interfering quantum source. Removing just the indicated final gate gives probability 3p/4. The true absolute error is p/4.

A promised NO therefore has deletion error at most 1/12; a promised YES has deletion error at least 1/6. The threshold 1/8 strictly separates them. A deterministic classical polynomial-time test that distinguishes these two cases for every supplied deletion would decide every promised source circuit. The reduction uses one source copy and seven extra gates. Conversely, on this constant-gap deletion promise a quantum algorithm can estimate the two circuit probabilities to fixed additive accuracy by independent repetitions. This is a completeness result for the specified deletion test. [Canonical bounded-error circuit acceptance](https://theoryofcomputing.org/articles/v014a011/v014a011.pdf)

A sound solver is free to decline that deletion, choose a different one, or exploit cancellations jointly. Consequently the reduction does not exclude a universal polynomial-time solver. It does exclude using a universally decisive error checker as an easier lemma without solving a problem of the same decision power. The remaining constructive question is when the gates reveal a cheaply computable cancellation of signed errors. The trace calculation supplies one such case.

## Reproduction

Run `OPENBLAS_NUM_THREADS=1 python prefix_discard_checks.py`. The checks replay each accepted edit in reverse time against independent full statevectors on 100 small random gate lists, verify the reduction at the actual last gate, exercise a nonzero coherent charge, compare the swap formula to statevectors and all 256 four-wire Pauli coefficients at m = 1, and check both polarities of the rare-control family. [Solver](prefix_discard.py) · [Circuit constructions](prefix_discard_families.py) · [Checks](prefix_discard_checks.py)

The [signed trace-group result](affine_trace_groups_proof.md) implements the collective trace calculation, proves polynomial-time coverage for commuting affine tests on jointly mixed data, and exhibits a correlated preparation invisible to every proper data marginal.
