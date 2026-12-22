# What the suffix needs from the prefix

At a cut, leave the wires already touched by the prefix in an arbitrary joint state $\rho$. Keep the known computational-basis initialization $|b\rangle$ of every untouched wire. For the suffix unitary $U$ and measured wire $o$, define

$$
F=\langle b|U^\dagger Z_o U|b\rangle,\qquad E=(I-F)/2.
$$

The matrix element acts only on fresh wires. The acceptance probability for every boundary state is $\operatorname{Tr}(E\rho)$. This remains true if the boundary is entangled with an external system, using its reduced state. One can also designate free input wires in a standalone suffix. The actual prefix may reach fewer states than this definition allows.

**Results.** The coefficients of $F$ identify the unique smallest set of physical wires needed for exact prediction on arbitrary boundary states. Its spectrum gives an optimal test of whether the suffix alone excludes either promised answer. We give a gate-level algorithm with certified polynomial work under explicit budgets, and a fixed-size search for approximate summaries. There is an obstruction independent of the size of the summary: distinguishing small from large dependence on even one free input qubit is PromiseBQP-complete. With arbitrarily many free qubits the corresponding problem is QMA-complete. These are statements about inspecting the suffix uniformly over possible boundary states. The actual-input decision problem is the project's original bounded-error circuit problem.

## Discovering an interface from gates

Pull $Z_o$ backward in the real Pauli basis $X^x Z^z$. At the first forward use of a nonfree wire, take its matrix element in the known input bit. This kills words with an X component there and replaces a Z component by its input sign. Merge equal words exactly. The existing project already implements this transport and early retirement. What is added here is the exact physical support test, the spectral decision at each reached cut, the approximate subset test and the hardness characterization. [Existing Pauli transport](bqp_experiment_v5.py) · [Earlier sector bounds on a quadratic readout](quadratic_sector_proof.md)

A physical subset $S$ determines the expectation for all $\rho$ exactly when $F=F_S\otimes I_{\bar S}$. Sufficiency follows by partial trace. For necessity, subtract the normalized partial trace tensored with identity from $F$. If the difference $D$ is nonzero, two states proportional to $I\pm\epsilon D$ for sufficiently small positive $\epsilon$ have the same marginal on $S$ and different expectations. Uniqueness of the Pauli expansion now gives the minimal physical subset: the union of supports of all nonzero words. This statement fixes the physical wire basis and does not minimize over nonlinear statistics or new encodings.

The best single constant approximation to $\operatorname{Tr}(E\rho)$ has worst-case error $(\lambda_{\max}(E)-\lambda_{\min}(E))/2$. The midpoint attains it, and the two extremal eigenstates force it. For promised decisions, $\lambda_{\max}(E)<2/3$ rules out YES and $\lambda_{\min}(E)>1/3$ rules out NO. If both hold, all states are inside the promise gap. The comparisons are strict since the endpoints themselves are promised.

For an approximate summary on $S$, let $T_S$ be normalized partial trace tensored with identity. It deletes exactly the Pauli terms outside $S$. The uniform probability error of $T_S(F)$ is $\|F-T_S(F)\|_\infty/2$. Furthermore $T_S$ contracts operator norm and fixes every summary on $S$. The triangle inequality therefore bounds this error by twice the optimal error on that subset. The implementation enumerates subsets of size at most a specified fixed $s$ and uses the spectral test below on the omitted terms. A returned summary certifies its stated strict tolerance. If some such subset has optimal error less than half the tolerance and the spectral budgets suffice, the search succeeds. Its subset enumeration costs $O((n+1)^s)$ for $n$ active wires. The main decision routine uses the full effect at each cut; the subset search is a separate callable operation.

## Computing the sharp decision without diagonalizing the whole register

Use the normalized Hilbert–Schmidt inner product, for which real unsigned Pauli words are orthonormal as matrices. Left multiplication by the Hermitian $F$ is self-adjoint. Start rational Lanczos at the identity $V_0=I$, with $V_{-1}=0$. At step $i$ use

$$
h_i=\langle V_i,V_i\rangle,\quad a_i=\langle V_i,FV_i\rangle/h_i,\quad
b_i=h_i/h_{i-1},\quad V_{i+1}=(F-a_iI)V_i-b_iV_{i-1},
$$

with $b_0=0$. All calculations use rational Pauli coefficients. Starting from identity includes every eigenspace of $F$: under its spectral decomposition the starting vector has a nonzero spectral projector at each distinct eigenvalue. Exact termination $V_d=0$ therefore gives **all** distinct eigenvalues as the spectrum of the $d$-dimensional symmetric tridiagonal matrix with diagonal $a_i$ and squared off-diagonal entries $b_i$. A budget stop supplies no spectral conclusion. [Lanczos recurrence](https://gerard-meurant.fr/Meurant_Tichy_2023.pdf)

Positive definiteness of $\pm(F-tI)$ on this tridiagonal representation is checked by the strict positivity of its leading principal minors. Their recurrence uses only the $a_i,b_i$ and $t$. This gives an exact endpoint comparison even for irrational eigenvalues. Certificates return outward rational bounds; a detected strict margin can be turned into a rational bound by halving. One- and two-point spectra with rational endpoints additionally return the exact interval.

Let $L$ be the input length, $T$ the term allowance and $d$ the recurrence allowance. Each gate produces at most a constant multiple of $T$ intermediate terms. Each spectral step uses at most $T^2$ word products before cancellation. At most $L+1$ cuts and $d$ steps per cut are examined. Polynomial budgets give polynomial bit cost as well: gate conjugations have dyadic denominators of $O(L)$ bits; moments through order $2d+2$ have polynomial bit size. The monic orthogonal polynomial coefficients and squared norms are ratios of determinants of the corresponding moment matrices, of order $O(d)$. The resulting tridiagonal characteristic polynomial has polynomial coefficient bit length after clearing denominators. A strict nonzero separation from the fixed rational threshold is at least inverse exponential in a polynomial in these sizes (evaluate the characteristic polynomial at the threshold and bound its other factors). Thus the halving step also has polynomial cost. Masks use compact wire indices. This proves a sufficient condition for exact decision: transport fits up to a conclusive cut, and the sparse recurrence there closes within budget. Failure of the recurrence at an earlier cut still permits continued transport.

## What the new test certifies

In the preceding [one-bit chain](commuting_core_proof.md), the last stage computes $u(v\oplus t_{\rm prev})$ for independent fair $u,v$. After pulling across the Toffoli, CNOT and the preparation of $v$, the sign is $(I+Z_u)/2$. Its spectrum gives $p\in[0,1/2]$, hence NO under the promise. One more gate gives $F=I/2$, so the exact probability is $1/4$ for every incoming prefix. Complementing gives $3/4$. No stage markers are supplied. We checked lengths up to 1,000 stages. Normalization and discovery of first uses read the complete gate list, even when the backward calculation stops after three gates.

A different example needs the noncommuting parts of the measurement. With fresh fair bits, select the constant zero with probability $1/4$, an X measurement of incoming qubit $q$ with probability $1/4$ and a Z measurement with probability $1/2$. The test generator implements this using a controlled swap, a Hadamard and reversible gates, without intermediate measurements. On arbitrary coherent inputs,

$$
F=(I+X_q+2 Z_q)/4,\qquad
p\in[(3-\sqrt5)/8,(3+\sqrt5)/8].
$$

The upper endpoint is about 0.65451, strictly below $2/3$. The coefficient absolute-sum bound gives $[0,3/4]$ after clipping and admits both promises. The new certificate uses the sharp criterion. Complementing rules out NO instead.

| Circuit | Gates | Previous combined solver | Suffix-spectrum solver |
|---|---:|---|---|
| Archived linked 82-wire witness | 324 | UNRESOLVED | UNRESOLVED |
| Same prefix with selector, 87 wires | 334 | UNRESOLVED | NO at cut 324 |
| Same prefix with complemented selector | 335 | UNRESOLVED | YES at cut 324 |

The original output bit has a diagonal reduced state: after the copy into it, the remaining reversible updates leave that bit determined by the other final basis labels. Thus its X expectation is zero. With the archived acceptance $p_0=97576081/536870912$, the two actual probabilities are $1/8+p_0/2=231793809/1073741824$ and its complement. This independent derivation verifies that both inputs meet the promise. The suffix certificate uses no knowledge of $p_0$. The historical Round 75 solver was not included in this comparison.

## How hard is recognizing a negligible interface?

Define **spread** $\Delta(E)=\lambda_{\max}(E)-\lambda_{\min}(E)$. The promise problem in this section asks for LARGE when $\Delta\ge2/3$ and SMALL when $\Delta\le1/3$. This is also a factor-two gap in the best uniform scalar approximation error.

**One free qubit.** Given any promised circuit $V$ with acceptance $p$, run it on private initialized wires and use one Toffoli to write the AND of its result and the free bit into a fresh zero target. On all one-qubit states the acceptance effect is exactly $p|1\rangle\langle1|$. Its spread is $p$. The reduction preserves both labels and works even when the effect is diagonal, has at most two Pauli terms, and has at most two eigenvalues. Conversely, one-qubit measurement tomography to fixed additive precision estimates the spread in quantum polynomial time. For this real gate model, basis states and the plus state suffice to determine the diagonal difference and the real off-diagonal part. The constant promise gap tolerates constant estimation error. Thus the problem is PromiseBQP-complete. The reduction concerns computing the coefficients from gates, even when their final representation is tiny. [Quantum circuit complexity and model](https://cs.uwaterloo.ca/~watrous/QC-notes/QC-notes.22.pdf)

**Arbitrarily many free qubits.** Start from a QMA verifier with acceptance effect $A$ on its witness. Use an extra free control to gate the verifier's output into a fresh target. The new effect is $|1\rangle\langle1|\otimes A$, so its minimum is zero and its spread is the verifier's maximum acceptance probability. Standard circuit amplification and compilation into the real universal model can use slack around the promise bounds. Conversely a verifier can request two registers, choose one uniformly, and on the first branch accept the original acceptance, on the second accept its complement on the second register. The maximum acceptance of this verifier is $1/2+\Delta(E)/2$: the two operators act on separate registers, and product extremal eigenstates attain the optimum. Entangled witnesses cannot improve it. The two promised verifier probabilities are separated by a constant, giving QMA membership after amplification. This stronger classification applies to optimization over arbitrary boundary states. It does not assign QMA complexity to the original fixed-input circuit problem. [Quantum verifier model](https://cs.uwaterloo.ca/~watrous/Papers/QuantumComputationalComplexity.pdf)

**The enlarged portfolio still has hard abstentions.** In the linked lift from the [earlier coverage theorem](universal_coverage_proof.md), every measured-target and control wire used in the correction tail already has earlier gates. No contraction with a fresh input occurs while crossing the ordinary corrections backwards. The partial observable is unitarily conjugate to $Z_t$, so its spectrum is exactly $\{-1,1\}$ and no all-prefix decision occurs there. Crossing $m$ ordinary corrections creates at least $4^m$ distinct Pauli terms by the disjoint controlled-Z expansion in that theorem. Choosing $m$ linear in the source length, with a sufficient additive constant, exceeds any specified fixed or polynomial term budget in the length of the lift. The other routes already abstain on this scaled linked family by the [conflict-cover proof](commuting_core_proof.md). The transformed probability remains exactly the source probability, so the promised joint abstentions of the new default portfolio remain PromiseBQP-complete.

For further progress, the distinction is between a suffix bound valid for **every** prefix state and a bound valid only on states the **actual** prefix can produce. A concrete next target is to grow a prefix constraint and suffix effect together, bounding the cost before either expands. The one-qubit hardness theorem rules out treating uniform interface discovery as a free preliminary step unless general bounded-error quantum circuit acceptance itself has a deterministic polynomial-time algorithm.

## Reproduction

Run these commands in the research directory.

    OPENBLAS_NUM_THREADS=1 python prefix_interface_checks.py
    OPENBLAS_NUM_THREADS=1 python commuting_core_checks.py

Checks include 100 seeded circuits against exact statevectors, 50 independent dense spectral comparisons, strict threshold and budget exhaustion cases, approximate physical subsets, the chain, the one-qubit reduction and both witness extensions. [Implementation](prefix_interface.py) · [Checks and gate generators](prefix_interface_checks.py)
