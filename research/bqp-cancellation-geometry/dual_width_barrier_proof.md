# No polynomial state-and-split budget covers every promised circuit

**Theorem.** Fix the [switching-frame and parity-projector route](switching_frames.py) at commit 98eecc8 (source revision `98eecc86ea`). For **every** polynomial bound on retained amplitudes $K$ and polynomial bound on backward splits $B$, there are promised YES and NO circuits on which this route finishes with an interval containing both promise thresholds. The construction preserves the exact acceptance probability of an arbitrary supplied source circuit. The forward obstruction even allows arbitrary Clifford changes of coordinates. The backward obstruction concerns positive mass certified by disjoint stabilizer subspaces. Other fallback algorithms have different representations and are addressed separately below.

The [previous proof](switching_frames_proof.md) established how to find a usable switch, an infinite family requiring repeated switches, and an exponential forward obstacle whose suffix could still certify the answer. The new step is to force the two obstacles in the right order on the *same* gate list, bound partial one-sided certificates, and account for every available cut.

## One circuit with two necessary costs

Start with any circuit $V$ on a basis input, with output wire $o$ and acceptance probability $p$. Run it on its own wires. For $m\ge1$ prepare independent triples $(a_i,b_i,t_i)$ by Hadamards on $a_i,b_i$ and a Toffoli writing their product to the zero target $t_i$. Each triple is in
$$
|g\rangle=\tfrac12\sum_{a,b\in\{0,1\}}|a,b,ab\rangle .
$$
Call the end of the preparation **cut F**. Toggle $o$ by all $t_i$ via CNOTs. For $i=1,\ldots,m-1$ apply the paired CNOTs $a_{i+1}\mathrel{\oplus}=a_i$ and $b_i\mathrel{\oplus}=b_{i+1}$. Call the new labels $a',b'$ and the end of that mixing **cut R**. Finally perform all $m$ Toffolis $o\mathrel{\oplus}=a'_i b'_i$ and measure $o$.

Each pair of CNOTs adds $a_i b_{i+1}$ twice to the binary dot product, preserving it. Thus $q(a',b')=a'\cdot b'=a\cdot b=\bigoplus_i t_i$ on the prepared support. The two output toggles cancel on every label, including for a source entangled with its other wires. The marginal output probability is exactly $p$. The helper labels $a',b'$ are uniform on all $2^{2m}$ strings. Their marginal is independent of the *original* source output bit. All helper gates lie in the measured cone. Beyond the compact source, the construction uses $3m$ wires and $7m-2$ gates, apart from initialization X gates for a supplied nonzero source input.

The same theorem holds with Hadamards acting on used data **between** the nonlinear layers. Immediately after F, for each $i$ insert H on $a_{i+1}$, CNOT from $t_i$ to $a_{i+1}$, and H on $a_{i+1}$ (cyclic indices). These native gates implement a controlled phase. On the graph support they multiply amplitudes by $(-1)^{\sum_i a_i b_i a_{i+1}}$. For $m\ge2$ this can couple adjacent triples. The two bounds below use the state before these links at F and only the computational label probabilities at R. Neither changes. The optional variant adds $3m$ gates.

## Forward bound at cut F, in every Clifford basis

Let $M(\psi)$ count the Paulis modulo scalar phase with nonzero expectation on a pure $n$-wire state. Clifford conjugation permutes these words, and the count multiplies on tensor products. If a state has only $K$ nonzero computational amplitudes, a nonzero expectation of $X^xZ^z$ requires $x$ to be the XOR of two support labels. There are at most $K^2$ such $x$ and $2^n$ choices for $z$. Hence $M(\psi)\le K^2 2^n$ in *any* Clifford basis in which the support size is $K$.

For $|g\rangle$ the count is 29. Directly, for support $S=\{0,1,2,7\}$ with $a$ the low bit, count nonzero values of $\sum_{y\in S,\;y+x\in S}(-1)^{z\cdot y}$ as $z$ varies. In order of $x=0,\ldots,7$ the eight counts are $5,4,4,4,0,4,4,4$. For the arbitrary pure $s$-wire source, Pauli orthogonality and purity give $\sum_P |\langle P\rangle|^2=2^s$ using Hermitian Pauli representatives. Each summand is at most one, so at least $2^s$ are nonzero. At F this yields
$$
K^2 2^{s+3m}\ \ge\ M(V|{\rm in}\rangle\otimes |g\rangle^{\otimes m})
\ \ge\ 2^s29^m,\qquad K\ \ge\ (29/8)^{m/2}.
$$
The count is a standard Clifford-invariant resource idea; the inequality here follows from the explicit support argument. [Leone, Oliviero and Hamma, *Stabilizer Rényi Entropy*](https://doi.org/10.1103/PhysRevLett.128.050402)

When $K$ is below this bound, the forward scan cannot cross F. Every checkpoint it can actually offer to the backward calculation is therefore **before** R. This argument uses exact sparse amplitudes; it does not assert a bound for arbitrary approximations, entangled tensor representations, or factored states.

## Backward bound at cut R, including unfinished trees

At R the preimage of final result $e\in\{0,1\}$ is the diagonal event
$$
E_e:\quad o=e+q(a',b'),\qquad q(a',b')=a'\cdot b'
$$
with addition over the binary field. Consider **any** nonzero stabilizer projector contained in this event. Its computational support (labels with positive diagonal entry) is affine. To verify this without assuming a rank-one projector, write the projector as the average over its signed stabilizer group. Only the diagonal subgroup contributes to a diagonal entry. The character sum there is positive exactly on the joint affine equations from that subgroup. [Earlier orbit calculation](parity_class_overlap_proof.md) · [Dehaene and De Moor](https://doi.org/10.1103/PhysRevA.68.042318)

Project that affine support onto $(a',b',o)$. It is still affine and lies in the graph of $e+q$. Its projection $A$ onto $(a',b')$ has a unique output value above each point. Therefore $q$ restricted to $A$ is affine. On the direction space $U$ of $A$ the polar form of $q$ must vanish, because the second differences of an affine function vanish. That form is
$$
\beta((a,b),(c,d))=a\cdot d+c\cdot b .
$$
It is nondegenerate in dimension $2m$. Thus $U\subseteq U^\perp$ and $\dim U\le m$. One stabilizer piece can cover **at most $2^m$ of $2^{2m}$ control labels**. This projection bound allows arbitrary extra wires, Pauli axes and coherent off-diagonal entries. For tightness of the geometric bound, fix all $a'$ and allow all $b'$.

There are two consequences, both needed for the implemented algorithm.

1. **An exact decomposition needs at least $2^m$ pieces.** For either outcome every control label appears in the unrestricted event for a suitable value of $o$. A complete tree has to cover them all. With fewer pieces the implementation cannot invoke its complete-tree exact-return shortcut, even if the input happens to put zero mass on some omitted leaves.
2. **A partial decomposition captures little true mass.** On the actual input the probability of the event and membership in any such $A$ is $p_e |A|/2^{2m}$, where $p_1=p$ and $p_0=1-p$. Indeed membership in $E_e$ at R is exactly the original source bit having value $e$. The source bit is independent of the uniform control labels. A projector contained in that joint diagonal event has expectation at most its probability. It follows that each piece has mass at most $p_e/2^m$.

The solver starts each binary outcome with one projector. With $B$ retained binary splits there are at most $B+1$ completed leaves. Each leaf completed at an earlier checkpoint descends from a piece at R; subsequent exact splits and unitary pullbacks cannot increase the mass attributable to that ancestor. The reference-frame Clifford gates at the handoff do not change this fact. Omitted or unsupported leaves earn no lower-bound mass. The same reasoning applies independently to the complementary event.

Put $r=(B+1)/2^m$. If $r<1$ and the forward scan cannot cross F, **every** checkpoint interval $[l,u]$ satisfies
$$
l\le rp,\qquad u\ge 1-r(1-p).
$$
The intersection over all checkpoints obeys the same inequalities. In particular if $3(B+1)\le 2^m$, even their intersection contains $[1/3,2/3]$. Equality at a promise threshold does not decide the promise. This proves a necessary tradeoff for a decision on this family: reach F with exponentially many forward entries, or use exponentially many backward pieces. The proof permits any choice of product guards and covers strategies that refine a diagonal event differently within the same positive stabilizer-subspace representation.

## What the fallback portfolio can and cannot inherit

For any fixed source, the input length of this family is polynomial in $m$ (the gate count is linear). Both exponential thresholds eventually exceed any polynomial budgets in the full input length. Taking a NO source or its output-flipped YES version proves the theorem. More generally, given an arbitrary promised source, choose $m$ linear in its encoded length with a sufficiently large additive constant for the chosen polynomial budgets. The wrapper is constructed in deterministic polynomial time, preserves the original answer, and forces the switching route to abstain. Thus deciding its promised abstentions is at least as hard under these reductions as deciding ordinary promised circuit acceptance. Executing the presented circuit gives the reverse quantum upper bound. [Earlier project treatment of promised-abstention reductions](universal_coverage_proof.md)

The combined entry point intersects the switching interval with the earlier portfolio's interval. On the hard scaling above the switching interval contains both thresholds. A fallback that also contains both cannot gain a decision by this intersection. If the combined solver were universally decisive, its fallback would therefore have to decide all sufficiently padded sources in this construction. The geometric lower bounds do not constrain symbolic substitutions, evaluation of factored states, or other fallbacks. They establish no separation of complexity classes.

For the unlinked construction there is a concrete algebraic way around this representation. Pull the output bit backward through the reversible tail as a Boolean polynomial. It stays of degree at most two: after undoing the CNOTs the dot product is again $a\cdot b$, and undoing the output copies adds the $t_i$. In each preparation triple, undoing its Toffoli cancels the $a_i b_i$ term, so the next two Hadamards act on variables absent from the pulled bit. At the original source boundary only $o+\sum_i t_i$ remains, and all the $t_i$ there are fresh zeros. This recovers the original output question. Degree-two polynomial transport has only quadratically many possible monomials. The existing reachable-readout implementation already carries a raw degree-bounded trajectory and can substitute facts at a cut. This mechanism recovers the source, which may still require its own solver.

For the variant with phase links, the Boolean observable coming back from the classical tail is diagonal, so conjugating it by the complete controlled phases fixes it as well. This algebraic identity does not assume the unmodified gate-by-gate Boolean scan recognizes the three-gate phase pattern.

## Replays

All solver comparisons below use code frozen at 98eecc8. The simple source is an AND of two independent fair bits. The harder source is the [previous 147-gate six-wire witness](switching_frames_witness.json).

| Seven-pair construction | Wires | Gates | True acceptance | Switching route, defaults | Full solver, defaults |
|---|---:|---:|---:|---|---|
| Fair AND | 24 | 50 | $1/4$ | UNRESOLVED | exact $1/4$ |
| Fair AND, flipped | 24 | 51 | $3/4$ | UNRESOLVED | exact $3/4$ |
| Archived source | 27 | 194 | $47/64$ | UNRESOLVED | $[237/65536,65503/65536]$, unresolved |
| Archived source, flipped | 27 | 195 | $17/64$ | UNRESOLVED | $[33/65536,65299/65536]$, unresolved |

On the 194-gate case the fallback alone returned $[0,1]$. The tests additionally check that the reachable-readout search exposes the actual source cut; composing that existing search with a cap-64 evaluator for at most six active wires gives the exact answers on the last two rows. This is a diagnostic using a different fallback. The finite full-portfolio misses and the asymptotic switching-route theorem have different scopes.

From the research directory run

    OPENBLAS_NUM_THREADS=1 python dual_width_barrier_checks.py

The checks verify both Pauli counts, exhaustively check the control remapping through five pairs and the affine bound through two, compare 56 small lifts (including the phase-linked version) to independent full-state simulation, check the proved inequalities with multiple budgets, and execute the actual combined decision entry on both promised labels. [Gate-list construction](dual_width_barrier.py) · [Checks](dual_width_barrier_checks.py)
