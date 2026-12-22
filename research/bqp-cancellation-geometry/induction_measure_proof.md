# A polynomial work measure, a failure of progress, and a lower bound on Pauli questions

The desired induction has two hypotheses. On every unfinished promised input there must be a deterministic polynomial-cost move that preserves enough information for a correct decision. Such a move must either decide the input or reduce a nonnegative integer measure of the *whole remaining computation* by at least one. If the starting measure is polynomial in the original input length and each move costs polynomially many bit operations in that length, iteration gives the desired polynomial-time decision. This is a sufficient proof scheme. A decreasing clock for an algorithm allowed to abstain establishes only termination.

## The measure we can already justify

For the existing [reachable-readout reductions](reachable_readout_proof.md), a question asks for the probability of a particular physical wire after a particular gate prefix, with an optional complement. Its key is (cut, wire, complement). For L gates and n active wires there are at most N=2n(L+1) keys. Let D be the set of keys fully processed, including unsuccessful ones. Use the global potential Φ=N−|D|. Every worklist expansion processes one previously unprocessed key, decreasing Φ by one regardless of how many earlier equal readouts it discovers. The memo table ensures no key is expanded twice; the queue can grow without increasing the potential. For fixed local block and degree limits the transition scan costs polynomial time, as proved in the earlier theorem. Charging one polynomially bounded fallback per key also preserves this bound. The measure counts blocks of work; multiplying by a uniform per-key upper bound gives a polynomial work allowance.

These edges are alternative *equalities* of probabilities, possibly up to complement. A visited key describes the same prefix experiment each time, with no additional conditioning context. The argument does not license merging questions with different conditions or signs under the same key. Nor can arbitrary conditioned children inherit the root promise: two independent fair bits have AND probability 1/4, but fixing the first bit to one leaves probability 1/2. Such branches need certified quantitative bounds that can be recombined.

## A promised root with no move

Fix the public dispatcher at commit 26a3614 and additionally allow every transition emitted by the reachable-readout analyzer at its default block cap four and degree limit three. The archived 200- and 201-gate collective-swap inputs have exact probabilities 21/64 and 43/64, respectively. The [probability-preserving construction](affine_trace_groups_proof.md) proves this from the six-wire source; the independent statevector on that source confirms 21/64. The public dispatcher returns [0,1] on each root. Enumerating *all* reachable-readout transitions from either root yields the empty list.

The measured wire ends in H. Both outcomes are possible, so the exact output bit is nonconstant. At the final H the raw diagonal readout cannot be pulled backwards as a Boolean function of the preceding basis labels. On these gate lists the implemented support-reduced trajectory also yields no transition. This is a terminal abstention at the root of these rules. No reassignment of ranks alone can make the required decide-or-reduce claim true for this move set and these defaults. The 163-gate linked source is different: the reachable-readout search there can hand a six-wire prefix to bounded sparse forward simulation.

## Would questions about arbitrary Pauli products suffice?

Here is a separate lower bound on a possible way of enlarging the key space. Supply a known suffix and access to exact expectations of **any individual Pauli observable** on the prefix's data wires. A deterministic selector can query adaptively, use arbitrary postprocessing, and knows the preparation family. Its only information about the particular prefix state comes from the answers. Even with a suffix of m Toffolis and a pure state prepared by O(m²) H, X and CX gates, there is no guarantee of deciding from at most 2^(m−2) such questions, for m≥2. The two possible answers are deterministic. The theorem allows nonlocal Paulis with support on *all* wires.

### The gate family

Use two data registers x,y of m bits each. All vector and matrix arithmetic in this construction is over the binary field. Choose a symmetric zero-diagonal m-by-m matrix M, a nonzero vector b and a bit c. Prepare the equal positive-amplitude superposition over

    S_c = {(x, Mx+b) : b·x=c}.

Pick a pivot j with b_j=1, prepare the other m−1 x wires in the plus state, and compute x_j by XOR from the other relevant x wires and c. Compute y=Mx+b into fresh zero wires. For equal preparation lengths across the two polarities, the initializing X on the pivot for c=1 can be replaced by X on an as-yet untouched plus wire for c=0. The size bound includes every controlled addition. The fixed suffix computes x·y into the fresh measured zero with m Toffolis. Since x·Mx=0 for every x, this answer equals b·x=c on every populated label. Reading the prefix gates gives a polynomial decision on this family: propagate the affine bit expressions from the fair inputs and simplify x·y. It reduces identically to the constant c.

### Why even adaptive exact queries fail

Give each upper-triangular entry of M above the diagonal an independent fair bit and reflect it below the diagonal. Draw b uniformly and independently from the nonzero vectors. For each nonzero t, Mt is uniform on the 2^(m−1) vectors orthogonal to t. To see this, pick j with t_j=1, fix entries outside row and column j, and vary the m−1 entries M_ij for i≠j. They freely specify all coordinates of Mt except j; orthogonality fixes the last one.

Write a Pauli, up to its phase, as a displacement X^(u,v) followed in the matrix product by a sign Z^(s,t). If (u,v) is nonzero, a nonzero expectation on either state requires the displacement to preserve the affine support. In particular v=Mu. For u=0 this is impossible; for u≠0 it has probability at most 2^(1−m) over M. This upper bound permits every choice of sign coordinates, including a Pauli with Y factors.

For a nontrivial diagonal Pauli, its value on a label is (−1)^[t·b+(s+Mt)·x]. Averaging over the hyperplane b·x=c gives zero unless s+Mt equals 0 or b. When t≠0 the first event has probability at most 2^(1−m); when t=0 it is impossible since s≠0. The second event has probability at most 1/(2^m−1) by independence of b. Thus for **either polarity together**, a fixed nonidentity query has a nonzero answer with probability at most

    2^(1−m) + 1/(2^m−1).

Follow the selector's transcript in which every nonidentity Pauli has expectation zero and identity has expectation one (or their signed versions). This fixes its query list, even if it would normally adapt. For at most 2^(m−2) queries the union bound is at most 1/2 + 2^(m−2)/(2^m−1), strictly less than one. Therefore some *single* choice of M,b avoids a nonzero answer for the entire list, for both c=0 and c=1. Those two physical, polynomial-size prefixes give exactly the same transcript and opposite promised outputs. If the selector tries to continue past its cap on the reference transcript, those same prefixes already violate that work guarantee. This proof makes no assumption that queries are independent or that an approximate answer was rounded to zero.

This obstruction is about *discovering* the right measurement. For example Z^(b,0) itself has expectation (−1)^c. A gate-aware algorithm can find b from this preparation. Counting exact Pauli queries with no access to the gates hides that information; a polynomial limit on this kind of search cannot justify universal progress. This differs from the earlier lower bound for proper reduced density matrices at a collective swap: here individual full-width measurements are allowed, and a suitable one distinguishes the states perfectly.

## What remains open

A new rule can use the actual prefix gates to construct a joint observable or a symbolic relation, and many such constructions work on specific classes. The missing universal lemma is that *on every unresolved promised input* a polynomial-cost construction either certifies the decision or yields sufficient subquestions, with a proved polynomial budget across all such constructions and their descendants. The no-move example rejects the specified current rules; the query lower bound rejects a particular way of searching for new ones. Neither excludes a gate-aware universal algorithm.

[Reproduction script](induction_measure_checks.py). Run `OPENBLAS_NUM_THREADS=1 python induction_measure_checks.py` in this directory. It reconstructs the archived roots, simulates both answers in the new gate family for m=2 through 8, and checks every nonidentity Pauli for all matrices and nonzero b at m=3. The lower bound for unbounded m follows from the argument above.
