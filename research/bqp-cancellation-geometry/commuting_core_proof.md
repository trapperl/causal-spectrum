# Progress on the original circuit by finding a commuting core

Fix the project's computational-basis input, H/X/CX/CCX gate set and one measured output. Let L be the encoded input length (or gate count after wire compaction when the input is zero). We give a gate-derived parameter, an exact algorithm, and two obstructions to using the parameter for universal coverage.

**Theorem.** Form the graph of Pauli-axis conflicts defined below, after output pruning. If its minimum vertex cover has size k, the output probability can be found exactly in deterministic time $64^k\,\mathrm{poly}(L)$, including finding the cover. Thus a family with $k=O(\log L)$ has a polynomial-time exact algorithm, even with linearly many interleaved non-Clifford gates. No commuting layout, basis, or exceptional gate positions have to be supplied. For a uniform procedure on all inputs the implementation uses an explicit budget; the default is the integer part of log base two of one plus the gate count. Larger fixed multiples of the logarithm still give polynomial total work.

The parameter is a property of the supplied representation and output-pruning rule. We do not minimize it over equivalent circuits. Prior work studies classical simulation of commuting circuits and simulation by expanding a small non-Clifford part. Here the unexpanded portion can itself contain many non-Clifford gates. The computable cover and the cancellation of its common cubic phase are the features used by this project. We make no priority claim. [Ni and Van den Nest](https://arxiv.org/abs/1204.4570) · [Bravyi and collaborators](https://arxiv.org/abs/1808.00128)

## Turning the gates into a progress measure

Keep the output cone. Move the Clifford gates (H, X and CX) into a running change of coordinates C. A Toffoli on a,b;t is exactly the reflection that gives sign minus one when the three commuting observables Z_a, Z_b and X_t all have eigenvalue minus one. Moving it through the running frame gives the triple of signed Pauli words $C^\dagger(Z_a,Z_b,X_t)C$. At the end the measurement is $M=C^\dagger Z_o C$. The program updates only the images of the single-site X and Z generators.

Sweep backward from M. Drop a triple if all its axes commute with M and with every axis of every retained later triple. Conjugation by that gate then fixes the entire algebra containing the pulled measurement. Join two retained triples by an edge if any of their axes anticommute. A vertex cover removes all edges, so all remaining axes commute. The criterion is sufficient even if two particular reflections happen to commute for other reasons.

Branch on either end of an uncovered edge. A size-k cover must take at least one end. Depth-k search costs at most $2^{k+1}\,\mathrm{poly}(L)$; iterative deepening through the first success preserves that bound up to a constant. A greedy matching gives a quick, checkable lower bound. Once the exceptional gates are identified, the number still to expand is a decreasing integer measure. Both the depth and the total number of children matter.

## Why the commuting core reduces to a quadratic sum

For one exceptional reflection with commuting axes A,B,D, expand the operator

$$
I-\tfrac14(I-A)(I-B)(I-D).
$$

This gives eight real Pauli terms with denominator four. Choosing a term at each of k exceptions gives at most $8^k$ paths. Push each chosen Pauli to the left as gates are read in time order. Moving it past a core gate merely flips a known subset of the three eigenvalue signs. On a path s the remaining core therefore has a phase given by a sum modulo two of products of three affine eigenvalue bits. The Pauli at the end is $P_s$, with any multiplication signs retained. Interleaving the exceptions changes offsets in those affine bits.

Here is a direct evaluation that also handles dependent axes, a nonzero basis input b, and real Pauli products whose transpose carries a minus sign. Choose commuting core words $B_1,\ldots,B_r$ whose X masks form a basis of all core X masks. The $2^r$ states $B^u|b\rangle$ are orthonormal since their computational basis strings differ. They are never enumerated. A core word acts there as a signed translation of u. Its translation is found by binary elimination and its sign by applying it and the matching basis product to b. In the Fourier basis indexed by h, each such word has eigenvalue with an affine sign bit in h. The input is the equal positive superposition over these Fourier labels.

On a pair of paths l,r', form $P=P_l^\dagger M P_{r'}$. If its X mask lies outside the basis span the overlap is zero. Otherwise, on the orbit P acts as $sX^v Z^w$ in u coordinates by the Pauli multiplication rule. In Fourier coordinates it maps h to h+w, with sign $s(-1)^{(h+w)\cdot v}$. Apart from s, the overlap is the uniform sign mean of

$$
D_{r'}(h)+D_l(h+w)+(h+w)\cdot v.
$$

For each individual core gate the two products contributing to this expression have **the same three linear parts**. Their offsets can differ. Expanding the products cancels their common cubic term, including when axes are dependent. The sum therefore has degree at most two. The implementation interpolates its coefficients at zero, at unit vectors, and at pairs of unit vectors, then calls the project's exact quadratic Gauss sum. There is no sum over all Fourier labels.

There are at most $64^k$ path pairs. Per pair, mask elimination, polynomial interpolation, all gate visits, and quadratic elimination are polynomial. The normalized integer denominator for the sign mean is $16^k 2^r$; summing all contributions uses polynomial bit length. Finally $p=(1-\langle M\rangle)/2$. This proves the time bound and provides an exact decision on either side of the promise. The bound is asymptotic; even modest values of k can be expensive.

## Strict progress on a source circuit

Use two independent uniform m-bit strings a,b. The first switches XOR their dot product into a zero target. Change bases to $a'=Ta,\ b'=T^{-\mathsf T}b$ using a sequence of dual CNOT pairs. A second group omits the last dot-product term. Its gates use the target as a phase control between Hadamards. The basis change preserves the full dot product. Without an exception the remaining output is $a'_m b'_m$, with probability 1/4.

Now add a single Toffoli that toggles $a'_1$ by the product de of two fresh fair bits just before the second group. The remaining output is $a'_m b'_m + d e b'_1$ for m at least two. Its summands are independent Bernoulli bits of means 1/4 and 1/8. Their XOR has probability 5/16; an output X gives 11/16. All nondistinguished triples use compatible axes in the running frame; deleting the one added gate restores that core. This works at every m, regardless of the chosen invertible product-preserving basis change.

At m=6 (15 wires with the exception), the support/sector/charge solver returned [0,1] for both 74- and 75-gate versions. The new algorithm and the independent statevector gave 5/16 and 11/16. The historical Round 75 solver separately obtained 5/16 by temporal contraction on the 74-gate input. At m=30 the 63-wire, 362-gate version also gave 5/16 with one exception, while the previous combined solver returned [0,1]. The independent check at this size is the dot-product identity above. Thus these examples extend the latest combined entry point and also show overlap with a different archived route.

## Why small conflict covers cannot give universal coverage

**An original circuit with a one-bit dependency and a large cover.** At stage j, generate fresh fair $u_j,v_j$ using H and compute $t_j=u_j(v_j+t_{j-1})$ into a fresh target, starting with $t_0=0$. Measure the last target. For every earlier history, $v_j+t_{j-1}$ is fair and independent of $u_j$, so the last output has probability 1/4 (3/4 if complemented). Each Toffoli fires with probability 1/4. Every stage has a causal path to the output.

In the running frame the jth triple is $X_{u_j},X_{v_j}Z_{t_{j-1}},X_{t_j}$, omitting the predecessor factor at the first stage. Exactly consecutive triples conflict. The last triple conflicts with the output measurement; pruning therefore retains the whole chain. The graph is a path on m vertices with minimum cover exactly floor(m/2): alternating edges give the lower bound and alternating vertices attain it. This proves linear growth on a connected source circuit whose measured probability is elementary. A large cover measures a limitation of this algorithm.

**The previous hard residual survives the new rule.** Combine the previous support/sector/charge solver and the new default solver, returning a decision if either succeeds. In the [previous linked lift](universal_coverage_proof.md), consider each of its m ordinary cells. Pair its first preparation Toffoli on a,b;d with its correction on c,d;t. The correction's target axis anticommutes with the final measurement: no subsequent Clifford acts on t. In the intervening Clifford frame, the first gate's target axis $X_d$ acquires $X_a$ under CX(d;a), and retains $X_d$. The phase links touch o and c, and the copy touches o and t. Thus this axis anticommutes with the correction's control $Z_d$. Both triples survive backward pruning. Different cells give vertex-disjoint edges, so every cover has size at least m, independently of the source circuit.

Take m equal to 16 plus the active source gate count including basis initialization. The linked gate count is that source count plus $11m+14$, so m exceeds the default logarithmic budget. The linked lift preserves the exact source probability and the previous algorithm already abstains there. Hence even with **both** solvers the promised acceptance problem restricted to their joint abstentions remains PromiseBQP-complete. Membership follows by running the circuit. Any fixed constant multiple of the logarithmic budget can be defeated by increasing m polynomially. This theorem does not include historical Round 75 in that union.

On the actual archived 57-wire source and 82-wire linked witness the program found matchings of 46 and 53 edges. These are independently verifiable lower bounds on the number of exceptions. In particular the new solver abstains on the 82-wire witness. The distinction suggested by the chain is between the total number of conflicts and the amount of information that must pass a given cut to determine the measured bit. A separator-based extension would need to discover that information and bound its cumulative representation and evaluation cost. The universal bound is open.

## Reproduction

Run `OPENBLAS_NUM_THREADS=1 python commuting_core_checks.py` from the research directory. With a two-exception budget, 184 of 220 seeded small circuits returned an exact answer and all 184 matched the independent statevector; the other 36 exceeded the budget. Both promised labels, conflict-cover lower bounds, the archived inputs, and the scaled linked-lift construction have explicit checks. The small panel is a correctness test, not a coverage estimate.

[Solver](commuting_core.py) · [Witness generators and checks](commuting_core_checks.py) · [Prior coverage theorem](universal_coverage_proof.md)
