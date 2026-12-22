# Can the two research programs prove both equalities?

13 December 2026 · [Sources and dependency audit](joint_audit_sources.md) · [Counting proof](joint_counting_proof.md) · Archived snapshot (source revision `3b8508504c`, [snapshot](README.md))

**Verdict.** The project can put both questions on exactly the same kind of generalized Sudoku. The argument stops when it must decide which of two completion counts is larger. We can locate two different gaps in the attempted proof. On the NP side we have no polynomial decision bound even for existence. On the quantum side, even granting that existence bound, the available translation can require discrimination at exponentially finer relative precision than a constant-factor count estimate provides.

This is a diagnosis of these arguments. It proves neither inequality, and it does not establish a lower bound on every possible combination of the tools. I would close the present attempt as incomplete. I would not start another sequence of puzzles to settle it.

**Follow-up on isolation.** [The marked-cell theorem](marked_cell.md) puts the two decisions on one kind of strip where every word can be isolated and recovered, with a known initial score distribution. It proves that the listed summaries alone cannot recover the decision and gives the exact scope of the query lower bound. [Check for one input bit](marked_cell_check.py)

## 1. The strongest common result

Write $N(S)$ for the number of completions of a generalized Sudoku with all the [strip restrictions](sudoku/strip_theorem.md). The following uses the archived compiler and the one-to-one part of the strip construction. The [derivations](joint_counting_proof.md) include every intermediate encoding, including unused input bits.

| Starting point | Polynomial construction of two strips with counts $A,B$ | Correct decision |
|---|---|---|
| A polynomial-time verifier with $s$ accepting strings | $A=3s+1,\ B=2$ | Accept if $A>B$. The larger count is at least twice the smaller. Both boards are solvable. |
| A promised quantum circuit with acceptance $p$ | $A+B=2^v$ and $A-B=2^{h/2}(2p-1)$ | Accept if $A>B$. Here $v$ counts free path bits and $h$ counts Hadamards in the compiled observable. |

The same comparison now answers both questions. **We did not preserve the same accuracy guarantee.** The circuit promises $|2p-1|\ge1/3$. In units of the number of completions the margin is

$$
\frac{|A-B|}{A+B}=2^{h/2-v}|2p-1|.
$$

The [memory calculation](memory_test.md) gives a family with factor $2^{-(n-2)}$ even after the specified exhaustive affine elimination. Its tree evaluation is cheap. That combination is decisive for the audit. A universal relative margin is false for this representation, while a general time lower bound still does not follow.

**Exactly how strong is the proposed comparison?**

* A deterministic polynomial algorithm for all strip pairs with $A+B>0$ and $|A-B|\ge(A+B)/3$ exists **if and only if P = NP**. The reverse direction has a [short hashing proof](joint_counting_proof.md#3-relative-comparison) with no quantum assumption.
* Comparing the particular circuit-generated pairs with their originating circuits available is equivalent to the project's bounded-error circuit promise problem. A solver for it gives P = BQP for languages. A language-class equality alone is not silently substituted for a uniform solver on arbitrary promised circuit descriptions.
* A polynomial algorithm for arbitrary pairs with **no** margin promise would compute exact counts by binary search. It would even compute the number of accepting strings of any polynomial-time verifier. Neither project needs to assert this stronger guarantee.

The precise combined decision task can be restricted to those two rows, with the generating input supplied. This gives a common theorem and a common unit of work. Rephrasing both tasks as one comparison gives no speedup by itself.

## 2. Attempt to complete the argument

| Step | Assessment | Reason |
|---|---|---|
| Choose one NP-complete problem instead of more families | Established | The sparse strip reduction accepts arbitrary positive one-in-three inputs including impossible ones. The counting proof also gives a direct verifier encoding. |
| Translate an arbitrary promised gate list | Established | The observable circuit gives a cubic Boolean phase with known normalization. This holds beyond the special two-phase parser. |
| Carry both to the same strips without changing the answer | Established | Use unique extensions for every gate, clause and wire. Retain the outside clues. |
| Run the fast deductions until a solution or a contradiction is forced | Unsupported | Sound deductions may stop. The complete solvers then search. The project proves no polynomial bound on the work left by the union of these rules. |
| Use successful existence reductions to compare two counts | Invalid in general | A lift that produces one witness may merge many. On counts 4 and 2, merging four witnesses to one on the first board reverses the comparison. |
| Grant P = NP and approximate both nonnegative counts | Sufficient under a relative margin | The quantum promise is on another scale. The displayed formula shows the loss. |
| Use the quantum decider in reverse to settle existence | Unsupported | Preparing uniform witness bits and reversibly checking a verifier gives $p=s/2^m$. Zero and one accepting string can both be promised NO. |

In the last step, polynomially many independent trials with acceptance on any success give probability at most $T/2^m$ for a unique witness and $T$ trials. That rules out this amplification argument. It says nothing against arbitrary algorithms using the description of the verifier.

## 3. What the existing proofs actually give

**Sudoku.** The [composition bound](sudoku/proof_status.md) is valid when its hypotheses hold. The [complete solver](sudoku/complete.py) can finish by exact-cover search. The [common XOR solver](sudoku/xor_solver.py) can split on the remaining choices. Typical proved costs, apart from polynomial factors, are $2^w$ with polynomial menus, $3^d$ for hitting product planes, $3^p$ for packed triples, and $3^r$ for the recovered graph kernel with its PSD hypothesis. Each parameter measures a different calculation. None of the proofs bounds the cheapest applicable calculation on every input.

**Quantum.** The [cubic identity](cancellation_geometry_v67_proof.md), [affine elimination](promise_width.md), [reuse bound](reuse_compiler.md) and [whole-observable accounting](universal_audit.md) are compatible. The first two leave a residual sum. The third bounds a specified evaluation under conditions on intermediate dimensions. The fourth says how much signed error is affordable. It supplies no general polynomial method to compute or certify that error. The [moment obstruction](proof_audit.md) and [hard abstentions](universal_coverage_proof.md) rule out concrete coverage claims for named procedures. Other procedures have different hypotheses.

**The exact quantifier error.** Suppose a fixed finite list of sound routines is run in parallel by interleaving elementary steps. Let $T_i(x)$ be time to a *valid decision*, infinite for abstention. For that fixed list a polynomial coverage result would follow from

$$
\exists c,C\ \forall x\text{ in the domain},\quad
\min_i T_i(x)\le C(1+|x|)^c .
$$

This includes failed discovery work inside each routine. The time to the first decision is at most the list length times the minimum, up to simulation overhead. A routine combining information from multiple methods can be included if its whole cost is charged. An input-dependent menu needs its generation and scheduling charged as well.

We have proofs on specified domains $D_i$ and examples outside individual $D_i$. Neither $\bigcup_i D_i$ covering the domain nor a common failure of every conceivable combination follows. The implication “each method fails somewhere, therefore they all fail together somewhere” is just as unjustified as “each example was eventually solved, therefore one polynomial bound covers them all.”

**Subsequent result.** The [combined lower-bound draft](sudoku/combined_bound.md) constructs a common obstruction for a specified rule system that shares exclusions among several of these procedures. It also identifies a short proof outside that system. The distinction between this model and an arbitrary combination remains essential.

## 4. A correction to the previous checkpoint

The [rank argument](sudoku/global_pairs.md) is a sound **conditional** bound. Once the two forced literal spaces cover and are orthogonal, their projection matrices are forced in every realization and their ranks add. At most $2r-1$ nodes are needed from rank $r$. The argument never supplies the required first split. Ambiguity is an inadequate diagnosis of that failure.

Here is one proof using the same board throughout. Use positive exact-one triples $E(F,F,T)$ and $E(X_i,Y_i,F)$ for $i=1,\ldots,5$. These force $F=0,T=1,Y_i=1-X_i$ and give 32 assignments. The strip is one-to-one. Every other candidate is a copy, a complement or a constant. Specify exchangeable pair data by $p=E[X_i]$ and $q=E[X_iX_j]$ for distinct indices. Write $S=\sum_i X_i$. For the moment calculations, $E[\cdot]$ denotes expectation.

| $p$ | $q$ | Joint laws with these pair moments | Reason |
|---:|---:|---|---|
| $2/5$ | $1/10$ | Exactly one | $E[S]=2$ and $E[S^2]=5p+20q=4$. Every positive-weight assignment has two ones. Its pair identifies it and forces weight $1/10$. |
| $1/2$ | $1/4$ | Several | Uniform on all strings and uniform on even-parity strings have identical pair moments. |
| $1/2$ | $3/16$ | None | $E[S]=5/2$ and $E[S^2]=25/4$. Zero variance would force a nonintegral number of ones. |

All three matrices are positive semidefinite (PSD). For the last, the five-bit covariance has diagonal $1/4$ and off-diagonal $-1/16$, with eigenvalues zero and $5/16$. It even has consistent triples, assigning $1/32$ each to 000 and 111 and $5/32$ to each of the other six patterns. Copies and complements extend these tables to the strip.

For every distinct pair of free bits all four joint cells are positive in **every row** of the example. A pivot forces only literals of that same bit onto its sides. Their spans together have dimension two. The full ranks are 5, 6 and 5 respectively. For the first row the covariance has nullity one, since the fixed sum removes one dimension and the other four eigenvalues are $p-q>0$. The middle covariance is diagonal and positive. Adding the constant column adds one dimension, and aliases add none. The extractor cannot split any of them. The archived [reconstruction code](sudoku/global_pairs.py) returned unknown on all three exact source matrices. The [wiring](sudoku/sparse_strip.py) contracts back to these 12 source variables, with 270 blanks and 552 candidate indicators. This is a check of the proof on the contracted representation.

Thus even uniqueness of the realizing distribution would not justify the recursive hypothesis. Also the impossible table belongs to a **solvable board**. The distinction between rejecting this table and rejecting the board survives even perfect detection of the table's inconsistency. This example concerns a supplied matrix. It does not claim that an LP solver must select it or that this trivial board is difficult.

The [masked extension draft](sudoku/shared_hardness.md) pursues a different claim. Its proposed reduction arranges that *a particular* table is realizable exactly on yes inputs. Granting the full draft would make the extension question NP-hard on those images. It gives no decision algorithm. The conclusions of this audit do not depend on accepting its Fourier or two-layer integer arguments.

## 5. Decision on the research direction

**Close the present universal proof attempt as incomplete.** Retain the reductions, conditional algorithms and specific obstructions. Withdraw three proposed shortcuts as sufficient arguments on their own.

1. Local agreement plus PSD implies a completed grid. The [impossible strip](sudoku/global_pairs.md) contradicts it.
2. Uniqueness implies the rank splitter will make progress. Section 4 contradicts it.
3. A constant quantum promise implies a constant relative gap in the compiler's two counts. Section 1 contradicts it.

The unproved coverage of a genuinely different combined algorithm remains open. A named safe move on every feasible input is already [equivalent to decision](sudoku/joint_proof.md) by repetition with a clock and final verification. Putting the original answer into a relevance test or an error certificate can likewise [contain the whole quantum decision](universal_audit.md). Neither is a cheaper lemma merely because it asks for one bit.

For P = NP alone, stop at ordinary existence on the existing strips. Counting and quantum simulation are unnecessary. For the combined goal the counts explain exactly which information the transfer loses. I would reopen this proof only for an argument that discharges a stated missing implication with a uniform cost bound, or demonstrates a specific error in the audit. Another successful family, benchmark score or finite set of new deductions cannot by itself supply that implication.
