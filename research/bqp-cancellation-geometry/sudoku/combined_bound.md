# A lower bound for combined deductions on the same Sudoku strips

13 December 2026 · [Proof status](proof_status.md#current-checkpoint) · [Construction details](combined_construction.md) · [Algebraic proof](combined_algebra.md) · [Checks](combined_checks.py)

**[Internal audit and corrections](combined_audit.md).** The revised proof retains the full inner triple for every shared read and gives a direct size calculation. [Targeted checks](combined_audit_checks.py) exercise those steps. Independent review is still outstanding.

**Research draft.** We can put the earlier obstructions on the same impossible boards, allow the procedures to exchange exclusions, and prove a lower bound for a precisely defined combination. We can also give a short proof of impossibility on these very boards when the proof language is enlarged. Consequently this does not establish a lower bound for every combination conceivable in the repository, let alone for all algorithms. The new arguments need independent review.

## 1. Result and size measure

For all sufficiently large integers $m$ there is an uncompletable [three-symbol strip](strip_theorem.md) with $O(m^7)$ holes, $O(m^7)$ Boolean candidates after clue substitution and explicit input length $O(m^{28}\log m)$. Use the usual exact-one clauses on the remaining placements. There are positive constants $c,c'$ independent of the board and field with the following property.

**Theorem.** In the proof system of section 2, every refutation has either at least $2^m$ leaves or a polynomial calculus resolution (PCR) call using at least $\exp(cm)$ expanded monomial occurrences. In particular, its size is at least $\exp(c'm)$, superpolynomial in the explicit input length. This remains true if feasibility of the specified probability and integer tests is given for free.

An optional padding in section 5 places the same obstruction on a family also forcing the [frozen classifier](frozen_strip_cost.md) to take exponential time in its box side. The unpadded proof does not depend on the implementation's search order.

**Why this is a combined bound.** The signed integer supports must lie within the shared real support, including after conditioning. The algebraic method can reuse lines, select a different field at each invocation and read the exclusions made by the other tests. Conversely the other tests see every permitted exclusion proved algebraically. A common family of locally possible answers survives this feedback. A separate bad example for each method would not give the theorem.

## 2. Exact rules being bounded

The following is an idealized proof system. Some of its tests are larger than practical implementations. Width counts Boolean placement coordinates, not the number of equations or the number of rows in a table.

* Work on the existing candidates of the strip. A node has the original exact-one rules, the path's unit assignments, and inherited forbidden tuples. A tuple ban is the clause excluding one assignment on at most $m$ coordinates. It can be stored and reused throughout the subtree. It is not passed to sibling nodes outside that subtree.
* At any node, provisionally pin any tuple of width at most $m$. If one of the two tests below refutes the pinned problem, add its ban. Provisional pins apply to one test call only. Further provisional tests cannot be nested inside it for free. An empty tuple closes a node. Repeat in any order, with unlimited reuse of the bans. An individual placement can also be queried with both outcomes handled in a search tree. There is no limit on the number of path pins. Each child can perform all these operations again.
* **Joint feasibility test.** Require normalized, nonnegative real probability tables on all scopes through $6m$, consistent under every projection. Give zero mass to violations of the current clauses. Require the single moment matrix of all events on at most $3m$ coordinates to be positive semidefinite (PSD). Its entries are joint event probabilities. Include the corresponding conditional PSD tests whenever the event and the two multiplied factors fit, in the sense $s+d\le3m$ for an event of width $s$ and factors of width $d$. Every rule can also be multiplied by events where the union fits.
* For each positive event specifying at most $m$ coordinates, including the empty event, require **signed integer** tables through $3m$ with total one and all projection identities. Their support must lie inside the conditional real support on every such scope. They therefore respect the same pins, bans and rule identities. Each conditioning can have its own integer tables. Feasibility is joint. There is no requirement that integer entries be nonnegative or equal the fractional probabilities. Requiring nonnegative integer singleton tables with the original equations would already amount to asking for a grid.
* **Algebraic test.** Allow an ordinary PCR refutation of the current CNF under the provisional pins over any one field. Count all expanded monomials in its lines, with reuse of a line free. Only the resulting bounded-width ban passes to other proofs or fields. The polynomial calculus test may also be used directly at a leaf. [The algebra note](combined_algebra.md) specifies the measure and the size–degree theorem used.

This includes local extension and exclusion as consequences of feasible tables, LP reasoning, the project's shared pair identities, integer linear feasibility on lifted event variables, and reduction of the same integer equations modulo any modulus. In particular an integer table supplies moments for square-free products. To multiply a row by a monomial, sum the corresponding local entries on the union of their coordinates. A surviving tuple also has its own signed witness after being pinned. This covers support exchange on those equations. It does not implement arbitrary cutting planes or nonnegative integer optimization.

The proof bounds rejection by infeasibility. Rejecting one proposed probability table does not reject a board. Passing information other than bans, introducing general new coordinates, identifying unrelated subproblems by arbitrary transformations, learning unrestricted clauses from whole subtrees, and using unbounded mixed-field proofs are outside these rules. A small PCR proof may itself have arbitrary internal width and reuse. There is no assertion that all repository source files are simulated by this model.

### How this maps to the repository

| Project method | What is covered on this family | Boundary |
|---|---|---|
| [Pair support and product lifting](solving.md), [integer projection](arithmetic.md) | Exact tests of the listed linear equations on event moments, under pins, with all zero-support consequences allowed through width $m$ | Passing an arbitrary global inequality is a different rule. |
| [Shared probabilities](global_pairs.md) | One consistent set of tables, global PSD, conditional support, and a failure of the recursive rank hypothesis | An arbitrary algorithm inspecting how the tables were constructed is outside the proof. |
| [Local extension and branching](joint_exchange.md) | Adaptive paths, including arbitrarily many forced moves and new exclusions after each move | Only the specified branching and feedback rules are bounded. |
| [Algebraic reuse and the exact-cover cache](shared.md) | Expanded PCR over any one field per call and, separately, the plain exact-cover state graph | No general lower bound on arbitrary compressed programs or general clause learning with other tests. |
| [Frozen classifier](frozen_cost.md) | Its actual default branches on the padded version in section 5 | No solver was modified. |
| [XOR representations](universal.md), [isolation](maximum_isolation.md) and structural solvers | Theorem only applies to operations simulated by the stated rules | Arbitrary new parity definitions, representation changes and independent terminal algorithms are outside the bound. |

## 3. Proof of the theorem

Two lemmas do the mathematical work. Both concern **the same strip**.

1. [The construction lemma](combined_construction.md) supplies one consistent family $\mu$ through $12m$ coordinates, with the required moment positivity. Although there is no grid, for every positive assignment $P$ on at most $2m$ coordinates the conditional laws pass the real and integer tests. This remains so after imposing any units and width-$m$ bans violated with probability zero under that conditioning.
2. [The algebra lemma](combined_algebra.md) says that under the same $P$, even adding **all** such units and bans, any PCR refutation in any one field has size at least $\exp(cm)$. This includes previously learned clauses, not merely the input equations.

Here conditional probability is always computed on a small union of coordinates by taking a ratio of table entries. Zero probabilities persist under further positive restrictions by marginal consistency. No full probability distribution on grids is assumed.

Assume every PCR call costs less than the lower bound. Along a surviving branch maintain a positive assignment $P$ recording only the queries where both answers were possible under the current tables. Keep the invariant that every path unit and inherited clause holds with probability one conditional on $P$. This is a separate statement for each clause, even if there are millions of them.

While $|P|<m$, a proposed ban of positive conditional probability would give a positive union of $P$ and the proposed pins of size at most $2m$. All earlier bans and units still hold there. Neither lemma permits the refutation. Hence every new ban preserves the invariant. This also prevents closing the node. The argument is by induction on the order of deductions and permits alternating tests.

If a queried coordinate has only one supported value, follow it without enlarging $P$. Its unit now holds with probability one. If both values have positive probability, follow both branches and record the answer on each. Every earlier probability-one clause stays so. No path retained in this way ends before $m$ genuine splits. Removing the one-child moves from this retained tree gives at least $2^m$ leaves. This proves the theorem. $\square$

The same argument handles a query revealing a full tuple of at most a fixed $b$ bits with branches for its exact values, with at least $2^{\lfloor m/b\rfloor}$ leaves. An arbitrary Boolean function of many bits is a different type of query.

### What happens to the rank splitter?

The [shared-pair reconstruction criterion](global_pairs.md) cannot have its covering split at every recursive node on the constructed root table. While conditioning on a logarithmic number of positive bits, the pair matrix has two PSD conditional submasses summing to the parent at each nonconstant pivot. If the two forced spans are orthogonal and cover, these are exactly the projected matrices. Indeed the submass on the opposite side kills each forced literal vector because it gives that literal zero diagonal mass. The two summands then act as the identity on their own span and zero on the other in parent Gram coordinates.

If a covering pivot always existed, follow the nonzero child of smaller rank. The rank at least halves at each step, starting at most one plus the number of candidates. In $O(\log m)$ steps it reaches one, well within the conditional budget. A normalized rank-one Boolean pair matrix makes each singleton zero or one, and the group identities give a completed grid, a contradiction. This shows failure of the recursive coverage hypothesis on this table. It is not a lower bound on all algorithms that examine Gram matrices.

## 4. A short proof outside the rules

The separation has a constructive limitation. With the encoding map available, allow the introduction of a Boolean coordinate for the parity of each designated group of $40m+1$ shares. Call that coordinate $X$. The following argument has polynomial length in the construction size.

* Sum the outer star equations over the binary field. Each edge cancels twice. For each inner triple the surviving identities are $X+Y+Z=1$ and $XY=XZ=YZ=0$ over the binary field. The product sums factor by distributivity. These statements follow directly from the compiled gate truth tables. They give an ordinary Boolean exact-one triple on the newly named coordinates.
* Return to the inner local equations on those coordinates. The selector activates one network, either modulo two or modulo three. Sum its vertex equations over the corresponding field. All edge contributions cancel and the charge sum is one. Both selector values are impossible.

The structure map can be supplied as a certificate and checked by replaying the polynomial construction. Thus this family even has short verifiable explanations of impossibility. A rule passing polynomially many long parity definitions and their derived relations between fields can bypass our bound. Detecting an appropriate map for an arbitrary board is not proved here. No claim is made that the existing XOR solver automatically finds it.

This distinction matters to the research decision. **The specified combination cannot be the universal polynomial proof.** The proof does not justify closing all routes that exploit larger algebraic relations. It also does not imply P unequal to NP or any quantum separation.

## 5. Optional padding for the frozen solver

Prepend $m^7$ disjoint positive triples, then the fixed $26$ by $26$ array of [the frozen strip proof](frozen_strip_cost.md), then the entire impossible system of the construction lemma. Use the same compiler order. This adds only $O(m^7)$ holes. The three groups of blank requirements are disjoint.

For the combined bound fix the padding to any one genuine solution. Use the point mass there in every table and map its placements to constants in the algebra proof. Every argument in section 3 still works. For the frozen counter, the new final block has an affine parity solution by the unconditioned signed integer singleton tables reduced modulo two. Each ternary cell thus supplies an odd subset, one choice or all three, and every binary cell supplies one choice. This is exactly the formal suffix needed in sections 2–3 of the frozen strip proof. All six orders put the disjoint last block after the fixed array. The $2^{13}$ distinct surviving keys at the array cut exceed the default cap of 4096.

The subsequent cell search must branch on the first binary ports of the disjoint early triples along extendible early histories before rejecting the last block, by the ordering and binary propagation argument in [section 4 of that proof](frozen_strip_cost.md). This gives at least $2^{m^7}$ early combinations on the padded variant. This last claim concerns the frozen defaults only. The combined lower bound does not need the padding, cap or ordering.

## Reading and verification

* [Construction and shared tables](combined_construction.md) · [Algebraic reuse bound](combined_algebra.md) · [Finite component checks](combined_checks.py)
* The local distributions and different denominator trick build on [the earlier fixed-width reduction](shared_hardness.md). The polynomial-size encoding, growing widths, compression of the algebraic variables and feedback argument require separate proofs here.
* Related results on CSP hierarchies include [Chan, Ng and Peng](https://eccc.weizmann.ac.il/report/2024/066/) and [Chan and Ng](https://eccc.weizmann.ac.il/report/2025/026/). Their models and random-instance results provide context. The theorem above relies on the constructions given here, not on assuming a hierarchy theorem transfers to Sudoku.

### What was checked

Run these commands from the parent research directory with assertions enabled.

~~~sh
python -m sudoku.combined_checks
python -m sudoku.masked_checks
python -m sudoku.shared_family_checks
~~~

The first replay checked all 512 words of the three-share gate example, 112 conditional scope tables for a four-vertex product example, 2,081 deletion sets on the side-four torus, and translations across individual oriented edges. The second checked the archived local flow laws, small PSD matrices and hidden products. The third verified the archived example where integer projection succeeds before masking. The latter two are controls from previous work.

These tests do not generate an asymptotic board or certify a proof lower bound. Independent review should focus on two points. First, the deterministic residual-tree assignment must preserve conditional support on the variables of each learned clause, even when the global demands are inconsistent. Second, the syntactic renaming in the algebra proof must keep both the variable count and the size cost claimed before applying the size–degree theorem.
