# Where the universal proof stands

[Universal proof attempt, discovery cost and the missing bound](universal_attempt.md)

**Universal proof audit.** The two-block construction gives an all-input cubic refutation on impossible systems with $O(2^{n/2})$ auxiliary variables. Keeping a quadratic representation of every point indicator requires that order of growth in total variables. With arbitrary definitions the existence of polynomial-size successful dictionaries is equivalent to polynomial-size Extended Frege refutations on the corresponding exact-one clauses. A uniform polynomial discovery guarantee remains unproved. This is a proof draft for independent review.

[Why reusable cubic equations suffice on the selector examples](cubic_proofs.md) · [Implementation](cubic_proofs.py) · [Checks](cubic_proofs_checks.py)

**Reusable deductions, proof draft.** The routed selector examples have exact binary refutation degree three. Iterated elimination finds these proofs in polynomial time from the equations alone. A separate compiler turns linear contradictions modulo three on exact-one triples into cubic binary proofs using automatically generated quadratic definitions. The earlier two-network construction shows that running these two tests still leaves some impossible inputs unresolved. The solver is unchanged.

[A width lower bound for every selector order](selector_width.md) · [Construction](selector_width.py) · [Checks](selector_width_checks.py)

**Selector width, proof draft.** A family of impossible affine-pair inputs forces superpolynomial width for every fixed selector order and every linear state rule certifying contradictions, even after rank reduction. The argument extends to fixed schedules allowing a small logarithmic number of reads per selector. It uses the monotone span program separation of Pitassi and Robere. Independent review of the transfer is outstanding. No general solver lower bound follows.

[Sharing linear contradictions across selector choices](selector_parity.md) · [Implementation](selector_parity.py) · [Checks](selector_parity_checks.py)

[Selecting independent equations and reducing the affine system](rank_selection.md) · [Implementation](rank_selection.py) · [Checks](rank_selection_checks.py)

[What a bound at halving points would require](checkpoint_cost.md) · [Checks](checkpoint_cost_checks.py)

[Progress over greedy intervals and a slow fitted start](greedy_windows.md) · [Checks](greedy_windows_checks.py)

[Greedy histories at large rank and a limit of rank estimates](greedy_history.md) · [Checks](greedy_history_checks.py)

[Greedy reachability and the limit of arbitrary refits](greedy_reach.md) · [Checks](greedy_reach_checks.py)

[The cost of forcing one quadratic basis](merge_cost.md) · [Checks](merge_cost_checks.py)

[A common quadratic basis for unrestricted certificates](quadratic_basis.md) · [Conversion](quadratic_basis.py) · [Checks](quadratic_basis_checks.py)

[Accuracy limits of failure parities](overlap_accuracy.md) · [Construction](overlap_accuracy.py) · [Checks](overlap_accuracy_checks.py)

[Universal bounds on the minimum term count](universal_terms.md) · [Constructor](universal_terms.py) · [Overlap conversion](overlap_correction.py) · [Checks](universal_terms_checks.py)

[Parity cost of impossibility certificates](parity_cost.md) · [Proof](parity_cost_proof.md) · [Compiler](parity_cost.py) · [Checks](parity_cost_checks.py)

[Unrestricted rational cancellation and the unique-solution promise](rational_transfer.md) · [Conversions](rational_transfer.py) · [Checks](rational_transfer_checks.py)

[Limits of affine compression and rational precision](affine_precision.md) · [Modular proof](affine_precision_proof.md) · [Checks](affine_precision_checks.py)

[Compiler recovery, sign certificates and the known-solution reduction](rank_bridge.md) · [Checks](rank_bridge_checks.py)

[The constant-vector rank test and limits of scalar queries](target_moments.md) · [Checks](target_moment_checks.py)

[Global elimination for exact-one equations](global_elimination.md) · [Limits of compressed rows](global_rows.md) · [Checks](global_elimination_checks.py)

[Internal audit and direct proof for any fixed number of premises](factored_audit.md) · [Additional checks](factored_audit_checks.py)

[Working directly with factored parity clauses](factored_projection.md) · [All-orders lower-bound draft](factored_lower_bound.md) · [Checks](factored_projection_checks.py)

[Total cost of the parity traversal and a lower bound for sparse parity sums](total_work.md) · [Finite checks](total_work_checks.py)

[Strategy verdict and stopping rule](strategy_verdict.md) · [Why one missing assignment can encode SAT](strategy_verdict.md#2-a-missing-assignment-can-contain-the-entire-decision)

[Joint proof audit](../joint_proof_audit.md) · [One comparison for both problems](../joint_counting_proof.md) · [Source index](../joint_audit_sources.md)

Review based on b862914 (source revision `b862914318`), 13 December 2026. Start here before proposing another solver experiment. [New theorem and tests](strip_theorem.md) · [Sudoku index](README.md) · [Quantum compiler guide](../compiler_guide.md)

**Objective.** Find one deterministic algorithm with a proved polynomial bound for an entire NP-complete decision problem. The original idea is right. A reduction from every NP problem to that target transfers the bound. There is no need to solve all families independently. See [Cook's problem description](https://www.claymath.org/wp-content/uploads/2022/06/pvsnp.pdf).

We have a complete algorithm, polynomial algorithms for specific families, and ways to translate general problems into a shared representation. The missing property is the intersection of correctness on a full NP-complete class and polynomial worst-case cost for the same algorithm. A finite 9×9 benchmark cannot supply asymptotic evidence of that kind. Even an infinite family can be easy for a special reason. On generated puzzles with a known inactive solution, the difficult question can be whether another solution exists. Ordinary existence on those inputs is already guaranteed.

Latest results are in the [current checkpoint](#current-checkpoint).

## The combined result

**Composition and work bound.** Let $L$ be the length of an explicit instance. Apply a deterministic sequence of sound reductions of polynomial total discovery cost and polynomial intermediate size. Each step must preserve existence in both directions and reconstruct a witness in polynomial time, or correctly terminate. At the end, any one of the following representations suffices. The analysis is for finding a witness or rejecting the input.

| Terminal representation | Sufficient work bound, up to polynomial factors in $L$ |
|---|---|
| [Certified matching, flow or blank bands](folding.md) with their stated hypotheses | $1$ |
| [Matching lists](profiles.md) with at most $M$ raw matchings per component and maximum prefix/suffix intersection dimension $w$ after binary elimination | $\operatorname{poly}(M)2^w$ |
| [Products of affine bits](nonlinear.md) with minimum parity dimension $d$ | $3^d$ for discovery plus $2^d$ slices |
| [Exact-one groups of size at most three](strip_theorem.md) with computed disjoint packing $p$ after binary contraction and private projection | $3^p$ |

**Proof.** A sound contradiction stops the chain. Otherwise take a terminal witness and undo each reduction in reverse. On negative inputs any terminal witness would lift to a contradiction. The matching list bound follows from polynomial delay and at most $2^w$ live keys per layer. One can try the three nonzero directions of each unhit product plane recursively and solve affine slices by elimination. In the last row each packed triple has three candidate winners and every remaining constraint becomes binary on each branch. The linked proofs give the details and domains of these statements. To combine alternatives, add the work of all failed attempts, including preprocessing, and of the successful one. Polynomially capped attempts may always abstain. A polynomial chain followed by one applicable row with $M$ polynomial where relevant and $w,d$ or $p$ logarithmic where used gives a polynomial algorithm on that class. Multiple terminal subproblems require summing the work over all of them.

This theorem is a sufficient upper bound. It neither requires all parameters to be small at once nor states that an arbitrary problem has a cheap representation. Necessary conditions may be used for pruning, but passing them alone supplies no inverse. A projection with a section can merge many witnesses. Uniqueness and counts require additional proofs. The [complete classifier](complete.py) and [common XOR solver](universal.md) both have unrestricted search paths. The rows in the table describe composable algorithms, not a claim that every module is already in one dispatch routine.

## Which ideas have already been tried?

| Route | Established result or limitation to retain |
|---|---|
| [One safe move](joint_proof.md), [one fixed support question](simplification.md), [common moves on unique boards](uniqueness.md) | These are equivalences under different soundness promises. A new name for progress does not reduce the difficulty. |
| [Binary deductions](uniqueness.md), [integer and modular projection](arithmetic.md), [joint moments](moments.md) | Fixed binary degree can miss uniquely forced values. Changing modulus helps on some constructions. Individual congruence tests can all stall. |
| [Counting](capacity.md), [squares](squares.md), [overlapping groups](overlap.md), [discovery](discovery_limit.md), [attainment](attainment.md) | Sound bounds can refute families. Even knowing every local filling leaves an NP-hard compatibility problem with three fillings in the abstract network. |
| [Postponement](postpone.md), [conditional repairs](conditional.md), [substitutions](substitutions.md), [palettes](relations.md) | Some choices can be removed and recovered. The prescribed repair and universal-extension tests have their own hardness results. |
| [Shared computations](shared.md), [cell parity](complete.md), [matching components](profiles.md) | Some exponential histories collapse to a single state. Reordering alone fails for explicit parity. Listing a full local component can cost a factorial. |
| [Folding](folding.md), [rotations](orbit_coordinates.md), [profiles](profiles.md) | Pairwise merging can lose liftability. A symmetric instance need not have a symmetric solution. Unboundedly many row patterns can still factor into binary choices. |
| [Quantum audit](../proof_audit.md), [memory](../memory_test.md), [compiler](../compiler_guide.md) | A promised circuit can require many parity restrictions yet admit short evaluation on a tree. Signed cancellations and the promise gap matter. A single satisfying path never suffices as a general probability certificate. |

The quantum and Sudoku projects share binary elimination, projection and work accounting. The quantum target is a deterministic polynomial classical decision for bounded-error circuits on their promise. Exact joint selector sums encode counts, while arbitrary SAT instances can have just one witness among exponentially many. That signal need not satisfy a constant promise gap. A conclusion about either equality does not follow from the shared code. See also [Arora and Barak on quantum computation](https://theory.cs.princeton.edu/complexity/ab_quantumchap.pdf).

## What changed in this pass?

The [strip theorem](strip_theorem.md) moves the three-choice boundary to ordinary Sudoku. Each three-way blank is isolated from every other in its row, column and box. Every affected unit has at most three possible local matchings, yet arbitrary positive one-in-three SAT survives binary contraction. The reduction accepts negative instances without a supplied solution. So finding smaller local matching menus alone cannot be the missing guarantee. The same proof gives a contrasting family where projecting private variables beats both explicit parity states and fixed-parity linearization. It provides a specific separation between algorithms, without establishing a complexity-class separation.

The four saved baseline logs reproduced byte for byte with Python 3.12, using the following commands from the parent research directory.

~~~sh
python -S -m sudoku.profile_checks
python -S -m sudoku.orbit_checks
python -S -m sudoku.folding_checks
python -S -m sudoku.complete_checks
python -S -m sudoku.sparse_checks
~~~

The first four check existing work. The fifth tests the [new construction and pass](sparse_checks.log). The old panel included 57 solved grids, while the two counters considered separately both exceeded their budgets on six. In the 2,200 single-band tests the projection alone abstained 524 times. Neither statistic measures worst-case complexity. This review covers the proof-relevant documents and these replays, not an independent verification of every archived experiment.

## What would finish the proof?

It would suffice to solve **just the image of the new reduction** in deterministic polynomial time, including failure detection. An alternative is a known polynomial deadline for constructing a witness on all positive instances, applied to every input and followed by verification. Neither requires computing counts. Conversely, the packing bound cannot itself be that deadline. The new log includes an explicit exponential failure of the uncapped routine.

## A stronger obstruction to combining earlier tools

**Claim.** The sparse strip class remains NP-hard even when both values of every surviving placement indicator separately pass **both** of the following tests, with only that value pinned.

* There exists a real solution of the exact-one equations with every coordinate between zero and one.
* There exists an unrestricted integer solution of the same equations. This includes consistency modulo every integer by [the arithmetic argument](arithmetic.md).

These are two different witnesses. Demanding a single bounded integer witness would require an actual solution. This extends the [guarded four-clique control](path_laws.md) to a decision reduction without a supplied solution. The coordinated use of the two tests below is limited to checking the same pin.

**Proof.** Use [graph three-coloring](https://homes.cs.washington.edu/~anuprao/pubs/lecture5.pdf) on a simple graph. Isolated vertices can be removed. Disconnected components can be joined by bridges between successive components since one can independently permute colors to satisfy each new bridge. Take at least three vertices. For each of two copies $h=0,1$, each vertex $v$ chooses one color by a positive triple on $x_{h,v,c}$ for $c=0,1,2$. For every edge $uv$ and each color use

$$x_{h,u,c}+x_{h,v,c}+s_{uvc}=1.$$

The same slack $s_{uvc}$ appears in both copies. Each Boolean solution gives a proper coloring in the first copy. Any proper coloring used twice extends by setting the slacks. Every variable occurs at least twice and no triples repeat. The [strip theorem](strip_theorem.md) therefore embeds the full decision problem. The extra copy keeps the slacks from being private after the specified binary contraction. Other algorithms may recognize that redundancy.

For witnesses pick a vertex $v$ and color $c$. In both copies set $v$ to the unit vector at $c$. In the fractional test give every other vertex half of each other color. In the integer test give every other vertex just color $c+1\bmod 3$. Define slacks by subtraction. In the fractional test no edge has a color sum above one. In the integer test some slacks may be negative, which is allowed.

Each vertex bit takes both values by varying the color at that vertex. For slack $s_{ijc}=0$ choose $v=i$ and pin color $c$. For value one take a vertex outside $i,j$ and pin color $c$ there. Both constructions realize the requested value. All strip indicators are signed copies of these variables after binary contraction. Expanding each copy as $x$ or $1-x$ preserves the relevant domain and all equations, since the remaining triples duplicate the source equations. This lifts the witnesses to the original Sudoku candidates. It proves the claim without testing an exponential panel.

[Replay](strip_probes.py) checks all equations and coverage of both pins on all 3,138 live indicators of a feasible triangle and all 6,020 of an impossible four-clique, in the compact strip. [Log](strip_probes.log)

~~~sh
python -S -m sudoku.strip_probes
~~~

### Even exchanging forced values under the pin

For context see [Brakensiek, Guruswami, Wrochna and Živný on combining linear and affine relaxations](https://doi.org/10.1137/20M1312745). Here we specify the propagation directly on exact-one indicators. The following argument concerns that rule only.

A stronger test under a single pin gives both systems every coordinate forced to zero or one by the other, repeating to stability. Here "forced" means constant over all solutions of that relaxation. The four-clique is a poor control for this. Pinning one vertex leaves a triangle with only two colors, and fractional saturation can force extra zero slacks.

**The stronger test also admits an NP-hard class.** Restrict the same reduction to triangle-free graphs. For each pin we exhibit six integer solutions, possibly repeated, whose average is a bounded fractional solution with the pin. Every coordinate where the average is zero or one has exactly that value in all six integer solutions. The average and all six points therefore survive every exchange by induction. These properties persist when expanding literals through the strip.

Use identical assignments in both copies and always set slacks by subtraction. Generate six assignments by cycling through each vertex's allowed colors in turn. A list of length one, two or three is visited uniformly.

* To pin vertex $v$ to color $c$, use that singleton, give its neighbors the other two colors and every remaining vertex all three. No two neighbors are adjacent. An edge incident to $v$ has average slack zero at $c$ in every assignment and slack $1/2$ at each other color. An edge from a neighbor to an unrestricted vertex has color sums at most $1/2+1/3$. All remaining edges have sums $2/3$. This covers every vertex bit at either value by choosing the color of the pin. It also covers a zero slack by pinning an endpoint to that color.
* To pin $s_{ijc}=1$, give both endpoints the other two colors in opposite order and everyone else all three. On that edge all three slacks are constant and correct. Other edges have strictly interior average slacks by the same bound.

Triangle-free three-coloring still encodes arbitrary three-coloring. To see this directly, use the [previous eleven-vertex example](attainment.md) consisting of a five-cycle, copies adjacent to their originals' neighbors, and a hub adjacent to the copies. It is triangle-free and fails three-coloring, since replacing each original of the hub's color by its copy's color would two-color the odd cycle. Delete edges while preserving failure until edge-minimal, then remove one remaining edge. Its endpoints now agree in every three-coloring, and by color permutation any common color works. They have no common neighbor by triangle-freeness before the last deletion. For each original edge $uv$, replace it by a fresh equality gadget between $u$ and a fresh $u'$ and a single edge $u'v$. The gadgets introduce no triangle, adjacent old vertices must differ and every proper old coloring extends. This is a constant-size replacement per edge. Isolated vertices may be discarded.

The last two [checks](strip_probes.log) cover all 252 source pins of the impossible eleven-vertex graph and all 90 of a feasible five-cycle. The proof covers arbitrary size. It does not cover simultaneous multi-coordinate probing, propagating exclusions between different probes, exchanging all inequalities or lifting to products.

**Completed follow-up.** [Pair checks and width proof](joint_exchange.md) perform the proposed two-pin test. The integer step rejected 720 additional pairs on the eleven-vertex example, enough for common support to refute it. There are also impossible strips surviving even linear width in the number of holes. [Global kernel recovery](strip_kernel.md) constructs witnesses or rejects two infinite classes outside the reach of this local analysis.

## Current checkpoint

**Combined lower bound, proof draft.** [One family of impossible strips](combined_bound.md) tests shared conditional probabilities, PSD moment matrices, signed integer supports, bounded-width exclusion exchange, expanded algebraic proofs with reuse, and adaptive branching. The proof gives a superpolynomial size bound for the specified hybrid. Its essential steps are [the common support construction](combined_construction.md) and [compression before the algebraic size–degree argument](combined_algebra.md). A separate argument gives a short refutation if the hidden parity definitions can be introduced with their encoding map. This is a limitation of the specified proof rules and does not establish a bound on all project algorithms. An [internal audit](combined_audit.md) repaired the use of shared input values in the support argument and checked the size calculation directly. Independent review is outstanding.

**What the transformations preserve.** [The marked-cell theorem](../marked_cell.md) carries an arbitrary predicate through exact-one equations and the strip into a cell shared by every completion of a given maximum description. The maximum dimension, completion count, normalized score distribution and the output of the initial winner together fail to determine whether a specified digit ever appears. The latter question remains NP-complete even with a supplied completion. Changing one placement weight gives an equivalent threshold test. For the quantum compiler the required information is a signed count of two marked digits. The lower bound applies only to procedures querying individual output labels. [Finite check](../marked_cell_check.py)

**Averaging proof.** [Derivation and counterexamples](isolation_estimator.md) correct the earlier goal. With arbitrarily small strict root slack the estimator conditions are equivalent to constructing one isolating vector in the same weight range. Local tables give explicit estimators for overlapping pair choices and bounded-arity affine constraints. Requiring every successful vector to expose compatible cheapest local options would already decide SAT. Keeping all mask suffixes free of minimum ties can fail for every prefix assignment in a prescribed order. General deterministic isolation remains open here.

**Limits of two deterministic isolation arguments.** [The exchange and probability proofs](isolation_limits.md) give one polynomial-size family where every pair can be the only tied winners under some small weights, yet weights from 1 through 3 isolate a winner. The exchange list needs exponentially many changes. On the graph-based exact-one systems, deterministically estimating the original random isolation failure probability to additive error 0.01 would imply P = NP. A one-sided bound with a provable averaging inequality remains a distinct possible approach. No general bound of that kind or deterministic zero-versus-one SAT algorithm is established.

**Deterministic isolation.** [Small exchanges](maximum_isolation.md) suffice for a polynomial-range score with a unique minimum among maximum descriptions, even with exponentially many ties. A single equation-independent score can need exponential range. The case of unrestricted input-dependent small scores remains open here. [The graph reduction](isolation_reduction.md) proves that the greatest dimension on edge triples equals the independence number. It gives direct extraction on bipartite graphs. On unrestricted systems and the three-symbol strips, returning a maximum description or producing a test that accepts exactly one and rejects every other description is equivalent to P = NP, even when all maxima contain the supplied solution. A filter allowed to accept smaller masks has a different guarantee.

**Solution structure.** The [exact-one argument](solution_structure.md) classifies the possible uniform Boolean operations on the entire set of completed grids. Three attainable digits in a cell force every such operation to copy an input. Otherwise the solutions decompose into independent binary choices. Recognizing the latter property is coNP-complete even with a completed grid supplied. This also limits explicit lossless unions of 2-CNF and affine descriptions.

**Different decision guarantee.** Given only the promise that each cell has at most two attainable digits, [deciding existence is deterministically equivalent to the zero-versus-one SAT promise problem](hidden_support.md). The proof uses a uniquely determined maximum support, even when the number of grids is exponential. With no promise the list of maximum supports can itself be exponential. Random isolation gives no deterministic guarantee. The proof does not settle P versus NP. No solver changes were made.

**Frozen solver result.** At 9caf016 (source revision `9caf016ed9`), the default [complete Python classifier](complete.py) has worst-case time $2^{\Theta(n^2\log n)}$ on boards of side $n=b^2$. [The proof](frozen_cost.md) forces exhaustive work before a contradiction. On the [NP-complete three-symbol strips](frozen_strip_cost.md) the same classifier takes $2^{\Theta(b)}$ in the worst case, even accounting for the capped counter. Both constructions are impossible boards, so stopping at the first witness would not rescue this version. This closes the polynomial-runtime claim for this algorithm. It leaves the complexity classes and the cost of other algorithms open.

The deterministic polynomial target is still unresolved. The earlier kernel bound is $3^r$ times a polynomial when the recovered graph matrix is positive semidefinite of nullity $r$. It is independent of the earlier packing parameter. The fixed-width tests combined with this unconditioned matrix still leave an NP-hard problem. The adaptive lower bound concerns only branches refuted by the specified local and linear rules. It neither settles general algorithms nor covers merging subproblems.

**Pinned global tests.** [The follow-up proof](pinned_vectors.md) constructs vector assignments respecting every locally retained tuple on the high-girth examples. The vector solution can share all its single-coordinate fractional values with the linear test. The lower bound concerns the specified proof rules. It does not apply to arbitrary algorithms or general semidefinite hierarchies.

**Shared probabilities.** [The new solver](global_pairs.md) enforces the same pair probabilities across all one-bit conditionals. When the forced literal spans cover recursively, Gram projections recover a unique distribution in polynomial time or reject that table. An impossible 4,774-blank strip has consistent triples and a PSD pair matrix. The solver abstains there.

**Universal decision.** [The proof draft](shared_hardness.md) reduces positive one-in-three SAT to extension of a prescribed rational pair table. Both yes and no instances admit mutually consistent local probability tables through any prescribed fixed width and corresponding PSD checks. A second layer handles the specified signed integer support tests. The reduction itself supplies the tables. It does not give a polynomial decision procedure.

**Correction after the joint audit.** Even a unique realizing distribution can defeat the rank splitter. [Section 4 of the audit](../joint_proof_audit.md#4-a-correction-to-the-previous-checkpoint) gives all three outcomes for the same strip. A table can have one, several or no global realizations while the board remains solvable. The composition theorem still has no coverage proof. Universal safe progress already implies decision, and a reduction preserving only existence can alter the count comparison needed for the quantum transfer.
