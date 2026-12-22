# Ninefold and the Sudoku side quest

[Universal proof attempt, discovery cost and the missing bound](universal_attempt.md)

[Why reusable cubic equations suffice on the selector examples](cubic_proofs.md) · [Implementation](cubic_proofs.py) · [Checks](cubic_proofs_checks.py)

[A width lower bound for every selector order](selector_width.md) · [Construction](selector_width.py) · [Checks](selector_width_checks.py)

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

[Internal proof audit](combined_audit.md) · [Lower bound for combined deductions](combined_bound.md) · [Construction](combined_construction.md) · [Algebraic reuse](combined_algebra.md) · [Component checks](combined_checks.py)

[Deriving the averaging bound and testing its limits](isolation_estimator.md)

[Why listing exchanges and estimating tie probabilities fail as shortcuts](isolation_limits.md)

[Deterministic isolation by small exchanges](maximum_isolation.md) · [Finding a maximum description and its equivalence to P = NP](isolation_reduction.md)

[Structure of all completions](solution_structure.md) · [When the supported choices are hidden](hidden_support.md)

[Worst-case proof for the frozen solver](frozen_cost.md) · [Three-symbol lower bound](frozen_strip_cost.md) · [Reproduction log](frozen_cost_checks.log)

[One shared table and exact reconstruction](global_pairs.md) · [Hardness of extending prescribed probabilities](shared_hardness.md) · [Exact checks](global_pairs_checks.log)

[Pair probes and a search lower bound](joint_exchange.md) · [Recovering assignments from a singular matrix](strip_kernel.md) · [Pinned vector proof](pinned_vectors.md) · [Current checkpoint](proof_status.md#current-checkpoint)

[Universal proof status](proof_status.md) · [Three-choice Sudoku theorem](strip_theorem.md) · [Decision pass](strip_decision.py) · [Reproduction](sparse_checks.log)

[Offline game](Ninefold.html) · [Research solver](sudoku.py) · [Trial comparison](ablation.log) · [Generated puzzles and solutions](fresh.log) · [Back to the quantum compiler](../compiler_guide.md)

[Follow-up · A unique grid beyond our binary deductions](uniqueness.md) gives a degree lower bound, a solver using arithmetic modulo three and the complexity of always finding a sound move.

[Letting the equations choose the arithmetic](arithmetic.md) covers integer projection, the 57-puzzle comparison and the limit of changing moduli.

[How many questions make all the products linear?](nonlinear.md) connects the quantum parity compiler to Sudoku, bounds the cost before branching and proves a limitation for adaptive trees of nonlinear binary questions.

[Can shared calculations close the gap?](shared.md) gives a reusable exact solver, a size lower bound for a specific cache on unique grids and a way past that bound using integer projection.

[Solving Sudoku with shared pairs](solving.md) adds product projection over the integers, a faster test for incompatible placements and a one-step deduction mode in Ninefold. Includes the 21-clue example and the 1,200-puzzle follow-up.

[What would a universal proof require?](capacity.md) tests the app on 20 independent puzzles, constructs an obstruction to local deductions and uses a global counting rule to solve the resulting family in compressed form.

[Discovering sums of squares](squares.md) combines integer elimination, shared pair support and exact certificates. It compares a global quadratic search with integer bounds proved on smaller groups. [Combined Python solver](combined.py) · [Replayable proofs](square_certificates.json)

[Discovering overlapping bounds](overlap.md) shows how shortest odd cycles reveal groups even across linked conflicts, proves polynomial-time deductions on several families and gives a counterexample. [Replayable proofs](overlap_certificates.json) · [Ordinary-grid comparison](overlap_panel.log)

[When can the solver find a hidden counting proof?](discovery.md) gives a polynomial search theorem for mapped patterns of fixed treewidth and solves the previous diagonal counterexample. [A limit and a different test](discovery_limit.md) covers the obstruction and a walk-based way past it. [Sudoku tests](reuse_board.log) · [Proof checks](reuse_checks.log)

[A complete solver and its cost](complete.md) includes the [general classifier](complete.py), an [exact parity counter](trellis.py), a [construction for blank bands](bands.py) and the distinction between completeness and polynomial time. [Verification](complete_checks.log) · [1,277 boards](complete_panel.log)

[One solver for Sudoku, 3-SAT and graph coloring](universal.md) uses a common XOR representation, reversible simplifications and exact probabilities of constraint failures. [Proofs and limits](xor_proofs.md) · [Common solver](xor_solver.py) · [Test panel](xor_panel.log)

[Discovering which decisions can wait](postpone.md) tests whether choices can be restored later, including whole cycles. [Python pass](postpone.py) · [Controlled comparison](postpone_panel.log) · [Integrated checks](postpone_run.log)

[Finding transformations before finding a solution](transforms.md) uses the original binary kernel to discover joint swaps and tests conditional one-way repairs. [Solver](transforms.py) · [Replay and controls](transform_checks.log)

[Can a solver discover what information it is missing?](invention.md) learns local equations from unnamed tables, invents product features after counterexamples and infers modular arithmetic. [Engine](invent_engine.py) · [Fresh comparison](invent_second.log)

[Learning which variables belong together](representations.md) uses forbidden patterns to separate independent constraints, learns new symbols and connects table choices to the Sudoku pair rule. [Opt-in solver](adaptive.py) · [Fresh tests](semantic_transfer.log) · [Sudoku and controls](adaptive_checks.log)

[Learning transformations from conflicts](maps.md) checks when the solver can move a choice without knowing a completion, proves a limit even with exponentially many solutions and tests a one-path construction. [Verified maps](map_search.py) · [Integrated results](map_integration.log) · [Construction controls](witness_transfer.log)

[Can we prove that one move is safe?](conditional.md) gives a safe deletion rule, a replayable proof on the 198-completion obstruction and the remaining universal progress question. [Solver](conditional.py) · [Certificate](conditional_198.json) · [Checks](conditional_checks.log)

[When a conditional repair would have to solve the whole Sudoku](rigid.md) gives a family of unique puzzles that defeats the nonconstant repair rule and shows why binary parity solves it. [Generator](rigid.py) · [Optional parity step](rigid_strip.py) · [Checks](rigid_checks.log)

[When repairs and all single-placement modular tests stall together](balance.md) constructs a unique family, proves a counting rule can discover a move and verifies 49 certificates. [Counting pass](balance.py) · [Certificates](balance_proofs.json) · [Checks](balance_checks.log)

[When counting pairs creates a new equation](moments.md) proves a limit of the previous counting pass and gives a polynomial solver for two families using pair counts and elimination modulo three. [Solver](moments.py) · [Certificate](moment_proof.json) · [Checks](moment_checks.log)

[Passing learned laws between representations](path_laws.md) shows how to preserve all additive equations and congruences of a layered path calculation. [Compressor](path_laws.py) · [Checks](path_law_checks.log)

[How many line constraints can we remove?](census.md) uses counts to solve trees of partially constrained planes and construct a single completion when there are many. [Solver](census.py) · [Checks](census_checks.log)

[Discovering groups that become equations](tight.md) finds hidden shortages and tight sets by matching, then proves exactly which moduli expose an obstruction on a prime-power family. [Solver](tight.py) · [Saved proof](tight_proof.json) · [Checks](tight_checks.log)

[Discovering transformations when grouping stalls](borrow.md) learns replacements that depend on a second choice. It proves why repeating those reductions solves an unbounded family and where the procedure stalls. [Solver](borrow.py) · [Parity discovery](local_maps.py) · [Certificates](borrow_proofs.json) · [Checks](borrow_checks.log)

[Changing whole groups at once](phases.md) reduces a region to two variables with a verified extension for every legal pair. A complementary square test handles a family where earlier grouping and parity stall. [Solver](phases.py) · [Saved proofs](phase_proofs.json) · [Checks](phase_checks.log)

[Finding where to apply a transformation](focus.md) locates hidden square proofs, joins local transformations and learns weights when every unweighted subset fails. [Proof and limit](focus_proof.md) · [Solver](focus.py) · [Checks](focus_checks.log) · [Sudoku results](focus_strip.log)

[Which choices must be considered together?](joint.md) turns products into possible label classes and applies weighted bounds to the groups left out. [Proof route and limits](joint_proof.md) · [Solver](joint.py) · [Parity reduction](joint_slices.py) · [Replay records](joint_proofs.json) · [Checks](joint_checks.log)

[Finding groups when every cheap cut ties](odd_layers.md) uses shortest odd cycles, the binary kernel and a second round of counting to recover hidden groups even when they overlap. [Solver](odd_layers.py) · [Checks](odd_checks.log) · [Sudoku replay](odd_proof.json)

[Discovering a rotation from conflicts](rotation.md) learns cyclic coordinates and classifies all 34 optimal selections for the 136-choice example. [Interactive replay](Rotation.html) · [Solver](rotation.py) · [Checks](rotation_checks.log)

[Can the solver learn the operation itself?](operations.md) fills binary tables from conflicts, verifies inequivalent laws on the same graph and recovers two unknown tables from structured Sudoku clues. [Interactive comparison](Operations.html) · [Table solver](operations.py) · [Sudoku](operation_grid.py) · [Checks](operation_checks.log)

[What must an operation do?](requirements.md) derives exact conditions from the final checks, learns a selection rule on the Petersen square and proves a limit on dropping Sudoku coordinates across the 57 archived puzzles. [Sudoku solver](requirement_grid.py) · [Conflict rules](requirements.py) · [Replay](requirement_proofs.json) · [Tests](requirement_checks.log)

[Combining smaller operations](composition.md) finishes all 57 archived grids without placement trials, rules out sums of partial addresses for each grid and gives a limit on local combinations. [Interactive replay](Composition.html) · [Solver](composition.py) · [Checks](composition_checks.log) · [Certificates](composition_proofs.json)

[Discovering global counts](global_counts.md) turns shared resources into new inequalities, learns request scores, proves a bounded-weight discovery guarantee and uses products when every individual scoring fails. [Nine-pool demonstration](GlobalCounts.html) · [Solver](global_counts.py) · [Tests](global_checks.log) · [Proofs](global_proofs.json)

[When do several choices fill a pool together?](reserve.md) solves the two-request example, learns new counting and modular contradictions, and constructs a different valid completion on a second Sudoku. [Solver](reserve.py) · [Checks](reserve_checks.log) · [Replay data](reserve_proof.json)

[Which choices are mandatory when a group fills?](attainment.md) proves polynomial enumeration at the counting bound, solves the two exception puzzles and locates a boundary between two and three possible fillings per group. [Solver](attainment.py) · [Sudoku extraction](guarded_choices.py) · [Proof records](attainment_proof.json) · [Checks](attainment_checks.log)

[Recovering substitutions from larger representations](substitutions.md) reduces the previous 31 groups to five binary choices, proves when the reduction works through two encodings and gives an infinite limit. [Solver](substitutions.py) · [Tests](substitution_checks.log) · [Certificate](substitution_proof.json)

[When do choices become sets?](palettes.md) recovers hidden color sets, proves discovery on ordered and reciprocal pairs, and repeats the reduction on 540 rows. [Solver](palette_sets.py) · [Checks](palette_checks.log) · [Certificates](palette_proof.json)

[When the remaining choices force containment](relations.md) derives an exact cutoff for mixed directions and shows how a single missing connection changes it. [Solver](palette_relations.py) · [Checks](relation_checks.log) · [Certificates](relation_proof.json)

[Which kinds of simplification can be universal?](simplification.md) connects projections and witness restoration, then proves a limit on positive Boolean deductions using a single cell in a solvable Sudoku. [Matching construction](matching_projection.py) · [Checks](matching_projection_checks.log)

[Discovering a smaller problem with a guaranteed way back](folding.md) proves order-independent merging of proportional counts, recovers hidden matching problems from clues and shows when every pair merge can fail. [Table solver](margin_folding.py) · [Sudoku integration](band_projection.py) · [Checks](folding_checks.log)

[When differences can be merged](orbit_coordinates.md) discovers joint rotations, solves the earlier pair-merge obstruction and shows why some solutions must break symmetry. [Solver](orbit_coordinates.py) · [Tests](orbit_checks.log) · [Certificates](orbit_proofs.json)

[How much of the starting row must we remember?](profiles.md) solves the 36×36 obstruction, discovers independent matching choices and proves a family needs unboundedly many whole-row patterns while local bits suffice. [Solver](profile_solver.py) · [Checks](profile_checks.log) · [Certificate](profile_proof.json)

Download **Ninefold.html** and open the file in a browser. Choose **New puzzle → Explore 50 puzzles**, or **Enter your own puzzle**. For paste, supply nine rows of nine digits with dots or zeros for blanks. You can also enter clues on a blank board. Select a cell, use the pad or keyboard and toggle Notes with N. Arrow keys move and Backspace erases. Undo reverses a hint or solution. The board saves locally when the browser permits it.

Choose **New puzzle → Try the 21-clue puzzle → Deduce forced digits**. The solver uses single choices, integer projection and shared pairs. If needed it tests up to 24 placements individually. It may leave a partial grid. **Solve puzzle** tries these rules first and can finish by iterative search. **Check** independently looks for a second completion. Longer searches run in batches until a decision or cancellation. Stopping leaves the board unchanged. The earlier experiments below use different solver versions.

## What transfers from the quantum project?

Sudoku has unknown digits constrained by overlapping rules. An assignment that looks possible in a single cell can become impossible after combining several rules. We reuse the [binary kernel routine](../bqp_experiment_v5.py) to capture those joint constraints. In Sudoku a satisfying grid is a witness. Quantum path contributions have signs and can cancel, so a surviving path alone cannot tell us which output wins.

The experiment solves **57 out of 57** selected or generated standard puzzles with a fixed-depth rule. A simpler method at the same depth also solves them all. What improved on three difficult examples was the number of conditional checks. That count alone does not establish a speedup. Binary matrix operations have their own costs.

## The rule for any square box size

Let the side length be $n=b^2$ for boxes of side $b$. Use one Boolean candidate for each cell and digit. With $N=n^3$ candidates, there are $4n^2$ groups. Exactly one candidate must hold in each cell, for each digit in each row, for each digit in each column, and for each digit in each box.

1. Restrict the clues. If a group is empty the state is impossible. A single remaining candidate rules out its competitors in all four groups. Repeat until no deletion is possible.
2. Over the binary field write the sum of each group's candidates as one. This requires an odd number. For each competing pair also impose $xy=0$. Together these equations are equivalent to exactly one.
3. Solve the linear part in affine coordinates using the project kernel with a constant coordinate. Substitute the resulting expressions into the products. Replace squares by the original bits. Treat distinct quadratic monomials as extra columns and eliminate those columns first. Keep every resulting linear relation and repeat in the smaller affine space. A contradiction rejects the state. A candidate whose affine expression is identically zero can be deleted. Relaxing the quadratic columns may miss deductions but cannot discard a valid grid.
4. In the enhanced pass, temporarily force a candidate $x$ and run the single-choice rule. If this fails then $x=0$. Otherwise, for every $y$ that disappeared we may add $xy=0$. This records consequences even of a trial that did not fail. Feed these equations to step 3. The code skips inner checks for already filled cells.
5. One outer level tests each remaining candidate by steps 1–4, deleting it only if that conditional problem is refuted. Restart after each deletion. It never recursively opens another outer level. If any candidates remain undecided, report that fact.

**Why the deductions are sound.** Any solution of the starting problem satisfies every original linear and product equation. If it contains $x$, each valid consequence under that assumption must also hold in this solution. A conditional disappearance of $y$ therefore proves $xy=0$ in all solutions. Substitution and row addition preserve all true equations. By induction every completion survives every deletion. When 81 candidates remain on a valid 9×9 board, each cell has exactly one and each group is satisfied. The independent checker also verifies the resulting digits and preservation of the original clues.

**Why this pass has polynomial cost.** At most $N$ candidate deletions can restart each closure. Each affine refinement lowers the number of free bits, at most $N$ times per fixed candidate set. There are $O(N^2)$ product equations and $O(N^2)$ monomial columns, hence even dense elimination takes polynomial time. At one step the inner probes number at most $N$ and use only single choices. The outer pass tests at most $N$ candidates per restart with at most $N$ successful deletions. These are fixed nested loops. Large polynomial costs are possible. In contrast, the independent reference search and the game can branch recursively.

**Completeness of this fixed-depth rule remains open on unique boards.** A fixed-depth pass can stop without a solution. For example, a blank grid of side at least four has completions realizing every candidate by symbol permutation, so these sound deletions cannot choose a grid. Even for uniquely solvable grids there is no proof that this pass must finish at every size. A scalable solver also has to deal with multiple solutions and unsatisfiable inputs. Standard 9×9 evidence cannot establish P = NP. For the complexity distinction see [Purdue's generalized Sudoku entry](https://www.cs.purdue.edu/homes/dickeye/games-atlas/catalogue.html).

## What the controls showed

The seven starting puzzles are development examples. Four finish by single choices alone. In the first experiment, one level of conditional algebra solved two more. Puzzle 3, with 21 clues, still had 256 candidates after 3,102 probes. We then added inner trials and learned pair exclusions. This was a change after seeing the results.

| Starting set | Single choices | One level with single choices | One level with algebra inside each probe | Two levels with single choices | Two levels with algebra and pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| 7 development puzzles | 4 | 4 | 6 | 7 | 7 |
| 50 generated puzzles | 19 | 50 | Not run in this configuration | 50 by the first level | 50 |

The generated set used seed 817302, randomized exact-cover completion, then greedy clue removal while preserving uniqueness. All 50 were generated before scoring. These self-generated cases were easier for these rules than the three hardest starting boards. They are not a representative sample of all Sudoku instances. The generator and reference checker can use exponential work.

### Did keeping the pairs actually help?

At the same two-level trial depth, all three versions solved all seven original grids. Each used the same outer probe counts on the three hard examples. The table compares the number of inner single-choice trials. Pair counts in the logs count additions per rebuild, so the same pair can be counted in later rounds.

| Puzzle | Outer probes | Plain inner probes | Algebra without learned pairs | Algebra with learned pairs |
| --- | ---: | ---: | ---: | ---: |
| 2 | 2 | 2,726 | 1,938 | 1,418 |
| 3 | 3 | 4,089 | 2,279 | 2,271 |
| 6 | 2 | 1,989 | 1,299 | 955 |
| Total | 7 | 8,804 | 5,516 | 4,644 |

For the 50 generated puzzles the two algebra versions both used 4,232 inner trials and no outer probes. Pair learning made no difference in these counts. The two-level control is important because it prevents crediting the algebra for gains from an extra level of lookahead.

## Reproduce

Run from the parent research directory with Python 3.12, assertions enabled. The older single-level calculation can be slow.

~~~sh
python -m sudoku.sudoku_checks
python -m sudoku.pair_checks
python -m sudoku.fresh
python -m sudoku.plain
python -m sudoku.ablation
(cd sudoku && node check_app.cjs)
~~~

The archived [initial run](results.log) includes 2,400 product tests and 300 partial 4×4 cases compared with all 288 completed grids. [Pair checks](pairs.log) include 300 more small grids and exact comparison with search on the development set. [Plain trials](plain.log) and the [matched comparisons](ablation.log) give the work counts. The Node script exercises the game code with simulated DOM controls, including solution checks for all 57 grids, hints, pencil marks, conflicts, multiple solutions, undo and puzzle import. It does not verify rendering.
