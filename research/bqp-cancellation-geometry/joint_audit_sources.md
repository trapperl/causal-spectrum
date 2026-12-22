# Sources and proof dependencies

[Audit](joint_proof_audit.md) · [Comparison theorem](joint_counting_proof.md)

The reference snapshot is 3b85085 (source revision `3b8508504c`, [snapshot](README.md)). GitHub's branch comparison showed that the two quantum research tips and both previous Sudoku tips are ancestors of the shared-marginals tip. Main is also an ancestor. The two divergent physics and architecture branches showed no separate BQP or Sudoku research tree in the path inventories. This review covers the complexity project in the research directory, including the early rounds collected in its README. It excludes the physics research.

I checked all 190 Markdown files against the Git blob IDs in the recursive tree, screened them for relevant claims and grouped them below by the inference they might support. There are 130 in the quantum track including the protocols, and 60 in Sudoku. Each appears once below. I followed the proofs and implementation paths needed for the common argument in more depth. This is a dependency audit. It is neither a line-by-line formal verification of the archive nor a rerun of all historical experiments.

## Dependencies actually used

| Claim | Where I checked it | Scope |
|---|---|---|
| The cubic has the correct sign and normalization | [Round 67](cancellation_geometry_v67_proof.md), [decision_polynomial and polynomial_gap](bqp_experiment_v5.py) | The variable mask counts all free bits. The denominator is set by half the observable's Hadamard count. The exact evaluator has explicit resource caps. |
| Phase size and relative margin can diverge after simplification | [Affine elimination](promise_width.md), [memory derivation](memory_test.md) | Uses the displayed reduced phase. No general lower bound against symbolic evaluation is assumed. |
| Each accepting string yields one completed strip | [Strip construction](sudoku/strip_theorem.md), [wiring](sudoku/sparse_strip.py), [contraction](sudoku/strip_decision.py) | The proof fixes the outside clues. The verification circuit uses deterministic gate tuples. Neither the optional projections nor the masked reduction are used to preserve counts. |
| Complete solvers can fall back on search | [Classifier](sudoku/complete.py), [XOR solver](sudoku/xor_solver.py) | The exact-cover fallback and the loop over split buckets are visible in the implementation. This observation alone is not a lower bound. |
| An extractor can stop on a unique law | [Matrix checks and split rule](sudoku/global_pairs.py), [rank argument](sudoku/global_pairs.md) | The three exact matrices in the audit separate the split rule from realizability. No floating-point optimization is needed. |
| Counting argument in the new proof | [Verifier construction and isolation proof](joint_counting_proof.md) | Self-contained apart from standard circuit simulation, the strip bijection and the stated quantum gate model. Neither the oracle discussion nor the newest hierarchy draft is needed. |

## Quantum computation

### Quantum archive and coverage

The original rounds record rank lifts, signed interfaces, conditioning, search budgets and structured successes. The two audits separate exact identities, information retained by a plan and total work. Only the identity is automatic for arbitrary gates.

[README](README.md) · [compiler guide](compiler_guide.md) · [tool inventory](tool_inventory.md) · [decision-research-plan](decision-research-plan.md) · [proof audit](proof_audit.md) · [universal audit](universal_audit.md)

### Fourier compilation and the observable

Parity pairs, hidden planes, nonlinear readouts and symbolic signs solve specified layouts. Round 67 supplies the all-circuit cubic identity used here. Round 68 rules out relying on width of the raw polynomial.

[Round 59 proof](cancellation_geometry_v59_proof.md) · [Round 60 proof](cancellation_geometry_v60_proof.md) · [Round 61 proof](cancellation_geometry_v61_proof.md) · [Round 62 proof](cancellation_geometry_v62_proof.md) · [Round 63 proof](cancellation_geometry_v63_proof.md) · [Round 64 proof](cancellation_geometry_v64_proof.md) · [Round 65 proof](cancellation_geometry_v65_proof.md) · [Round 66 proof](cancellation_geometry_v66_proof.md) · [Round 67 proof](cancellation_geometry_v67_proof.md) · [Round 68 proof](cancellation_geometry_v68_proof.md) · [Round 69 proof](cancellation_geometry_v69_proof.md)

### Circuit protocols and replications

These establish what a frozen procedure decided at its stated settings. A finite success supplies neither an induction step nor a bound at larger sizes.

[Round 70 protocol](cancellation_geometry_v70_protocol.md) · [Round 71 protocol](cancellation_geometry_v71_protocol.md) · [Round 71 results](cancellation_geometry_v71_results.md) · [Round 72 protocol](cancellation_geometry_v72_protocol.md) · [Round 72 results](cancellation_geometry_v72_results.md) · [Round 73 protocol](cancellation_geometry_v73_protocol.md) · [Round 73 results](cancellation_geometry_v73_results.md) · [Round 74 protocol](cancellation_geometry_v74_protocol.md) · [Round 75 protocol](cancellation_geometry_v75_protocol.md) · [Round 75 replication](cancellation_geometry_v75_replication.md) · [Round 75 results](cancellation_geometry_v75_results.md) · [Round 76 results](cancellation_geometry_v76_results.md) · [scaling challenge/README](scaling_challenge/README.md) · [scaling challenge/protocol](scaling_challenge/protocol.md) · [global study/README](global_study/README.md) · [global study/protocol](global_study/protocol.md)

### Where a portfolio can abstain

Several transformations hide the original answer from a specified algorithm without changing it. A fallback may inherit the original difficulty. Limits on these representations do not automatically survive adding a new rule.

[combined coverage proof](combined_coverage_proof.md) · [combined lift proof](combined_lift_proof.md) · [universal coverage proof](universal_coverage_proof.md) · [dual width barrier proof](dual_width_barrier_proof.md) · [connected parity barrier proof](connected_parity_barrier_proof.md) · [coherent reduction barrier proof](coherent_reduction_barrier_proof.md) · [conserved weight proof](conserved_weight_proof.md) · [commuting core proof](commuting_core_proof.md) · [transported charge proof](transported_charge_proof.md) · [sparse history cuts proof](sparse_history_cuts_proof.md)

### Fair inputs and conditional averaging

The gate model contains ordinary randomized computations. Reversible suffixes, valid independence assumptions, restricted thresholds and small statistics can simplify averages. The promise alone gives no method to average arbitrary predicates.

[balanced rectangle proof](balanced_rectangle_proof.md) · [fair seed interface proof](fair_seed_interface_proof.md) · [correlated rank proof](correlated_rank_proof.md) · [factored moment proof](factored_moment_proof.md) · [live fair average proof](live_fair_average_proof.md) · [shared threshold proof](shared_threshold_proof.md) · [weighted conditioning proof](weighted_conditioning_proof.md) · [yes phase certificate proof](yes_phase_certificate_proof.md) · [site label counts proof](site_label_counts_proof.md) · [shared value messages proof](shared_value_messages_proof.md)

### Histories and normalization

Signed aggregation preserves the observable when scale and residuals are carried correctly. Individual small contributions and low squared mass can conceal a large signed total. A progress measure also needs an affordable separating test.

[affine branch expansion proof](affine_branch_expansion_proof.md) · [affine trace groups proof](affine_trace_groups_proof.md) · [cancellation budget](cancellation_budget.md) · [diagonal history proof](diagonal_history_proof.md) · [history balance](history_balance.md) · [history separation](history_separation.md) · [input diagonal groups proof](input_diagonal_groups_proof.md) · [rewrite budget](rewrite_budget.md)

### Readouts, guards and parity sectors

The gain comes from proved support, restricted control forms, sparse couplings or small interfaces. The general compiler does not ensure these hypotheses. Recovering one of these structures on a constructed family cannot establish universal coverage.

[aligned branch proof](aligned_branch_proof.md) · [chain cancellation proof](chain_cancellation_proof.md) · [joint pauli readout proof](joint_pauli_readout_proof.md) · [late readout proof](late_readout_proof.md) · [local basis readout proof](local_basis_readout_proof.md) · [multiple zero guards proof](multiple_zero_guards_proof.md) · [pinned quadratic proof](pinned_quadratic_proof.md) · [quadratic fourier transport proof](quadratic_fourier_transport_proof.md) · [quadratic sector proof](quadratic_sector_proof.md) · [quartic controls](quartic_controls.md) · [quartic readout decision](quartic_readout_decision.md) · [quartic readout proof](quartic_readout_proof.md) · [reachable readout proof](reachable_readout_proof.md) · [separator walsh proof](separator_walsh_proof.md) · [shared guard coverage limit](shared_guard_coverage_limit.md) · [shared guard forms proof](shared_guard_forms_proof.md) · [supported quadratic proof](supported_quadratic_proof.md) · [surviving controls](surviving_controls.md) · [visible wire sums proof](visible_wire_sums_proof.md) · [zero guard chain proof](zero_guard_chain_proof.md)

### Evidence about a measurement

Compressed observables, overlap certificates and constraints on prepared states can decide one output. The subspace and its description matter. An affordable state-independent list of expectations or a universally sharp interval is not guaranteed.

[backward relations](backward_relations.md) · [decisive paulis](decisive_paulis.md) · [global measurement](global_measurement.md) · [invariant spaces](invariant_spaces.md) · [joint pattern proof](joint_pattern_proof.md) · [outcome overlap proof](outcome_overlap_proof.md) · [output pattern evidence proof](output_pattern_evidence_proof.md) · [paired disagreement proof](paired_disagreement_proof.md) · [pairing evidence proof](pairing_evidence_proof.md) · [parity class overlap proof](parity_class_overlap_proof.md) · [parity moment proof](parity_moment_proof.md) · [pauli block join proof](pauli_block_join_proof.md) · [preparation constraints](preparation_constraints.md) · [prefix interface proof](prefix_interface_proof.md)

### Induction, relevance and discarded work

Counting single-wire keys does not bound all predicates needed to combine them. Classification of a supplied sector or the relevance of one label can encode the original answer. Shortening needs smaller valid subcalls and a total bound.

[conditional agreement proof](conditional_agreement_proof.md) · [induction measure proof](induction_measure_proof.md) · [interval refit](interval_refit.md) · [prefix discard proof](prefix_discard_proof.md) · [recursive shortening](recursive_shortening.md) · [reduced key proof](reduced_key_proof.md) · [residual summaries proof](residual_summaries_proof.md) · [single wire induction](single_wire_induction.md) · [suffix relevance proof](suffix_relevance_proof.md) · [two wire mass reduction](two_wire_mass_reduction.md)

### Spectral, geometric and projection arguments

A sign, winding, violation or projection can suffice as an observable. Even a constant spectral gap can coexist with exponentially many coordinates or a tiny raw determinant. A proof must include the cost of discovering and evaluating a certificate.

[circuit winding](circuit_winding.md) · [collective influence](collective_influence.md) · [gap sign](gap_sign.md) · [gate inequalities](gate_inequalities.md) · [gate scores](gate_scores.md) · [influence space](influence_space.md) · [joint turns](joint_turns.md) · [path selection](path_selection.md) · [projection influence](projection_influence.md) · [projection rounds](projection_rounds.md) · [winding reduction](winding_reduction.md)

### Compilers, normal forms and reuse

Normalization can be order-independent while the residual is large. The memory example separates quadratic slicing from tree reuse. Cheap reuse in turn requires a bound on distinguishable residual functions or another verified evaluation rule.

[block compiler](block_compiler.md) · [function compiler](function_compiler.md) · [joint compiler](joint_compiler.md) · [memory test](memory_test.md) · [network compiler](network_compiler.md) · [parity sets](parity_sets.md) · [predictive compiler](predictive_compiler.md) · [product compiler](product_compiler.md) · [promise grid proof](promise_grid_proof.md) · [promise width](promise_width.md) · [reuse compiler](reuse_compiler.md) · [rewrite compiler](rewrite_compiler.md) · [switching frames proof](switching_frames_proof.md) · [switching proof](switching_proof.md)

## Sudoku and NP

### Sudoku entry points and exact reductions

The strip with outside clues intact preserves the number of solutions. Complete search supplies termination. The XOR quotient can change counts. The comparison proof uses only the one-to-one construction.

[README](sudoku/README.md) · [proof status](sudoku/proof_status.md) · [strip theorem](sudoku/strip_theorem.md) · [complete](sudoku/complete.md) · [universal](sudoku/universal.md) · [xor proofs](sudoku/xor_proofs.md)

### Linearization, arithmetic and uniqueness

Congruences, moments, shared suffixes and nonlinear branching help on different families. A unique grid need not have a short deduction in a specified proof system. Large caches or many quadratic slices constrain those algorithms only.

[arithmetic](sudoku/arithmetic.md) · [balance](sudoku/balance.md) · [census](sudoku/census.md) · [moments](sudoku/moments.md) · [nonlinear](sudoku/nonlinear.md) · [path laws](sudoku/path_laws.md) · [shared](sudoku/shared.md) · [uniqueness](sudoku/uniqueness.md)

### Counting and discovery

Counting, matching, spectral and overlapping inequalities can prove contradictions. Finding a witness to a particular weighted obstruction is useful when one exists. A bound can hold without simultaneous attainment, and not every instance has a known decisive obstruction.

[attainment](sudoku/attainment.md) · [capacity](sudoku/capacity.md) · [discovery](sudoku/discovery.md) · [discovery limit](sudoku/discovery_limit.md) · [focus](sudoku/focus.md) · [focus proof](sudoku/focus_proof.md) · [global counts](sudoku/global_counts.md) · [odd layers](sudoku/odd_layers.md) · [overlap](sudoku/overlap.md) · [reserve](sudoku/reserve.md) · [solving](sudoku/solving.md) · [squares](sudoku/squares.md) · [tight](sudoku/tight.md)

### Transformations and discovery of representations

Learned operations, permutations and compositions preserve feasibility under verified compatibility or lift conditions. The test language, search and remaining problem must all be charged. Experiments with learned rules have no general completeness proof.

[alphabet plan](sudoku/alphabet_plan.md) · [borrow](sudoku/borrow.md) · [composition](sudoku/composition.md) · [invent plan](sudoku/invent_plan.md) · [invent second](sudoku/invent_second.md) · [invention](sudoku/invention.md) · [map plan](sudoku/map_plan.md) · [maps](sudoku/maps.md) · [operations](sudoku/operations.md) · [palettes](sudoku/palettes.md) · [phases](sudoku/phases.md) · [relations](sudoku/relations.md) · [representations](sudoku/representations.md) · [requirements](sudoku/requirements.md) · [rotation](sudoku/rotation.md) · [semantic plan](sudoku/semantic_plan.md) · [substitutions](sudoku/substitutions.md) · [transforms](sudoku/transforms.md) · [witness plan](sudoku/witness_plan.md)

### Elimination, smaller descriptions and progress

A verified section lets the solver discard detail for witness recovery. Local repairs can require a full solution. Profile size and interface width remain assumptions. Universal safe progress already suffices to solve decision by iteration.

[conditional](sudoku/conditional.md) · [folding](sudoku/folding.md) · [joint](sudoku/joint.md) · [joint proof](sudoku/joint_proof.md) · [orbit coordinates](sudoku/orbit_coordinates.md) · [postpone](sudoku/postpone.md) · [profiles](sudoku/profiles.md) · [rigid](sudoku/rigid.md) · [simplification](sudoku/simplification.md)

### Pins and global consistency

Fractional, signed-integer and vector checks impose different necessary conditions. Small kernel nullity and recursively covering literal spans permit recovery in different domains. The extension hardness draft is not required for the common theorem.

[global pairs](sudoku/global_pairs.md) · [joint exchange](sudoku/joint_exchange.md) · [pinned vectors](sudoku/pinned_vectors.md) · [shared hardness](sudoku/shared_hardness.md) · [strip kernel](sudoku/strip_kernel.md)
