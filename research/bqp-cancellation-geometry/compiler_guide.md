# Where to resume the classical compiler proof

[Joint proof audit](joint_proof_audit.md) · [One comparison for both problems](joint_counting_proof.md) · [Source index](joint_audit_sources.md)

[Original research archive](README.md) · [Proof audit](proof_audit.md) · [Frozen benchmark](global_study/README.md) · [Latest application and theorem](memory_test.md)

**Goal.** Given the gates and one output bit, decide whether its probability is at most 1/3 or at least 2/3, assuming one of those alternatives holds. Count the entire deterministic classical cost, including failed searches and changes of representation. Exact probabilities are useful for tests. A certified choice suffices for the proof.

**Current result.** [Affine summation](promise_width.md) has an order-independent result for any fixed cubic phase. The [memory calculation](memory_test.md) shows that a large, irreducible phase can still have a short evaluation. Neither its dimension, its amplification exponent nor its minimum number of simultaneous parity restrictions has a universal logarithmic bound under the promise. The missing theorem is about the cost of *finding and combining* sufficient summaries.

## What to run first

From this research directory with Python 3.12, pass only native gates and the measured wire to the solvers. Evaluation starts from all zeros. This example uses a generator solely to construct the input.

~~~python
from memory_test import balanced, circuit
from promise_width import evaluate

for shared in (False, True):
    gates, out, _ = circuit(balanced(3), shared)
    probability, stats = evaluate(gates, out, tables=True)
    print(probability, stats)
~~~

For a new circuit try [global_measurement.solve](global_measurement.py) for the commuting test and capped contraction. [promise_width.evaluate](promise_width.py) implements a separate pass for the full affine kernel and a shared parity, with optional capped tables. Unresolved means the method stopped. It supplies no evidence for the excluded interval. Charge both attempts when using both. For small cases compare against [reference](bqp_experiment_v5.py) independently.

## Index by obstruction

| If the calculation stalls here | Reuse these notes and tools |
| --- | --- |
| Following the requested measurement | [Single-wire induction](single_wire_induction.md), [backward relations](backward_relations.md), [constraints from preparation](preparation_constraints.md), [decisive Pauli measurements](decisive_paulis.md) |
| Too many observable terms | [Switching representations](switching_proof.md), [parity moments](parity_moment_proof.md), [invariant spaces](invariant_spaces.md), [global measurement](global_measurement.md) |
| Bounding everything left at once | [Projection influence](projection_influence.md), [influence space](influence_space.md), [projection rounds](projection_rounds.md), [collective influence](collective_influence.md) |
| Deciding which gate or direction matters | [Joint turns](joint_turns.md), [path selection](path_selection.md), [gate scores](gate_scores.md), [interval refits](interval_refit.md), [recursive shortening](recursive_shortening.md) |
| Compiling functions from the gate list | [Function declarations](function_compiler.md), [Hadamard rewrites](rewrite_compiler.md), [predicting diagram cost](predictive_compiler.md), [joint phase](joint_compiler.md) |
| Simplifying a cubic before branching | [Order independence](promise_width.md), [minimum parity sets](parity_sets.md), [hidden blocks and their interfaces](block_compiler.md), [reuse and decision certificates](reuse_compiler.md) |
| Charging work across transformations | [Cancellation budget](cancellation_budget.md), [rewrite budget](rewrite_budget.md), [history balance and normalization](history_balance.md), [history separation](history_separation.md) |
| Nonlinear functions survive the reduction | [Products of quadratics](product_compiler.md), [function networks](network_compiler.md), [quartic controls](quartic_controls.md), [surviving controls](surviving_controls.md) |
| Assessing whether a claim could be universal | [Universal audit](universal_audit.md), [proof techniques and failure modes](proof_audit.md) |

## Earlier proposal for studying reuse

The [joint audit](joint_proof_audit.md) treats this as a conditional research direction. No universal bound on discovery and combination has been established.

For a cut between a subcalculation and its surroundings, two boundary conditions can share work if they give the same response to every permitted continuation. The memory example needs only two possible incoming values. Revisit [hidden block interfaces](block_compiler.md) and [reuse bounds](reuse_compiler.md) to look for these responses without being given a tree. The key cost includes recognizing equivalent responses, composing them and certifying the final decision. A bound on the number of distinct answers alone would leave the search cost open.

## Keep the evidence separate

The [original challenge](scaling_challenge/README.md), [second study](global_study/README.md) and [retrospective checks](promise_width_checks.log) have different protocols. The memory study has an analytic reference and was designed to test a proof claim. It supplies no new blind benchmark score. The main Quantum Reality research program is separate.

[Sudoku side quest](sudoku/README.md) reuses the binary kernel to test deductions on overlapping constraints. The game and its experiments have separate checks and scores.
