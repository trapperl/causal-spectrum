# Can a solver discover what information it is missing?

[Run the engine](invent_engine.py) · [Binary learner](invent.py) · [Integer learner](invent_integer.py) · [First freeze](invent_plan.md) · [Second freeze](invent_second.md)

**Result.** We can automate a limited version of representation discovery. From explicit tables of allowed combinations the program learns equations, explains some failures with concrete counterexamples, and adds features that break those counterexamples. In a follow-up it also extracts moduli directly from the tables. No completed puzzle, names of the local rules, hidden labelling, generating formula, or candidate modulus is supplied to the learner.

We supplied the mathematical language and the order of the tests. Both the training examples and transfer families were chosen by people or code written with knowledge of that language. Giving a complete local table provides much more information than a few observations. This is a test of exact rule reconstruction and transfer. It leaves open the invention of new mathematical languages, and it does not imply P = NP.

## What it found

Give the program the three allowed rows 001, 010, 100. It first learns $a+b+c=1$ over the binary field. This also admits 111. With a constant coordinate in front, the feature vector of 111 equals the XOR of the three allowed vectors. No linear equation on those coordinates can separate it. The engine notices that the product $ab$ is 1 on 111 and zero on the three allowed rows. It adds that coordinate and finds

$$
a+b+c=1\pmod 2,\qquad ab=0.
$$

These two conditions are already sufficient for exactly one choice. For a different unnamed table it learned $c=ab$. It also recovered parity and a cubic test for a three-literal disjunction. [Examples and counterexamples](invent_checks.log)

Across **all 256 relations on three Boolean inputs**, a conjunction of equations on single bits sufficed for 52, allowing products of two sufficed for 248 and allowing products of three covered 256. The last number is expected from Boolean polynomial representation. The [independent check](invent_checks.py) compares the actual accepted set with the strongest possible rejection obtainable by exhaustively generating every polynomial at the same degree.

## What transferred

We froze the binary code and protocol (source revision `4f7197e4e9`) before generating those transfer instances. The generator seeds derive from the frozen source hash. A unique case and a contradictory case are paired. The cases test controlled mechanisms and are correlated.

| First transfer suite | Single features | Add learned products |
|---|---:|---:|
| Shuffled addition tables on 4 or 8 symbols | 6/6 | 6/6 |
| Shuffled addition tables on 3 symbols | 0/2 | 0/2 |
| Equations hidden by a shared nonlinear term | 0/6 | 6/6 |
| Total | 6/14 | 12/14 |

The larger nonlinear example has 51 Boolean variables. Its two kinds of constraints, before scrambling, have the form $t=x_i+uv$ and $x_j+x_k+t+uv=b$ over the binary field. Sharing one coordinate for each identical product lets elimination cancel the mask. We supply only the permuted tables. The learned features need not give the shortest formula. Extra multiplication of equations was unnecessary on these six cases. The [old pipeline](invent_previous.log) also decided the two size-nine cases, as well as [the larger cases](invent_extra.log). The product comparison isolates what helped this learner. It establishes no speed advantage.

[Generator and independent rank checks](invent_transfer.py) · [Full transfer log](invent_transfer.log) · [Earlier pipeline on some addition cases](invent_compare_a.log) · [Additional regular networks](invent_regular.log)

**What changed after seeing the failures.** The three-symbol cases exposed a limitation of using binary equations alone. We then supplied a second method based on the project's [integer elimination](arithmetic.py). It infers divisibility conditions without a list of candidate moduli. On both missed cases it returned twelve equations modulo three and the correct decisions. The revised system decided all 14 prior cases on replay. This is a post-test improvement.

On an [additional graph experiment](invent_flow.log) the earlier no-search pipeline stalled on both three-symbol cases. The integer test refuted the impossible one. Its first version would not choose among several possible values. We added the constructive procedure proved below. The [follow-up tests](invent_followup.log) include 600 small networks checked by enumeration, and 18 flow instances with alphabet sizes 3 through 12 as listed there.

**Second freeze.** We fixed the revised code (source revision `16a6076993`) before generating another graph in that same family. It has 14 vertices, 21 edges and three independently permuted labels per edge. Each vertex lists the allowed combinations of its three incident edge labels. The hidden rule is conservation modulo three, with one version requiring a nonzero total imbalance. Each edge contributes with opposite signs at its ends. Summing the vertex requirements proves the imbalanced case impossible. Assigning every hidden value zero witnesses the balanced case.

| Fresh network | Earlier no-search pipeline | Frozen binary method | Revised engine |
|---|---|---|---|
| Balanced | Unknown | Unknown | Verified assignment |
| Imbalanced | Unknown | Unknown | Proved impossible |

The learner recovered fourteen modulo-three conditions in each case. [Exact inputs generator and comparison](invent_second.py) · [Output and witness](invent_second.log). The earlier pipeline is transform followed on unknown by enhanced with search disabled, using the same relations through the earlier table encoder. It includes pair tests, transformations, postponement and bounded probes. It is not the complete backtracking solver. This test shows transfer to a new graph inside a known family. It is not a blind test of arbitrary problem types.

**Sudoku control.** On the [existing 77 boards](invent_recheck.log) the revised engine alone completed 33 and left 44 undecided. All 33 came from the first stage. The frozen binary pass had [the same result](invent_boards.log) and left the empty 9×9 undecided. Each local table lists the one-hot rows for a requirement. Clues restrict the domains. The [prior integrated pipeline](postpone_run.log) already solved the 77 with its other methods. The new experiment remains separate from that solver.

## Why the learned equations are safe

### Counterexamples and the missing features

For each variable omit one reference label and use one indicator per other label. Include a constant 1. Given a set F of features, form the binary matrix whose rows are the feature vectors of allowed tuples. The original [binary kernel](../bqp_experiment_v5.py) gives a basis of all equations vanishing on these rows.

A forbidden tuple passes every equation precisely when its vector lies in the row span. Elimination supplies a subset of allowed rows whose XOR equals that vector. The algorithm searches for a product of indicators on distinct variables on which the equality fails. It adds that coordinate and recomputes. This breaks a particular explanation. Another explanation can survive, so a single step need not reject the tuple.

**Bounded discovery guarantee.** When the entire local Cartesian product fits the configured budget, the final test rejects every tuple that any equation in the specified degree bound could reject. An added feature is always new since the current coordinates all agree on the witness. There are finitely many candidate products. At termination every still-missed tuple has a span witness that agrees on *every* permitted product. Even the full feature set cannot reject it. The reference label requires no separate coordinate because its indicator is one plus the sum of the others over the binary field. For fixed degree the number of possible products is polynomial in the total number of explicit labels. The claim applies to the local table, with work also depending on the size of the local universe. Above the budget the code uses only the initial features and declines to certify exactness.

The global system identifies identical feature names across all constraints. Every actual solution induces a consistent assignment to these coordinates. We project the linear equations back to each local tuple, delete tuples with no possible extension in that linear system and recompute. This cannot delete a real solution. A new round requires a deletion, so only polynomially many rounds are possible. The default public pipeline tries degree one, then degree two, then the integer method on the original tables. An optional product lift is confined to the experiment code. Exact local descriptions do not guarantee an exact global relaxation.

### Learning the arithmetic

Over the integers use a constant and the unary indicators again. For a table R form the integer lattice generated by its allowed rows $u(t)$. For a vector z with first coordinate 1, membership means

$$
z=\sum_{t\in R} k_t u(t),\qquad k_t\in\mathbb Z,\qquad \sum_t k_t=1.
$$

The coefficients can be negative. The Euclidean row operations in triangular preserve the generated lattice. In the resulting echelon basis, process coordinates in increasing order. A pivot coefficient is the residual at that coordinate divided by the pivot. Requiring that coefficient to be an integer gives a congruence by clearing denominators. A coordinate without a pivot requires zero residual. Symbolic substitution thus yields an exact finite list of ordinary equalities and congruences on z. Moduli arise from denominators. The reported moduli can be redundant and are not a canonical group identification.

Share each variable's indicators across all tables. Add a private integer multiple for each congruence and use the existing integer parameterization. To test a label, simultaneously pin **all** its indicators to their true zero-one values and check feasibility over the remaining integer parameters. Every completion survives this test. In construction mode we select the first feasible label and retain that choice when there are alternatives. If only one value passes, it is recorded without a pin. Any later true completion must also use this unique value. Outside the class below a provisional choice can fail. The engine then returns unknown, and it always checks a final positive answer against the supplied tables. A contradiction before any discretionary choice is sound.

### A class with a proof of complete recovery

**Theorem.** Suppose each variable's labels can be put in bijection with a finite abelian group, possibly different groups for different variables. Suppose in those hidden coordinates each nonempty allowed table is a coset of a subgroup of the corresponding product group. No bijections, groups, subgroups or generators need be given. The integer method with construction decides feasibility and recovers a solution when one exists, including when there are many solutions.

**Proof.** A real solution gives an integer solution. Conversely take an integer solution of the indicator system. Restore the omitted label weight as one minus the other weights, then take the integer-weighted sum of the hidden group elements at each variable. This produces a genuine group element and hence a label. For any table the resulting tuple is an integer combination of its allowed tuples with coefficient sum one. To see this, the local lattice membership supplies coefficients and its unary coordinates equal the shared weights, including the omitted weight. If the table is $r+H$, that combination belongs to $r+H$, since its translation term is exactly r and H is closed under integer combinations. The decoded labels therefore satisfy all tables at once. A pinned label has exactly its own group element. Thus every set of feasible pins has a true completion. The algorithm can choose a passing label at each step without knowing the hidden decoding. Induction proves the claim. Empty relations are rejected immediately.

The promise matters. Arbitrarily permuted addition modulo m satisfies it, as do systems of affine constraints across different groups. A generic Sudoku exact-one relation need not. There is no general polynomial bound for solving all networks here. A polynomial bit implementation for this promised class can keep the local coefficient variables explicitly and use polynomial-time integer linear feasibility for each pin test. The prototype uses the project's exact sparse arithmetic. No bound on intermediate integer sizes for that pivot policy is claimed.

**Prior work.** The integer formulation is the basic affine integer programming relaxation with local tuple variables eliminated. Restoring those variables gives the signed local weights and shared unary marginals in [Ciardo and Živný, CLAP, Appendix A.2](https://www.cs.ox.ac.uk/people/standa.zivny/publications/cz23sicomp-clap-preprint.pdf). The proof above spells out why it suffices on the promised family. This work makes no claim to have invented that relaxation. The experimental contribution is testing the discovery process and tracing which representation repairs a failed case.

## Reproduce

Use Python 3.12 in the parent research directory. The replay tests require assertions. CORPUS refers to the [previous 20 Champagne files or their 1,000-file source](capacity.md). The two checksum manifests are relative to this parent directory.

~~~sh
sha256sum -c sudoku/invent.sha256
sha256sum -c sudoku/invent_second.sha256
echo '{"sizes":[2,2,2],"allowed":[[0,0,1],[0,1,0],[1,0,0]]}' | python -S -m sudoku.invent_engine
echo '{"sizes":[2,2],"relations":[[[0,1],[[0,1],[1,0]]]]}' | python -S -m sudoku.invent_engine
python -S -m sudoku.invent_checks
python -S -m sudoku.invent_transfer
python -S -m sudoku.invent_transfer --previous
python -S -m sudoku.invent_boards "$CORPUS"
python -S -m sudoku.invent_regular
python -S -m sudoku.invent_flow
python -S -m sudoku.invent_followup
python -S -m sudoku.invent_second
python -S -m sudoku.invent_recheck "$CORPUS"
~~~

Use nonnegative integer labels starting at zero and distinct variable indices per scope. In the local report binary laws are bit masks over the ordered feature list, with bit zero the constant. Each integer law gives its modulus and coefficients starting with the constant. Modulus zero denotes equality. In network mode the trace records the stages tried and the verified answer when one was found.
