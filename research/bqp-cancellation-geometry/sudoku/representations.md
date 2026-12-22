# Learning which variables belong together

[Run the pipeline](adaptive.py) · [Symbol discovery](alphabets.py) · [Factor discovery](semantic_blocks.py) · [Replay](adaptive_checks.log) · [Previous equation learner](invention.md)

**Question.** When equation discovery fails, can we change what the equations are about? The earlier program learned laws over the supplied variables. This experiment can create a variable whose values are classes of patterns spread across several original columns. It also learns when to separate independent constraints presented in a single table.

For example, in a [development case](alphabet_checks.log), the program put 00 and 01 in one class and gave 10 and 11 their own classes. The new variable has three values. Two recorded contexts distinguish the classes. Neither the grouping nor the number three was supplied to the program. The solver only sees domain sizes and permitted local tuples.

We chose the available operations and the order in which to try them. The algorithm learns the factors, blocks, distinguishing contexts and resulting equations within those limits. Failure triggers a new representation attempt. It does not synthesize arbitrary algorithms or establish a universal runtime bound.

## Results and controls

**First transfer.** We froze code and a protocol (source revision `d526cd72b7`) before generating 12 networks, with 7 or 11 hidden variables and alphabets of size 3, 4 or 5. The 12 networks consist of six pairs, each with one feasible and one infeasible version. The generator hides each symbol behind a many-to-one code on two columns. It shuffles the columns and table argument order. An invertible system uniquely determines the hidden symbols. This need not uniquely determine the raw assignments. Altering the right side of an additional equation on a fresh scope gives the infeasible variant. The matrix is checked modulo the prime divisor of the alphabet size, which is sufficient for these prime powers.

| Input to the same equation engine | Decisions out of 12 | Total permitted rows |
|---|---:|---:|
| Original columns | 2 | 4,755 |
| Group columns, retain every observed pattern | 12 | 4,755 |
| Group and merge interchangeable patterns | 12 | 2,000 |

Grouping explains the additional decisions. Merging equivalent patterns reduced the stored rows by 58%. It gave no extra decisions here. All 108 block partitions across the paired cases matched the hidden codes up to renaming. The 108 observations are correlated, since pairs reuse their codes. [Generator](alphabet_transfer.py) · [Results](alphabet_transfer.log)

**Failure and revision.** Adding a tautological unary table to each column changed the input incidence without changing any solution. Both seven-variable three-symbol controls then stalled with zero recovered blocks. We added a general step that splits independent relations and removes free factors. Its success on these same two controls is a development result.

**Second transfer.** We froze the revision (source revision `148b446af6`) before generating four new cases. Each original constraint was mixed with an independent equality between a column borrowed from another constraint and a new private label under a shuffled bijection. The new columns and rows were interleaved. There were no separate unary distractor tables. Each genuine solution extends to its own uniquely determined private labels.

| New inputs | First representation pass | With factorization and private projection |
|---|---|---|
| 7 hidden variables, feasible and infeasible | Both unknown, 0 blocks recovered | Both correct, all 7 in each |
| 11 hidden variables, feasible and infeasible | Both unknown, 0 blocks recovered | Both correct, all 11 in each |

This comparison uses the same equation engine on both outputs, with tuple-event fallback disabled. The [full pipeline replay](adaptive_checks.log) also checks the raw inputs first. These are purpose-built networks in a known family. No claim about performance on a random distribution follows. [Second protocol](semantic_plan.md) · [Generated tests](semantic_transfer.py) · [Log](semantic_transfer.log)

**Sudoku.** We ran the [earlier encoding of exact-one groups](invent_boards.py) on the 77 familiar unique boards. The equation engine alone solved 33. Creating event names for local rows and applying existing pair support finished another 33. The remaining 11 required 29 one-level probes in total, with at most 64 permitted per board. For the 44 boards reaching the event pass, 94,416 local tuple occurrences were represented by 23,604 names. All reconstructed boards were checked against clues, rows, columns and boxes. [Measured stages](alphabet_boards.log)

This recovers the coverage of [earlier specialized work](postpone.md). No new Sudoku solve-rate record or speedup is claimed. The hidden-alphabet experiments and the event calculation are different routes. The earlier transformation pipeline also solved a three-color triangle that this version left undecided even with probes. The [follow-up on learning transformations](maps.md) fixes that case. Set maps to false in the current adaptive solver to reproduce this comparison. [Integrated test](adaptive_checks.py)

## 1. Discovering the finest independent factors

Take one nonempty finite relation R. A split is exact if R equals the Cartesian product of its projections on coordinate blocks. Start with each column alone. At each step the product contains R. If their sizes agree we are done. Otherwise select a combination of projected rows missing from R. This is a counterexample to the current independence assumptions.

Shrink that forbidden combination by deleting a coordinate whenever the remaining assignments still have no supporting row in R. A single scan suffices because a supported partial assignment stays supported after deletion. The remaining assignment is minimally forbidden. Merge the current blocks it touches and repeat.

**Proof.** Every minimally forbidden assignment must lie inside a single factor of every exact decomposition. If it met multiple factors, its restriction to each would have support by minimality. The supporting rows could be combined, a contradiction. It touches at least two current blocks since the missing combination was built from allowed projections of each block. Thus every merge is necessary and strictly reduces the number of blocks. Starting at singletons, the algorithm ends at the unique finest exact decomposition. At arity k it needs at most k−1 merges. Even for a huge product, inspecting the first |R|+1 distinct combinations suffices to find a missing one. Projection, size tests and shrinking have polynomial cost in the explicit table size.

After factoring, a full unary domain imposes no restriction. A column appearing in just one factor can be projected out by retaining one witness per surviving row. Repeat because projection can expose more independent factors. Lift in reverse order. This preserves feasibility and one witness. It can change the number of solutions.

## 2. Discovering the smallest local alphabet for a fixed block

Group columns that occur in exactly the same set of remaining constraints. A block B can be treated as one variable since every table mentions all of it or none. Only patterns that actually appear in a table need to be named. We do not enumerate the block's entire Cartesian product.

Initially all observed B-patterns have one name. For each incident table and each outside assignment occurring there, split every class that contains both an accepted and a rejected pattern in that context. The program saves a pair of patterns and the separating context. At convergence two patterns have one name if and only if their accepted contexts are identical, including the table identity. The independent verifier recomputes the context sets, replays the splits and reconstructs the quotient tables.

**Proof.** A separating context forbids identifying its two patterns if replacements must preserve each table entry in both directions. Conversely equal context sets permit arbitrary substitutions, one block at a time. Therefore every raw solution projects to a solution of the quotient, and choosing any representative in every class of a quotient solution gives an original solution before private-column restoration. This is the coarsest partition with that local interchangeability guarantee for these blocks. Global equivalence could be coarser because some local contexts may never occur in a global solution.

**When recovery is guaranteed.** Suppose the exposed columns come in hidden blocks with distinct table incidence. In each block a surjective coding maps raw patterns to hidden labels. Each table is precisely the inverse image of a hidden relation. Every hidden label occurs in an allowed row of at least one incident table, and every two labels of a block are distinguished by at least one context. Then the algorithm recovers the hidden labels up to bijection. Equal labels have identical contexts. Unequal labels have a separating context, whose other labels have raw preimages by surjectivity. If the hidden relations are cosets of subgroups of products of finite abelian groups, [the earlier integer argument](invention.md) then guarantees feasibility decisions and witness construction. This extends that argument to redundant encodings with many representations per symbol. The promise is essential. It applies after preprocessing if preprocessing is used.

For an explicit input, grouping and context splitting are polynomial in the input length. One may run the integer feasibility part directly on the quotient for the promised class. As before, a polynomial bit bound for that implementation requires polynomial-time integer elimination. We do not bound coefficient growth of the prototype's sparse pivot policy. There is no conclusion here for all of NP.

## 3. Discovering shared events

When these representations fail, the pipeline can give each row of each input table a Boolean name meaning that this tuple is selected. If a specific variable value appears in exactly one row of a table, selection of that row is equivalent to the variable taking that value. We identify names across tables by transitive closure of these equalities. Inconsistent names are removed. Each table requires exactly one name. Two names conflict when they select different rows of the same table or disagree on a variable.

A solution picks compatible names covering all tables, and every such cover assigns the variables consistently. Each singleton-fiber merge equates events true on exactly the same solutions. Distinct rows of one table merged into one name cannot be true. The [old pair rule](partners.py) checks whether each possible pair has common support in each group. Optional probes assume one name, run this rule and reject the name only on contradiction. They do not nest. Deduction failure yields unknown. Unmentioned variables receive value zero.

## Verification, limits and prior work

The [first checks](alphabet_checks.log) enumerated all solutions on 1,000 small networks and compared them with the full expansions of the learned alphabets and both shared and unshared event encodings. The [factor checks](semantic_checks.log) compared every nonempty four-bit relation (65,535 total) with every two-way cut and validated the minimal forbidden patterns. There were also 600 small network checks of restoration and verdicts. These checks test soundness and allow undecided cases.

Related foundations include [Freuder on interchangeable values](https://cse.unl.edu/~choueiry/Documents/FreuderAAAI91.pdf), [binary encodings of nonbinary constraints](https://arxiv.org/abs/1109.5714) and [prime factorization of relations](https://doi.org/10.1016/j.tcs.2008.05.004). No priority claim is made for these techniques. The experiment asks how far these automatically generated representations take the project's existing mathematics.

## Run

Use Python 3.12 with the standard library from the parent research directory. The table interface uses zero-based variables and values with distinct indices per scope. The grid interface accepts a flat Sudoku grid with zero for blanks. Trials default to zero. The command prints a trace. There is no unrestricted backtracking in this pipeline.

~~~sh
echo '{"sizes":[2,2],"relations":[[[0,1],[[0,0],[1,1]]]]}' | python -S -m sudoku.adaptive
echo '{"grid":[1,2,3,0,3,4,1,2,2,1,4,3,4,3,2,1],"trials":64}' | python -S -m sudoku.adaptive
sha256sum -c sudoku/alphabet.sha256
sha256sum -c sudoku/semantic.sha256
python -S -m sudoku.alphabet_checks
python -S -m sudoku.alphabet_transfer
python -S -m sudoku.semantic_checks
python -S -m sudoku.semantic_transfer
python -S -m sudoku.alphabet_boards "$CORPUS"
python -S -m sudoku.adaptive_checks "$CORPUS"
~~~

CORPUS is the [existing Champagne data](capacity.md). In Python, compile_tables and verify_encoding in alphabets.py expose the symbol classes and replayable contexts. The factors function in semantic_blocks.py returns both the exact decomposition and its minimal forbidden assignments.
