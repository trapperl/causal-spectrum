# One solver for different constraint problems

[Run it](universal.py) · [Common solver](xor_solver.py) · [Encodings](encodings_xor.py) · [Mathematical details](xor_proofs.md) · [Panel](xor_panel.log)

**Research question.** Can we reuse a single calculation across problems, instead of designing a new procedure for every puzzle? The common step in much of our earlier work was to keep just the information needed to preserve a completion. The parity counter kept a running XOR. The pair table kept possible partners. The affine and integer solvers projected away variables. The blank-band construction proved that some remaining choices can always be filled in later.

This experiment gives those ideas one target. Choose one binary vector from each finite list $S_i$ such that

$$
s_1\oplus s_2\oplus\cdots\oplus s_m=t .
$$

All the core sees is the lists and target. Each vector is stored as a nonnegative integer. Its binary digits are coordinates. For the lists $\{0,1,2\}$ and $\{0,1,2\}$, every two-bit target is possible. We can drop both coordinates and later fill in the two choices. The same simplification can work on a small part of a much larger problem.

The algorithm decides feasibility and returns one witness. It can search exponentially many alternatives. Its compression rules preserve existence and permit recovery of a witness. The number of original witnesses may change. For counting or uniqueness use the [separate Sudoku tools](complete.md).

## What is universal here?

[Cook–Levin and the reduction to 3-SAT](https://zoo.cs.yale.edu/classes/cs468/previous-years/spr15/lectures/Cook.pdf) imply that a single correct solver for 3-SAT is enough in principle for every decision problem in NP. Each problem needs an encoding. A general construction can encode a polynomial-time verifier rather than inventing a fresh algorithm for the problem. This implementation takes explicit inputs in the formats below. It does not translate arbitrary program source into constraints.

**Finite constraints.** Give each incidence of a variable in a relation a separate bit block, one bit per domain value. Each variable chooses a value and sets its corresponding bit at every incidence. Each relation chooses an allowed tuple and sets all bits except its indicated value in each block. Target all ones. One block matches the target exactly when its two choices agree. This works for repeated occurrences, isolated variables, empty relations and self-loops.

* **3-SAT** uses two values per variable. Each clause contributes its satisfying local assignments, at most seven for three literals.
* **Graph coloring** uses a value per color and an unequal pair relation per edge.
* **Sudoku** has a smaller direct encoding. One list per cell chooses an allowed digit and sets its row-digit, column-digit and box-digit bits. A clue has one option. All target bits must be odd. Since the n cells in a row contribute n occurrences across n odd counts, each digit occurs exactly once. The argument repeats for columns and boxes.

The reductions have polynomial size for explicit domains and tables. In particular the common decision problem is NP-hard by 3-SAT and in NP by direct witness checking. A polynomial worst-case solution would establish P = NP. There is no such bound here. NP-completeness alone also gives no ranking of practical difficulty.

## What the common solver does

1. **Detect an exact cover.** The number of one bits in an XOR is at most the sum of the individual bit counts. If the target meets the sum of the per-list maxima, every chosen vector must attain its maximum and no bits can overlap. This automatically recovers exact-one groups from any such encoding. Reuse the project's [shared pair rule](partners.py) for tables of at most 400 live options after singles.
2. **Discard interchangeable changes.** Look for a translation that leaves the possible XORs of a group of lists unchanged. Quotient it out everywhere. The [proof](xor_proofs.md) shows that for a fixed group-size bound, the final subspace removed by this phase is independent of the order of successful steps. The solver keeps enough information to reverse each step.
3. **Replace the remaining lists by their affine hulls.** Solve the joint parity equations and remove options absent from the resulting local projections. Repeat when an option disappears. This reuses the project's binary bases and affine reductions.
4. **Study failures together.** In the resulting affine space, each list has a failure bit, true if its value is outside the actual list. First try a sum of failure probabilities, then a bound correcting for overlaps along a tree. A strict bound below one lets us fix the free bits deterministically. A tight tree bound of one can certify impossibility.
5. **Learn a formula for failure.** Project the constant one onto products of failure bits, using exact rational arithmetic. A separate identity checks whether the result equals the union of failures everywhere. The solver can repeat the test on a single proposed choice and remove it if the equations prove that every assignment using it fails.
6. **Finish if necessary.** If the polynomial passes stall, split on the surviving alternatives of one list and repeat. This stage ensures completeness and can be exponential. The no-search mode explicitly returns unknown when it stalls.

These steps work from the same representation in every test. No problem tag or answer reaches the solver. The generalization reuses selected project techniques. The strip-specific square, matching and walk-based routines are not silently called. Nothing here proves that every earlier method is a special case of this engine.

## Results

All runs below used the same defaults. An entry under “no split” counts either a verified witness or a correct infeasibility decision before fallback. It can include local conditional checks.

| Test set | Cases | No split | Needed splitting | Correct |
| --- | ---: | ---: | ---: | ---: |
| Archived Sudoku | 57 | 56 | 1 | 57 |
| Previously sampled Champagne Sudoku | 20 | 10 | 10 | 20 |
| Generated 3-colorability | 120 | 72 | 48 | 120 |
| Generated 3-SAT | 120 | 115 | 5 | 120 |
| Total | 317 | 253 | 64 | 317 |

Sudoku references came from the existing exact-cover search. The generated graphs had four through eight vertices. The formulas had three through seven variables. Exhaustive enumeration checked the graph and formula decisions, including 39 uncolorable graphs and 31 unsatisfiable formulas. These are small correctness tests. The earlier [specialized solver](complete.md) finished all 77 Sudoku boards without its unrestricted fallback. The data give no speedup or asymptotic evidence for the universal engine.

[Raw checks](xor_checks.log) compare 1,500 random XOR systems with explicit sets of attainable results, test forward and reverse simplification, and verify reconstruction. A separate enumeration of 160 small affine spaces checks the computed moments, the tree criterion and whether a formula of the requested degree really exists. The [constructed examples](xor_families.log) isolate individual rules.

A particularly useful contrast comes from 16 independent flags. Describing the entire success event in the failure bits takes degree 16. On the version with duplicated restrictions, 32 independent bits remain after linear elimination. The solver uses degree-one conditional checks to remove 64 options and leaves 16 free bits. This is a proof about a family of structured instances. The $2^{32}$ assignments belong to the relaxation. Only $2^{16}$ satisfy the original constraints.

## Run it

Use Python 3.12 from the parent research folder. The following commands use only the standard library and the project's Python modules.

~~~sh
echo '{"kind":"3sat","variables":3,"clauses":[[1,-2,3],[-1],[2]]}' | python -S -m sudoku.universal
echo '{"kind":"coloring","vertices":3,"edges":[[0,1],[1,2],[2,0]]}' | python -S -m sudoku.universal
echo '{"kind":"tables","sizes":[2,2],"relations":[[[0,1],[[0,1],[1,0]]]]}' | python -S -m sudoku.universal
echo '{"rows":[[0,1,2],[0,1,2]],"target":3}' | python -S -m sudoku.universal --no-search
~~~

SAT uses signed one-based literals. Graph vertices, colors, table variables, values and returned indices start at zero. Sudoku accepts kind "sudoku" with a flat grid of integers, zero for blanks and digits starting at one. The command prints JSON. The witness is the original variable assignment, while indices include choices for the auxiliary relation lists too.

~~~python
from sudoku.encodings_xor import sudoku
from sudoku.sudoku_checks import EXAMPLES
from sudoku.xor_solver import solve

problem = sudoku(tuple(map(int,EXAMPLES[2])))
report = solve(problem.rows,problem.target)
print(report.status,problem.decode(report),report.stats)
~~~

The default group-size bound is two. The polynomial pass uses degree one and skips the matrix when it would need more than 28 nonconstant terms. For a fixed-degree experiment set degree explicitly and use max_terms=None. This can be expensive. The numerical bound called initial_cost is the expected number of failed restrictions before overlap correction in the first stable affine relaxation. The success_probability statistic, when present, refers to that particular projected affine space at the point the formula was found.

~~~sh
python -S -m sudoku.xor_checks
python -S -m sudoku.xor_families
python -S -m sudoku.xor_panel "$CORPUS"
python -S -m sudoku.partner_checks
~~~

Use the [previous 20 Champagne files or their 1,000-file source](capacity.md) for CORPUS. Omitting that argument skips the external set. Assertions must be enabled.
