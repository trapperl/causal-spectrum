# Solving Sudoku with shared pairs

[Open the offline file](Ninefold.html) · [Pair solver](partners.py) · [Integer product solver](lift.py) · [Earlier experiments](README.md)

Download Ninefold.html and open it in a browser. Choose **New puzzle → Try the 21-clue puzzle** and press **Deduce forced digits**. Undo restores the puzzle. For another board, choose **Enter your own puzzle** and paste 81 digits, with dots or zeros for blanks.

## What solved the puzzles?

The existing tools already finished all 57 archived puzzles with two levels of conditional deductions. This run asks how far we can get by sharing information about pairs before testing individual moves. All counts below are complete, correct grids. These are separate configurations, with no recursive search inside the measured deduction methods.

| Method | Archived grids solved out of 57 |
| --- | ---: |
| Single choices | 23 |
| Single choices and linear integer projection | 26 |
| Quadratic projection using only exact constants | 42 |
| Quadratic projection including congruences | 43 |
| Single choices and shared pair support | 56 |
| Linear integer projection, shared pair support and bounded one-step trials | 57 |

The two quadratic rows use the same integer solver. Both can detect integer infeasibility. Only the last of those two rows acts on positive periods greater than one. The comparison uses satisfiable boards throughout. The two pair-support rows use a different, combinatorial test. The browser uses the final configuration, leaving the larger quadratic system in Python.

[Quadratic log](lift_panel.log) · [Python pair log](partner_checks.log) · [App log](app_pairs.log)

## How one table can do most of the work

A placement means a digit in one cell. A group lists all possible ways to fill a cell, or to put one digit in a particular row, column or box. For each placement x store a bit set R(x) of placements that can still accompany it, including x itself. Initially strike out direct conflicts. For every group G update

$$
R(x) \gets R(x) \cap \bigcup_{z\in G\cap R(x)} R(z).
$$

Keep each deletion symmetric. If x loses its own bit, discard x. If a group becomes empty, report a contradiction. Revisit endpoints of deleted pairs until no bits change. Each deletion can affect the witness set for a pair containing one of its endpoints, so revisiting those two rows suffices. There are at most quadratically many bits to delete, and a row update uses polynomial work.

**Why this is sound.** In a completion containing x and y, every group supplies a placement z compatible with both. If all pairs of that completion survived before the update, z preserves y in R(x). This argument also holds when placements coincide. By induction the table keeps all pairs in every valid completion. A surviving pair may still be impossible.

**The last grid.** On the 21-clue puzzle, single choices left 275 placements. Pair support reduced this to 266. Test just one proposed placement at a time by restricting the table to its surviving partners and repeating the same rule. Discard a placement only on contradiction. A successful test makes no commitment. In the Python run the first test ruled out 3 at row 8 column 7. The second allowed 3 at row 7 column 7 to remain. The third ruled out 5 there. Propagation then finished the grid. A one-step trial can involve many updates to the pair table. Counts of trials alone do not measure runtime.

In Ninefold, **Deduce forced digits** uses at most 24 such trials with no nesting. The app skips trials on tables initially larger than 350 placements and has work limits on integer elimination and pair filtering. It can stop with a partial answer. **Solve puzzle** first uses deductions, then falls back to capped recursive search if needed. A valid complete grid obtained entirely from forced moves is unique given the entries. **Check** independently uses the previous search routine. The app reports when a search limit prevents a decision.

## What did integer projection add to products?

On collection puzzle 30 the original linear integer method left 185 candidate placements. In the quadratic calculation the first pass eliminated three placements of 3. With 182 placements and 441 learned pair exclusions still in force, the next pass found four products congruent to 1 modulo 2. Each contains the same factor, the indicator for **1 in the center cell**. The other factors are the indicators for these placements.

| Row | Column | Digit |
| ---: | ---: | ---: |
| 2 | 2 | 3 |
| 3 | 1 | 2 |
| 3 | 6 | 1 |
| 4 | 2 | 2 |

An odd Boolean product equals one, so both its factors equal one. These four products fix five placements. Further deductions finish the board. The constants-only run stalls at 182. The [check](lift_checks.py) also verifies the parity consequences over GF(2) by forming the multiplied group equations directly, using the learned exclusions as inputs for the second pass. Thus parity suffices here once those exclusions are known. No claim that every modulus was necessary follows from this example.

### The compact system

Write the linear group equations as Ax=b. Use a shared symmetric matrix Y with one entry per unordered product. Require

$$
Ax=b,\qquad AY=bx^T,\qquad Y_{ii}=x_i,\qquad Y_{ij}=0\text{ for excluded pairs}.
$$

Every completion gives Y=xxᵀ. We allow any integral matrix satisfying the displayed equations, including signed entries. For each entry of x and Y project the integer solutions onto that coordinate as in [arithmetic.md](arithmetic.md). A single feasible Boolean value fixes the entry. A zero product adds an exclusion, a unit product forces both placements, and a missing Boolean value refutes the system. Repeat with the new restrictions. No test requires all surviving products to be jointly realizable.

To avoid expanding every equation, parameterize all integer solutions of Ax=b as x=a+Kt with a full integer kernel basis K. Substitute

$$
Y=aa^T+a(Kt)^T+(Kt)a^T+KUK^T
$$

with U a free symmetric integer matrix. Its diagonal entries represent formal squares. The free parameters t need not be Boolean. The displayed substitution automatically satisfies AY=bxᵀ. Conversely, subtract the first three terms from any feasible Y. The symmetric remainder Z has columns and rows in the kernel. An integer left inverse L of K exists because the integer kernel is a direct summand of the ambient integer lattice, whose quotient by the kernel is the free abelian image of A. Then U=LZLᵀ is integral and KUKᵀ=Z. This gives the same projections as the expanded lift. If a parameterization uses a redundant integral generating set, factor it through a basis and lift the basis coordinates using an integer right inverse of the resulting surjection.

There are at most quadratically many entries to fix. With polynomial-bit integer normal form, this fixed-degree relaxation takes polynomial work. The particular Euclidean prototype has no intermediate bit-growth bound here. The [checks](lift_checks.log) compare 500 small systems with direct expansion. A stronger complete Sudoku solver does not follow from the projection theorem.

## Additional tests

The browser code ran under Node with simulated controls. The new boards used the existing randomized generator and separate exact-cover search for uniqueness and reference solutions. No answer was passed to the deduction routine. All 1,257 puzzle strings across the archived and two new sets were distinct.

| Set | Finished with singles and linear projection | Additional finishes with pairs | Additional finishes with one-step trials |
| --- | ---: | ---: | ---: |
| Original 57 | 26 | 30 | 1 |
| Seed 613947, 200 generated | 92 | 108 | 0 |
| Seed 924818, 1,000 generated | 459 | 541 | 0 |

The 40 boards with most branch points for the reference search within the last 1,000 also all needed pairs. They are counted once. Separately, 100 permutations of the 21-clue puzzle all solved with two to four trials. These are ordering tests of one puzzle. The app checks include undo, conflicting entries and preservation of alternatives. The Python tests compare 300 small partial grids with all 288 completed 4×4 boards. These checks do not test visual rendering.

[Generated and permuted runs](sample_pairs.log) · [Generator and checks](partner_checks.py) · [Browser solver harness](check_sample.cjs)

The self-generated puzzles rarely challenge this method. Success here does not establish a universal solver, an overall speedup or a result about P versus BQP. The next practical test is an independently sourced set of hard Sudoku puzzles, keeping the trial cap fixed and saving every stall.

## Reproduce

From the parent research folder use Python 3.12 with assertions enabled and Node.js. Generating and checking the additional boards uses recursive reference search outside the solver. The stress command regenerates the 1,000 boards before selecting 40.

~~~sh
python -m sudoku.lift_checks
python -m sudoku.lift_panel
python -m sudoku.partner_checks
(cd sudoku && node check_app.cjs)
for set in new all stress relabel
do
  python -m sudoku.partner_checks "$set" | (cd sudoku && node check_sample.cjs)
done
~~~

~~~python
from sudoku.partners import deduce
from sudoku.sudoku import read
from sudoku.sudoku_checks import EXAMPLES

grid = tuple(map(int, EXAMPLES[2]))
mask, trials = deduce(grid, limit=24)
print(read(9, mask), trials)  # mask zero means contradiction, partial means unresolved
~~~
