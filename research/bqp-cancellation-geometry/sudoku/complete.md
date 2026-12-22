# Solving every board and identifying the cost

**Follow-up.** [The frozen classifier has an exponential worst case](frozen_cost.md), including a [separate superpolynomial lower bound on the three-symbol strips](frozen_strip_cost.md). The classification code is unchanged.

[Complete Python solver](complete.py) · [Parity counter](trellis.py) · [Matching construction](bands.py) · [Ninefold](Ninefold.html) · [Tests](complete_checks.log)

**What is proved here.** The combined algorithm terminates on every finite, explicit square-box Sudoku in the mathematical model with sufficient resources. It reports impossible, unique or multiple and returns zero, one or two completed boards respectively. A separate algorithm counts all completions. Both algorithms can cost exponential time. Sections 3–5 give polynomial guarantees in specific circumstances and an example that distinguishes two methods.

The repository already had complete recursive search for small grids. This work adds an iterative completion path with validated witnesses, a new exact counting algorithm and a polynomial construction that bypasses some exponential cases. The earlier research passes still expose their budget exits for comparisons.

## 1. Using the solver

From the parent research directory, run with Python 3.12 and the standard library.

~~~sh
python -S -m sudoku.complete 800000000003600000070090200050007000000045700000100030001000068008500010090000400
~~~

Use zero for a blank. Compact input through 9×9 also accepts dots and whitespace. For larger sides give a flat or square JSON array of integers on standard input. A solution respects all nonzero input entries. A malformed grid is an input error. A well-formed but inconsistent grid is impossible.

~~~python
from sudoku.complete import solve
from sudoku.trellis import count

r = solve([0]*16)
assert r.status == 'multiple' and len(r.solutions) == 2
assert count([0]*16).count == 288
~~~

The classifier can stop at a second solution. Its count is left null for multiple solutions unless an exact count is already available. The separate counter defaults to no state limit. With an explicit positive limit, a null count means a layer exceeded the requested budget. Never infer impossibility from a null count. Large counters can exhaust memory.

The offline 9×9 app keeps the existing deduction buttons. Solve, Check and Hint now continue exact search in batches of 512 positions when needed. The earlier 100,000-position exit has been removed. Stop discards pending work and preserves the grid. The app uses its own JavaScript solver. The larger Python experiments are separate.

## 2. Why the classifier is complete

Let the side be $n=b^2$ with square boxes of side b. A solution covers each requirement exactly once. The four kinds of requirement are a cell, a digit in a row, a digit in a column and a digit in a box.

1. Reject repeated clues. Accept a complete, legal grid. Whenever whole bands or stacks are blank, the solver can omit them and use the construction in section 4. With one occupied band or stack it first tries [automatic projection to counts or matching](folding.md). For unresolved partial bands it searches the remaining cells until the first legal filling of those bands. A blank band guarantees two extensions when $b>1$. The singleton board is handled separately by the same construction.
2. On the dense representation the solver applies singles. It reuses [integer projection](arithmetic.md) and [shared pair support](solving.md) on small enough candidate sets. A state that is forced down to one candidate per cell yields a unique completion. Each deletion preserves every completion, as proved in those notes.
3. Try the exact counter below. If the working layer would exceed 4,096 states by default, discard the partial count. On dense boards through side 25 with a positive state budget, try [matching choices](profiles.md) with the same layer limit. On eligible boards reuse bounded one-step pair trials. Intersecting two sound candidate masks preserves every completion. Larger grids can use a sparse candidate representation or go directly to cell search.
4. If still undecided, select a requirement with the fewest remaining choices and try every placement for it. In the sparse version choose a blank cell and try every legal digit. Propagate fixed choices. Each branch strictly reduces the number of blanks, siblings have disjoint solution sets and every completion belongs to a child. Use an explicit stack, stopping only at exhaustion or after two different completions. Check every returned witness against the original clues and Sudoku rules.

Thus exhausting the stack without a witness proves impossibility. Exhaustion with one witness proves uniqueness. Two witnesses prove multiplicity directly. The tree has depth at most $n^2$ and branching at most n. This crude bound proves termination and gives no polynomial worst-case time guarantee. The proof assumes sufficient time and storage. The code has ordinary machine limits.

## 3. Exact parity counting

### Why parity is enough after choosing one digit per cell

Suppose we choose exactly one candidate in every cell. In one row, require every digit to occur an odd number of times. The n counts are nonnegative odd integers summing to n. Every count must equal one. The same proof works for columns and boxes. This argument requires a genuine one-digit choice at every cell. Arbitrary binary solutions of all the relaxed parity equations can violate that premise.

Assign a vector $v_{i,d}$ with three ones to each placement, recording its row-digit, column-digit and box-digit requirements. The selected vectors must XOR to the all-ones target. Pick a reference digit in each cell and translate the target by their XOR. Now each choice contributes a difference vector, with the reference contributing zero.

### Eliminate all two-choice cells simultaneously

A two-choice cell supplies zero or a single difference vector. Let B contain those difference vectors as columns. Project the remaining differences and target to the quotient by the column space of B using binary elimination. Store the corresponding changes to the witness grid during each row operation. Let $f$ be the number of binary cells minus the rank of B.

For every selection in the cells with three or more candidates, exactly two outcomes are possible. A mismatched quotient has no binary extension. A matching quotient has $2^f$ extensions by rank-nullity. This is an equality about Sudoku completions by the parity argument above. A single nonzero null vector suffices to provide a second witness if $f>0$. In particular an arbitrary number of two-choice cells can be solved and counted in polynomial bit time when there are no larger domains.

On the [earlier rectangle family](shared_checks.py), the 256×256 example has 512 two-choice cells and 128 free bits. The new algorithm counts $2^{128}$ completions with one state after elimination. This state count excludes building and eliminating the linear system.

### Combine the remaining choices by their XOR

For a fixed cell order, store a running XOR, the number of prefixes producing it and at most two example assignments. Prefixes with equal XOR have exactly the same legal suffix choices. Merge by adding counts. Reject a prefix if the residual target is outside the binary span of the remaining difference vectors. The span is a necessary condition. The transition itself still takes exactly one option per cell.

At cut i let U be the span of prefix differences and V the span of suffix differences, after binary elimination. With target t, every retained key lies in

$$
U\cap(t+V).
$$

A nonempty intersection is a translate of $U\cap V$. Define

$$
w=\max_i \{\operatorname{rank}(U_i)+\operatorname{rank}(V_i)-\operatorname{rank}(U_i+V_i)\}.
$$

There are at most $2^w$ retained keys per layer. The implementation shifts all keys by a known common offset for speed. When a suffix pivot disappears it applies that pivot's contribution to the translated target. The remaining translation lies in the suffix span and does not change the membership test. This is a bijective change of keys.

**Time bound.** With at most $n^2$ layers and n options per layer there are at most $n^3 2^w$ transitions before polynomial overhead. Keys, witnesses, basis rows and counts have polynomial bit length, since the count is at most $n^{n^2}$. A deterministic sorted dictionary or sorting each layer gives polynomial overhead per transition in the bit model. The prototype uses Python dictionaries. Even a linear lookup over the layer preserves polynomial cost when $w=O(\log n)$. Thus logarithmic width in any tried order suffices for polynomial-time exact counting. Width is computable before enumerating states. This is a sufficient condition. A large width need not mean the bound is attained.

The solver tries row, column, box, domain-size and two component orders. Components join cells whose quotient vectors share a bit. Ordering components consecutively permits no interaction across a completed component. For background on the linear-code width connection, see [Kashyap, Matroid Pathwidth and Code Trellis Complexity](https://doi.org/10.1137/070691152). Here each remaining cell is an indivisible list of choices.

### A family with many genuine four-way choices

[Generator and checks](four_choices.py) · [Counts](four_choices.log)

Take b a power of two, at least two. Write a row as $(i,j)$ and a column as $(s,t)$ using the band, row within band, stack and column within stack. The solved digit, in zero-based pairs, is

$$
(j\mathbin{\mathrm{xor}}s,\ i\mathbin{\mathrm{xor}}t).
$$

This is a Sudoku because each row, column and box runs bijectively through the digit pairs. Erase the four digit pairs with both coordinates below two. Every blank has exactly those four candidates. A blank requires i and t to agree above their lowest bit, and likewise j and s. For each fixed pair of high parts the low bits form an ordinary empty 4×4 Sudoku. The row, column and box constraints involving erased digits stay entirely within that component. There are $n/4$ components, each with 288 completions by exhaustive enumeration. They are discovered from the incidence vectors.

| Side | Four-choice cells | Completions | Maximum keys per layer | Total retained keys across layers |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 16 | 288 | 336 | 1,318 |
| 16 | 64 | $288^4$ | 336 | 5,269 |
| 64 | 256 | $288^{16}$ | 336 | 21,073 |
| 256 | 1,024 | $288^{64}$ | 336 | 84,289 |

The same component order works at every size. Within a component the box order is identical up to renaming the three sets of requirements. It has width nine, verified by the 4×4 rank calculation. At a component boundary the intersection dimension returns to zero. The observed peak is the maximum number of distinct keys in one layer. The implementation can hold two consecutive layers plus witnesses, input and elimination data.

## 4. Complete any legal collection of whole bands

A band is a block of b consecutive rows aligned with the boxes. Suppose t whole bands are blank and all other bands are legally complete. In each stack construct a bipartite graph between its b columns and all n digits. An edge indicates a missing digit in a column. Each column has degree bt. Each digit has degree t because every completed box in the stack used it once and those occurrences were in distinct columns.

Split each column into b copies with t incident edges apiece. This gives a t-regular bipartite graph with n vertices on each side. It has a perfect matching, since counting incident edges on any subset on one side shows at least as many neighbors on the other. A matching assigns b different digits to each original column and every digit once within the stack. These are the contents of the next box for that stack.

Combine the assignments across all b stacks. In the resulting graph of n columns against n digits, each column and digit now has degree b. Repeatedly take a perfect matching and remove it. Degrees decrease uniformly, so b matchings fill the b rows of the new band. All row, column and box rules hold. Repeat for the remaining bands. Transposition gives the stack version.

The code finds matchings by iterative augmenting paths in polynomial time. For $b>1$ swapping two rows of any newly filled band gives a second completion. This is also why projecting away a completely blank band is exact for existence and multiplicity. A legal filling of all other bands always extends. Counts of distinct extensions are not computed by this shortcut.

## 5. Why reordering alone cannot suffice for this counter

**Claim for the explicit parity layers.** There are solvable boards with clues for which every fixed ordering of blank cells requires a layer of at least $2^{n^2/64}$ distinct keys, even if every prefix without a completion is discarded. Section 4 solves and classifies these boards in polynomial time.

Use the XOR grid above for a power of two $b\ge64$. Reveal the first $b/64$ whole bands. This fixes $n^2/64$ cells. Permuting the rows within any blank band shows that each blank cell can realize at least b digits. No sound deletion of individually impossible candidates reduces a blank to a binary cell.

Take any fixed order and insert the clue cells arbitrarily into it. Let A be the first half of this full order. Its blank cells are a prefix of the original order. Pick a uniformly random cell X and independently resample all four coordinates one at a time. The final cell is independent and uniform, so membership in A changes between the endpoints with probability one half. By a union bound at least one of the four single-coordinate changes flips membership with probability at least one eighth. Resampling a coordinate is equivalent to XOR with a uniform offset. Some fixed nonzero offset therefore flips membership for at least $n^2/8$ starting cells.

Pair the changed coordinate with its partner in the same digit expression, j with s or i with t. Toggling either coordinate or both by this offset partitions the grid into four-cell rectangles. In each rectangle two digits alternate. Exchanging them preserves rows and columns. For the j,s case each affected box contains the two cells in one column of the rectangle. For the i,t case it contains the two in one row. Thus the exchange also preserves every box.

At least $n^2/32$ rectangles cross the cut, since a rectangle accounts for at most four starting cells. Discard every rectangle touching a clue. At most $n^2/64$ are discarded. The remaining $n^2/64$ or more rectangles are disjoint and can be exchanged independently.

Every split rectangle changes the prefix parity vector. Some row or column contains exactly one of its two rectangle entries in the prefix. The change toggles the two relevant digit coordinates of that row or column. Distinct rectangles have disjoint supports for their changes, since each affected requirement is occupied in the original solution by a cell in that rectangle alone. The changes are therefore linearly independent. All combinations extend to complete boards and survive the suffix test. This proves the claim.

The lower bound applies to representing **every distinct prefix XOR** explicitly in this counting algorithm. It imposes no lower bound on finding a single solution, deciding uniqueness by a different representation, or the full portfolio.

## 6. Checks and open question

[Classifier tests](complete_checks.log) · [9×9 panel](complete_panel.log) · [Browser logic tests](complete_app.log)

* Exact counts agreed for every one of the 65,536 clue subsets of **one** completed 4×4 board. An independent reference used all 288 completions and a superset sum over agreement masks. Another 1,000 boards, including 284 impossible ones, were checked at three budgets.
* The classifier matched independent search on 1,277 distinct known 9×9 puzzles. They comprise 57 archived boards, 20 previously sampled Champagne boards and 1,200 generated boards. Earlier deductions finished all of them, including 11 by bounded pair trials. The new counter did not increase the solved total on this panel.
* Low-budget controls forced the uncapped search path on unique, multiple and impossible inputs. Matching tests include both orientations through side 64. Browser logic was checked in Node with simulated controls, including continuation and cancellation. These tests do not verify browser rendering.

~~~sh
python -S -m sudoku.complete_checks
python -S -m sudoku.four_choices
python -S -m sudoku.partner_checks new > holdout.txt
python -S -m sudoku.partner_checks all > all.txt
python -S -m sudoku.complete_panel "$CORPUS" holdout.txt all.txt
(cd sudoku && node check_app.cjs)
~~~

Use the [previous Champagne corpus or its 20 selected files](capacity.md) for CORPUS. Run with assertions enabled.

The remaining question is how to identify and project away more subproblems whose feasible boundaries have short descriptions. Blank bands give one exact construction. The lower bound shows that retaining every distinct parity vector can waste exponential effort even on an easy completion problem. A universal polynomial proof would have to bound the cost on all inputs, including the instances that reach unrestricted search. See [the complexity target](capacity.md).
