# Worst-case running time of the frozen Sudoku classifier

13 December 2026 · [Frozen source](complete.py) · [File hashes](frozen_solver.json) · [Checks](frozen_cost_checks.py) · [Run](frozen_cost_checks.log) · [Three-symbol proof](frozen_strip_cost.md)

**Verdict.** The existing complete solver takes exponential time in the worst case. A polynomial amortized bound on its actual work is impossible. The obstruction occurs on legal, uncompletable inputs, so it also applies if we stop at the first solution and ask only about existence.

## 1. What was frozen

The entry point is `sudoku.complete.solve(grid)` at commit `9caf016ed9566422cbca96b7efa4b94838a43596`. The arguments are the unchanged defaults `state_limit=4096`, `trials=8`, `algebra=True`. The repository describes it as the [complete Python classifier](complete.md). The manifest pins the Git blobs for the solver and the project modules imported for the checks, including the optional odd-cycle path. No branch choice, cap, clue, failed search or preprocessing pass is overridden in the full-board replays.

The subject is the algorithm with enough memory, unbounded mathematical input sizes and ordinary bit costs. A hardware limit or an interpreter error does not count as a decision. The input is a flat explicit square-box Sudoku of side $n=b^2$, including zeros for blanks. In the standard fixed-width encoding its length is $L=\Theta(n^2\log n)$. This is independent of how a particular host stores Python objects. We measure worst-case time over all boards of a given side. Fixed 9 by 9 games cannot establish an asymptotic bound.

**Theorem.** For all sufficiently large integer box sides $b$, the worst-case cost of this frozen algorithm satisfies

$$
T(n)=n^{\Theta(n^2)}=2^{\Theta(n^2\log_2 n)}=2^{\Theta(L)} .
$$

For the [NP-complete three-symbol strip class](strip_theorem.md) there is a separate tight bound $2^{\Theta(b)}$ in box side, superpolynomial in the explicit board length. See [the second proof](frozen_strip_cost.md). The strip bound must account for the counter, which the main construction bypasses.

## 2. The branch that decides the first theorem

Read [complete.py](complete.py) from the top of `solve`. On a board with no conflicting clues, $n>25$, no fully blank band or stack, and more than $4n$ holes, the following happens.

* The completed-grid test, orientation swap and one-band projection do not apply.
* The large-board counter requires at most $4n$ holes. It is skipped.
* The large-board branch calls `search_bands` with no blank bands, before the small-board integer, pair and profile passes. The name of the resulting method is `cell search`.

At each stack pop the solver builds masks and scans unresolved cells. It forces a one-option cell, discards a branch with a zero-option cell, or branches on a cell with the fewest legal digits, retaining the first tie in row-major order. In particular it does **not** test whether a missing digit has any position in a row, or whether several cells together have enough digits. It keeps no cache across stack entries. With no completion, the two-solution stop cannot fire.

We force the solver to finish a large independent region before it can branch on an impossible one. Both regions are inside a single ordinary board.

## 3. Two independent regions

Use zero-based indices. Let $d=\lfloor b/3\rfloor$, $k=d^2$, and take $d\ge6$. Construct a Latin square $Q$ of order $b$ with two disjoint $d$ by $d$ diagonal subsquares using the same symbols $0,\ldots,d-1$.

Partition the index range into consecutive intervals of lengths $d,d,b-2d$. In each diagonal block of size $u$ place symbol $x<d$ at local positions $i+j\equiv x\bmod u$. Each symbol occurs once per full row and column. The unfilled positions form a regular bipartite graph. Remove a perfect matching for each remaining symbol. A regular bipartite graph of positive degree has a perfect matching by counting incident edges from any subset into its neighborhood and applying Hall's theorem. This also works for $b=2d$ by omitting the third block.

Now index a row by band $i$ and row within band $j$, a column by stack $s$ and column within stack $t$. Put the digit pair

$$
(Q(j,s),Q(i,t))
$$

in the cell, encoded as $1+bQ(j,s)+Q(i,t)$. Each row, column and box runs through all pairs once by the Latin property. Take region U where all four indices belong to the first interval and region V where all four belong to the second. They have disjoint rows, columns and boxes. Each region is an ordinary order-$k$ Sudoku with box side $d$ on the same $k$ digit pairs. Within each affected row, column or box, positions outside its region already contain every other digit. Keep all outside clues. Therefore decisions in one region cannot change a domain in the other. There are no entirely blank bands or stacks.

## 4. The contradiction the solver postpones

In V use local rows and columns $0,\ldots,k-1$ and number its symbols $1,\ldots,k$ in pair order. Set $h=k-d$.

* Leave the first $h$ cells of row zero empty. Give its remaining $d$ positions the distinct symbols $h+1,\ldots,k$ in order.
* In stack $s=0,\ldots,d-2$ put symbol $h$ in row $s+1$, column $sd$. Leave the rest blank.

These clues are legal. The repeated symbol has different rows, columns and boxes. Every one of the first $h$ blanks can use just $1,\ldots,h-1$. A row needs $h$ different symbols there. This proves impossibility immediately.

Yet **no cell in V has fewer than $k-d-1$ options**. For rows below the first, the only possible forbidden local symbols are the $d$ high symbols and symbol $h$. In the first row equality holds. There are $k^2-2d+1$ blanks in V.

In U retain just the first two local stacks of the original solution. Every row therefore has $2d$ distinct clues. Each blank has at most $k-2d$ options, strictly below the minimum in V. It can only lose options as U is filled. There are $k(k-2d)$ blanks in U.

The total $2d^4-2d^3-2d+1$ exceeds $4b^2$ for $d\ge6$ and $b\le3d+2$. Thus section 2 applies. On any path compatible with a completion of U, no zero-domain failure occurs in U and V remains unchanged. Every forced move and branch stays in U until U is full. No tie-breaking assumption is needed.

## 5. How much work is forced

Let $M_d$ denote the number of Latin squares of order $d$. Within U keep the original first digit $(j+s)\bmod d$. For each fixed $(j,s)$ with $s\ge2$ independently replace the second digit $(i+t)\bmod d$ by $P_{j,s}(i,t)$ for an arbitrary Latin square $P_{j,s}$ of order $d$. Retain the old second digit in the two fixed stacks.

This gives valid completions of U. In a row the first digit distinguishes stacks and the second runs over all values as $t$ varies. In a column the first distinguishes $j$ and the second runs over all values as $i$ varies. In a box the first distinguishes $j$ and the second runs over all values as $t$ varies. Different choices change at least one cell. We get at least $M_d^{d(d-2)}$ completions.

**Elementary count.** Write $a=\lfloor d/4\rfloor$. Construct the first $a$ rows in succession. In the first $a$ positions of each such row the previously completed rows and earlier positions in the current row exclude at most $2(a-1)$ symbols, leaving at least $d/2$ choices apiece. After these choices there are $d-a$ columns and $d-a$ remaining symbols. Each vertex in this bipartite graph has degree at least $d-a-(a-1)\ge(d-a)/2$ since each earlier row forbids at most one incident edge at each vertex. Hall holds. Small subsets have enough neighbors by the degree bound, and subsets larger than half reach all vertices on the other side. Complete that row by a matching. After $a$ rows, finish the rectangle one row at a time by regular bipartite matching. Each sequence of early choices is still visible in the finished square. Thus

$$
M_d\ge(d/2)^{a^2}.
$$

**From completions to actual stack pops.** Follow any completion of U. Propagation in U agrees with it. Each branch inserts the continuation matching it. Two different completions must diverge at a branch, because deterministic propagation cannot assign different values along the same path. With V impossible, the solver pops every branch. Even if the last cells of U are forced in the same pop that first considers V, that pop belongs to just one completed U. Consequently

$$
\text{nodes}\ \ge M_d^{d(d-2)}
\ge(d/2)^{\lfloor d/4\rfloor^2 d(d-2)}
=2^{\Omega(n^2\log n)}.
$$

The last step uses $d=\Theta(\sqrt n)$. This counts work the solver actually performs. It is stronger than counting a set of possible states or citing the maximum branching factor.

## 6. Matching upper bound

The stack tree has depth at most $n^2$ with at most $n$ children per branch. Each pop runs at most $n^2$ forced updates plus a final scan, on polynomial-size masks and boards. Even counting every proposed child gives $n^{O(n^2)}$ bit work. [Blank-band extension](bands.py) uses polynomially many bipartite matchings. Sides at most 25 form a finite set and do not affect the asymptotic bound.

For completeness, the other large-board paths cannot exceed this bound either.

* [The sparse counter](trellis.py) has at most $n^2$ layers, at most $n$ choices per cell and at most 4,096 keys per retained layer. The six order scans and binary eliminations use polynomial-length vectors. Counts need $O(n^2\log n)$ bits.
* [One-band compression](band_projection.py) and [margin discovery](margin_folding.py) start with at most $n^2$ units of demand on each pair of axes. A fold deletes a vertex. Each continuing discovery round subtracts at least one unit. Checks, reconstruction and the directed flow searches have polynomially many steps on integral margins of polynomial magnitude. Trying the second orientation at most doubles the cost.
* [Matching profiles](profile_solver.py) have at most $n^2$ individual demand copies in any call. Even a crude unrestricted enumeration of injections on that many labels is at most $(n^2+1)^{O(n^2)}$. The number of components and calls is polynomial. The code caps stored menus, tests the multiset count before enumeration and uses a bounded trellis for selection.
* [Orbit coordinates](orbit_coordinates.py) use three axes, at most two proposed cyclic orders per axis plus orientation choices, polynomial residue loops and a capped parity enumeration. The call to [rotation discovery](rotation.py) from `circle` is only on a verified single odd cycle. Every pair of consecutive steps lies on that shortest odd cycle, so the direction equations identify all steps up to orientation. There are no four-cycles. Integration gives one direction with a single cycle period, so the integer calculation here has bounded dimension and polynomial-size entries. This argument needs no generic runtime assumption on unrestricted integer elimination.

Together the two bounds give the stated worst-case exponent for the algorithm in the bit model. The lower bound is independent of the behavior of the optional one-band routine.

## 7. A small exact replay

[The check script](frozen_cost_checks.py) verifies the masks, hole thresholds and strict domain inequality on members of the asymptotic family without asking the solver to enumerate that enormous tree. It also runs the unchanged solver to completion on the following smaller variation.

Use $b=2d$ with even $d\ge4$. In V use $h=4$, with just one blocker in the first box. The first four cells have options 1, 2 and 3. All other blank cells have more than three options even as those four are filled. In fact at most $d$ symbols can be used in their box by the first row, plus the blocker and at most one further column symbol. The first row branches three ways, then two ways, then forces a digit and encounters an empty domain. This uses $1+3+6=10$ pops including its root.

In U use $r$ disjoint four-cell rectangles in the original solution. For each chosen $(i,x)$, with $0\le x<d/2$, take both rows $j=x,x+d/2$, both stacks $s=-x,-x+d/2$ and the common in-stack column $t=-i$, using residues modulo $d$. These rectangles use disjoint rows, columns and boxes. Their two symbols alternate. Either first choice forces the other three cells, with no effect elsewhere. Whenever the hole threshold is passed, the binary tree has $2^r-1$ internal pops followed by $2^r$ copies of the ten-pop obstruction. The exact counter is

$$
\text{nodes}=11\cdot2^r-1.
$$

| Side | Rectangles | Observed pops |
|---:|---:|---:|
| 64 | 4 | 175 |
| 64 | 8 | 2,815 |
| 144 | 0 | 10 |
| 144 | 5 | 351 |
| 144 | 10 | 11,263 |

Run from the parent research directory with Python 3.12 and assertions enabled.

~~~sh
python -S -m sudoku.frozen_cost_checks
~~~

[Full output](frozen_cost_checks.log) distinguishes structural checks, complete runs and checks of the compact strip calculation. Runtime measurements are unnecessary for either lower bound.

## 8. Consequence for the proposed potential

Assign one unit of cost to each stack pop. Any nonnegative potential that pays at least one plus the sum of child potentials at each pop, with the same unit charge for leaves, is at least the number of pops in the entire subtree by induction. If only branching nodes are charged, the replay still has exponentially many internal nodes. No polynomial root budget can meet that requirement. More generally any correct total-work analysis must account for the repeated searches.

**Research decision.** Close the polynomial-runtime claim for this version. The missing-position contradiction in section 4 can be checked directly in polynomial time. It demonstrates why the solver spends so much work and also why its lower bound implies no separation of complexity classes. No change to the solver is part of this result.
