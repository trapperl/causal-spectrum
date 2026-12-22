# Letting Sudoku constraints choose the arithmetic

[Play Ninefold](Ninefold.html) · [Research solver](arithmetic.py) · [Ordinary checks](arithmetic_checks.log) · [Large boards](arithmetic_boards.log) · [Previous obstruction](uniqueness.md)

**Result.** For a fixed list of linear integer equations we can tell whether *any* modulus can rule out a candidate value without trying primes or factoring a determinant. Solve the integer equations once and read each candidate's possible values from a greatest common divisor. This is an application of integer linear algebra. The guarantee covers consequences of the linear equations alone. Exclusion of competing pairs, bounds on other variables, and other nonlinear reasoning can still reveal more.

**Try it.** In Ninefold open **New puzzle → Explore 50 puzzles → 50** and press **Deduce forced digits**. The ordinary single choices leave 103 candidate placements. The indicator for putting 2 in row 2, column 2 must be odd. Its only Boolean value is one. After that move, single choices finish the grid. Undo restores the starting position. The [current app](solving.md) also checks shared pairs and can test individual placements when integer projection stalls. **Solve puzzle** can use recursive search.

## 1. One test for every modulus

Each placement has an indicator that must eventually be zero or one. Make the ordinary cell, row-digit, column-digit and box-digit sums equal to one. Apply clues and single choices. Temporarily allow the remaining variables to be arbitrary integers, including negative numbers. Write the resulting system as $Ax=b$.

For a candidate $i$ and target value $v$, the following are equivalent.

1. There is an integer solution with $x_i=v$.
2. For every modulus $m\ge2$, the equations including $x_i=v$ have a solution modulo $m$. Different moduli may have different witnesses.

The forward direction follows by reduction. For the reverse direction, take Smith normal form of the augmented system **with the extra equation as a row**. Integer row and column transformations with determinant $\pm1$ are invertible modulo every $m$. A diagonal equation $s y=c$ with positive $s$ fails over the integers exactly when $s$ does not divide $c$. In that case $s\ge2$ and reduction modulo $s$ witnesses failure. A zero row with nonzero right side $c$ fails modulo $|c|+1$. Otherwise the diagonal system has an integer solution. This proves the equivalence.

We do not need a separate normal form for every trial. Parameterize all solutions to the original system as

$$
x=x_0+Kt,\qquad t\in\mathbb Z^k.
$$

The columns of $K$ must span the **whole integer kernel**. Independently clearing denominators in a rational nullspace basis need not do this. For each row let $g_i$ be the nonnegative gcd of its entries, zero for an empty or zero row. Then

$$
\{x_i:Ax=b,\ x\text{ integral}\}=x_{0i}+g_i\mathbb Z.
$$

Every integer combination is divisible by this gcd and Bézout's identity gives every multiple. These are separate projections. Arbitrarily combining values from different projections may be impossible.

| Period | Meaning |
| --- | --- |
| 0 | The equations fix the value exactly. |
| 1 | Both zero and one have integer witnesses. No modulus alone excludes either. |
| Greater than 1 | At most one of zero and one belongs to the progression. |

If neither value is possible the puzzle is impossible. Otherwise use the forced digits and deletions and repeat until nothing changes. There can be at most as many productive rounds as initial candidates. On a grid with side $n$ there are at most $n^3$ such candidates.

### A period and a working modulus can differ

For $2x=4y$, integer $x$ must be even. Taking the original equation modulo two loses the restriction. Modulo four it excludes $x=1$. In fact testing every prime separately would miss this example.

A common working modulus is available if desired. Write $UAV=D$ in Smith form, let $s$ be the largest nonzero invariant factor (one at rank zero), and suppose an integer solution exists. For a coordinate of positive period $g_i>1$ use $M=s g_i$. For period zero use $M=2s$ to distinguish zero from one when the fixed value is Boolean. To see why, subtract an integer particular solution and work in Smith coordinates. For each nonzero diagonal $d_j$, its coordinate difference must be divisible by $M/d_j$, hence by $M/s$. Free coordinates contribute multiples of $g_i$ or zero. The test on the integer progression already suffices, so the implementation does not need to construct $M$.

**Cost.** Polynomial-bit-complexity Smith algorithms with transformation matrices give such a full parameterization in polynomial time. See [Kannan and Bachem, 1979](https://doi.org/10.1137/0208040). Gcd extraction and a polynomial number of productive rounds preserve the bound. The sparse prototype here uses Euclidean row elimination and exact Bézout changes of free variables. Each two-column change has determinant one. It gives the exact progression but we have not bounded intermediate coefficient growth for this particular pivot policy. The browser uses BigInt and a work guard. The mathematical complexity guarantee refers to using a polynomial normal-form algorithm.

## 2. Why this discovers the earlier hidden switch

In the [previous construction](uniqueness.md) replace the charge alphabet by residues modulo any $q\ge2$. The torus has two incoming and two outgoing edges at every vertex. Each vertex selects a legal tuple in active mode. Let $G$ denote the active switch. After relaxing the indicators to integers, the sum of legal tuple indicators at every vertex equals $G$. Each end of a shared edge gives the same total indicator for each possible value on that edge. Weight by the edge values, add the local charge equations modulo $q$ and cancel the two copies of each edge. The total charge is one. Hence $G=0\bmod q$.

**The period is exactly $q$.** The inactive assignment gives $G=0$. For an integer witness with $G=q$, choose at each vertex any legal tuple and add each common shift $t=0,\ldots,q-1$ to its four coordinates modulo $q$. The two positive and two negative incidences preserve its charge. Put weight one on these $q$ distinct tuples and zero on all others. Every edge value then appears once at either endpoint. Set the edge-complement indicators to zero and the dummy indicators to $1-q$. This satisfies the integer group equations.

These witnesses extend to the Sudoku equations. Along two-choice paths use complements. At each splitter the port values are the affine extensions of the two Boolean states. At a group whose true-port weights sum to one, take the same weighted sum of the corresponding legal slack and tether colorings. They satisfy the linear palette and cell equations even for negative weights. Clues are fixed. Thus the switch projection contains zero and $q$, and the divisibility argument excludes all nonmultiples. The period follows. This applies to composites as well as primes.

## 3. Checks on the solver

The [generator](arithmetic_boards.py) supplies only blank positions and the unordered sets of missing symbols for each row and column of the compressed Latin strip. The box groups duplicate the column groups in this construction. It does not send the alphabet, flag position or a solution to the solver. The first four inputs independently permute the row, column and symbol labels in that representation. The last uses the previous large test unchanged. These are designed examples. The solver does not scan the enormous filled padding.

| Torus side | Period recovered at switch | Cells fixed by projection and two-choice relations | Blanks solved after singles |
| ---: | ---: | ---: | ---: |
| 3 | 2 | 553 | 10,525 / 10,525 |
| 3 | 3 | 553 | 32,719 / 32,719 |
| 3 | 4 | 553 | 75,487 / 75,487 |
| 3 | 5 | 553 | 145,687 / 145,687 |
| 13 | 3 | 10,645 | 614,651 / 614,651 |

On the last board a single component had period three. The other 23,998 components entering the reduced system had period one. The displayed results are from the [run log](arithmetic_boards.log).

### Ordinary 9×9 puzzles

| Method | Initial 7 | Generated 50 | All 57 |
| --- | ---: | ---: | ---: |
| Single choices only | 4 | 19 | 23 |
| Single choices plus integer projection | 4 | 22 | 26 |
| Then use the existing bounded pair trials if needed | 7 | 50 | 57 |

The previously tested pair method already finished all 57. In the generated set, the combined code used 3,945 inner trials compared with 4,232 before. The extra linear algebra is not included in those counts. This is a repeat on known puzzles, not evidence of an overall speedup. At the time of this experiment the browser's deduction button implemented the second row. The third row is the Python research path.

**Where all moduli stall.** On development puzzle 2, 24 cells were filled after singles. Of the 240 surviving indicators, 216 were undecided. Each had period one. The [checker](arithmetic_checks.py) constructs separate integer witnesses for zero and one and substitutes all 432 into the original 324 groups. These witnesses may use negative values or values above one in other positions. They preserve the linear equations, not every Sudoku rule. The puzzle itself has exactly one completion. This gives a concrete stop condition for switching arithmetic on the same linear system. To go further one must use more structure, for example the existing pair constraints.

### Reproduction

Run in the parent research directory with Python 3.12 and assertions enabled.

~~~sh
python -m sudoku.arithmetic_checks
python -m sudoku.arithmetic_boards
(cd sudoku && node check_app.cjs)
~~~

The [ordinary check log](arithmetic_checks.log) also includes 300 small grids and 600 tiny integer matrices checked using minors. For a rank-$r$ matrix the gcd of its $r$-minors is the index of its column lattice in the integer points of its rational span, by Smith form. Removing column $i$ either lowers rank, giving period zero, or gives a sublattice whose relative index is the order of that column in the quotient, exactly $g_i$. The Node checks use simulated controls, not a visual rendering test.

~~~python
from sudoku.arithmetic import solve
from sudoku.sudoku_checks import EXAMPLES

grid = tuple(map(int, EXAMPLES[1]))
print(solve(grid, use_pairs=False))  # unresolved after the integer pass
print(solve(grid))                  # try bounded pair deductions too
~~~
