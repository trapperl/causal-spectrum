# How many line constraints can we remove before a second solution appears?

[Count solver](census.py) · [Generator](census_family.py) · [Checks](census_checks.py) · [Results](census_checks.log) · [General theorem on passing learned laws](path_laws.md)

**Proof draft.** The [previous count](moments.md) required equal coverage of every pair. Removing even one line from its 49-point example leaves some pairs uncovered. No reweighting of the surviving lines can cover those pairs with positive multiplicity. Yet the example still has a unique solution after removing **any three parallel lines**. Remove four parallel lines and there are exactly **170** solutions.

We recover the missing information by counting the same choices in three ways. Directions constrain which line weights can occur together. The lines through a point constrain that point's surroundings. Columns connect these counts across the puzzle. We obtain an exact description for this particular family and a polynomial method for solving trees of these blocks. The [companion result](path_laws.md) explains how to pass information from these calculations to the existing integer learner without expanding every possibility.

## 1. Definitions and counts

Use the 49 points of the affine plane over the integers modulo seven, each carrying one bit. Call one parallel class of seven lines **columns**. The other 49 lines are transversals, each containing one point in each column. Require each transversal to have 0, 4 or 5 true points. Keep the same constraint on any $7-h$ columns, leaving the other $h$ columns unrestricted. A missing line means one omitted constraint in the underlying system. It does not mean deleting a clue or a row of an existing Sudoku.

The [existing compiler](uniqueness.md#4-from-exactly-one-groups-to-a-sudoku) makes one master and seven links per retained line, with one word per legal pattern. Each bit assignment determines exactly one choice of words and exactly one auxiliary coloring, and conversely. The resulting ordinary Sudoku has the same number of solutions. We use the unpadded compiler because this experiment makes no claim about preventing global permutations.

| Omitted parallel constraints $h$ | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Completions | 1 | 1 | 1 | 1 | 170 | 1,246 | 4,936 | 14,316 |

## 2. The count calculation

The general algorithm takes $q$ columns of $q$ points each and $q^2$ transversals of size $q$. Every transversal visits each column once. Each pair in different columns occurs once, and the transversals partition into $q$ directions of $q$ disjoint lines each. A transversal's allowed true counts are $0,a,b$ with $0<a<b\le q$. We use $q=7,a=4,b=5$ for the classification.

Let $S$ be the unknown number of true points and $B$ the unknown number of transversals of weight $b$. All steps below give necessary conditions.

**Directions.** In every direction the numbers $i,j$ of lines of weights $a,b$ satisfy

$$
ai+bj=S,\qquad i+j\le q.
$$

Combine $q$ such choices with total $j$ equal to $B$. A dynamic program keeps the minimum number $p$ of directions with $i=q$ for each attainable $B$. Every point therefore lies on at least $p$ lines of weight $a$.

**Points.** Suppose a column has $t$ true points. The $q$ transversals through any of its points see every point outside the column once. Through a true point all these lines are nonempty. The number $y$ of them of weight $b$ obeys

$$
(b-a)y=S-t-(a-1)q,\qquad 0\le y\le q-p.
$$

If $t>0$, require an integral $y$ and set $z=ty$. If $t=0$, set $z=0$. At a false point the options are $ai+bj=S-t$ with $i+j\le q$ and $i\ge p$. Since each transversal visits the column once, its $q-t$ false points must be able to contribute exactly $B-z$ more incidences on weight-$b$ lines. Compute the possible sums by repeated addition of the finite menu of $j$ values.

**Columns.** Keep the pairs $(t,z)$ that survive, also requiring $t$ to be in the current domain of its column. Join these menus by adding one column at a time. The two target sums are

$$
\sum t=S,\qquad \sum z=bB.
$$

The second counts the true points on the $B$ heavy lines with incidence multiplicity. A path stores the two running sums. Retain only edges that can reach the target. The union of labels at each position over all successful paths and all $(S,B)$ gives the remaining possible totals there. Nothing here requires enumerating all sequences of column totals. All loops, states and transition counts are polynomial in $q$ since $S,B\le q^2$ and $bB\le q^3$.

## 3. Why the test is exact at order seven

Here is a finite proof with an [independent enumeration](census_checks.py) in the function classify. Sort the seven totals. There are $\binom{14}{7}=3432$ profiles. For a second way to compute $B$, count ordered true pairs in different columns. Subtract three times the number of true incidences on the transversals. This gives

$$
5B=S^2-\sum t^2-21S.
$$

For each sorted profile compute $S$ and this $B$. Reject a fractional or negative $B$. Enumerate the multisets of seven direction options from section 2 with total $B$, then the multisets of $7-t$ false-point options for each distinct $t$. Enforce the integer true-point count and the column total $B$ as above. These tests are equivalent to the path conditions for this order. Indeed summing $t(S-t-21)$ gives the displayed identity, and the point options at this stage depend only on $t,S,B,p$.

Before applying the lower bound $p$, eleven sorted profiles survive. The bound eliminates just $(3,3,4,4,4,5,5)$. Here $S=28$ and $B=16$. A direction uses seven fours or two fours and four fives with one empty line. Hence three directions have only fours. In a column of weight four, every false point sees 24 true points outside. It would need six fours or one four and four fives. The second option violates the three guaranteed fours. Thus the false points contribute no fives. The four true points contribute three fives each, giving 12 where 16 are required.

The remaining ten profiles and their realizations are as follows, allowing any permutation of columns.

* **All zero.**
* **$(0,0,t,7,7,7,7)$ for $0\le t\le7$.** Any subset of size $t$ in the distinguished column works. A transversal always sees four or five.
* **$(0,0,6,6,6,6,6)$.** Here $S=30$ and $B=18$. The incidence sum $4A+5B=7S$ gives $A=30$, leaving exactly one empty transversal. That line must contain the sole off-point in each of the five occupied columns. Conversely choose any transversal to be empty. Every other transversal misses it or intersects it once, and has weight four or five. The empty line is unique.

This proves both necessity and sufficiency. The independent checker constructs the 14,316 distinct assignments and checks every transversal of every one. The solver itself needs only the count calculation and a single lift.

**Counting completions.** The full columns must be among the $h$ omitted ones. Four full columns with all others empty give $\binom h4$ choices. An optional strictly partial fifth column allows 126 nontrivial subsets if unrestricted and $\binom74+\binom75=56$ if restricted. Five full columns give $\binom h5$ choices. The five sixes require five unrestricted columns and have 49 choices of empty transversal. Including the empty solution gives

$$
1+\binom h4\big[1+126(h-4)+56(7-h)\big]+50\binom h5.
$$

For $h=4$, every nonzero assignment has **all four missing columns full**. The remaining three columns can be empty, or one can contain four or five true points. Thus the 170 choices are one empty assignment, one with just the four full columns, and $3\cdot56$ more.

## 4. Automatic recognition, propagation and construction

Start with [signed groups and table discovery](balance.md#6-discovering-the-missing-count-without-the-geometry). In these instances a master and its links are recognized as before. Every three bits extend to some legal word. Thus different links disagree on at least two word indicators each way, and different lines meet in at most one point. The compiler's small threshold groups do not enter discovery.

In each bucket of common width and positive weights, connect two literals when they occur in a common table. Group the resulting edges by chains of triangles, each successive triangle sharing an edge. Within one block all cross-column edges are connected this way since any three points from three different columns form a triangle. Edges inside a retained column join that same component. A tree of blocks glued only along **whole unrestricted columns**, with all other points private except for further such gluings, creates no mixed triangles. Across a cut the shared column is an independent set with no edges from one exclusive side to the other. The edges of each block are therefore recovered separately.

For $1\le h\le7$ the components of uncovered pairs of size greater than one are the omitted columns. The lines disjoint from one such column are precisely the retained columns. Recover directions by disjointness among transversals. The code checks the set sizes, distinct variables, absence of repeated pairs, partition and transversal properties, and reconstructs the tables before using them. The fully covered case $h=0$ is handled by the [previous solver](moments.py). Recognition can fail on unrelated inputs without affecting soundness.

**Tree theorem.** Suppose the incidence graph whose nodes are blocks and whole columns, with an edge for each membership, is a forest. Assume the complete order-seven menus above, with only restrictions on individual column totals. Exchange the surviving sets of totals on every shared column until stable. Every change removes at least one label, so this takes polynomial time. At a nonempty fixed point any listed total at the root has a compatible tuple in each incident block. Repeatedly condition on one supported choice within the block and recompute support to obtain one complete tuple. Continue away from the root. No child has to satisfy two previously assigned columns.

A shared total is enough to respect the **actual incoming arrangement of bits**. In the one-partial-column case any subset of the right size works. In the five-sixes case, if the incoming column has six on, choose an empty transversal through its one off-point. If it is empty, any transversal works. Thus each child extends the parent without branching. Induction proves exactness of the column projections and polynomial-time construction on the forest. For the compiled family the constructor sets the corresponding master choices, propagates the original equations and verifies them. A failure on a different input gives no impossibility claim.

This gives examples requiring arbitrarily many synchronous propagation rounds. Start a chain with three omitted columns and use four in each subsequent block. Consecutive blocks share one omitted column and successive interfaces are distinct. The first block forces zero. Every later block permits zero or seven on its omitted columns until one is forced to zero, which forces zero throughout that block. With $m$ blocks the algorithm takes $m$ productive rounds. Thus even a polynomial process need not finish in a constant number of exchanges.

## 5. Tests and boundaries

The [test log](census_checks.log) checks count profiles, all predicted witnesses, 200 arbitrary restrictions on the total domains, controls of orders three and five, 400 small Sudoku solution sets and several relabelled chains. The 32-block test used the exact-one equations. It fixed all 1,351 switches and verified all 96,256 Boolean values. The earlier balance and moment passes made no moves there.

Two runs used actual compressed Sudoku strips with independently scrambled row, column and digit labels. Both full Sudoku sides are $2^{52}$. Only the blank positions and missing symbols were materialized for solving. With three omitted lines all 399,205 blanks were recovered by deduction. With four, the new deduction pass correctly forced no switch. A separate constructor chose one solution for all 391,585 blanks. It differed from the construction witness in 42,552 cells. The checker verified every missing symbol once per row and column. The box conditions repeat the column conditions in this strip. There is no measured improvement claimed for ordinary 9×9 play.

The optional command-line pass uses deductions only. For the forest constructor use the function census.construct with balance.strip as in the checks. The additional [integer exchange](path_laws.md) is a separate experiment on count factors, including cycles. It can solve some cycles but admits an explicit counterexample to universal progress.

~~~sh
python -S -m sudoku.census_checks
python -S -m sudoku.path_law_checks
python -S -m sudoku.conditional --parity --balance --moments --census < grid.json
~~~
