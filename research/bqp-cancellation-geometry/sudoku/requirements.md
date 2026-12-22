# What must an operation do for this particular problem?

[Sudoku code](requirement_grid.py) · [Conflict code](requirements.py) · [Checks](requirement_checks.py) · [Run](requirement_checks.log) · [Saved examples](requirement_proofs.json)

Previously we supplied a law such as preservation of every edge and asked the [table solver](operations.md) to find an operation satisfying it. Here we supply a family of possible computations and the test the final output has to pass. The solver works backward to conditions on unknown table entries. It can print those conditions before assigning the entries.

For one structured 9 × 9 Sudoku, the rules and clues eliminated 20 of 21 layouts. In the remaining layout the solver merged 54 table entries into two groups of three unknowns. Each group needed three different values. This sufficed to recover a completion. On the 57 archived puzzles a similar calculation proved a limitation even when one table could use the entire cell address.

## 1. When is the backward calculation exact?

Suppose the operation has unknown parameters $z$ and produces an output $F(z)$. A verifier checks a conjunction of local conditions. For check $j$ find a set $S_j$ of parameters determining that check. Keep precisely the local assignments on $S_j$ that pass it, giving a relation $R_j$. Then

$$
F(z)\text{ passes} \quad\Longleftrightarrow\quad
\bigwedge_j z|_{S_j}\in R_j .
$$

Each check sees exactly the same values during lookup as in the original computation. This proves both directions. In particular every sufficient condition on the parameters implies the displayed condition. This is the weakest sufficient condition **in the chosen representation**. Individual clauses may be redundant. Any additional goal, such as selecting at least $k$ cells, must also be enforced.

For $m$ checks, alphabet size $d$, at most $w$ parameters per check and local evaluation cost $T$, direct construction takes $O(m d^w T)$ given the supports, including the cost of reading the local tuple in $T$. This can be polynomial even when there are exponentially many complete assignments. Solving the conjunction is a separate problem. The graph experiment uses local truth tables. Sudoku uses a symbolic comparison to avoid enumerating all assignments to the tables.

## 2. Which Sudoku operations are sufficient?

Write a cell as $(a,i,s,j)$, giving band, row within band, stack and column within stack, numbered 0 through 3 as axes. A side $b^2$ puzzle uses coordinates from 0 to $b-1$. Try

$$
D(c)=L\big(U(c|_P),V(c|_Q)\big).
$$

Each output ranges over $b$ labels and $L$ is an unknown bijection from label pairs to digits. The program tries all 21 unordered pairs of two- or three-axis projections covering all four axes. It assumes no Latin rule, addition or other table identity.

**Eliminating the digit map.** Repeated clues for a digit force equal entries in each table. Merge them with the [connected components routine](focus.py). If two cells $c,c'$ share a row, column or box, require

$$
U(c|_P)\ne U(c'|_P) \quad\lor\quad V(c|_Q)\ne V(c'|_Q).
$$

Also apply this to one representative per distinct clue digit, taken together as an extra group. This last step prevents different digits in unrelated units from claiming the same label pair.

A comparison on one side that is already equal forces the other side to differ. A repeated pair in the group immediately fails. Since any one label can occur at most $b$ times in a group of distinct pairs, a merged class larger than $b$ fails. Two classes whose sizes sum to more than $b$ must differ. The compiler discards comparisons already satisfied by these inequalities.

**Exactness.** Necessity follows from injectivity of $L$ and the pigeonhole argument above. Conversely the comparisons force $b^2$ distinct pairs in every unit and an injection of the observed digits into pairs. Extend this injection arbitrarily to the unused digits and invert it to get $L$. Every unit now contains each digit once and every clue is preserved. Thus the compiled requirements characterize exactly the operations admitting a digit map.

**Cost and search.** Each layout has $O(b^4)$ cells and $O(b^6)$ pair comparisons, including all three unit types. If both tables have exactly $b$ merged classes, give a different value to each class. This satisfies every surviving comparison because the compiler already rejected collisions of two identical classes. With more classes, the existing [entry solver](operations.py) colors the two graphs of forced inequalities. A violated disjunction splits the search into two cases by adding one edge to either graph. The solver spends at most 128 coloring nodes per layout by default. A missed answer gives `unknown`. Replaying a positive answer reconstructs the grid, checks all clues and reruns the ordinary Sudoku verifier.

### A family with a polynomial recovery guarantee

Use the layout $U(a,i,s), V(a,s,j)$. In a box, $U$ must be bijective in $i$ and $V$ in $j$, since the other output stays fixed along each such line. In a row each stack contains $b$ copies of its $U$ value, so those values must differ across stacks. The column argument forces $V$ to differ across bands. Conversely these conditions give every pair in each unit. The familiar Latin conditions thus follow from the goal. They allow an independent Latin square per band for $U$ and per stack for $V$.

Generate these squares independently by random perfect matchings and shuffle the digits. Reveal one whole box and all occurrences of the $b$ digits with equal output labels, a total of $b^3+b^2-b$ clues. In every box each first-table slot pairs once with every second label, and vice versa. Thus every slot appears in a revealed equal-label digit. Repetition of that digit joins all slots of its label, leaving exactly $b$ classes per table. The full box determines the digit map. The solver only sees the resulting puzzle. Recovery on this layout takes polynomial time and trying the other layouts first costs polynomial time with the fixed search budget. Other representations might allow different completions.

| Side | Clues | Blanks completed |
|---:|---:|---:|
| 4 | 10 | 6 |
| 9 | 33 | 48 |
| 16 | 76 | 180 |
| 25 | 145 | 480 |
| 36 | 246 | 1,050 |
| 64 | 568 | 3,528 |

All six runs reproduced the generating grid. The [previous solver](operation_grid.py) returned no result on these six. For a second test, use 20 independently seeded grids per size and mask each at three clue probabilities. Each success below means a verified completion. There is no uniqueness assumption.

| Side | 15% | 30% | 50% |
|---:|---:|---:|---:|
| 9 | 20/20 | 20/20 | 20/20 |
| 16 | 17/20 | 20/20 | 20/20 |

The previous fixed pair of projections gave 0/120. This comparison measures the benefit of the enlarged representation and the new search together.

### A necessary dependence in all 57 archived puzzles

The new solver also returned **0/57** on the [seven examples](sudoku_checks.py) and [50 archived puzzles](fresh.log). Direct compilation eliminated every compact layout on 54 of them. To distinguish a representation limit from a timeout, allow $V$ to use all four axes and omit just one axis from $U$.

**Finite result.** On these 57 puzzles, in every completion, every partition of the nine digits into three triples gives a triple index depending on all four original coordinates. Depending on an axis means that there exist two cells differing only there whose triple indices differ. This concerns the original coordinates. Changing coordinates or combining terms that each omit an axis is a different question.

**Proof by exhaustive check.** If an index ignored an axis, use it as $U$ and use the within-triple rank as the unrestricted $V$. Conversely any such representation defines this partition via $L$. The four omissions cover every way to ignore at least one axis. Of $57\cdot4=228$ systems, 213 failed immediately. For each survivor the [independent exhaustive routine](requirement_checks.py) enumerated proper first-table colorings up to renaming colors. At each vertex try every legal existing color and a single fresh color, since new colors are interchangeable. Twelve systems have no first coloring. The other three have 576, 192 and 2 respectively. For each of these 770 assignments turn every disjunction with a false first inequality into a mandatory second edge. None of the resulting graphs admits three colors. This check has no node limit.

The small-grid cross-check computes the feasible layouts from all 288 complete 4 × 4 grids and all 24 digit encodings directly. It agrees with the derived systems on the 288 grids and 60 partial inputs, across 31 layouts including the single unrestricted output. This gives 10,788 comparisons.

## 3. A selection rule learned from conflicts

In the [Petersen square](odd_layers.md#5-a-second-round-of-counting-that-changes-the-answer), cells are ordered pairs of vertices of a graph $G$. Two cells conflict when one coordinate stays fixed and the other moves along an edge. The [previous operation](operations.md) mapped the square into $G$ while preserving every edge. On Petersen no such operation exists. Our immediate goal only requires one large conflict-free selection, so we changed the output to a Boolean decision on each pair.

Supply the relation between $x,y$ (equal, adjacent, other) and optionally one unknown bit $s_x$ per vertex. The program learns a Boolean table with at most $3\cdot2\cdot2=12$ entries. A table entry has weight equal to the number of cells of that type. Unused entries default to zero.

**Discovering the constraints on the table.** For a fixed bit assignment, start with no exclusions and maximize accepted weight. When two selected cells conflict, forbid accepting their two types simultaneously. If both have the same type, that entry must be zero. Store one offending edge per exclusion and optimize again. Each exclusion is necessary. At most 78 unordered pairs including self-pairs can be learned. Once the proposal passes, it is optimal for those bits because every valid table remained eligible throughout. The learned trace need only certify the winning score. It need not list every condition for lower scores.

The small-factor search tries all bit assignments, exponential in the factor size, capped at 12 vertices in the integrated pass. Without a marker the best score on Petersen was 30. With one bit the winning trace used 13 exclusions and reached 34. The selected slots were 0, 3, 9, 10, with slot number $4r+2s_x+s_y$ for relation index $r$. Reading them gives

$$
T_s(x,y) = [x=y]\ \lor\ [x\ne y,\ x\not\sim y,\ s_x\ne s_y].
$$

This recovers the earlier optimum by a different method. The [independent layer bound](odd_layers.py) excludes 35. Both checks passed on ten shuffled squares.

**Discovering the constraints on the bits.** Freeze this table and forget the winning bits. For each conflict evaluate the two lookups on at most eight local assignments of the at most three involved bits. Give the safe rows to the earlier [nonlinear equation learner](invent.py) and check its equations against every row. The result for an edge $x\sim z$ and $y$ distinct from and nonadjacent to both endpoints is

$$
(s_x+s_y)(s_z+s_y)=0\quad\text{over }\mathbb F_2.
$$

In words, **if the endpoints agree, the third vertex must agree with them**. Indeed a diagonal choice has only adjacent-pair neighbors, which are never selected. A conflict between two other choices occurs exactly when both endpoint bits differ from the third bit. Reversing the roles of the two coordinates gives the same equation. This proves necessity and sufficiency on any simple graph for this table. There are 60 distinct equations on Petersen. Of all 1,024 bit assignments, two give only the diagonal, ten give 34 cells and the rest conflict.

For a general Boolean table the score compiler expands each lookup with values $a,b,c,d$ at $00,01,10,11$ as $a+(c-a)s_x+(b-a)s_y+(d-b-c+a)s_xs_y$ over the integers. It combines equal terms using $s_x^2=s_x$. Here the result is the vertex count plus twice the number of unordered nonadjacent distinct pairs crossing the bit partition. For a target $k$ the precise requirements are the equations and score at least $k$.

### All solutions of the learned equations on a family

Take vertices to be unordered pairs of $p\ge5$ points and join disjoint pairs. Regard the bit as the color of an edge of the complete graph on the points. The equation says that two disjoint edges of one color force every edge on their four points to have that color.

There are always two disjoint edges of one color. Otherwise on five points each color would be pairwise intersecting. Such a family is contained in a star or triangle (take two edges sharing a point and consider any edge missing that point). Each color could cover at most four of ten edges. Thus some four points form a red clique, after renaming colors.

Extend it to a maximal red clique $C$. If an outside point had a red edge into $C$, pairing that edge with red edges on the other points of $C$ would force all its edges into $C$ red. Hence all edges from outside into $C$ are blue. Two outsiders would give disjoint blue edges to distinct points in $C$, forcing a blue edge inside $C$, impossible. There is at most one outsider.

So the only safe bit assignments are constants, full stars and their complements. Each works directly. A star gives

$$
\binom p2 + 2(p-1)(p-2)
$$

selected cells, since each of its $p-1$ edges meets $p-2$ edges outside the star. This is optimal for the frozen table. Global optimality here is asserted only for $p=5$.

**Finding the marker without enumerating its bits.** In the old [group generator](joint.py), two intersecting pairs produce their common star plus the edge between their other endpoints. That extra edge has $p-3$ conflicts in the pool, while any star edge has at most one. Removing the largest-conflict vertex produces the star. No larger candidate contains it, so it survives. Thus evaluating the derived conditions on these polynomially many group proposals suffices on the entire family, given the factor graph. The program receives shuffled vertex labels and no point names.

| Points | 5 | 6 | 7 | 8 | 9 | 10 | 12 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Selected | 34 | 55 | 81 | 112 | 148 | 189 | 286 |

On the square of a nine-cycle the frozen table reaches 9 and re-learning the table reaches 24. The [rotation solver](rotation.md) reaches 36, matching nine row bounds of four. The earlier methods still matter.

## 4. Reproduce

Run from the parent research directory with assertions enabled. Supply a flat JSON grid with zeros for blanks.

~~~sh
python -S -m sudoku.requirement_grid --requirements < grid.json
python -S -m sudoku.requirement_grid < grid.json
python -S -m sudoku.requirement_checks
~~~

In the first output, each layout specifies the two lists of axes. The two arrays in `classes` map table slots in lexicographic order to merged variable numbers. In `different` each edge requires unequal labels. An `either` item gives one edge per table and at least one of them must differ. Labels range from zero through `alphabet` minus one. A layout marked `impossible` has a direct contradiction. Other layouts may still be inconsistent.

The tests regenerate both searches and compare with [saved data](requirement_proofs.json). The graph trace records search history. Independent positive replay uses the coordinates, marker, table and actual conflicts. The Sudoku replay uses the two tables and digit mapping. The archive entries give case numbers, omitted axes and counts for the surviving systems. The checker reruns the exhaustive search to verify those counts.

The main open step is finding an expressive representation whose requirements can always be solved efficiently. A useful next test is to let several smaller tables contribute to the same label, so their combination can depend on all four coordinates. The [universal progress question](joint_proof.md#1-what-would-prove-universal-progress) remains open.
