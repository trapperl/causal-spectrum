# A boundary for the Sudoku proof

[Research audit](proof_status.md) · [Construction](sparse_strip.py) · [Decision pass](strip_decision.py) · [Checks](sparse_checks.py) · [Results](sparse_checks.log)

**Question.** Do small local matchings and spatial separation of the remaining nonlinear choices suffice for the parity method? We can now answer this at the level of ordinary Sudoku inputs. This is a project proof draft. The literature below already gives related hardness results. We make no priority claim.

## Theorem

Use explicit square-box Sudoku of side $N=q^2$. Compute each blank's candidates by removing the clues in its row, column and box. A local filling of a unit is a bijection between its blanks and missing symbols using those candidates.

1. **Boundary.** If every blank has at most two candidates, completion is polynomial-time decidable. It is NP-complete even with **all** these restrictions together.
   * All blanks are in the first band, only in the first column of each stack. Every other cell is given.
   * Across the whole grid only three symbols can go into blanks. Every affected row, column and box has two or three blanks and exactly two or three local fillings.
   * Every blank has two or three candidates. No two three-candidate blanks share a row, column or box. Each candidate occurs in a local filling of each of its units.
2. **Constructive bound.** On the restricted class, the algorithm below decides and returns a witness in $3^p\operatorname{poly}(L)$ time, where $L$ is input length. The algorithm computes $p$ in polynomial time by packing disjoint triples **after** contracting binary equations, removing duplicate equations and projecting private literals. In particular a logarithmic packing suffices.
3. **Separation on the same class.** For every $n\ge 2$ there are boards of polynomial size in $n$ with $p=0$. In either row or column matching coordinates, the [explicit parity counter](profiles.md) needs at least $2^{\lfloor n/2\rfloor}$ simultaneous keys for every ordering, even after eliminating all binary lists and discarding every unextendible prefix. On the corresponding reduced Boolean products the [fixed parity linearization cost](nonlinear.md) is exactly $n$.

The last part concerns particular representations. No assertion is made about the time needed by all algorithms, or even by the complete portfolio. Part 1 concerns decision. We preserve the source solutions one for one in the reduction.

## Background and what is being combined

[Easton and Parker (2001)](https://doi.org/10.1016/S0166-218X(00)00282-1) already establish hardness of Latin completion with at most three holes per row and column and only three available symbols. [Yato and Seta (2003)](https://globals.ieice.org/en_transactions/fundamentals/10.1587/e86-a_5_1052/_p) prove the stronger another-solution result for Number Place. The strip embedding is the one used in [the earlier construction](uniqueness.md#43-embed-the-latin-square-into-ordinary-sudoku). We give a direct proof to control the individual domains, the local matching counts and what survives the project's binary elimination. The previous embedding in this project used an already known solution. That would leave every generated instance feasible.

The source problem is [positive one-in-three SAT](https://doi.org/10.1016/j.dam.2008.09.011). One must make exactly one variable in every triple true. Use only variables that occur. The polynomial side of the two-candidate statement is immediate by 2-SAT. Give each binary cell a bit, force singletons and prohibit any pair of equal symbols in a unit. Empty domains reject. The proof of part 2 uses the familiar [strong backdoor](https://cgi.cse.unsw.edu.au/~sergeg/papers/GaspersMOSZ14.pdf) idea of reaching 2-SAT by fixing variables.

## 1. Reduction with no supplied witness

Start with a simple bipartite graph. A vertex has a prescribed set of colors, its palette, of size equal to its degree. A coloring must use every color in the palette once. Use colors 0, 1 and 2. Vertices come in twins, one on each shore with the same palette. A port below always describes both twins. The actual constraints never demand equality of twins by fiat.

### Wiring

Reuse [the previous paths and splitters](unique_family.py). A variable has two twins with palette $\{0,1\}$ joined by a source edge. Its color is the variable bit. Both outgoing signals therefore have color 0 for true and 1 for false.

A signal uses an ordered pair $(t,f)$ for true and false. With interior vertices of that two-color palette a path alternates, so length three preserves the color and length two reverses it. Use one path per twin, crossing shores for odd length and staying on the same shore for even length. Always use fresh interiors. This lets either coding of the same pair be chosen at the destination.

To split a signal add a twin pair of full palette, supplying the input $(t,f)$. For the remaining color $u$, restrict the two outputs to $\{t,u\}$ and $\{f,u\}$ by their paths. If the input is $t$ the outputs must be $(u,f)$, and if it is $f$ they must be $(t,u)$. Thus the two new signal codes are $(u,t)$ and $(f,u)$. To change to a different two-color palette keep the desired output and join the spare ports of the twins by a length-three path. Its two end colors agree, as they must by induction from the source. This path fills uniquely. Every signal is supplied from a source, so there is no assumption of equality in reverse. Repeated splitting supplies any number of occurrences at linear cost.

### The only three-way edges

For each clause $(x,y,z)$ make two full-palette pairs $A,B$. Join each $A$ to the opposite $B$ by one edge $F$. Supply two other signals to each vertex as follows.

| Vertex | First port, true / false | Second port, true / false |
|---|---|---|
| $A$ | $x$ with 0 / 1 | $y$ with 0 / 2 |
| $B$ | $z$ with 1 / 0 | $y$ with 1 / 2 |

The variable $y$ is copied by the wiring. The following is the entire table for one edge.

| $F$ | Ports at $A$ | Ports at $B$ | True variable |
|---|---|---|---|
| 0 | 1, 2 | 1, 2 | $z$ |
| 1 | 0, 2 | 0, 2 | $x$ |
| 2 | 1, 0 | 0, 1 | $y$ |

Each side separately has exactly those three local possibilities. A source assignment extends precisely when every clause has one true variable. Both mirror edges are then determined and all wiring is unique. Reading the sources in any coloring inverts the construction.

Only the $F$ edges have full-palette vertices at both ends. They form a matching. Every other edge has exactly two available colors, since each path uses one common pair included in both endpoint palettes. A path vertex or source has two local fillings. A splitter has two, one per input. A clause vertex has three. Each permitted color occurs at each relevant port in these local tables. In particular there are no hidden singletons in a unit. This is a local statement even on a globally impossible instance.

### Embedding without solving the instance

Use each edge as a hole in a Latin square with the two shores as its rows and columns. Add ten empty-palette vertices per shore and let $q$ be the new shore size. The padding is just a convenient constant.

For each color $c=0,1,2$ in turn take the rows and columns whose palettes omit $c$. Their numbers agree by pairing. On this square of order $h\ge10$, forbid the holes and already placed colors. At most five positions per row or column are forbidden, so minimum available degree is at least $h/2$. A set of at most $h/2$ nonempty rows has at least that many neighbors. A set of more than $h/2$ reaches every column. Hall's condition therefore supplies a perfect matching. Fill it with $c$.

Each row or column now has exactly three positions either holes or filled, because each palette has size equal to its degree. The remaining graph is $(q-3)$-regular bipartite. Repeatedly remove a perfect matching and assign one fresh symbol to it. This works by the same incident-edge count as in [the band construction](complete.md). It uses polynomial time without consulting a coloring. The partial Latin square now has exactly the desired missing sets.

For zero-based $i,j$ use the completed Sudoku

$$S(i,j)=(q(i\bmod q)+\lfloor i/q\rfloor+j)\bmod q^2.$$

The shifts are a permutation over rows, and within a box the row offsets supply multiples of $q$ while the column offsets supply all residues. In cells $(i,qj)$ for $i,j<q$ substitute $q$ times the partial Latin square entries, preserving its holes. Those cells formerly held all multiples of $q$ once in each affected unit. The column and box restrictions on them coincide. This proves the required bijection and all stated restrictions. The code adds one to distinguish symbols from blanks. The explicit board has $q^4$ entries, polynomial in the source size. Checking a purported board is polynomial, proving membership in NP.

**The latest single-band route is also implicated.** Erase all clues outside the first band instead. A solution still has to solve the identical Latin problem in that band. Any band completion extends by cyclic column shifts within stacks as in [folding](folding.md). This preserves existence only. The additional blank bands do not satisfy the sparse restrictions of part 1. Conversely, leaving the original outside clues intact makes the count exact.

## 2. Recover the small system from clues

For the strip, read off the missing sets and holes. Make one Boolean for each possible placement. Impose exactly one per hole and per missing row-symbol and column-symbol. Boxes repeat the latter constraints. The algorithm also works on arbitrary exact-one systems with at most three options per group.

1. A two-term equation forces opposite truth values. Two-color this graph, rejecting odd cycles. Use one signed bit per connected component, including isolated variables. Keep singleton and triple equations after substitution and deduplicate identical multisets. Repetitions inside an equation matter.
2. If some variable occurs once in the entire remaining system and lies in a triple, remove **one** such literal per eligible triple. Store that literal and its other two companions. Replace the triple by the prohibition that both companions be true. Every permitted pair restores the removed literal uniquely as the negation of their OR.
3. Greedily pack a maximal set of variable-disjoint remaining triples. Call its size $p$. Try each of the three possible true positions per packed triple, rejecting inconsistent signed choices. Every remaining triple touches a fixed variable by maximality. Enforce pairwise exclusions and, unless already satisfied, require at least one remaining literal. This last clause now has length at most two. A false empty clause rejects.
4. Solve the binary constraints by [the existing pair pass](borrow.py), restore private variables and expand signed components. The implementation checks every original group. A compatible partial choice extends greedily after pair closure because each next domain has size at most two and the allowed subsets intersect pairwise. Equivalently use 2-SAT.

Every witness takes one branch and each successful branch reconstructs a witness. Projection and building all binary clauses are polynomial, as are pair closure and reconstruction. The search has at most $3^p$ leaves. The default cap is zero. An over-budget return is unknown. The implementation returns one solution and makes no uniqueness claim.

**What exactly survives on the reduction?** On a wire every literal is linked by complements through the two-color cells and two-term unit equations. At a splitter each color appears on exactly two incident lists, connecting all three signal bits. At $A$, colors 1 and 2 force $F_1=x$ and $F_2=y$. At $B$, colors 0 and 2 force $F_0=z$ and $F_2=y$. These identities follow solely from binary equations. The remaining equations at a clause are copies of exactly-one$(x,y,z)$, including the cell equation for $F$. No binary equation links distinct source variables. Consequently contraction and deduplication recover the original distinct clauses up to signs and names. No generator metadata is needed.

**Why the bound stops.** Even if no variable is private, the residual decision problem is NP-hard. Remove duplicate source clauses. For each variable $v$ occurring once introduce fresh $a_0,\dots,a_3$ and add $(v,a_i,a_{i+1\bmod4})$ for all four indices. Either value extends, by all zeroes if $v$ is true and by alternation otherwise. Each fresh variable occurs twice. This part preserves existence only. The packing can grow linearly. For example, take disjoint copies of the four triples on each four-element set. Each block requires $3\sum x_i=4$, impossible for Boolean values. Each contributes one packed triple. With the uncapped routine as written, the disjoint assignments are internally consistent and all $3^p$ attempts fail. Integer elimination or componentwise processing would win on this example. There is no runtime lower bound here for the full portfolio.

## 3. One family separating three methods

For each $1\le i,j\le n$ require exactly one of

$$x_i,\quad y_j,\quad z_{ij}.$$

Every $z_{ij}$ is private. The extracted problem reduces to forbidding $x_i=y_j=1$. All $x$ can vary freely with every $y$ zero, or vice versa. The overlapping all-zero choice for $x,y$ is counted once, so there are $2^{n+1}-1$ completions, and every clause position can be the winner. The decision pass finds a witness at $p=0$ even under independent permutations of rows, columns and colors. The reduction has $O(n^2)$ graph vertices per shore and the explicit Sudoku has $O(n^8)$ cells.

**Fixed parities.** The parity part determines $z_{ij}=1+x_i+y_j$ over $\mathbf F_2$. The remaining products are $x_i y_j=0$. To make each product affine on every slice the space of questions must meet each plane $\langle x_i,y_j\rangle$ nontrivially, by the [second-difference test](nonlinear.md). The $n$ diagonal planes are in direct sum, giving the lower bound. Asking all $x_i$ attains it. This prices the fixed linearization of these products before private-variable projection. The same $n$ applies with the joint selector phase by section 2 of that note.

**Explicit parity states.** Consider local row matchings, or transpose and take local column matchings. Each clause gives precisely two ternary lists on the selected shore. Each names the unique true position, since its filling fixes the full edge. All other nontrivial lists are binary. Crucially, after eliminating the binary lists, a complete tuple of ternary choices reaches the target **if and only if** it extends to a grid. Binary differences span all binary moves. In the original masks odd coverage is exact because the fixed total number of marks equals the number of resources.

Put any $n^2$ of the $2n^2$ ternary lists first. Think of each pair $(i,j)$ as having two copies. A row index $i$ is split if its copies collectively occur on both sides, and similarly for a column index $j$. If fewer than $n/2$ row indices are split, those rows have fewer than $n^2$ copies in total. Each side therefore contains a whole row, forcing every column to split. Otherwise at least $n/2$ rows split.

In the row case set all $y$ to zero and independently toggle the split $x_i$ with the remaining $x$ fixed to zero. Take the corresponding completions. Their prefixes need different XOR keys. If two keys agreed, use the first prefix and the second suffix. This would still reach the quotient target and so admit a binary extension. But some split $x_i$ would have different values on two clauses or copies, impossible by the wiring proof. The column case exchanges $x,y$. Every prefix used here already has a completion. The bound survives exact suffix pruning and applies also to a deterministic table that merges prefixes only when they admit identical sets of suffixes in this order. It does not cover algebraic representations of a whole set of keys, adaptive orders, or projecting the private variables first.

## 4. Reproduction

Run from the parent research directory with Python 3.12 and assertions enabled.

~~~sh
python -S -m sudoku.sparse_checks
~~~

For a flat ordinary board with blanks represented by zero use the following entry point. The default packing cap is zero. A wider group returns unknown. Passing a cap of None permits exponential branching. The existing classifier remains unchanged.

~~~python
from sudoku.strip_decision import solve_grid
status, witness, stats = solve_grid(grid, max_packing=0)
~~~

The [saved output](sparse_checks.log) includes 2,000 small exact-one systems versus exhaustive enumeration, 40 formulas compared with independent graph colorings, counts in both projections and decisions on relabeled strips, and two fully materialized boards. For side 576 the solver also fills and checks the full grid. For side 1,296 all blank domains are checked on the full board and the grid entry point rejects it by the extracted equations. The deliberately impossible triple there repeats a variable. The four distinct triples on four variables supply an independent impossible control without repetitions.

| $n$ | Holes | Private literals restored | Matching count | Peak in tested order | Minimum parities |
|---|---:|---:|---:|---:|---:|
| 2 | 234 | 4 | 7 | 6 | 2 |
| 3 | 528 | 9 | 15 | 12 | 3 |
| 4 | 832 | 16 | 31 | 24 | 4 |
| 6 | 2,118 | 36 | 127 | 96 | 6 |
| 12 | 8,484 | 144 | — | — | — |
| 24 | 33,960 | 576 | — | — | — |

All six use one binary solve after projection. Those six decision tests use missing sets and holes, with no source formula, colors of edges or twin labels supplied to the solver. Counts through $n=6$ use the partial Latin squares. Dashes mark computations skipped. These are designed tests of mathematical claims, with no general speed or coverage estimate.
