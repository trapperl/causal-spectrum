# When the remaining choices force containment

[Solver](palette_relations.py) · [Integration and replay](palette_sets.py) · [Checks](relation_checks.py) · [Results](relation_checks.log) · [Two refutations](relation_proof.json) · [Earlier set method](palettes.md)

The two mixed examples left open by the earlier set method are settled. With three colors the nine-row network has a witness and the fourteen-row network has a contradiction. Removing one row from the latter can leave either outcome. **Where** that row occurs matters, even when the counts of rows and sets agree.

## 1. From conflicts to relations

After [alignment](phases.py), think of each row as needing a color. An edge forbids equal colors. For a complete bipartite block with shores $P,N$, let $A$ be the colors used on $P$. The colors used on $N$ lie outside $A$. When both shores are nonempty, $A$ is a nonempty proper subset of the $k$ colors.

Given another such block with set $T$, there are four regions in a fixed order.

| Bit | Region | A shared row proving it nonempty |
|---:|---|---|
| 1 | $A\cap T$ | Both positive shores |
| 2 | $A\setminus T$ | Positive for $A$, negative for $T$ |
| 4 | $T\setminus A$ | Negative for $A$, positive for $T$ |
| 8 | Outside both | Both negative shores |

Add the bits of the nonempty regions to obtain a type. There are seven possible types before fixing $k$. A missing witness leaves its bit undecided. For example, type 13 forces $A$ to be a strict subset of $T$. Types 6 and 14 force disjointness. A type containing bits 2 and 4 forces incomparability.

Fix $|A|=s$. Inside $A$, choosing all or none gives one possibility each, and splitting gives $2^s-2$. The same rule outside uses $k-s$. Multiplying gives the exact number of sets of each type for this reference. The solver applies three tests.

1. **Distinct sets.** When every pair of other blocks has at least one witnessed difference, all those sets must be different. Give each a menu of possible types. For each of the 127 nonempty groups of types, count how many menus lie entirely in the group. Excess demand contradicts feasibility. Exact saturation reserves all its slots for those menus. This computes exact support for the distinctness relaxation by Hall's theorem. Expand each type into its slots. Any deficient collection of menus violates the test for their union. For a proposed assignment of one menu to one slot, removing both can create a deficiency only in a previously tight group containing that slot and excluding at least one option of the assigned menu. This is exactly the pruning rule. Without pairwise distinctions the solver skips this reservation.
2. **Products.** For two partners, consider their four regions inside and outside $A$. Enumerate which cells are occupied, keeping only patterns that fit each side and all observed shared rows. Four colors on a side suffice to realize any nonempty pattern there. Project back to pairs of types and use [common support](partners.py) to remove incompatible pairs. Every genuine assignment supplies its own supports. This optional test runs for at most 32 partners.
3. **Two references.** If a partner $B$ has only one possible type and all partners must differ, enumerate the four region sizes for $A,B$. They are determined by $|A\cap B|$ and $|B\setminus A|$ at fixed $s$. For a third set in each region of size $d>0$, use the same all, none, split counts $1,1,2^d-2$. An empty region has one choice. Multiply and aggregate by the two resulting types. For each group of other partners with identical requirements against $A,B$, count the distinct sets meeting those requirements. If some group exceeds capacity for every split, discard this reference size. Different groups can compete for the same sets, so passing is only necessary.

An empty list of surviving sizes proves impossibility. Replay checks every claimed crossing against the input and recomputes the bounds. A proposed coloring is always checked on the actual edges. No discovery heuristic is trusted in a refutation.

## 2. An exact family and a sharp exception

For $k,m\ge3$, use one row per ordered pair $i\to j$ with $0\le i<j\le m$, plus $i\to 0$ for every $1\le i\le m$. Two rows conflict whenever the pairs can be consecutive in either order. Optionally delete the row $0\to h$ for one $1\le h\le m$.

At each index take outgoing and incoming rows as the positive and negative shores. Call the palette at zero $A$, and the others $T_i$. Each arrow $i\to j$ requires a color belonging to the source set and outside the target set. Conversely, picking any such color for each row gives a valid coloring. Allow a full set if its incoming shore is empty.

Define

$$
a=\lfloor k/2\rfloor,\qquad L=2^a-1,\qquad M=L(2^{k-a}-1).
$$

**Theorem.** With all rows present, feasibility is equivalent to $m\le M$. With the one deletion, feasibility is equivalent to

$$
m\le M\quad\text{or}\quad (m=M+1\text{ and }m-h\ge L).
$$

**Proof.** The increasing arrows between partners make them distinct. Every partner with both arrows to and from zero must be incomparable with $A$. For $|A|=s$ this permits exactly

$$
M_s=(2^s-1)(2^{k-s}-1)=2^k+1-2^s-2^{k-s}
$$

choices. We can select any proper subset inside $A$ and any nonempty subset outside. Moving one unit from the larger exponent to the smaller when their gap exceeds one strictly increases $M_s$. Thus the maximum is $M$ at the balanced sizes. In the complete case this gives the upper bound. For sufficiency, put $A$ on the low $a$ bits and assign the first $m$ incomparable masks in decreasing numerical order. An earlier mask has a bit absent from any later mask. The same assignment works after a deletion.

After a deletion at least $m-1$ incomparable sets are still needed, ruling out $m>M+1$. At $m=M+1$ they exhaust the supply and $s$ is balanced. The exceptional $B=T_h$ must differ from all of them and still has a color outside $A$. Hence $B$ strictly contains $A$. Write $J=B\setminus A$. The number of incomparable partners contained in $B$ is

$$
(2^s-1)(2^{|J|}-1)\ge L.
$$

All must come after $h$ because earlier partners need a color outside $B$. This proves necessity. For sufficiency let $s=a$ and $J$ consist of the lowest exterior bit. The last $L$ masks in the same decreasing list are exactly the incomparable subsets of $B$. Insert $B$ at position $h$ leaving at least $L$ later masks. Every earlier partner has a bit outside $B$, and $B$ has a bit of $A$ absent from every later partner. This proves the claim.

| Colors | Complete limit $M$ | At $m=M+1$, last feasible deletion $h$ |
|---:|---:|---:|
| 3 | 3 | 3 |
| 4 | 9 | 7 |
| 5 | 21 | 19 |
| 6 | 49 | 43 |

## 3. Why anonymous discovery works here

The solver receives shuffled choices and conflicts. The graph is connected through the central block. Even after one deletion each interior row $i\to j$ touches $j\to0$. Consistent alignment therefore recovers common colors up to permutation.

The central block is first in the [common-neighbor cover](palette_sets.py). A pair sharing a source or target has the corresponding incoming or outgoing neighborhood in common. A pair with different sources and different targets has at most two common neighbors, the possible connecting arrows. Thus a block with both shores of size at least two is either part of a natural block or at most two by two. Indeed if one shore has three rows, any two rows on the opposite shore must share an endpoint in the same role, and two of their common neighbors recover the natural block. The central area is at least $m(m-1)$, strictly exceeding both four and the other natural areas bounded by $(m+1)^2/4$. Closing two central rows recovers the full block.

Write $x_i=(0,i)$ and $y_i=(i,0)$. Their outside neighborhoods $X_i,Y_i$ are respectively the interior arrows starting and ending at $i$. They have sizes $m-i,i-1$. When an endpoint is missing, the other outside neighborhoods on that shore partition all interior arrows except the missing neighborhood, so set subtraction reconstructs it.

The [matching routine](bands.py) pairs endpoints across the block requiring disjoint, completely joined outside neighborhoods with combined size at least $m-1$. True pairs qualify. The total across all pairs is $m(m-1)$, so every accepted matching attains equality everywhere. The degrees are unique on each side, forcing the true pairing. The recovered shores are $X_i\cup\{y_i\}$ and $Y_i\cup\{x_i\}$, omitting a missing endpoint. Reversing all signs just complements the sets and reverses the order. On other inputs these proposals are safe because the outside sets are checked for complete crossing and each actual endpoint touches its own outside neighbors.

The distinct-set test detects the supply bound. At the exceptional boundary with $h>1$, saturation leaves only type 13 for $B$ in the displayed orientation. The $h-1$ earlier partners form a single demand group against $A,B$. The two-reference test gives exactly the necessary upper bound on their number proved above. If $h=1$, the empty negative shore is omitted from the counting proof, leaving the $m-1$ ordinary partners. Construction uses all groups and ranks masks directly with integer division. It tries the ordinary order and then the exceptional insertion. This proves discovery for these isolated aligned networks, even if an earlier reduction fails to decide them.

The procedure is polynomial in the explicitly listed rows and choices. There are polynomially many proposed blocks, one matching per proposed anchor, $k-1$ sizes, seven types and at most $(k+1)^2$ size splits per second reference and size. Each split uses at most $3^4$ occupancy patterns. Counts take $O(k)$ bits. Pair filtering only removes entries. Earlier reductions strictly shrink the row count. These bounds apply to this pass, which can return unknown.

## 4. Checks and remaining obstacle

The [checks](relation_checks.log) include 119 shuffled boundary cases, all deletion positions at $M,M+1,M+2$ for three through five colors, and the two complete boundary cases for six. They also check 200 distinctness problems by enumeration and 200 random systems of overlapping shores. All 9,089 feasible tuples examined survived. The [500-network control](palette_checks.log) went from 74 decisions to 222, with 84 assignments, 138 refutations and 278 unknowns. Every decision agreed with independent exhaustive search.

In the [compressed Sudoku construction](tight_family.py), an impossible active branch leaves a fallback completion. A feasible active branch supplies another completion. The checks replay the appropriate proof and consume every missing row and column symbol in the scrambled strip representation.

| $m$ | Deleted row | Active branch | Verified digits |
|---:|---|---|---:|
| 3 | None | Feasible | 3,880 |
| 4 | None | Impossible | 7,250 |
| 4 | $0\to3$ | Feasible | 6,225 |
| 4 | $0\to4$ | Impossible | 6,384 |

**Open for the algorithm.** With $k=3,m=4$, delete the interior arrow $1\to4$ instead. The current pass returns unknown. There are three possible incomparable partners of $A$ and only $T_1,T_4$ may coincide, so they must coincide. Both $T_2$ and $T_3$ must then be incomparable with this repeated set. Among the three available partners there is only one incomparable pair. For singleton $A$ the partners are the two other singletons and their union. Complementation covers the other case. This is impossible. A next step is discovering forced equalities and merging their incident constraints even when distinctness holds only on part of a group. The result here gives no universal progress guarantee.

Run from the parent directory with assertions enabled. Add `--write` to the first command to regenerate the saved refutations.

~~~sh
python -S -m sudoku.relation_checks
python -S -m sudoku.palette_checks
python -S -m sudoku.substitution_checks
python -S -m sudoku.attainment_checks
python -S -m sudoku.global_checks
~~~
