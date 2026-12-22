# Recovering substitutions from a larger representation

[Solver](substitutions.py) · [Reproduction](substitution_checks.py) · [Results](substitution_checks.log) · [Replay data](substitution_proof.json) · [Earlier two-input maps](borrow.md)

**The stalled example reduces from 31 groups to 11 and then to five.** Each of the final five positions has two choices. They must alternate around an odd cycle, which is impossible.

The [previous experiment](attainment.md#4-why-three-fillings-change-the-question) left 93 possible local fillings in 31 groups. The solver starts with 116,401 shuffled exclusions on 155 positions and recovers those groups. It now identifies 20 groups that can always be filled later. On the remaining 11, the [existing transformation search](borrow.py) finds one pivot, five sources of replacement values and five retained positions. The solver receives no graph labels, correspondence between copies or solution.

This is a result about **discovering and composing transformations**. A separate check found that the repository's earlier two-input parity search also refutes the 31 lists once supplied directly. The old counting pipeline did not make that connection. The new proof uses no parity branching and works in both directions, including reconstruction of a witness when one exists.

## 1. From fillings to a smaller problem

A row lists alternatives. Pick one per row while avoiding forbidden pairs. A filling is one alternative, even if it specifies many position values. In the tight sets considered here, fillings within each row have equal size and the row sizes sum to the number of positions. Two fillings in different rows conflict whenever they use the same position. Disjointness therefore implies complete coverage. The code checks the size and membership assumptions before using this equivalence.

**Postpone a row.** For each neighbor $j$ of a row $i$, let $b_{ij}$ be the maximum number of alternatives of $i$ that a single choice in $j$ can block. If

$$
\sum_j b_{ij}<|D_i|,
$$

every solution of the other rows extends to $i$. Whatever the neighbors choose, the union of their blocked sets cannot exhaust $D_i$. Delete the row and save its conflicts. Later, in reverse order, take any compatible option. This preserves exactly the projection of all complete solutions, even when the number of possible extensions varies.

**Identify two rows.** Pick two adjacent witness rows and two common neighbors. Enumerate all legal assignments on the four rows and project to the last two. If the resulting pairs are exactly the graph of a bijection $y=f(x)$, every full solution must respect it. Substitute $f(x)$ for the removed row by transferring every one of its external conflicts to $x$. Conversely every solution of this smaller network extends by that formula. The witnesses remain in the network. The four-row test only proves the correspondence, and does not assume that any local filling extends globally.

Try postponements first, then identifications, until neither applies. Each step removes one row. A pass through all quadruples and all options per quadruple is polynomial in the explicit input length. The proof records row indices in the current network. Replay recalculates each bound or bijection and the resulting conflicts. After the existing map routine finishes, reconstruction checks the lifted witness against the original network.

**When the substitution uses two inputs.** The earlier routine searches for simultaneous option swaps that let it fix a pivot value. A retained row can then replace one designated choice by a function of a neighboring source row's value. It checks all compatible inputs to pairs of output rules and checks reverse rules for lifting. See the [map proof](borrow.md) for the exact checks. This stage can preserve feasibility and one witness without preserving the number of solutions.

In the 11-row example call the pivot color red. The pivot neighbors cannot be red. Whenever an original is red, use its corresponding copy's color. Adjacent originals cannot both change. The copy sees the original's neighbors, so no new conflict arises. The five originals now use only two colors. In the other direction, any two-color solution would extend by copying each original and setting the pivot red.

## 2. A family where the representation can always be undone

Start with a cycle of length $n\ge5$. Keep it, create a copy of each vertex adjacent to the original neighbors of that vertex, and join a hub to all copies. Call the result $H_n$. It is triangle-free and has $2n+1$ vertices, $4n$ edges and minimum degree three. The two-input argument above makes it three-colorable exactly for even $n$. The [earlier discovery theorem](borrow.md) shows that the transformation is found from shuffled conflicts.

**Claim.** Even after both stages of the [degree-five and filling construction](attainment_family.py), the new pass at the filling interface recovers $H_n$ up to relabeling and solves the resulting problem in polynomial time for all $n\ge5$.

* Each edge has a helper row with three possible colors. Its two endpoint choices can each block only one. Every helper can be postponed. The graph vertices still have at least three real neighbors, so none of them passes the postponement test at this stage.
* In the degree-five construction each vertex was split into a chain of incidence copies. A link between copies uses two adjacent witnesses, both adjacent to each endpoint. They need two different colors. Their common neighbors must use the third color and every common color is locally possible. This yields a bijection even when all the option names have been shuffled independently.
* The only triangles at this stage consist of a witness pair and one endpoint. Indeed, the incidence edges between chains come from a simple triangle-free graph and each witness has only its partner and the two endpoints as neighbors. Thus an adjacent pair with two common neighbors must be a witness pair. Identifying its endpoints contracts a chain link. The two witnesses now have at most two neighbors each and are postponed.
* These properties persist. Every uncontracted chain segment represents at least one original incidence. If the chain is unfinished, the segment also touches at least one remaining witness pair. Once finished it has the original degree. Consequently no such segment is postponed. All links are eventually contracted regardless of discovery order.

There are $8n$ incidences and $6n-1$ chain links. The degree-five graph has $20n-2$ vertices and $34n-5$ edges. The resulting $54n-7$ rows lose $46n-7$ postponed rows and $6n-1$ identified rows, leaving $2n+1$. The earlier reduction reaches $n$ binary rows. This guarantee is for the explicit filling network. Extracting an appropriate tight network from an arbitrary Sudoku remains open.

| Starting cycle | Filling rows | Postponed | Identified | Recovered rows | Active branch |
|---:|---:|---:|---:|---:|---|
| 5 | 263 | 223 | 29 | 11 | Impossible |
| 6 | 317 | 269 | 35 | 13 | Feasible |
| 7 | 371 | 315 | 41 | 15 | Impossible |
| 8 | 425 | 361 | 47 | 17 | Feasible |

**More than one transformation.** Start with the earlier layered construction on a cycle, with $d\ge1$ rounds of copying and $k=d+2$ colors. Give each edge one position per color. Each endpoint claims the position for its chosen color. Add $k-2$ helper rows per edge, each claiming one position there. Every helper has at most $k-1$ neighbors that can each block one option. The original graph has minimum degree at least $k$ by induction, so all helpers disappear first. The [existing layered proof](borrow.md) now gives $d$ reductions. With two layers, tests went from 165 groups to 23 to 11 to 5 and from 197 to 27 to 13 to 6. These tests call the general filling routine directly. Automatic invocation inside the counting pass is currently for three surviving alternatives per group.

## 3. An infinite limit for this search

For $n\ge9$ use one row for every ordered pair $(i,j)$ with $0\le i<j<n$. Give each row three options. For every $i<j<k$, require different colors on $(i,j)$ and $(j,k)$. This is a shift graph.

**Short proof of impossibility.** Let $S_i$ be the set of colors used on all $(i,j)$ leaving index $i$, including the empty set for the last index. For $i<j$, the color of $(i,j)$ belongs to $S_i$ and cannot be in $S_j$. The $n$ sets must be distinct. Three colors have only eight subsets.

**Why the pass misses it.** At the direct three-choice network interface the first rule removes exactly six rows. The original degree of $(i,j)$ is $i+n-1-j$. Exactly six rows have degree at most two. Their removal affects only rows ending at 1 or 2 or starting at $n-3$ or $n-2$. Such rows had degree at least $n-3$ and lose at most two neighbors. All remaining degrees are at least three. The graph is triangle-free, so the four-row search has no adjacent witnesses with common neighbors.

For any attempted pivot $(i,j)$, take four consecutive indices $r<s<t<u$ in the sorted list with $i,j$ excluded. The gaps are at most three, so the rows $(r,s),(s,t),(t,u)$ survived and are outside the pivot neighborhood. Only $(s,t)$ is adjacent to both outer rows. No proposed donor from the pivot neighborhood sees both. Choose any donor value compatible with the pivot and the trigger, which excludes at most two colors. Any changed output color is blocked by putting that color at the missed outer neighbor. This is locally compatible with both inputs. Thus the existing two-input search cannot supply the middle row with a valid rule. The binary terminal is unavailable.

This limit applies to the stated substitution routine with its parity fallback disabled. Other tools may prove a contradiction. The [follow-up](palettes.md) recovers these distinctions from shuffled conflicts and now handles the family before the six deletions.

## 4. Sudoku and reproduction

The [counting pass](attainment.py) tries the transformation on tight tables of three alternatives each when pair support leaves them intact and the modular tests have not refuted them. The [optional global Sudoku pass](global_counts.py) also tries it on guarded triples. An impossible necessary network rules out the active switch. A successful assignment on a subnetwork alone proves no placement is forced. The separate witness path propagates through the original equations and checks every equation.

The two compressed Sudoku tests use [guarded conflicts](tight_family.py) between the recovered fillings, avoiding materializing the much larger list of forbidden tuples in Sudoku cells. In the first test, the 31 groups led to 13,965 verified digits. In the second, 317 groups led to 143,132 verified digits and 71,670 differences from the generator's completion. The solver sees scrambled holes and missing row and column symbols. Each test checks the set of holes and consumes each missing symbol exactly once. Within the strip, affected boxes repeat the column constraints. These deliberately generated tests are separate from the ordinary 57-grid archive, where the full solver still finishes all 57 with zero additional removals from the optional global pass.

Run from the parent directory with assertions enabled.

~~~sh
python -S -m sudoku.substitution_checks
python -S -m sudoku.attainment_checks
python -S -m sudoku.borrow_checks
python -S -m sudoku.global_checks
~~~

The first command regenerates the shuffled input, compares the proof with the saved JSON and replays the transformations. Use `--write` to replace the record. It also tests damaged proofs, compares every intermediate projection on 500 small networks with exhaustive solution sets, and verifies both Sudoku witnesses. Of the 500 networks, 192 produced a solution, 23 were refuted and 285 returned unknown.
