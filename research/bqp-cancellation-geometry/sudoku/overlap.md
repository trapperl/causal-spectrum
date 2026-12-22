# Discovering overlapping bounds in Sudoku

[Solver](combined.py) · [Counting and verification](overlap.py) · [Construction](weave.py) · [Certificates](overlap_certificates.json) · [Previous question](squares.md)

The previous solver could exploit a shortage when conflicts separated neatly into components. What if every choice has conflicts across groups?

**Result.** Short odd cycles identify useful groups on several infinite families of connected conflict graphs. Counting how many times each choice occurs lets us use overlapping groups. On these families there is a deterministic polynomial-time deduction from scrambled Sudoku strips, including group discovery. Section 6 gives an explicit failure on a closely related graph. This is a proof draft for particular algorithms. Universal polynomial-time solving remains open.

## 1. Measurements

The harness [compiled](unique_family.py) ordinary square-box Sudokus and scrambled the row, column and digit names of the compressed Latin strip, independently for two seeds. The solver saw blank positions and unordered sets of missing symbols. Only the harness had the completed digits. These counts exclude the large filled padding. The exact counting pass used no optimizer, answer oracle, recursive search or preassigned groups.

| Constructed puzzle | Comparison pass | Digits recovered by comparison | Exact counting pass |
| --- | --- | ---: | ---: |
| 17 resources, 7 requests | Previous combined solver | 0 | 109,912 / 109,912 |
| 13 resources, 5 requests | Previous solver or unconditional weighted cover | 0 | 41,170 / 41,170 |
| Two linked layers, 9 requests | Weighted cover with one occupied resource tested at a time | 0 | 336,005 / 336,005 |
| 17 resources joined to a 7-cycle, 10 requests | Weighted cover using both cycle lengths | 293,260 | 293,260 / 293,260 |

[Family log](overlap_families.log) records the modes and seeds. For the last row the exact pass first bounds the vertices on shortest cycles by six, then bounds the remaining seven by three. A different proof, saved for replay, used 18 weighted terms at seed 471 and 14 at seed 714. The controls with four requests on 13 resources and six on 17 admit both switch settings. The solver made no deduction there.

### Ordinary 9×9 Sudoku

The same eight-candidate limit applies to each run. All three use singles, integer projection, binary polynomial reduction, learned pair exclusions and one integer product pass. The remaining tests reject individual candidates by contradiction. A successful test restarts the cheaper passes. Exact search independently verified the reference answers. Fallback was disabled during measurement.

| Candidate tests | Archived 21-clue board | Same 20 Champagne puzzles |
| --- | --- | ---: |
| Previous sum-of-squares test | Solved | 19 |
| Weighted covers | Solved | 11 |
| Covers followed by squares if needed | Solved | 19 |

On the 21-clue board covers rejected the same three candidates as squares. The first and third certificates used odd walks. On Champagne 130093 a cover with nine odd-walk terms replaced a square proof. Puzzle 178698 still stalled at eight attempts. [Earlier work](squares.md) solved it with the separate one-step fallback or a larger budget. These are repeat tests on known puzzles. There is no measured gain in solve count over the previous combined solver. [Full panel](overlap_panel.log)

## 2. Recovering the graph

Start with a simple graph on resources. In the constructed family each request i has the exact-one row $(O,X_{i1},\ldots,X_{in})$. The off switch O has a complement G. For each pair of different requests forbid equal or adjacent resources with an exact-one row $(X_{ia},X_{jb},S)$ using a fresh slack S. Thus O false requires an independent set of size p, the number of requests. O true fixes all selections to zero and all slacks to one. The [previous encoding](capacity.md) splits long groups into ternary rows with unique carries and compiles them into Sudoku with unique wiring extensions.

From the strip, contract two-choice relations, deduplicate rows and join complementary single-use carries. In this encoding the zero-color rows restore the source equations. Splitters and converters copy or negate one signal. The port and tether equations identify the remaining colors as individual ports, their complements or partial sums, as in section 4 of [the counting construction](capacity.md). Ternary splitting leaves no additional long source rows. The algorithm tries each literal shared by at least two rows of width four or greater, temporarily setting it false. It retains all original equations for propagation.

For the remaining lists, connect mutually exclusive literals. Propose merging conflicting literals from different lists if their conflict sets coincide outside both lists. Collapse a connected set of proposals only after checking every pair conflicts. A failed check leaves singletons. Add an edge between two buckets only if **every** cross-pair conflicts.

If a literal serves several lists, weight its bucket by the maximum number of lists served by one member. Any completion must occupy an independent set of buckets of weight at least the number of lists. This follows by counting the true literal in each list and observing that a bucket contributes at most one true member. For ordinary grids each placement is its own bucket. To require a candidate, add one to its weight and one to the target, representing a new singleton list.

On the families below the buckets recover exactly the resources. With at least three requests, a third list distinguishes two labels with different closed neighborhoods. Equal labels in different lists conflict with each other and have identical signatures outside those lists. Distinct adjacent vertices in a triangle-free graph of minimum degree at least two cannot have equal closed neighborhoods. This proves recovery independently of label order. Once O is forced, single-choice propagation through the original rows recovers the missing digits.

## 3. A polynomial counting rule

An independent set uses at most $\lfloor g/2\rfloor$ positions on any odd closed walk of length g, counting repeated positions. Sum the edge inequalities around the walk and round down. For all shortest odd cycles let M be their number and $r_v$ the number through vertex v. For occupation bits $x_v$ and positive weights $w_v$,

$$
\left(\min_v r_v/w_v\right)\sum_v w_v x_v
\le \sum_v r_v x_v \le M\lfloor g/2\rfloor .
$$

If the left factor times the target exceeds the right bound, the assumption is impossible. Three extensions keep the arithmetic exact.

* **Balance coverage.** Choose an integer scale at least every $r_v/w_v$. Pair deficits across edges, then pay any remaining deficit with singleton bounds. Test the total cost against the scaled target.
* **Remove covered vertices.** Use the minimum ratio over covered vertices only. Floor the resulting bound on their total weight, remove them and repeat. Charge untouched vertices their entire weight if there are no odd cycles. Ignoring cross-conflicts only weakens upper bounds.
* **Condition once.** If v is occupied, delete v and its neighbors and subtract its weight from the target. If every such case is impossible, a positive target is impossible. The implementation uses this on groups of at most 48 vertices, without nesting.

### Shared calculations

Replace each vertex by even and odd copies. Each edge flips parity. From each even root count shortest paths to its odd copy by breadth-first search, adding predecessor counts. The global minimum distance g is the odd girth. A shortest odd closed walk at that distance is simple, since a repeated vertex would split off a shorter odd closed walk. For roots attaining g divide the path count by two for the two orientations. Other roots have zero hits. Divide the sum of hits by g to obtain M.

This takes $O(V(V+E))$ graph operations with polynomial-bit integers. A simple path in the doubled graph has fewer than $2V$ edges, so even $(2V)^{2V}$ bounds its number of possibilities. The [checks](overlap_checks.log) include a 31-cycle with each position replaced by four independent twins and each consecutive pair joined completely. On just 124 vertices the count is $4^{31}=4,611,686,018,427,387,904$. Every shortest odd cycle chooses one twin per position. The capacity is 60 by the inequality and by selecting all four twins at 15 alternating positions. This is a graph test.

### Finding smaller groups

An edge ij is on a shortest odd cycle exactly when a shortest even path from i to j has length $g-1$. First try connected components of these edges, retaining isolated vertices. Next try **edge** classes. For each qualifying edge walk backwards through the predecessor graph of all shortest even paths between its ends. Link it to every edge seen. The components of these links are generated by co-membership on a shortest odd cycle. Take the endpoint set of each class. Such sets can overlap even when the vertex graph is connected.

For b groups covering every vertex at least h times, total weight T would force some group to have weight at least $\lceil hT/b\rceil$. Check that threshold separately inside each induced graph, keeping all internal conflicts. Skip the test if any vertex is uncovered. There are at most E edge classes. A predecessor traversal costs at most $O(V+E)$ per closing edge. No cycle enumeration is required. The number of peeling rounds is at most V. Group checks and one-place conditioning have fixed nesting depth. The joins, signature comparisons, candidate guards, integer counts and propagation therefore all have polynomial bit cost on explicit inputs in the usual unbounded-storage model. The Python implementation has practical memory and index limits.

## 4. A connected family beyond disjoint counting and one global quadratic test

Take $n=17r$, $r=5s+1$ for integer $s\ge0$, so $n=5q+2$. Join residues modulo n at differences $\pm1,\pm4$. Demand $p=2q+1$ choices. Every consecutive window of five forms a pentagon. There are no triangles. By translation symmetry every vertex is on the same number of shortest cycles. The rule gives capacity at most $\lfloor 2n/5\rfloor=2q$. The labels $5j,5j+2$ for $0\le j<q$ attain it. For n=17 the algorithm finds 34 pentagons, each resource occurs ten times, and seven selections require 70 appearances where at most 68 fit.

A partition into singleton, clique and odd-cycle bounds cannot refute p on this graph. Each such bound costs at least two fifths per covered vertex, since cliques have size at most two and odd cycles have length at least five. The sum is integral and at least $\lceil 2n/5\rceil=p$. This argument also covers unscaled integral covers with repeats. It leaves other kinds of bounds unrestricted.

The earlier [fixed-degree integer coordinate and support obstruction](capacity.md) transfers by restricting local injections to the exhibited $2q$ independent resources. Other selections are zero. A conflict slack still reads at most two requests. The signed tables and support proof therefore apply with $h=2q$ under the same sufficient size condition and rule restrictions.

### A rational witness for the active switch

Use [the earlier moment construction](squares.md) with first moments $1/n$, within-request block $I/n$ and between-request block $K/n$. For n=17 define the symmetric circulant $K_{17}$ by the numerators at cyclic distances 0 through 8,

$$
(0,0,4,6,0,6,3,3,4)/52 .
$$

The row sum is one and equality and forbidden distances have weight zero. [Exact rational elimination](overlap_checks.py) checks $I+6K_{17}$ is positive definite. For general r repeat each entry of that last matrix as an r by r constant block, grouping vertices by residue modulo 17. Call the result B. It is positive semidefinite with diagonal one and row sum $7r$. Set

$$
K=(B-I)/(7r-1).
$$

This symmetric nonnegative stochastic matrix vanishes on the diagonal and all forbidden edges. Since $p=(2n+1)/5\le7r$, $I+(p-1)K$ is a convex combination of I and B. Also $I-K$ is positive semidefinite by symmetry and stochasticity. These are the two blocks obtained by splitting the request index into its constant direction and its orthogonal complement. Thus the full moment matrix is positive semidefinite. Summing one request supplies the constant coordinate. Diagonals, all row sums times a variable and all excluded products agree. Slack columns are one minus two orthogonal selections. Carries are sums of orthogonal alternatives. Wiring substitutions preserve these identities and positivity by the same affine argument as in section 5 of [the previous draft](squares.md).

This witness also satisfies the one connected component's count equation at p, so it defeats that single real quadratic test as well. For the 13-vertex example below use distances 0 through 6 with $(0,0,3,3,4,0,4)/28$ and p=5. The same checks apply. These are separate limitations of specified relaxations. They do not cover arbitrary combinations of additional cuts, conditioning or higher degrees.


## 5. Recovering linked and overlapping groups

Let H be the graph on residues modulo 13 with steps $\pm1,\pm5$. It is triangle-free. If 0 is occupied, the remaining vertices are 2, 3, 4, 6, 7, 9, 10 and 11. The four shortest odd cycles, written in cyclic order, are

* 2, 3, 11, 6, 7
* 2, 3, 4, 9, 10
* 2, 7, 6, 11, 10
* 3, 4, 9, 10, 11

They cost eight selections in total. Add the edges (4,9) and (6,7), at cost one each. Every remaining vertex is now covered three times. The four additional selections needed for five would require 12 appearances and the bound is 10. The four undercovered vertices induce just those two edges, so the greedy balancing rule works in any label order. Translation handles each possible first vertex. The independent set 0, 2, 4, 6 attains four.

Without conditioning, assigning $2/5$ at every vertex satisfies every clique and odd-walk inequality on a triangle-free graph. Indeed any odd walk has length at least five. On H this fractional weight totals $26/5>5$. No weighted sum of those inequalities alone can prove the shortage.

**Linked layers.** Make k copies of H and connect equal labels in successive layers. The entire graph is connected. Any 5-cycle stays within one layer. Its layer steps must cancel in pairs, and two or more such steps would require a closed odd walk of length at most three in H. Every edge of H lies on a pentagon, for example by translating the walk with increments $1,1,1,5,5$. Thus the vertex components of shortest-cycle edges recover exactly the k layers. With $4k+1$ requests, the local threshold is five. The preceding proof works on each component. Alternating the independent set and its translate by one attains $4k$.

For $k\ge2$, even after occupying any one vertex the uniform $2/5$ assignment on the residual graph still meets the remaining target $4k$. There are 20 remaining vertices for k=2 and at least $13k-7$ for larger k. This explains the zero on the linked example. More generally after j compatible occupations there are at least $13k-7j$ remaining vertices. For fixed depth t, $6k\ge5+9t$ ensures the same fractional obstruction for every $j\le t$. This concerns applying the same undivided bound to those residuals.

**Overlapping lines.** In the Cartesian power $H^{\square d}$, an edge changes one coordinate by an H step. Each 5-cycle lies in a single coordinate line. Projecting the walk onto the coordinates gives closed walks with total length five. One must be odd and hence uses all five steps. Within each line the translated pentagons above share consecutive unit edges and link every edge of both step sizes. Consequently the edge classes in section 3 recover exactly the $d13^{d-1}$ lines. Each vertex lies on d lines. With target $4\cdot13^{d-1}+1$ the local threshold is five. The exact capacity is $4\cdot13^{d-1}$, attained by taking vertices whose coordinate sum modulo 13 is in $\{0,2,4,6\}$. This proves discovery on an unbounded family whose groups overlap. For d=2 the check finds 26 groups on 169 vertices. Fifty-three choices would require 106 appearances where at most 104 fit. This experiment used the graph directly. No dense or compressed Sudoku of that size was run.

## 6. A counterexample and a next question

On the 169-vertex example add edges in direction $\pm(2,2)$. The previous 52 bound remains valid by deleting these extra conflicts. The new graph is triangle-free. A triangle with a single diagonal would require one allowed horizontal and one allowed vertical step of size two. Two diagonal steps cancel or sum to a vector with both coordinates nonzero, and three cannot close. Each diagonal now closes a pentagon with two horizontal and two vertical unit steps. Translating this pentagon connects every horizontal and vertical class to the others. There is just **one** edge class and all vertices have the same cycle multiplicity.

The fractional assignment of section 5 gives total $169(2/5)$, and even after occupying any one vertex there are 158 remaining, giving $158(2/5)>52$. This blocks the undivided weighted proof and its one-place version, even if the size cap is removed. Uniform cycle counts leave no deficit for balancing, and peeling removes everything at once. The [graph check](overlap_checks.log) confirms the exact counting rule stalls. The limitation applies to this family of deductions. Other solvers may find the answer.

The next question is whether a useful subset of conflicts can be selected **before** grouping. A sound proof on a subgraph remains sound with all edges restored. On this input deleting just the diagonal direction works. A general proof needs a polynomial procedure for finding helpful subgraphs and a progress guarantee on every required input. The latter is still missing.

## 7. Weighted discovery and reproduction

The optional weighted pass begins with singletons, edges and available row cliques. It maximizes the weighted selection sum by linear programming. For a tentative solution x, give edge ij length $1-x_i-x_j$. An odd closed walk of total length below one violates its rounded inequality. A shortest-path search in the parity graph proposes such rows. The numerical code clips small negative lengths, caps rounds and can miss a proof. It rationalizes the dual weights, clears denominators and charges deficits with singleton bounds. The verifier checks every clique or walk, all multiplicities and the strict integer inequality. No floating-point result can force a digit on its own. See [the discussion of odd-cycle separation](https://www.lancaster.ac.uk/people/letchfoa/articles/2003-primal-separation.pdf) for classical context. No claim of novelty for that technique is intended.

Use Python 3.12 with assertions enabled from the parent research folder. The first two runs require only the standard library. The rest use NumPy and SciPy. The panel accepts the [previous Champagne sample](capacity.md) or its full 1,000-file folder and verifies the 20 hashes.

~~~sh
export OPENBLAS_NUM_THREADS=1
python -S -m sudoku.overlap_families --replay
python -S -m sudoku.overlap_families --counts
python -m sudoku.overlap_checks
python -m sudoku.overlap_families
python -m sudoku.overlap_panel "$CORPUS"
~~~

The family runner regenerates certificates in memory. Pass --save to replace the saved examples. The controls compare 180 small weighted graphs with explicit enumeration and 100 partial 4×4 grids against all 288 completions. Use the following entry points.

~~~python
from sudoku.combined import solve, strip

# Ordinary 9×9. Add the cover test before the existing quadratic test.
status, solution, trace = solve(grid, covers=True)

# Generated strip. Deterministic counting with no optimizer.
placements, report = strip(holes, rows, cols, mode="counts")
~~~

Strip mode "before" reproduces the previous pipeline. Mode "overlap" uses the global cover after integer projection, "conditional" adds one level of conditioning, and the default "combined" includes the earlier techniques and exact group discovery. Ordinary covers remain opt-in. Ninefold is unchanged. A stalled pass gives no conclusion about solvability.
