# Discovering transformations when grouping stalls

[Reduction and replay](borrow.py) · [Parity discovery](local_maps.py) · [Generator](borrow_family.py) · [Checks](borrow_checks.py) · [Results](borrow_checks.log) · [Certificates](borrow_proofs.json)

The [previous example](tight.md#5-a-genuine-stopping-point) had a unique completion and no useful tight group. The human proof replaced a choice by a value depending on a second choice. Can we discover that dependence from conflicts alone?

**Yes on this example and on an unbounded family.** There are two useful operations. We can search for a parity contradiction among functions of small groups. We can also discover a smaller problem and prove how to translate solutions in both directions. Repeating the second operation succeeds on instances that defeat every single parity test of the specified width. Section 6 gives a family where both operations fail.

## 1. The object being transformed

A row here means a list of options. Choose exactly one per row, avoiding forbidden pairs. Names are distinct across rows. Different options of a single row also conflict. There are no color labels or instructions about which rows correspond.

For signed exactly-one equations we reuse [contraction and grouping](tight.py) and the [chain reconstruction](capacity.py). Consider long equations sharing a literal $o$, with otherwise disjoint underlying variables. Under $o=0$ each remaining list requires one choice. Two choices in a common exactly-one equation conflict. We thus have a necessary network for activation. A contradiction forces $o=1$. An assignment to the network might violate omitted equations. The construction path propagates it and checks every original equation before returning a full witness. Only the deduction path is used for pruning.

In [our test encoding](tight_family.py) each forbidden pair has a private slack in a triple. Hence every legal selection extends uniquely when active, and the off switch forces every choice false and every slack true. The split carries are deterministic too. We use the existing [Sudoku compiler](uniqueness.md) to turn these controls into square Sudokus. The [strip reader](balance.py) receives blank coordinates and missing digits by row and column. Box requirements repeat column requirements on the strip.

## 2. Find arbitrary Boolean functions that give a parity proof

Fix a width $h$. Take every block $B$ of one to $h$ rows and tabulate its internally compatible tuples $T_B$. An empty table proves impossibility. Otherwise a link between two distinct blocks consists of two Boolean functions, one on each table, with equal output whenever the two input tuples are jointly compatible. Shared rows must agree.

A proof consists of links whose incident functions at each block XOR to a constant $b_B$ over the entire table, with $\bigoplus_B b_B=1$. In any solution the two ends of each link agree and cancel. This contradicts the odd total.

**Discovery theorem.** For fixed $h$ we can find such a proof whenever one exists, in polynomial time in the explicit network size, including when the functions are nonlinear.

Give every tuple a formal weight $w_{B,t}$ over the field of two elements. Require the weights in each block to sum to one. For each pair of blocks build the bipartite graph of jointly compatible tuples. A link is precisely a bit constant on each connected component, including isolated vertices. For each component $C$ add the equation

$$
\sum_{t\in C\cap T_B}w_{B,t}=\sum_{u\in C\cap T_D}w_{D,u},
$$

where the two tables are tagged by their blocks $B,D$. The last component equation follows from the others and normalization.

Any link is the XOR of the component indicators on which it takes value one. A proof therefore gives a linear contradiction by summing the corresponding equations and the normalizations for the odd blocks. Conversely a linear contradiction is an XOR of equations giving $0=1$. Its component equations supply links. Cancellation of every weight means the incident functions on each block XOR to the constant given by its normalization coefficient. The constants total one. This proves both directions.

There are at most $\sum_{s=1}^h\binom ns d^s$ tuples for $n$ rows of size at most $d$. Graph construction and binary elimination are polynomial in this bound and the input size. We never enumerate the exponential set of truth tables. [The checker](local_maps.py) reads the selected truth masks and verifies compatibility and parity directly. These weights are formal and need not come from a solution. For related work on constraint problems and affine systems see Dalmau and Opršal, [Local consistency as a reduction between constraint satisfaction problems](https://arxiv.org/abs/2301.05084).

The fallback uses $h=2$. It tries pivots in descending number of neighboring rows. For a pivot it tests each option by fixing it and deleting conflicts with it. A contradiction is accepted only with proofs covering **all** options of the same pivot. There is no nested guessing. Adding conflicts preserves a proof by restricting its truth tables, possibly creating an empty table.

### What the first example means

The graph in the previous note consists of a pentagon on $v_i$, copies $u_i$ adjacent to the old neighbors of $v_i$, and an apex adjacent to every copy. Conflicts forbid equal colors at adjacent vertices. Pin the apex red. Each copy now has only two colors. Define a bit on $(v_i,u_i)$ by reading the color of $v_i$ when nonred and the color of $u_i$ otherwise. Adjacent bits must differ. At most one endpoint changes, and its copy also sees the unchanged neighbor. Complementing one end on each edge makes equality links. The five complements give odd parity.

With one input per block after any single pin, every compatibility graph is connected. Restricted neighbors of the pin are independent. Every other edge gives a complete bipartite graph minus a matching on lists of sizes at least two and three. The pin itself is compatible with every surviving option. So no one-input proof exists. On the shuffled example even the unpinned two-input test fails. Pinning lets the program find seven links per apex case without supplied colors, pairs or functions. The five-edge argument explains the mechanism and need not be the exact proof returned.

## 3. Learn a smaller equivalent problem

The solver tries this operation first. For a pivot $p$ let $D$ be its neighbors and $K$ the remaining rows other than $p$. Discovery requires nonempty $D,K$ and independent $D$. The [simultaneous swap kernel](transforms.py) proposes row-preserving permutations. Replay checks that each is an involution preserving conflicts and that they connect all pivot options. Thus we can assume the first pivot option without losing feasibility.

* For each retained row $i$ try removing a trigger option $x$. Choose a donor $j\in D$. For each donor value $y$ compatible with the pin and $x$, seek an alternative $c$ in row $i$. Every option in another retained row conflicting with $c$ must already conflict with $x$ or $y$. Store this table and pass through all nontrigger inputs unchanged.
* Keep just the reduced rows and their original conflicts. To restore each removed donor, try reading a single reduced row. For each input $x$ find a donor output compatible with the pin whose conflicts among reduced options are all conflicts of $x$. Keep the reduced selection unchanged and restore the pivot to its pin.
* Replay checks coverage, output domains and every pair of output tables on jointly compatible inputs, in both directions. This last check matters when two rows can change together. Discovery picks first matches and skips a pivot if the tables fail verification. It can miss valid reductions.

**Soundness.** Normalize a full solution and apply the forward tables. Every output exists, and pair checks prove that the result solves the smaller network. Conversely the reverse tables lift each smaller solution. Projecting that lift recovers the smaller solution because no retained input triggers a replacement. This preserves feasibility and supports building one witness. It need not preserve solution counts.

Each accepted step deletes rows and one option from each retained row. All searches above are polynomial and there is only one chain. When every row has at most two options, [pair closure](partners.py) and [binary reconstruction](conditional.py) decide the remainder. Indeed any pairwise compatible partial selection extends by one more row after closure. Failure would have at most two selected blockers, one per available option, contradicting single or pair support. Lifts are checked against the original conflicts at every step. On other stalls the parity fallback can refute the remainder or return `unknown`.

## 4. An unbounded family where discovery always works

Start with any cycle of length $n\ge5$. For each layer retain the old graph, add one copy $u_i$ joined to every old neighbor of $v_i$, and join a new apex to all copies. This is the classical [Mycielski construction and recoloring argument, Theorem 6.5](https://www.sfu.ca/~mdevos/notes/graph/445_colouring0.pdf#page=4). After $L$ layers give each vertex $L+2$ colors, with matching-color exclusions on edges. The question here is whether a greedy search on unnamed options discovers the reductions.

**Claim.** For every $L\ge1$, even after independent relabelings of options and a permutation of rows, the algorithm performs exactly $L$ reductions and reaches the original binary cycle. It proves active impossibility for odd $n$ and constructs an active witness for even $n$.

The graphs stay connected and triangle-free with minimum degree at least two. A triangle through a copy would require adjacent neighbors of the corresponding original. The apex sees an independent set. For the starting graph $2\Delta<N$ where $N$ is vertex count and $\Delta$ maximum degree. Old degrees double, copy degrees are at most $\Delta+1$, and the new apex has degree $N$. It is the unique highest-degree pivot, and $2N<2N+1$ maintains the inequality.

A transposition of two colors in one row forces the corresponding transposition across every incident matching. The swap equations propagate it through the connected graph, without a conflicting requirement since these matchings come from colors. Each color pair forms its own component in the binary kernel. Thus verified swaps connect the pivot options. Call the pinned color red. The donors are precisely the copies and the retained rows are the originals.

For each $v_i$, the trigger red with donor $u_i$ works by borrowing its color. We must also check that **any first successful choice** works.

1. A donor missing an old neighbor of $v_i$ cannot work. Choose any donor value compatible with the trigger and the pin, possible with at least three colors. Each proposed replacement $c$ differs from the trigger. Color $c$ at the missed neighbor conflicts with the replacement and with neither input.
2. Thus a successful donor covers the whole old neighborhood. It cannot be adjacent to $v_i$ itself, by triangle-freeness and the existence of an old neighbor. It can take any nonred color. If the trigger were nonred, giving the donor that same color would leave every alternative blocked by the preceding neighbor test.
3. For a red trigger the only possible replacement is the donor color. Adjacent triggers cannot fire together. The changed output avoids each unchanged neighbor because the donor sees it. Hence the simultaneous check passes.
4. Copying the reduced color of $v_i$ restores $u_i$ and meets the reverse test. Any earlier passing restoration also works since donors are independent and each output was checked against the pin and the retained options.

The reduced instance is exactly the preceding graph with red removed. Induct and use binary reconstruction. This proves polynomial time in the size of the explicit network, even as the number of layers grows. Each expansion itself more than doubles the vertex count.

For comparison, the [tight group search](tight.md) on the initial guarded lists finds only edges as cross-list resources, one per edge per color. With $k\ge3$ colors, a nonempty vertex set with $I$ internal edges and $B$ boundary edges demands $2I+B$ resources and touches $k(I+B)$. The latter is strictly larger. There are no isolated vertices. The counting test cannot make the first deduction.

## 5. Why composing reductions matters

**Width-two limit.** On any triangle-free graph with $k\ge4$ colors, after any one pin and deletion of its immediate conflicts, Section 2 has no proof at width two. This holds even if the graph cannot be colored.

Treat the pivot as fixed. Every other vertex has a list of at least three colors. For each vertex choose a formal unit weight on any one surviving color independently. For each pair of vertices we can realize these singles as marginals of a table on legal pairs over the field of two elements. The bipartite graph of allowed pairs is connected, being complete or complete minus a matching with both sides of size at least three, or a star for the fixed pivot. Put unit weights along a path between the two desired colors. Interior degrees are even, giving the required marginals.

It remains to prove that these tables satisfy *all* link equations. For any two distinct blocks of size at most two the components of the compatibility graph are precisely the fibers of agreement on their shared rows.

* Every tuple extends to the union. At most two additional free vertices remain, each with at least one available color. If they are adjacent, they have disjoint sets of fixed neighbors other than the pin. At most one can lose two colors to the fixed tuple. Hence they can be colored together.
* Fix the shared rows and omit the pivot. If there is no shared free vertex, at most four vertices remain. All their legal colorings are connected by single-vertex changes. To see this, repeatedly remove a vertex whose list has size at least its current degree plus two. Forests allow leaf removal. The only triangle-free cycle on at most four vertices is a four-cycle. Some vertex of that cycle is not adjacent to the pin, so it has at least four colors and can be removed first. To lift a recoloring sequence, move the removed vertex to a spare color before a neighbor changes to its current color. At the end adjust it to the desired value.
* With a shared free vertex fixed, at most two others remain and each has at least two colors. If adjacent, at least one is not adjacent to the shared vertex and still has at least three colors. The same removal argument applies.

Each coloring of the union gives an edge of the compatibility graph. Consecutive recolorings preserve at least one endpoint of that edge. Together with extension this proves the component assertion. Component equations now follow from normalization or equality of single-row marginals. The weights therefore exclude every proof of this form.

In particular the 23-row graph from two layers above the pentagon resists every such single-stage test at every pivot. Two learned reductions refute it.

**Any fixed width.** Let $T(s)=s(s+1)/2$. When $k\ge 1+T(2h)$, the [consistent signed weights construction](capacity.md) gives an even broader obstruction. Reserve the pinned color and assign weight tables on injections of up to $2h$ remaining vertices into the other colors. Start with mass one on the empty tuple. At size $s$, start each table at zero. Correct each deletion marginal in turn by placing its residual on a fresh color for that coordinate, using the $s$ new colors beyond $T(s-1)$. The residual uses only older colors and earlier corrections. Summing it over an earlier corrected coordinate gives zero by commuting deletions and consistency at size $s-1$. Thus every earlier correction survives. Reduce modulo two and reinsert the pin. Each pair of blocks has a consistent joint table on their union supported on legal tuples. Any link agrees pointwise there, so all component equations hold. For every fixed width, sufficiently deep odd towers defeat this single-stage proof system while the repeated two-input maps still solve them.

## 6. Where the combined procedure stops

For $k\ge4$, choose a graph with no triangles or four-cycles and chromatic number greater than $k$. Existence follows from [Erdős's theorem, Theorem 3.4.1](https://ocw.mit.edu/courses/18-226-probabilistic-methods-in-combinatorics-fall-2022/mit18_226_f22_lec05.pdf#page=4). Take a vertex-minimal such subgraph. Minimum degree is at least $k$, since otherwise a coloring after deleting a low-degree vertex extends back to it.

At any pivot, retained rows exist because its neighbors are independent and have other neighbors. Each retained vertex has at most one neighbor in the donor set, or there would be a four-cycle through the pivot. It therefore has at least $k-1$ retained neighbors. No donor sees two of these, or there would be another four-cycle. The missed-neighbor argument in Section 4 rules out every trigger. Tight grouping stalls and Section 5 rules out the parity fallback. Thus the guarded encoding has a unique off solution while this particular procedure on the recovered lists returns no move. The conclusion concerns these operations on the network. Other deductions or preprocessing can change that network.

A concrete next question is whether replacing **several dependent outputs together** can overcome the missed-neighbor condition. Merely widening the search for a single parity proof to another fixed width cannot guarantee progress on all these inputs.

## 7. Reproduction and scope

Run from the parent research directory with assertions enabled. Use `--write` on the checks only to regenerate the five saved certificates.

~~~sh
python -S -m sudoku.borrow_checks
python -S -m sudoku.conditional --tight --borrow < grid.json
~~~

Use `census.exchange(factors, domains, borrow=True)` for count domains. Use `balance.strip(*args, deduce=borrow.deductions)` for forced values or `deduce=borrow.construct` to request a witness. The ordinary-grid flag enables deductions only. Existing defaults stay unchanged.

| Base cycle | Layers | Network rows | Active result | Verified missing Sudoku digits | Differences from off completion |
|---|---|---|---|---|---|
| 5 | 1 | 11 | impossible | 4,796 | 0 |
| 5 | 2 | 23 | impossible | 20,706 | 0 |
| 6 | 1 | 13 | feasible | 5,694 | 2,726 |
| 6 | 2 | 27 | feasible | 24,756 | 9,418 |

The [checks](borrow_checks.log) use shuffled compressed strips. They verify each missing digit against the row and column palettes. They do not materialize the full padded boards. Separate network tests go to four layers, 95 and 111 rows. In the first signed example grouping fixed zero of 116 Boolean values and the new deduction fixed all 116. Adding a conflict between two copies over a seven-cycle prevented the two-way step in the test. Parity then fixed all 163 values.

We compared 220 small random networks with exhaustive solution sets and checked the parity search against explicit truth-table enumeration on 100 of them. There were 86 inconclusive network results. A feasible four-color Petersen graph also stalled. Five saved certificates replayed and thirteen damaged versions were rejected. The integrated deduction preserved every solution on 400 small Sudoku tests. On 57 archived 9×9 puzzles pair closure solved 56 and the extra pass removed zero candidates. These are controlled results and a proof for the stated family. Universal polynomial-time Sudoku solving remains open here.
