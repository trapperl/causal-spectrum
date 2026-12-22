# Can the solver learn the operation itself?

[Interactive comparison](Operations.html) · [Table learner](operations.py) · [Sudoku application](operation_grid.py) · [Tests](operation_checks.py) · [Results](operation_checks.log) · [Replay records](operation_proofs.json)

The [previous pass](rotation.md) explicitly looked for a clock. This experiment supplies a different starting point. Given a conflict graph $G$, fill an unknown table $F$ on its vertices. Write $x\sim y$ for a conflict. The requirement is that for every $z$,

$$
x\sim y \implies F(x,z)\sim F(y,z)\quad\text{and}\quad F(z,x)\sim F(z,y).
$$

We supply the **binary table format** and the **conflict preservation rule**. The search receives no group law, modulus, coordinates, identity, examples of table entries or solved selections. One search proposes whole rows using permutations. The other starts with every output possible at every entry. The implementation checks the returned table exhaustively. It studies commutativity, associativity, an identity and additive coordinates only after the table passes.

The first test reconstructed a selection of 136 on the scrambled 17 by 17 network without calling the rotation solver. On three other networks the earlier greedy, rotation, binary fold, tree and saturation constructions all missed the target.

| Conflict rows | Omission choices | Maximum simultaneous omissions | Least labels | Verified lower test |
|---:|---:|---:|---:|---:|
| 484 | 121 | 44 | 77 | 76 impossible |
| 980 | 196 | 70 | 126 | 125 impossible |
| 1,734 | 289 | 102 | 187 | 186 impossible |

These are generated conflict networks tested through the compressed graph interface. The 289 choices in the last row have different conflicts from the previous 136-choice example. The methods for discovering and checking the operations are the same.

## 1. Why the table is useful

The Cartesian product connects two tuples when exactly one coordinate changes along an edge. The rule above says precisely that $F$ is a graph homomorphism from $G\square G$ to $G$. Existence is called **hom-idempotence** in graph theory. This does not require $F(x,x)=x$. See [Larose, Laviolette and Tardif, On Normal Cayley Graphs and Hom-idempotent Graphs](https://www.sciencedirect.com/science/article/pii/S0195669898902347), especially their discussion of automorphisms and shifts in Section 2. The graph property and its relationship to permutation groups are established mathematics. Our experiment concerns automatic construction from the project's anonymous constraints, use in the Sudoku pipeline and verifiable bounds. We make no priority claim.

**Transfer lemma.** On $G^{\square d}$ evaluate a tuple from left to right using $F$. A single edge in the input changes the intermediate result along an edge at the step incorporating the changed coordinate. Every subsequent step preserves that edge. Thus the inverse image of any independent set of $G$ is independent in the whole product. The proof fixes the order of evaluation and needs no associativity.

If every row is a permutation, each output occurs $m^{d-1}$ times for $m=|V(G)|$, by fixing the first $d-1$ coordinates. If the base set has size $\alpha(G)$, the lifted set is optimal. The upper bound follows by partitioning the product into coordinate lines, each a copy of $G$. For nonpermutation tables the solver counts actual multiplicities. It tries independent neighborhoods and minimum-degree greedy sets with each possible starting vertex. Every lifted set is checked directly.

There is also a useful obstruction. Suppose a family of independent sets of $G$ has constant size $a$ and covers every vertex equally often. Averaging the sizes of their inverse images under any such table gives $ma$. A certified upper bound below $ma$ on the square therefore rules out **every** binary table satisfying this rule, including nonbijective ones. On the Petersen graph the five stars each contain four of ten vertices and every vertex occurs twice. A table would give at least 40 in the square. The [earlier counting proof](odd_layers.md#5-a-second-round-of-counting-that-changes-the-answer) bounds the square by 34. The bounded solver also exhausted the table search in 581 nodes when allowed 1,024. With one node it correctly abstained. The negative conclusion concerns the operation only. A solution to the original selection problem still exists.

## 2. How the operation is found

* **Identify repeated factors.** Use the [odd-cycle layer finder](odd_layers.py). Try the layers through vertex zero as candidate axes. Simultaneous breadth-first search from each layer assigns each vertex its unique nearest point there, if one exists. Align the factor labels through [map refinement](map_search.py). Verify that the resulting coordinate chart is bijective and reproduces the complete neighbor set of every vertex. No certificate relies on the layers being genuine before this check.
* **Propose entire rows.** Mark one vertex and a distinct vertex having the most common neighbors with it. Try possible images and refine colors using neighbor color counts. Accept a map from this test only if refinement distinguishes every vertex and the resulting permutation preserves the graph. Form a graph of these maps. Two maps are adjacent when their outputs conflict at every input. For each component of size $m$ try indexing its rows by evaluation at one point. A bijective index gives a candidate table. Check both arguments.
* **Fill blank entries.** If the row approach misses, use one unknown per cell of the table. Delete outputs with no support in adjacent cells. On small residual problems apply the existing [pair filter](partners.py), then try values in a smallest surviving domain. The ordinary budget is 128 search nodes. A budget miss is inconclusive. A complete search could require exponential work.
* **Decode afterward.** For a table with an identity, pass all triples $(x,y,F(x,y))$ to the existing [integer learner](invent_integer.py). From each congruence take its output function $c$ and subtract $c(e)$ for identity $e$. Check that the resulting function sends the operation to modular addition on every input pair. Retain coordinates that distinguish additional symbols. Report a full additive representation only if the coordinates jointly separate every symbol. The decoder is optional and plays no part in finding the table or verifying a selection.

In the omission model, independent sets encode necessary conditions on which groups can be left out. For disjoint-edge conflicts over triangle-free graphs of minimum degree at least two, the [earlier reduction](joint_proof.md#4-why-perfect-group-discovery-alone-leaves-a-hard-problem) is exact. In general the solver still has to construct and verify a valid label template. A positive template has to pass the original Sudoku checks before it can be used as a completion.

## 3. A graph can support inequivalent operations

We shuffled the 16 vertices of the [Clebsch graph](joint_proof.md#5-what-the-new-representation-can-prove-and-where-it-stops) two ways and ran the blank-entry search. Then we undid both shuffles on **both inputs and the output**, verifying the two tables against exactly the same graph. The integer learner found the following representations, checked on all 256 input pairs of each table.

| Search seed | Nodes explored | Additive coordinates | Nonidentity elements of order two |
|---:|---:|---|---:|
| 0 | 12 | $\mathbb Z_4\times\mathbb Z_4$ | 3 |
| 14 | 14 | $\mathbb Z_4\times\mathbb Z_2\times\mathbb Z_2$ | 7 |

A renaming that carries one law to another must preserve the identity and the number of elements whose square is the identity. So these operations cannot be equivalent by renaming. In each case the inverse image of a five-vertex neighborhood gives 80 independent choices in the 256-vertex square. The older conditioned bound on each line proves optimality.

The input ordering changes which valid operation the search encounters first. This demonstrates nonuniqueness. There is no reason to assume that a single hidden law is uniquely determined by a conflict graph. On six mutually conflicting symbols the returned table was Latin, noncommutative and nonassociative. On a five-vertex path the unrestricted pass used only two output symbols. Neither a group nor a bijection is required by the blank-entry pass.

## 4. A family on which discovery is guaranteed

Take $m=3k-1$, $k\ge2$. On residues modulo $m$, join two vertices when their difference belongs to $\{k,\ldots,2k-1\}$. These are the [Andrásfai graphs](https://doi.org/10.1112/jlms.70621). Multiplying the steps by three modulo $m$ gives the equivalent [step convention](https://mathworld.wolfram.com/AndrasfaiGraph.html) of one modulo three. Denote this graph by $G$. Below, residue labels are for the proof only.

**Theorem.** For any $d\ge2$ the graph routines recover an operation on an arbitrarily relabeled $G^{\square d}$ and find an independent set of maximum size $k m^{d-1}$ in polynomial time in the explicit graph size. Fixed dispatcher limits are omitted from this mathematical statement.

**Layer recovery.** Each neighborhood is an independent interval of $k$ points. For vertices at circular distance $j$ with $1\le j<k$, the neighborhoods share $k-j$ points. For more distant vertices they are disjoint. Thus the graph is triangle-free, has diameter two and has distinct neighborhoods.

Every vertex belongs to a five-cycle through any prescribed edge $uv$. If a third vertex $w$ is adjacent to neither endpoint, connect it by length-two paths to both. Their intermediate vertices must be different because $uv$ has no common neighbor. If $w$ is adjacent to $u$, it cannot be adjacent to $v$. Choose a neighbor $z$ of $w$ outside the neighborhood of $v$, possible because the neighborhoods are distinct and equally large. The vertices $z,v$ have a common neighbor, completing the five-cycle. The case with endpoints exchanged is identical. This proves the claim including the endpoints themselves.

A closed walk of length five in the product must spend all five steps on one axis, since at least one projected walk has odd length and no odd cycle is shorter. Hence the layer unions are exactly the factor lines. The nearest point on a line through the origin retains the coordinate of that line and resets all others. The product chart is recovered once the copies have been aligned.

**Row discovery.** Pairs with the greatest number of common neighbors are exactly neighbors on the underlying ordinary $m$-cycle. Every graph automorphism preserves that cycle, so is a translation or reflection. All such maps do preserve $G$. Mark two consecutive cycle vertices. A uniquely colored vertex allows its neighbors to be recognized in the next refinement round and their counts in one more round. Consequently the two vertices sharing the most neighbors with it are recognized. With one already distinguished the other becomes unique. Inducting around the cycle shows that the two marked points suffice for discrete refinement. Trying their images therefore recovers all isomorphisms between copies and all $2m$ automorphisms.

Translations form a connected component isomorphic to $G$ in the graph of row maps. The same holds for reflections. There is no cross edge because the difference of a translation and a reflection ranges over a coset of the doubles. That coset contains either zero or one, neither a conflict step. Evaluating either component at a fixed vertex indexes it bijectively. Thus the search finds a table with permutation rows without using the entry search. The factor alignments can differ by reflection or translation without affecting the proof.

**Matching certificate.** Condition on including vertex zero. Remaining candidates are $\pm1,\ldots,\pm(k-1)$. Pair $i$ with $i-k$ for $1\le i<k$. Each pair conflicts, so at most $1+(k-1)=k$ vertices can be selected including zero. Translation handles any starting vertex. A neighborhood attains $k$. Without residue labels the code uses the existing [matching algorithm](bands.py) after every possible starting vertex. It finds a permutation of the remaining vertices sending each to a neighbor. Any independent subset is disjoint from its image and so has size at most half. This proves the upper bound independently of the operation. Apply the transfer lemma for the product.

All these steps are polynomial. At most $m(m-1)$ marked image pairs are considered per alignment. Refinement has at most $m$ strict splits, the map graph has at most $m(m-1)$ vertices, and the table check costs $O(m^3)$. Chart checks, layer discovery and bipartite matchings are polynomial in the explicit graph. This argument does not need general graph isomorphism, an exhaustive table search or a complexity bound on the optional integer decoder.

## 5. Learning tables directly from Sudoku clues

For an $N\times N$ grid with $N=b^2$, write a cell as band $a$, row within band $i$, stack $s$, column within stack $j$. Try the following **supplied representation** with three unknown tables,

$$
D(a,i,s,j)=L(U(i,s),V(a,j)).
$$

Here $U,V$ must each be Latin tables of order $b$ and $L$ assigns a different Sudoku digit to each pair. The program supplies the arrangement of indices. The clues determine equalities among unknown entries. There is no given digit decomposition and no assumption about the group laws of $U,V$.

**Why it works.** In a row, varying $s,j$ varies the two outputs independently and bijectively. In a column the roles belong to $i,a$. In a box they belong to $i,j$. Thus all three Sudoku conditions follow. Repeated copies of the same clue digit must have identical pairs because $L$ is injective. Join the corresponding locations in each latent table and take connected components. Row and column neighbors must receive distinct labels. This is the same table-cell graph solver as before, with the complete graph on $b$ output labels. The program then checks that every observed digit has a distinct pair, assigns unused digits to remaining pairs, and checks all clues and complete Sudoku units.

**Conditional guarantee.** If each table has exactly $b$ connected components after merging equalities and a completion of this form exists, recovery is polynomial. Each row must touch every component once, as must each column. Naming the components arbitrarily recovers both tables up to independent output permutations. The observed digit pairing is forced up to these names. If extra components remain the program can try the bounded entry solver. It can miss solutions, including when independently proposed tables do not combine. All failures mean unknown for general Sudoku.

**Structured test.** Generate the two tables independently by repeated random perfect matchings, then shuffle the names of the $b^2$ digits. Reveal the first box and, for every other box with $a=s$, the $b$ positions whose two table outputs agree. The first box supplies one digit for every pair. In each chosen box the extra digits link the entry for each output to its representative in the first box, simultaneously for both tables. This gives $2b^2-b$ clues and the component guarantee above.

| Sudoku size | Clues | Missing digits verified |
|---|---:|---:|
| 9 × 9 | 15 | 66 |
| 36 × 36 | 66 | 1,230 |
| 81 × 81 | 153 | 6,408 |
| 256 × 256 | 496 | 65,040 |

These are deliberately structured completion tests. No uniqueness claim is made outside the supplied representation. As a control, 40 random clue masks were tried at each of 15%, 30% and 50% density on one other generated board per size. The 9 × 9 counts were 38, 40 and 40. The 36 × 36 counts were 40, 40 and 40. The standalone rule completed **0 of the 57 archived ordinary 9 × 9 puzzles**. This is a concrete reason to distinguish learning the operations inside a representation from learning a representation suitable for every problem.

## 6. Replay

Run from the parent research directory. The standalone grid command expects a flat JSON list with zero for blanks. The graph operation search runs in the optional joint solver through the layer pass. Its ordinary size limits remain. The large network tests call the graph routines directly.

~~~sh
python -S -m sudoku.operation_checks
node sudoku/check_operations.cjs
python -S -m sudoku.operation_grid < grid.json
python -S -m sudoku.conditional --tight --joint < grid.json
~~~

The test module replays saved tables, a 121-vertex network and a 36 × 36 grid. Its optional write flag regenerates the JSON and embedded comparison data. The [page checks](check_operations.cjs) exercise all 512 clickable cells with a minimal DOM. The existing joint, odd-layer and rotation suites also reproduced their saved outputs. The earlier [one-move theorem](joint_proof.md#1-what-would-prove-universal-progress) still requires a polynomial guarantee on every solvable unfinished grid.
