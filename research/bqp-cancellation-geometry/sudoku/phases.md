# Changing whole groups at once

[Solver](phases.py) · [Generators](phase_family.py) · [Tests](phase_checks.py) · [Results](phase_checks.log) · [Replay records](phase_proofs.json)

**Question.** Can the solver discover a coordinated replacement when no single donor covers the affected neighbors? [The previous stopping point](borrow.md#6-where-the-combined-procedure-stops) gave us a test with no triangles or four-cycles.

**Result.** On some of these networks we can reduce a region of unbounded size to two retained variables. We prove that on one family the number of variables that must change together is itself unbounded. On another family we rule out the entire active branch using a quadratic form computed from the same recovered coordinates. The latter result includes a shuffled Sudoku with 1,590,241 missing digits. Section 6 gives an explicit limitation of both methods.

## 1. Learn coordinates, then keep a boundary

Use the [previous guarded network](borrow.md#1-the-object-being-transformed). A row is a list of choices, not necessarily a line of the Sudoku. Each row requires one option and some pairs are forbidden. Under the active guard, solving this network is necessary. The original signed equations are retained for propagation and for checking any proposed witness.

Look for pairs of equally sized rows where every option conflicts with exactly one option across the pair, in both directions. This gives a bijection. Start at one row with arbitrary names $0,\ldots,k-1$ and transport them along these bijections. Decline the component if two paths disagree or if there are other internal conflicts. This uses the idea of [matching transport](maps.md) to recover a graph $G$ with a common set of labels. Each internal edge now forbids equality. The solver receives no graph labels or proposed coloring.

Suppose all links to the outside originate at the endpoints $a,b$ of one internal edge. With zero or one such endpoint we complete the pair with any available edge. Retain $a,b$ and the exterior. We want a replacement for **every legal setting** of these two rows. This is stronger than extending a single guess about the rest of the puzzle.

**Extension lemma.** A proper label template $f$ on $G$ suffices. On input $x\ne y$ at the two endpoints, send $f(a),f(b)$ to $x,y$ and pair the unused labels in increasing order. Apply that permutation to all template outputs and translate back to row-local names. This keeps the two endpoints fixed. It preserves each internal inequality and cannot introduce an exterior conflict. The checker tests all $k(k-1)$ cases directly.

Projection deletes the interior. Restoration is a right inverse, so every solution of the smaller network lifts and every original solution projects. The composition on original solutions is an idempotent transformation. Several regions can be replaced together since all cross-region links have retained endpoints. A witness may change and the number of completions can decrease. We never report the chosen template as forced.

This separates two costs. Discovery can proceed before solving the exterior. It **does** construct one valid template inside the region. If the region is the whole network, finding the template already supplies a solution. There is no claim that this bypasses the cost of finding a local coloring in general.

## 2. Use parity to coordinate many outputs

With four labels, propose two pools of two. Edges across pools are safe. For each edge $ij$ within a pool require the low bits to satisfy

$$
z_i+z_j=1\pmod 2.
$$

We homogenize with one shared extra bit. The project's [binary kernel](../bqp_experiment_v5.py) returns a basis. A solution with the extra bit set exists exactly when some basis vector has it set. The two pool bits and the corresponding low bits specify a template. With three labels use a greedy independent set for the singleton pool and the other two labels on its complement.

For four labels the first partition uses distance parity from a root. A second proposal flips one row at a time whenever that strictly increases the number of crossing edges. There are at most $|E|$ flips. Repeat with new roots up to 64 total proposals. At average degree at least eight we try the square test after the first failed proposal. This order and budget are engineering choices. The checker depends only on the verified output.

**Guarantees.** On a connected bipartite component distance parity succeeds immediately for four labels. On any graph of maximum degree three the locally improved partition has internal degree at most one at each vertex, so its two internal graphs are unions of isolated vertices and edges. The parity test necessarily succeeds. These claims require a usable boundary for deletion. Transport, partition proposals, binary elimination, checking each output edge for all endpoint pairs, and the matrix test take polynomial work in the explicit network size. The search can miss other valid partitions. In fact every four-coloring gives a partition into two bipartite induced graphs, and conversely. Trying all partitions would reintroduce exponential work.

We check the boundary against all original conflicts before deletion. After projection we try the existing [postponement solver](postpone.py) on the residue and fall back to [earlier reductions](borrow.py). A recognized case of the previous impossibility theorem can skip those older calculations. That shortcut returns only `unknown`.

## 3. How many outputs really need to change?

Take two sides of $4t$ rows each. Each side has $t$ copies of each of four types. Join opposite rows of unlike type. Give every row the label of its type. Each row sees exactly $t$ neighbors in every alternative label.

**Minimum change theorem.** From this particular valid assignment, every different valid assignment changes at least $2t$ rows. If a left row changes to label $c$, all $t$ right neighbors originally carrying $c$ must change. Pick one of them. Its new label forces at least $t$ changes on the left by the same argument. The starting side is immaterial. The bound is attainable even with a retained edge fixed. Choose two labels unused at its endpoints. Exchange those labels between all left copies of the first type and all right copies of the second. These rows form a complete bipartite component of the subgraph in the two labels. Every other edge is safe.

No chain of moves changing fewer than $2t$ rows per step while maintaining validity can even leave the starting assignment. The solver never receives this assignment during discovery. Distance parity assigns the two sides distinct pools and the kernel can use zero low bits everywhere. After transport to the retained pair this changes $6t$ rows in one step. For $t=32$ the minimum is 64, the discovered move changes 192, and both endpoints stay fixed. This is a lower bound on moving from the specified witness. It places no lower bound on finding a solution from scratch.

### Keeping the old obstruction too

The lower bound also holds if every vertex has exactly $t$ neighbors in each alternative label without complete bipartite links. Construct offsets with residues $1,2,3$ modulo four repeated $t$ times. In order, choose the smallest greater positive number of the requested residue such that its positive differences from all earlier offsets are new. With $r$ offsets there are at most $r\binom r2$ forbidden new candidates, so the largest offset grows polynomially. Take a multiple $N$ of four larger than twice that maximum. Join left $i$ to right $i+d$ modulo $N$ for each offset $d$. The initial labels are the indices modulo four.

Distinct ordered differences modulo $N$ exclude four-cycles. Bipartiteness excludes triangles. Offsets 1 and 2 ensure connectivity. The degree is $3t$, and the same two-sided argument gives the $2t$ lower bound. The [older grouping, donor and single-pin parity arguments](borrow.md#6-where-the-combined-procedure-stops) apply. In detail, a retained vertex has at least two retained neighbors since at most one neighbor can see the pivot. No donor can see both. This version needs only minimum degree three. The new reduction still succeeds by distance parity. The largest test kept two of 1,936 rows and changed 1,452 while preserving those two settings.

We also tested nonbipartite controls. On opposite sides of length $N\ge15$, use offsets $0,1,4,6$ and add a left edge from 0 to 7. All six positive differences are distinct and none is 7. There is no triangle or four-cycle. The added edge closes a five-cycle via left 6 and right 6 and 7. The minimum degree is four. The shuffled 30, 46 and 62 row cases each reduced to one edge.

## 4. From transformed labels to a proof of impossibility

A failed partition proves nothing. The same recovered coordinates also give a way to use the [square verifier](squares.py) on one matrix indexed by rows, without a variable for every pair of placements.

Let $A$ be the adjacency matrix, $n$ the vertex count, $m$ the edge count and $k$ the number of labels. In a putative solution let $z_c(i)=k[\text{label}(i)=c]-1$. At each vertex the sum of squares over labels is $k(k-1)$. Across an edge the dot product is $-k$. Consequently

$$
M=2mI+n(k-1)A,\qquad \sum_c z_c^T M z_c=0.
$$

Positive definiteness contradicts the nonzero label vectors. For a regular graph of degree $d$ this is the strict obstruction $d+(k-1)\lambda_{\min}>0$ from [Hoffman's classical chromatic bound](https://arxiv.org/abs/1210.7844). The argument above also works with the average degree for irregular graphs. The implementation verifies the integer matrix directly. It does not decide a sign by numerical eigendecomposition.

**Rounding guarantee.** Remove the common integer factor from $2m$ and $n(k-1)$. Scale the remaining matrix by $1+\lfloor n^2/2^{36}\rfloor$. The existing checker works in units of $2^{-40}$. At a Schur step with $r$ rows left, entrywise flooring of the subtracted product introduces errors in $[0,1)$ in checker units, reflected symmetrically. Subtracting $rI$ makes the correction negative semidefinite by diagonal dominance, with norm at most $2r$. A lower bound on the smallest eigenvalue of a positive definite matrix passes to its Schur complement by minimizing the quadratic form over the removed coordinate. Total possible loss is less than $n^2$ checker units, hence below $1/8$ in normalized units. This certifies positive definiteness conservatively and ensures success when the normalized margin exceeds $1/8$.

## 5. An infinite family beyond the previous tests

Use a prime $q\equiv1\pmod4$. In the projective plane over the field of $q$ elements, keep one representative of each direction in three dimensions whose dot product with itself is a nonsquare. Join orthogonal directions. This is the [classical construction of Parsons](https://www.cambridge.org/core/journals/combinatorics-probability-and-computing/article/turan-problems-in-pseudorandom-graphs/8510159104E6820D83FD3DD4C2901845). The generator uses the geometry. The solver sees anonymous conflicts.

* Two distinct directions have just one common perpendicular direction in the full plane, excluding four-cycles. A triangle would give a basis with diagonal Gram matrix of nonsquare determinant, whereas its determinant must be the square of the basis determinant.
* The perpendicular plane at a retained point has nonsquare determinant up to squares, since adjoining the original vector gives a basis of the ambient space. Diagonalize this binary form. Since $-1$ is a square, the form is a nonzero scalar times $x^2-Dy^2$ with $D$ nonsquare. This is a scalar times the norm in the quadratic extension. The norm raises a nonzero element to power $q+1$ in a cyclic group of order $q^2-1$, so each nonzero field value has $q+1$ preimages. Dividing by $q-1$ representatives per direction gives exactly $(q+1)/2$ directions of nonsquare norm. Thus $d=(q+1)/2$.
* The symmetric incidence matrix $P$ for orthogonality on the **full** plane includes diagonal incidences. It satisfies $P^2=qI+J$ by counting common perpendiculars, and $P\mathbf 1=(q+1)\mathbf 1$. Its eigenvalues off the constants have magnitude $\sqrt q$. The induced adjacency matrix has smallest eigenvalue at least $-\sqrt q$ by zero extension of vectors. The same calculation bounds quadratic forms on the orthogonal complement of the constants from above by $\sqrt q$, so the regular induced graph is connected when $d>\sqrt q$.

For four labels and $q\ge37$, $d-3\sqrt q>0.75$. Normalization divides this margin by at most three, leaving more than $1/8$. Hence the integer check succeeds **throughout the family**. Primes congruent to one modulo four are unbounded, as seen by taking any odd prime divisor of one plus the square of twice the product of a purported finite list. The divisor has an element of order four and is absent from the list.

The previous rules stall by the absence of triangles and four-cycles, high minimum degree and four labels. The new contradiction forces the guard off. Private slacks and split carries then have unique values in the [encoding](phase_family.py). For the smaller three-label control at $q=17$ the same calculation uses $9-2\sqrt{17}$. The older four-label parity limitation is not asserted for that control.

## 6. Limit and next test

The 66-row instance at $q=11$ with four labels returned `unknown`. We also have a provable failure on a network where activation is impossible. Join the $q=37$ graph by one edge to the sparse bipartite construction with $t=4$. Use four labels everywhere. This is one connected region with no triangle or four-cycle and minimum degree at least 12. The old rules stall. It admits no template because its first part is impossible. Yet the vector zero on that first part and alternating $+1,-1$ across the second part has adjacency Rayleigh quotient $-12$. The average degree of the combined graph is below 20. Thus $M$ has a negative direction and the whole-region square test fails.

A promising next step is to look for a square certificate on a **subset** of a region, using separators to select that subset. For this example the first side of the bridge suffices. No universal progress theorem follows from either calculation.

## 7. Verification and use

Run from the parent research directory with assertions enabled. The default suite omits the memory-intensive final strip. Add `--write` to the large run only to regenerate the [six records](phase_proofs.json). Replay recomputes the coordinates and checks the maps or repeats the integer matrix proof.

~~~sh
python -S -m sudoku.phase_checks
python -S -m sudoku.phase_checks --large
python -S -m sudoku.conditional --tight --phases < grid.json
~~~

The ordinary-grid option includes the previous borrowing fallback and changes no defaults. For the [compressed strip](balance.py) pass `deduce=phases.deductions` for forced values or `deduce=phases.construct` to request one answer. Construction requires all original equations to pass. The latter path is never used for pruning.

| Shuffled Sudoku strip | Network rows | Labels | Verified blanks | Different from the off completion |
|---|---:|---:|---:|---:|
| Petersen | 10 | 3 | 3,852 | 2,022 |
| Petersen | 10 | 4 | 5,583 | 2,787 |
| Five-cycle control with offsets | 30 | 4 | 20,745 | 8,225 |
| Four types, three copies | 24 | 4 | 29,635 | 10,807 |
| Polarity graph at 17 | 136 | 3 | 120,762 | 0 |
| Polarity graph at 37 | 666 | 4 | 1,590,241 | 0 |

Each strip stalled under tight grouping. The first four used maps to construct active witnesses. The last two used square refutations. The largest had 6,327 graph edges. These are constructed square-box Sudokus represented by shuffled blank positions and missing palettes. The tests check coverage and uniqueness of every missing digit within each row and column. Box restrictions duplicate columns on this strip as in the [compiler](uniqueness.md). The huge filled padding was never materialized.

The [checks](phase_checks.log) also compare 240 small networks against exhaustive solution sets. For every detected map the projected set equals the full smaller solution set and every lift is validated. A Petersen block with a separate binary row retained all 18 permitted boundary assignments. Replay rejected damaged templates, invalid square references, an added outside link and a twisted matching. All 400 small Sudoku tests preserved the full solution set. Pair closure solved 56 of 57 archived 9×9 puzzles and this pass removed no further candidates there.
