# Seven questions, six connections

[Interactive replay](Composition.html) · [Solver](composition.py) · [Tests](composition_checks.py) · [57 grids and certificates](composition_proofs.json) · [Run](composition_checks.log) · [Additional checks](composition_extra.log)

**Research question.** Can we discover how to combine smaller tables when the [previous two-table representation](requirements.md) cannot express an answer? The experiment has two distinct results. Every archived completion defeats the proposed additive representation, even allowing a change of modulus and digit labels. A nonlinear combination finishes all 57 puzzles when added to our existing pair filter.

The starting point matters. [Shared pair support](solving.md) already finished 56 of these puzzles and the old method with conditional trials finished 57. The new result is a way to close the last gap using simultaneous constraints, without committing to a digit, trying a placement or backtracking. The search for useful questions is guided by a ranking we chose. Only the third archived puzzle needs it.

## 1. What happened on puzzle 3?

One candidate is one possible digit at one cell. The initial filter stopped with 266 candidates. The solver learned three ways to split a placement into lower-dimensional questions. It found 70 different pairs of support masks for questions with two possible answers, selected 17 questions including a tie, and combined every two. All 136 connections together left exactly 81 placements. Each final cell, unit and clue was checked.

We then asked which connections were doing the work. Removing blocks of connections and rerunning the deduction left these seven questions. Bands are horizontal groups of three rows. Stacks are vertical groups of three columns. All indices in this table start at one.

| Question | Where is this digit? | Possible answers |
|---|---|---|
| A | 5 in row 9 | Stack 1 or 3 |
| B | 5 in column 3 | First or third row within its band |
| C | 3 in column 7 | Band 1 or 3 |
| D | 9 in row 7 | Stack 2 or 3 |
| E | 7 in column 1 | Band 2 or 3 |
| F | 1 in row 4 | Stack 1 or 3 |
| G | 2 in box 9 | Second or third row within its box |

| Connections retained | Remaining placements |
|---|---:|
| Seven separate questions | 266 |
| All except A–G | 262 |
| All except B–C | 265 |
| All except B–D | 266 |
| All except B–E | 265 |
| All except B–F | 265 |
| All except B–G | 265 |
| A–G, B–C, B–D, B–E, B–F and B–G | **81** |

A connection tracks up to four joint answers. These six add 24 events. We computed all 64 subsets of this particular list from the same starting state. Only the full set completes the board in this pass. This proves inclusion minimality for this replay. Another set of questions, a different order of construction or multiple rounds might need fewer. The [offline page](Composition.html) lets you toggle them. Each view is a saved result checked by Python.

## 2. How the operations are discovered

Write a cell of a side $n=b^2$ Sudoku as $(a,i,s,j)$ for band, inner row, stack and inner column. In any row, column or box, one digit occupies exactly one position. Two axes vary within that unit. For a target position $x$, ask whether the selected position agrees with $x$ on a subset of those axes.

The learner tries pairs of nonempty proper subsets of the varying axes and all 16 two-input Boolean tables. It compares every possible local position with every target and requires the output to say whether they coincide. This uses only a single exact-one constraint. For $b\ge2$ all four input pairs occur. The only gate that passes is AND. The three choices of axes are $(s,j)$ in a row, $(a,i)$ in a column and $(i,j)$ in a box.

**Representation theorem.** Every completed Sudoku admits each of these three factorizations. For example, for digit $d$ in box $(a,s)$ let $u_d(a,s)$ and $v_d(a,s)$ be its inner row and column. Then

$$
[D(a,i,s,j)=d]=[u_d(a,s)=i]\,[v_d(a,s)=j].
$$

Each Boolean factor ignores one positional coordinate. Uniqueness of the occurrence within the box proves the identity. The other identities follow by taking the other unit types. These are separate indicators for each digit, with a nonlinear product. The earlier impossibility result concerned a pair of shared digit labels, each omitting an axis.

Having a factorization does not determine the unknown entries. For efficiency the base pass works with ordinary placements, which are already the products in these identities. On a stall the program uses the discovered projections to create questions. After solving it extracts the tables and reconstructs the answer as a check. The final extraction plays no role in choosing questions.

**Ranking.** For a projected table entry, group surviving placements in its unit by their visible coordinate. Keep entries with two nonempty alternatives and more than two surviving positions in total. For each alternative take the union of the current compatibility masks of its underlying placements. Deduplicate questions by the unordered pair of masks. Smaller total mask size means more possible exclusions. Try the first 16 including ties. Repeat while exclusions are learned. At a fixed point allow the first 24 including ties. These are experimental settings. The second cutoff was introduced after seeing a stall in the additional benchmark.

**Combining answers.** If events $A$ and $B$ are sets of placements in two units, a simultaneous answer is the disjunction of their compatible placement products. Let $R(x)$ be the current set of events that can accompany $x$. Initialize the context for that answer to

$$
\bigcup_{x\in A}\ \bigcup_{y\in B\cap R(x)} R(x)\cap R(y).
$$

Skip empty contexts. Add a new exact-one group of all remaining joint answers to these two questions. Give each new event its own diagonal and symmetric links to its context. Earlier joint events are present when computing later contexts. Then run the [existing support filter](partners.py) on the expanded graph. Discard auxiliary events and retain all deletions among the original placements. A replay uses the recorded order of the connections.

**Soundness.** A completion picks one answer to each question. For its simultaneous answer the actual two placements are witnesses in the union. Every other selected event survives in their intersection by induction, including earlier joint answers. Distinct answers within a question pair are mutually exclusive. The enlarged system therefore preserves every completion. In the support filter every selected pair has a common neighbor in every group, namely that completion's selected event in the group. Thus no deletion removes a completed grid. Zero support in a required group certifies impossibility. Exactly one survivor per cell plus direct validation certifies a unique completion. A residual ambiguity returns `unknown`.

## 3. Why addition failed even with arbitrary arithmetic

The proposed experiment was a sum of four three-coordinate tables modulo three. We tested a stronger model. Encode each digit by one fixed element $c(d)$ of any abelian group. Ask for an injective encoding with

$$
c(D(a,i,s,j))=\sum_t f_t((a,i,s,j)|_{P_t}),
$$

where each $P_t$ omits at least one axis. Any number of terms is allowed. A tuple of simultaneous sums is covered by taking the direct product of the groups.

**Short obstruction.** Give every cell an integer weight. If weights sum to zero on every line obtained by varying one coordinate, then every term on the right has weighted sum zero. In each of the 57 verified grids we found weights whose digit totals are $+1$ on one digit and $-1$ on another, zero elsewhere. Hence these digits must have identical labels. This includes arithmetic modulo every integer. Each grid was forced by deductions, so another completion cannot avoid the collision.

**Finding the witnesses.** For every tuple of nonzero coordinates choose either that coordinate or zero on each axis. Put alternating signs on those 16 corners. This annihilates every lower-dimensional term. Collect the signed counts by digit. There are 16 such contrasts on a 9 × 9 grid. Use [integer elimination](arithmetic.py) on their rows after setting the first digit label to zero by translation. To certify an individual collision solve for an integer combination giving $e_d-e_e$. The saved record contains the two digits and the 16 coefficients ordered lexicographically by nonzero tuple. A separate checker expands them to 81 weights and checks every line sum and digit total directly.

**Why the test is exact.** If all these contrasts vanish, expand a function by inclusion and exclusion around zero on the four axes. The contribution indexed by a subset is the alternating sum obtained by turning on just those coordinates in all possible ways. Summing the contributions cancels every evaluation except the original one. The full-set contribution is precisely the contrast, so the surviving terms each omit an axis. This argument works in any abelian group.

Take the free integer group on the eight remaining digit labels modulo the lattice of contrast rows. The images of the digit generators in this quotient satisfy all contrasts. Every other additive encoding factors through that quotient. Reduction by increasing pivot with Euclidean remainders gives canonical representatives because the triangular rows generate the same lattice and a nonzero lattice difference must be divisible by its leading pivot there.

| Most digit classes that addition can distinguish | 1 | 2 | 3 | 5 | 6 | 9 |
|---|---:|---:|---:|---:|---:|---:|
| Archived grids | 26 | 3 | 26 | 1 | 1 | 0 |

On puzzle 3 every digit collapses to the same label. A constructed additive control preserves all nine. This result concerns fixed digit encodings in the original four coordinates. A decoder permitting several codes for a single digit or a nonlinear operation is a different model.

## 4. Where the polynomial argument stops

**Bounded cost.** There are $n^3$ placement bits and at most $n^6$ ordered placement pairs. The algorithm considers at most six projections per digit and unit index pair, so there are $O(n^2)$ questions even with ties. A round adds at most four outcomes for each of $O(n^4)$ question pairs. All masks and all exact-one groups are therefore polynomial in size. Constructing contexts just scans pairs and performs mask operations. During filtering, every changed row loses at least one bit. A worklist entry is created initially or by a deletion, and each visit scans a polynomial number of groups and masks. Across rounds a change deletes at least one original support bit permanently. With two cutoffs at most $n^6+2$ rounds are needed. This loose bit-complexity argument covers the deduction algorithm, including when it returns unknown. The integer analysis and proof compression are separate experiments.

**A limit even on unique grids.** The [capacity construction](capacity.md#2-a-family-that-still-defeats-the-previous-deductions) encodes a switch, $h+1$ pigeons and $h$ holes. In active mode they must occupy distinct holes, which is impossible globally. The inactive mode has one completion. We use the same local property of its Sudoku compilation as in that proof. In active mode each Sudoku group can be evaluated on at most two pigeon labels, with exactly one of its placements selected, and the evaluations agree on shared placements. Any injection of a subset of pigeons into holes extends to any larger subset of size at most $h$.

For $h\ge12$ the wrong active switch survives even if the algorithm joins **all** pairs of projected questions. Call a placement or joint event locally realized if it is selected by one such injection on its arguments. Protect a pair of events when one injection realizes both. An original group uses at most two pigeons. A joint group uses at most four because its questions each partition just one original group. Two events therefore need at most eight pigeons. To check support against a third group, extend to at most twelve. Its selected event supports both. During construction of any joint event the same local injection selects the two witnessing placements, so the context union retains every protected link to an earlier event. Distinct outcomes in the same group cannot be jointly realized. Induction protects every such pair through creation, filtering, discarding auxiliaries and later rounds. It protects singles by the same extension argument. Hence one incorrect digit survives beside the genuine one and the algorithm cannot certify the grid.

This proof uses the earlier compiled-family property, not a timing extrapolation. It applies to events on two original groups, regardless of the ranking. More generally, if the same construction takes joint answers to at most $r$ original groups at once, the argument uses at most $6r$ pigeons. Increasing a fixed cutoff on the number of underlying groups cannot guarantee completion. The earlier [global capacity rule](capacity.py) handles this example. A useful next experiment is to infer such global counts from which groups of answers compete for the same alternatives.

## 5. Checks and reproduction

| Cases | Original pair filter | After at most one joint round | Final |
|---|---:|---:|---:|
| 57 archived puzzles | 56 | 57 | 57 |
| 20 earlier Champagne puzzles | 10 | 19 | 20 |
| 5 rearrangements of puzzle 3 | 0 | 3 | 5 |

The solver receives only the clues. The tests independently check all completed grids and compare 120 partial 4 × 4 boards with all 288 completions. On the archived 9 × 9 grids all three learned plans reconstruct every answer. The separate benchmark uses the digests in [external.log](external.log) and a local copy of the same 20 input files. It helped choose the widening rule and is a development comparison. Rearrangements are controls, not additional independent puzzles. No general success rate follows.

Run from the parent research directory with assertions enabled. Supply a flat JSON list with zeros for blanks. The interactive page is self-contained and can be opened locally.

~~~sh
python -S -m sudoku.composition < grid.json
python -S -m sudoku.composition_checks
node sudoku/check_composition.cjs
python -S -m sudoku.composition_checks --more /path/to/champagne
~~~

Use `--write` on the Python checks to repeat the deletion experiment and regenerate the saved records and embedded data. Default replay derives the placement masks from clues and reconstructs the seven questions by unit and axis. It checks the arithmetic witnesses by direct sums. The Node test uses a minimal DOM to exercise the controls and compare all 5,184 displayed cells against the saved subsets.

The [universal progress target](joint_proof.md#1-what-would-prove-universal-progress) remains open. A representation of every solution and a polynomial deduction pass do not imply that the pass can always choose an extendible move.
