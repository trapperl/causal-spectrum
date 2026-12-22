# What would a universal Sudoku proof require?

[Solver](capacity.py) · [Checks](capacity_checks.py) · [Results](capacity_checks.log) · [Independent 9×9 sample](external.log) · [Previous solver](solving.md)

**Proof draft.** The previous deductions have a specific obstruction even with no trial cap. A global counting argument resolves that obstruction. The completeness of a general solver remains open. This is a project-specific application of established ideas, with no claim of priority.

## 1. A target that would suffice

Let n be the side of a square-box Sudoku, with n a perfect square. The explicit board has n² cells and at most n³ candidate placements. Ask for a deterministic procedure that runs in polynomial bit time on **every** input. Whenever the current board is unfinished and solvable, it must pick a blank cell and a digit for which at least one completion remains. On unsatisfiable boards it can fail or return an arbitrary move.

Call it at most n² times. Reject failure, malformed moves, or an invalid final board. On a solvable input the invariant guarantees success by induction. On an impossible input a valid completion cannot pass verification. At cost P(n) per call this takes O(n² P(n)) plus polynomial overhead. Conversely a full solver supplies such a move. This target allows symmetry breaking on boards with multiple completions. A rule requiring every completion to agree cannot fill even the first cell on an empty board.

Equivalently, a polynomial-time test that always detects inconsistency would let us test the digits of a blank cell one by one. Generalized Sudoku completion is NP-complete. Either target would imply P = NP. See [Yato, Theorem 3.6 and Lemma 3.5](https://www.cs.umd.edu/users/gasarch/BLOGPAPERS/msasp.pdf) and the [Purdue catalogue](https://www.cs.purdue.edu/homes/dickeye/games-atlas/catalogue.html). The [earlier proof](uniqueness.md) covers a different target, making moves common to all completions and guaranteeing progress only on unique boards. Neither argument gives a simulation of quantum interference.

## 2. A family that still defeats the previous deductions

Use h holes and h+1 pigeons. Every symbol below is a bit, and every displayed group must sum to one.

* A switch G and its complement O form one group.
* For each pigeon i take the group O, X(i,1), …, X(i,h).
* For each pair i < k and hole j take X(i,j), X(k,j), S(i,k,j) with a private slack bit.

When G is one the pigeons must occupy distinct holes, which is impossible. When G is zero every X is zero and every slack bit is one. The solution is unique. The existing [source, palette and Latin strip construction](uniqueness.md) turns these equations into an ordinary square-box Sudoku with a unique completion. The source cell of G admits the wrong digit locally. The known solution is used in generating the board and checking the experiment.

We also split each long group into triples. Replace a,b,tail by the groups (a,b,1−c) and (c,tail), implementing the complement by a separate two-choice group. Repeat until the width is at most three. The carry c=a+b is uniquely determined. This gives a second family with the same obstruction.

### Which solver operations are covered?

Fix d ≥ 1 and t ≥ 0. Allow the following rules, in any order and repeated to a fixed point.

1. Singles and [shared pair support](solving.md), including removing unsupported pairs.
2. The integer lift with one coordinate per square-free product of at most d placement bits, including the constant one. Multiply group equations by monomials of degree at most d−1. Include within-group pair exclusions and learned coordinate equalities with their monomial multiples up to the degree bound. Reduce repeated factors. Allow all linear consequences and exact integral projection of each **individual coordinate** against its Boolean domain. At degree one, pair exclusions remain available to the support rule separately.
3. Try a placement and reject it if these rules give a contradiction, with at most t simultaneously nested placement assumptions. Unlimited sequential attempts are allowed. Conditioning may also delete a pair if its second member is eliminated under the first.

The claim concerns these particular rules. It excludes added inequalities, arbitrary new Boolean predicates, multiplication of general derived linear combinations after degree cancellation, general recursive search and the counting step in section 4. With fixed d,t a straightforward exhaustive implementation still has polynomial cost using polynomial-bit integer normal form. There are polynomially many coordinates and deletions per level, and only a fixed number of nested levels. This does not bound coefficient growth for the current sparse implementation.

**Claim.** Write K=2d and T(K)=K(K+1)/2. For

$$
h \ge 2t + \max\{6,\;2d + T(2d)\}
$$

the wrong active digit of G survives all these deductions. In particular h=8 suffices for linear projection, pair support and one-step trials, and h=16 suffices even if quadratic integer projection is added. The bounds are sufficient and may be loose.

### Local assignments

Work in the impossible active mode. On any small set of pigeons assign distinct hole labels. Each X tests one label. Each slack bit is one if neither of its two pigeons uses the given hole. Each carry only reads one pigeon. Every source group is satisfied on its own set of at most two pigeons.

Every placement indicator in the compiled Sudoku can be read from at most two pigeons. A source, path, splitter or converter reads one source bit. Group slack and tether colors read the true port of one source group. Clues are constants. All indicators in any one Sudoku constraint can be evaluated together from at most two pigeons. Row and column constraints at wiring vertices use the same source bit, and those at group vertices use one source group. Box constraints on the strip repeat column constraints. Hence each individual Sudoku equation holds on every injection of its local pigeons. This uses the deterministic ports in [sections 4.1–4.4](uniqueness.md).

Call a local value protected if some such injection realizes it consistently with the pigeon labels already pinned by trial assumptions. For a pair require one common injection. A protected pair cannot lose support at a group. Extend its at most four pigeons by the at most two read by the group. Its selected placement then simultaneously supports both members. This covers the diagonal too. At most 2t pigeon labels have already been pinned. There are enough holes to extend every injection needed here. The same argument protects singles.

### Why the integer calculation cannot reject protected products

Here is an elementary signed marginal construction. Given any number of free pigeons and at least T(K) available holes, assign integer weights to injections on **every** subset of at most K pigeons. Each table has total weight one. Deleting any pigeon by summing over its label gives exactly the table on the smaller set. Allowing negative weights is important. With many more pigeons than available labels, local consistency alone supplies no global distribution.

Start with weight one on the empty injection. For size s use only the first T(s) available holes. Fix a set U of size s and start its table W at zero. Process each pigeon i of U once, in order. Write D_i for summing out that pigeon. The residual on the other pigeons is

$$
R_i=W_{U\setminus\{i\}}-D_i W.
$$

Extend every entry of this residual by assigning i its own fresh hole among the s holes numbered T(s−1)+1 through T(s). Add the resulting signed table to W. The fresh hole is unused in the residual, since smaller tables use the earlier holes and previous repairs use different fresh holes. This makes D_i W correct. For each earlier repaired pigeon j, D_j R_i is zero by consistency on smaller sets and commutation of deletions. The new contribution therefore changes none of those earlier marginals. After all repairs W has the prescribed marginals and total one. This proves the construction by induction.

To protect a particular product value, first pin an injection witnessing that value on at most 2d additional pigeons. Remove all pinned pigeons and their holes and construct the tables on the remaining pigeons. Reinsert the pins deterministically. The bound on h ensures enough free holes. Assign each lifted coordinate the signed weighted sum of its Boolean function on its local pigeons. Marginal consistency makes this independent of enlarging the set of pigeons up to K free ones.

Each multiplied group equation reads at most 2(d−1)+2 pigeons. Each pair exclusion times a permitted product reads at most 4+2(d−2) when d ≥ 2. Each holds pointwise, so the weighted integer sums satisfy it. Previously fixed coordinate values valid on all protected injections obey the same argument, including their allowed multiples. The queried product is constant under its extra pins, hence attains its desired value exactly. Other coordinates need not be Boolean in this witness. Separate projection allows a different witness for each query. Reduction modulo any integer preserves each such witness.

### Why repetition and trials do not repair the gap

Initially every protected local configuration survives. At a first purported loss, the support argument or signed witness above applies to all facts learned so far. For a trial of a protected placement, pin a realizing injection on at most two more pigeons. Apply the same induction with one fewer trial level. For a protected pair, choose the pin from its common injection, so the second member survives the conditional test as well. At depth zero only the non-trial rules remain. Thus no first loss is possible. A group always has a locally selected placement, and the joint lifted integer system always has a witness. In particular there is no contradiction on the active switch. The real inactive solution also survives by soundness. The solver cannot finish. This is a limitation of a class of deductions, not a lower bound for all algorithms.

## 3. What information did we lose?

For a hole j let C_j be the sum of the X(i,j) over all pigeons. Pair exclusions imply C_j²=C_j, and the rows imply G C_j=C_j. Summing the pigeon rows gives ∑ C_j=(h+1)G. Therefore

$$
\sum_{j=1}^h (G-C_j)^2
= hG-\sum_j C_j=-G.
$$

A real assignment has nonnegative squares. That forces G=0. The signed tables can give a square a negative weighted value. In the 11-pigeon, 10-hole residual test the ten values were −10 followed by nine ones, summing to −1. This explains exactly why projecting each product separately misses a short quadratic argument. An inequality on a combination of products supplies new information.

## 4. Finding the counting argument without being told the switch

[The implementation](capacity.py) takes only blank positions and unordered missing-symbol sets in the compressed strip representation. It uses the existing two-choice contraction and integer routines. It deduplicates identical groups and can join groups A+x=1 and B+(1−x)=1 into A+B=1. It chooses links used once in each sign, with distinct remaining variables, and retains the original equations for propagation. Each join reduces the number of working rows.

For each signed literal common to several groups of width greater than three, temporarily remove that literal. Require disjoint alternative lists. Connect alternatives from different lists if they conflict. Take connected components and explicitly check that each is a clique, so it can supply at most one selection. If there are fewer cliques than lists, the common literal must be true. All these operations take polynomial work. Finding a minimum clique cover is unnecessary. If the test fails, it makes no inference.

For the direct family the common literal is O. The lists are pigeon rows and the cross-list components are holes. The encoding preserves the needed rows under two-choice contraction. Paths and splitters copy a signed literal, the zero-color requirement of each group gives its original row, and the two-choice port and slack equations identify the corresponding slack colors. Long-group tethers add only local partial sums. In the split family the carry links reassemble the rows. The solver verifies the conflict certificate on the actual input. The checks below are finite implementation tests. No general guarantee of discovering a useful partition in arbitrary Sudoku follows.

| Pigeons / holes | Form | Blanks recovered by linear projection and propagation | With counting, no joining | With counting and joining |
| --- | --- | ---: | ---: | ---: |
| 5 / 4 | direct | 0 | 2,667 | 2,667 / 2,667 |
| 9 / 8 | direct | 0 | 17,009 | 17,009 / 17,009 |
| 17 / 16 | direct | 0 | 126,567 | 126,567 / 126,567 |
| 9 / 8 | split | 0 | 0 | 20,843 / 20,843 |
| 17 / 16 | split | 0 | 0 | 143,465 / 143,465 |

The labels were independently permuted. The harness checked every recovered value. No dense padding was constructed. The 17/16 experiments did not allocate the full quadratic lift or run all pair trials. The obstruction is analytical. The [test log](capacity_checks.log) records the signed table checks, balanced controls and 300 small signed systems. The new rule is a research prototype for compressed strips, separate from the browser game.

## 5. Independent test of the previous solver

The [Champagne collection](https://github.com/heetbeet/purge-and-merge/tree/72f77030afd36ac3a31bc0708ec9179f5d1b8fc4/sudoku-champagne-collection) contains 1,000 files sampled from ph_1910 according to its [maintainer](https://github.com/heetbeet/purge-and-merge/blob/72f77030afd36ac3a31bc0708ec9179f5d1b8fc4/README.md). Sort filenames lexicographically and take positions 0, 50, …, 950. All 20 had exactly one completion by independent search. With the unchanged app cap of 24, ten finished with pairs and ten with one-step trials, at most four per puzzle. The Python solver with a nonbinding cap also finished all 20, using up to five trials in its group order. No reference answer entered either deduction method. This small systematic sample does not establish a worst-case guarantee. The [log](external.log) identifies inputs by name and SHA-256 of the 81 digits.

Run from the parent research folder with Python 3.12, assertions enabled and Node.js. Set CORPUS to the directory above or the 20 selected files in one directory.

~~~sh
python -m sudoku.capacity_checks
python -m sudoku.external "$CORPUS"
python -m sudoku.external "$CORPUS" --emit | (cd sudoku && node check_sample.cjs)
~~~

## 6. Context and next proof question

[Lichter and Pago](https://doi.org/10.4230/LIPIcs.ICALP.2025.166) give limitations for several affine integer CSP algorithms. [On the Chvátal rank of the Pigeonhole Principle](https://doi.org/10.1016/j.tcs.2009.03.035) provides context for short counting proofs using inequalities. Those results motivate the distinction between signed integer witnesses and inequalities. The specific local construction, Sudoku transfer and solver scope are argued above. No novelty claim is made.

**Next task.** Can the solver find a useful sum of nonnegative squares directly from the placement equations when no short sequence of two-choice joins reveals a counting partition? Count the work of discovering the certificate and verifying its coefficients. A collection of short proofs supplied along with the puzzles would leave the main algorithmic question open.
