# Finding transformations before finding a solution

[Implementation](transforms.py) · [Tests](transform_checks.py) · [Detailed results](transform_checks.log) · [Previous method](postpone.md)

The solver takes a list of choices for each variable and pairwise compatibility tables from the [existing XOR compiler](postpone.py). Here a row means one variable, for example a single cell. The algorithm inspects those tables to find a map from completions using a particular option to completions avoiding it. It never requires a completed board, an example assignment, a problem label or a solution count. The maps may identify many completions. Use this for deciding feasibility and obtaining one witness only.

## A concrete conditional rule

The input is a 4×4 Sudoku with 2×2 boxes.

| | c1 | c2 | c3 | c4 |
|---|---:|---:|---:|---:|
| r1 | · | · | · | 4 |
| r2 | · | · | · | · |
| r3 | · | · | · | 3 |
| r4 | · | · | 2 | · |

The first rule applies only if r1c1 is 3. Make the following replacements simultaneously, leaving every other digit untouched.

| Cell | If it contains | Replace with |
|---|---:|---:|
| r1c1 | 3 | 1 |
| r1c3 | 1 | 3 |
| r2c1 | 1 | 3 |
| r2c3 | 3 | 1 |

Replacing the top left digit alone fails verification. The four replacements pass on the specified slice. Applying the same replacements unconditionally fails the pair test. No reversible swap of the limited form in section 2 was available initially.

The test captured three certificates before enumerating any boards. A separate exact-cover search then found six completions. Applying each rule only to boards with the trigger value and leaving the others intact produced 6 → 5 → 2 → 1 distinct completions. The second rule eliminates 2 at r1c1 and maps three surviving boards with that trigger into two possibilities. The final swap eliminates 4 at r2c1. Every image was checked against the clues, constraints and preceding set. The [log](transform_checks.log) uses zero-based cell indices in reading order and ordinary digits.

## 1. The verification principle

Let $D_i$ be disjoint domains of option identifiers, and $C_{ij}$ the zero-one matrix of compatibility between distinct rows. The initial pair closure can remove options and pairs, but it preserves every solution by the [support argument](postpone.md). We use the current, possibly strengthened relations.

For a trigger $a \in D_i$, keep only a in that row and restrict every other row to options compatible with a. Call these input sets S. A proposed function f sends each option to an option of its original row. It suffices that $f(a)\ne a$ and

$$
  x\in S_j,\ y\in S_k,\ C_{jk}(x,y)=1
  \quad\Longrightarrow\quad C_{jk}(f(x),f(y))=1
$$

for every pair of distinct rows. Output options need only belong to the current domains. Unchanged pairs need no work. Every solution containing a consists entirely of checked pairs, so the image satisfies every constraint and avoids a. Solutions without a are kept unchanged. Deleting a thus preserves feasibility in both directions, even if the map has no inverse. A solution after deletion already satisfies the former problem. Recompute on the smaller domains before using another certificate. Two independently valid deletions need not be valid together.

The pass can also prove infeasibility after a deletion. A rule may hold vacuously if there is no solution containing its trigger. The certificate alone makes no existence claim.

## 2. Expanding the coordinates and changing basis

The [earlier project](../README.md) used auxiliary variables and changes of basis to expose cancellation in signed sums. The [quantum code](../bqp_experiment_v5.py) includes both backward observable rotations and a search for useful binary directions. Sudoku has also used [degree-two products](lift.py) and [affine coordinates](xor_solver.py).

Here we expand into one binary activation coordinate for every possible within-row transposition. For the blank 9×9 board that gives $81\binom{9}{2}=2916$ coordinates. A second view uses an orthogonal change of basis for a candidate pair a,b. The normalized sum of their unit vectors is invariant under the swap, and the normalized difference changes sign. Thus a swap is a reflection in these coordinates. We compute the difference directly with exact bit operations. There is no need to evaluate square roots or construct a large dense rotation matrix.

**Discovery theorem.** For each proposed transposition the algorithm detects whether it occurs in any symmetry of all current compatibility matrices that fixes row identities and uses at most one transposition per row. If so, it constructs one such symmetry in polynomial time. Individual generators suffice to answer these queries. The algorithm does not enumerate the full symmetry group.

**Proof.** Write $d=e_a-e_b$. For rows i and j, a symmetry must satisfy $P_i C_{ij}=C_{ij}P_j$ since the row permutations here are involutions. If $P_i$ swaps a,b then $C_{ij}^T d$ must be negated by $P_j$. It can be zero, in which case this row pair alone needs no partner. Otherwise it must be a signed difference of exactly two columns u,v, because a single transposition has just one negative eigendirection and entries of the difference lie in $\{-1,0,1\}$. The reverse difference $C_{ij}(e_u-e_v)$ must likewise be supported exactly on a,b with opposite signs. The common two-by-two submatrix fixes the consistent sign. These conditions suffice since the two rows coincide elsewhere, the two columns coincide elsewhere, and the intersection is a permutation matrix.

A failed test forces that activation bit to zero. A valid nonzero difference forces equality of the two activation bits in both directions. We solve the resulting homogeneous equations with the original project's **binary_kernel**. The only equations are zeros and equalities. Its free bits therefore generate the individual connected equality components that are not forced off. If a component would use two swaps in one row, no allowed symmetry can activate it. Every other component works by itself. A final direct check verifies the actual mapped pairs. This proves the claim. Different components can conflict in their use of a row, so arbitrary sums of the basis vectors need not give allowed symmetries.

The new object being analyzed is a transformation of choices. The kernel coordinates encode joint swaps. The problem has no signed amplitudes and the signed cancellation routine is not called.

## 3. Directed repairs

Try a proposed move $a\mapsto b$. Inside its input slice, changing x to its designated output can destroy compatibility with an unchanged y. Then y must move too. The solver queues it and propagates until no more changes are forced. For each input y other than a, the menu is identity plus at most one alternative in its row compatible with b. With several alternatives the implementation selects one with maximal support in the slice, breaking ties by bit order. Finally it checks all affected pairs, including pairs of changed options.

**Fixed-menu theorem.** Within these menus the test is complete for the pairwise certificate of section 1. Each forced move follows from the previous forced moves because retaining the old value would violate a required pair. If an alternative is absent, no map in the menus works. If two forced outputs conflict, no additional moves can repair that pair. Otherwise the closure itself works. This includes every option-to-option map on the slice when all domains have at most two values. With larger domains a different choice of alternative can work when the selected one fails. The pair test itself is stronger than preserving only pairs that actually occur in solutions.

The work is polynomial for explicit binary networks. There are quadratically many candidate swaps and ordered seeds in the total number of options, polynomial-size linear systems, at most one forced change per input in a trial, and fewer successful deletions than options in any nonempty feasible problem. Pair filtering and the [fixed-width cycle pass](postpone.md) also have polynomial cost. The compiler can decline unsupported XOR representations. Unknown remains a possible result. Only the optional unrestricted fallback completes every instance.

## 4. What the tests show

All comparisons below hold compilation, pair filtering and postponement fixed. The two graph cases use the direct edge encoding from [the previous tests](postpone_checks.py). The 9×9 examples use a cyclic solved pattern with every occurrence of digits 1 through k removed. Only the clues go to the algorithm.

| Input | Neither transformation | Both enabled |
|---|---|---|
| Petersen graph | Unknown | Coloring verified |
| Four-clique with three colors | Unknown | Infeasible |
| 9×9, k = 2 | Solved | Solved |
| 9×9, k = 3 | Unknown | Solved |
| 9×9, k = 4 | Unknown | Unknown |

With k = 3, swaps alone sufficed while directed repairs alone stalled. On an empty 9×9 the first discovered exchange acts on 162 options across 81 cells. Even 36 certified deletions left the pass undecided. On the empty 4×4 it returned a checked solution.

[77 unique Sudoku boards](transform_sudoku.log) had identical coverage of 66 with and without the new rules. The latest pass made no transformation deletions there. On a unique puzzle a valid map must fix the only completed board. It can still eliminate a candidate absent from that board. The earlier one-level probes remain available separately. All four configurations resolved all 240 small table-encoded [graph and formula tests](transform_panel.log). No general speed or coverage advantage follows.

[Independent checks](transform_checks.log) compared the reachable swaps against 12,474 candidate permutations across 1,000 random networks. They also checked 1,532 ordered binary seeds against exhaustive functions, replayed 1,103 affected assignment images and compared 1,500 raw XOR inputs with explicit reachable targets. Of those raw cases, 581 were undecided. The published topics of [value symmetry](https://cgi.cse.unsw.edu.au/~twalsh/wcp07b.pdf) and [strengthened neighbourhood substitution](https://arxiv.org/abs/2007.06282) are directly relevant. This is a project result with no claim of priority or universal polynomial-time solving.

## Run

From the parent research directory, with assertions enabled and the [same external corpus](capacity.md) for CORPUS, run

~~~sh
echo '{"kind":"sudoku","grid":[0,0,0,4,0,0,0,0,0,0,0,3,0,0,2,0]}' | python -S -m sudoku.universal --transforms --no-search
python -S -u -m sudoku.transform_checks
python -S -m sudoku.transform_panel --small
python -S -m sudoku.transform_panel "$CORPUS"
~~~

The CLI is opt-in. With both --transforms and --discover, an undecided transformation pass falls back to the earlier discovery pipeline on the original input. Omitting --no-search permits complete search. In Python, transform accepts an audit callback receiving the current domains, compatibility, rule type, trigger and mapping immediately before deletion. The [example test](transform_checks.py) shows how to decode and replay these.
