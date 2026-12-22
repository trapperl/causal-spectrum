# When should local choices become one global count?

[Interactive example](GlobalCounts.html) · [Solver](global_counts.py) · [Scores](global_weights.py) · [Products](global_cover.py) · [Tests](global_checks.py) · [Run](global_checks.log) · [Saved counts](global_proofs.json) · [Saved cover](global_cover.json)

**Proof draft.** Group decisions when they compete for a common limited resource. Derive an inequality on the decisions, forget the internal choices for this calculation, and use that inequality as a resource for other decisions. This works through arbitrarily many levels in a specified family. On unrestricted input the summaries can lose information.

The [previous local pass](composition.md) can stall even when all pairs of projected questions are joined. The [capacity detector](capacity.md) and [matching pass](tight.md) already address a shortage under one shared switch. Here several different switches can each fit on their own. The solver discovers a bound on **how many can be active together**. It can then combine the bounds, learn different weights for each request, or pass to products when no individual weights can suffice. We supplied the forms of inference. The program chooses the groups, weights and proofs within those forms.

## 1. A shortage invisible in the total

Suppose 37 requests each need two distinct slots in a single pool. Each request chooses one of three pools, each containing 25 slots. Total demand is 74 and supply is 75.

Let $a_{ij}$ indicate request $i$ choosing pool $j$. Sum the local rows requiring two slots whenever $a_{ij}=1$. No slot can be used twice. The solver derives

$$
2\sum_i a_{ij}\le25
\quad\Longrightarrow\quad
\sum_i a_{ij}\le12.
$$

The **three separate roundings** are essential. The pools together admit at most 36 requests. This rules out the mode in which every request has to run. In the generated system the other mode uniquely fixes every remaining value. The program recovered all 208,348 Boolean variables from 202,945 shuffled, signed exactly-one rows. These are system variables, not Sudoku cells.

The generator supplies the decision structure only to build and check the example. Discovery receives no pool names, switch names, demand sizes, depth or solution.

## 2. What the algorithm discovers

A signed literal $-a$ means $1-a$. First [contract binary choices](tight.py), [eliminate complementary single-use carries](capacity.py) and deduplicate. Keep the original equations for propagation. Use simple rows of length at least four with just one signed literal shared with other long rows. Orient each as

$$
(1-a)+\sum_{x\in R} x=1.
$$

Call $a$ the activation. Several rows can use it. A signed option occurs in at most one such row because it was private among the long rows. The orientation is a discovery heuristic. The verifier checks the resulting implications directly.

1. For options that are not themselves unresolved activations, form the cross-row conflict graph. Two literals conflict if complementary or present together in an exactly-one row. Give each component capacity one only if every pair conflicts. Otherwise use singleton bounds.
2. Wait until every option of an activation belongs to a verified bound. Connect ready activations using any common bound, and work on each connected component. Before summing, use the earlier matching search to look for a deficient subset of a single activation's rows.
3. Derive a new weighted inequality and an upper bound on the number of active switches. A bound of zero fixes all those literals false. Reuse the new bound on the next pass. Cycles of unavailable bounds can leave the algorithm stuck. A missing deduction is inconclusive.

**Validity of one step.** A parent inequality has nonnegative integer coefficients and the form $\sum w_x x\le B$. Sum the cited inequalities. Each selected row with activation $a$ contributes at least $a\min_{x\in R}w_x$ using the summed weights. Require every option to be covered and the alternative lists to be disjoint as sets of signed literals. Sum the charges for repeated activations. Divide the resulting coefficients by their greatest common divisor and round the right side down. This is valid because the left side after division is integral. Sorting costs from least to greatest bounds the number of activations that can fit. Replacing a parent by this cardinality bound is another valid step. Replay needs only the normalized input and a sequence of earlier bound indices, rows, activation signs and arithmetic choices.

**Matching by cost.** If a pool selects items in descending cost order, its $k$th selection costs at most $B/k$. Offer an item of weight $w$ the first $\lfloor B/w\rfloor$ positions, capped at the pool's count bound. Every real selection has such a matching. A failed augmenting path in [matching_core](tight.py) identifies rows without enough positions. Independently verify the shortage by restricting each pool to those rows' options and counting how many of its cheapest options fit. This number cannot exceed its reachable positions, since the cheapest of any $k$ fitting items has weight at most $B/k$.

## 3. Discovery guarantees and what is exact

**Uniform pools.** For $t\ge1$ use $3t+1$ requests, two slots each, three pools of $2t+1$ slots. Encode each request by one common off literal and three pool choices. For each choice create two rows activated by that choice, one option per slot. Give each pair of users of a slot a private slack in a three-literal exactly-one group. The [generator](global_family.py) uses explicit complement pairs before contraction.

After normalization the only repeated signed term in each long row is its off literal. Cross-row conflict components at the bottom are exactly the slot cliques. Rows in one pool are connected through those cliques. Distinct pools are separate. The first pass learns three capacities $t$. The top rows now compete for those three bounds and prove $3t+1\le3t$ would be necessary in active mode. No slot names are required. This proves discovery on the normalized family under arbitrary permutations and consistent sign changes. Every subset of at most $t$ switches in a pool can actually run by assigning successive distinct slots. Thus the pool summary is exact.

**Arbitrary depth.** Replace a pool by three independent child pools. Each active switch has two requests, each choosing any one child. Each request to a child has its own switch there. With three slots at the leaves, a leaf admits at most one switch. Three children accepting one switch each admit exactly one parent switch, since two parent switches would need four child choices. One active parent works by sending its two requests to different children. Induction proves the same exact summary and the same automatic recovery at every depth. Four top requests cannot fit into three such pools. On three signed shuffles at each of two, three and four aggregation rounds the code fixed every variable. The proof measures cost in explicit input size. An explicit tree can grow exponentially in its depth.

**Separation from the local calculation.** On the uniform family, active mode still has consistent local assignments to any set of at most $t$ top requests. Give each request one pool and two different slots, with no slot reuse. Any partial assignment of fewer than $t$ requests extends to one more because even a single pool with at most $t-1$ assigned requests has space. Each original equation is determined by at most two requests, including its private slack. Binary carry splitting preserves this locality. With the same local wiring property of the [Sudoku compilation](capacity.md#local-assignments), the [earlier support argument](composition.md#4-where-the-polynomial-argument-stops) applies. Two joint events and the group supporting them involve at most twelve top requests. For $t\ge12$ the wrong active switch survives that local rule. This is a theoretical argument about the compiled family. The large $t=12$ run used its signed equations. The end-to-end compressed Sudoku runs below use smaller new instances and the old 12-hole example.

## 4. Discovering the arithmetic

All four examples have three pools. Each request must choose one pool for all its slots. The tests disable the later rules in turn to check what was needed.

| Slots per pool | Request costs | First successful rule |
|---:|---|---|
| 5 | 4, 2, 2, 2, 2, 2 | Keep different costs and divide by two |
| 11 | 6, 6, 6, 6, 2 | Matching isolates four requests that need one of three first positions |
| 10 | 7, 7, 7, 4, 4 | Automatically rescale by $2/7$ |
| 6 | 5, 5, 3, 2, 2 | Learn a separate score per request |

**Multipliers.** For $0<r<1$, replace each coefficient and the capacity by their scaled values rounded down. Indeed $\sum\lfloor rw_x\rfloor x\le\lfloor r\sum w_xx\rfloor\le\lfloor rB\rfloor$. With $r=2/7$ the costs become $2,2,2,1,1$ and each pool supplies two. Demand eight exceeds six. The solver tries breakpoints $j/c$ of the minimum cost $c$ of a row. With disjoint parent supports every minimum charge is $\lfloor rc\rfloor$. Between demand jumps the available supply only increases. Thus the breakpoints suffice for this common-multiplier test. We cap $j$ at the number of requests for polynomial cost, which is exhaustive when all $c$ are at most that number plus one. A truncated search may miss proofs.

**Learned scores.** When one activation would require all $m$ rows, assign each row a nonnegative score $p_i$. In pool $j$ let $F_j$ consist of the subsets of rows that fit when charged their cheapest eligible option. Every actual assignment gives such a subset, possibly subject to further constraints. An obstruction is

$$
\sum_i p_i > \sum_j\max_{y\in F_j}p\cdot y.
$$

On the last example the program found scores $5,5,2,1,3$ in the cost order shown, up to permutations among equal costs. The large items must sit alone. Without them at most two of the three smaller items fit and the highest two scores sum to five. Total score 16 exceeds $3\times5=15$. The entire calculation is checked from the saved weights. No choice of the common multiplier suffices on this example, as checked at every demand breakpoint.

### When will automatic scoring find a proof?

Start at zero. For each pool find a maximum-score subset $y_j$ by dynamic programming, retaining the least cost per score. If the inequality fails, update

$$
v=\mathbf1-\sum_j y_j,\qquad p\gets\max(0,p+v)
$$

coordinatewise. This adapts the [project's projected perceptron method](focus_proof.md) to subset counts. The default search uses 64 steps.

**Bounded-weight theorem.** Suppose there are $k\ge1$ pools and some nonnegative integer scoring vector $u$ with entries at most $W$ proving the strict inequality. Every update then has $u\cdot v\ge1$ by integrality, while $p\cdot v\le0$. Clipping negatives can only increase the dot product with $u$ and decrease the Euclidean norm. After $T$ unsuccessful updates,

$$
T\le u\cdot p\le\sqrt m W\sqrt{Tmk^2}.
$$

Hence more than $m^2 k^2 W^2$ unsuccessful updates are impossible. A stationary unsuccessful update also rules out such a separator. Entries of $p$ grow by at most one per step. The dynamic program therefore needs at most $mT+1$ score positions, even for large binary-encoded costs. This gives a polynomial discovery guarantee for a polynomial bound on $W$ with the corresponding step budget. There is no assumption that such a vector always exists.

## 5. A proof that no individual scores suffice

Try the [nine-pool example](GlobalCounts.html). There are three blocks, each with three pools of 18 slots. Each small request costs two and can choose one of three specified pools, one from each block. There is one such request for each of the 27 triples. Each pool consequently sees nine small requests.

**One large request per block.** That request uses all 18 slots of its chosen pool. Whichever three pools fill up, their triple has a small request with nowhere to go.

Yet in each pool separately consider an equal mixture of three legal local subsets. Select the large request alone, all nine small requests together, or nothing. Each eligible request is selected with probability $1/3$ in each of its three pools. For any scores, the sum of the local maxima is at least the sum of these local expectations, exactly the total demand score. Thus **even an unlimited search over all individual scores of this form cannot certify the shortage**. These are separate local distributions. Their marginals agree, but they have no joint realization satisfying the problem.

**Passing to products.** The program identifies the rows whose every option fills its pool. Use their choices as product coordinates. Two choices are incompatible if their combined cost in any parent exceeds its capacity. For another request, try to restrict the coordinate sets until every one of its options is blocked by a whole coordinate set. Each successful restriction gives a Cartesian box of impossible combinations. The checker reconstructs those exclusions and verifies a lower bound on the number covered,

$$
\left|\bigcup_i B_i\right|\ge
\sum_i|B_i|-\sum_{i<j}|B_i\cap B_j|.
$$

Indeed a point covered $c$ times contributes $c-\binom c2$, at most one for $c\ge1$ and zero otherwise. Compute every size as a product of coordinate counts. If the bound covers the whole domain, activation is impossible. The general box search is greedy and the overlap bound can be loose.

Here all 27 boxes are distinct singletons covering $3^3$ assignments. The program found them from the shuffled equations, replayed the [saved cover](global_cover.json) and fixed 108,073 Boolean variables. Removing one box fails verification.

**Where the product rule stalls.** Replace the one large request in each block with four requests costing nine each. An active assignment would need to put at least two of those four in one pool per block. That pool is full, so again a small request has nowhere to go. The inactive solution remains unique.

For the local distribution in a pool, choose all nine small requests with probability $1/3$. Otherwise choose two of the four large requests uniformly. Every eligible request again has marginal $1/3$. Individual scores still cannot work. Now even two large requests together fit in one pool. No two eligible choices exceed its capacity, and no single option fills it. The product rule cannot construct a blocked box from these pair exclusions. The original pass fixed zero of 240,805 variables. The [follow-up on joint blockages](reserve.md) now derives the missing step automatically and fixes all 240,805.

A concrete next step is to discover a predicate such as “these choices together fill a pool” and use that as a product coordinate. The [earlier local obstruction](composition.md) gives a reason to look for compressed descriptions instead of imposing a fixed upper bound on how many choices may be involved.

## 6. Cost, scope and checks

For explicitly listed signed groups, contraction and joining have polynomial cost. Each aggregation iteration retires at least one activation or stops. Each proposed inequality has at most as many terms as there are input literals. All counts, graph operations, matching instances and tested multiplier sets have polynomial size. In particular, matching expands a pool only to its count bound, at most its number of terms. At each level the largest coefficient or right side grows by at most a polynomial factor in the input length, so its bit length remains polynomial. This includes division by a common factor and rescaling by a fraction below one. The score budget is fixed by default. Product counts may be exponential in value but their bit lengths are bounded by the sum of the coordinate bit lengths. The box procedure proposes at most one subset per other row. An unsuccessful pass can abstain. This is a cost bound for discovery, not a polynomial-time algorithm deciding all Sudoku instances.

The [generator](global_family.py) uses the existing [Sudoku compiler](unique_family.py). For the strip tests we split long rows into ternary constraints, compile, then scramble row, column and symbol names. The [strip interface](balance.py) receives blank positions and the missing symbols for each row and column. The known inactive assignment is used in generating clues and checking the result. It is unavailable to discovery. These are compact encodings of deliberately constructed square-box Sudokus. The large padded grids were never materialized.

| Compressed Sudoku | Aggregation rounds | Missing digits verified |
|---|---:|---:|
| Earlier 12-hole family | 1 | 65,071 |
| Two nested levels | 3 | 206,373 |
| Uniform, seven slots per pool | 2 | 258,987 |
| Learned multiplier | 2 | 757,475 |
| Learned scores | 2 | 161,471 |

The previous matching pass fixed no variables on the four new examples. On the earlier 12-hole example both methods succeed. Conversely, on a cyclic overlapping-resource control the new pass fixed zero variables and the prior matching and modular pass fixed all 65. These techniques are complementary.

On 80 small three-pool systems we enumerated allocations as a control. Of these, 44 permitted active mode. The solver excluded none of those and refuted all 36 impossible active modes. Separate tests compare 500 rounded-score breakpoints with exact interval checks, 500 local optimizations with all subsets, and 300 box collections with exhaustive verification of positive coverage results. Tests also replay four saved proofs, reject corruptions including an omitted destination and verify every original completion on 120 partial 4 × 4 grids.

The optional ordinary-grid pass runs after pair support and before the earlier joint questions. The full pipeline still completes all 57 archived puzzles. The new step made **no extra placement deletions** there. These development results carry no general success-rate claim. Our [universal progress question](joint_proof.md#1-what-would-prove-universal-progress) remains open.

Run from the parent directory with assertions enabled. The CLI accepts a flat JSON grid with zeros for blanks. The HTML illustration works offline. The Node check uses a minimal DOM.

~~~sh
python -S -m sudoku.global_checks
python -S -m sudoku.composition --global-counts < grid.json
node sudoku/check_global.cjs
~~~

Use `--write` on the first command to regenerate [the four counting certificates](global_proofs.json) and the nine-pool cover. The tests reconstruct canonical signed rows from the generators and saved seeds. Verification does not trust the proposed ranking, matching, scaling search or perceptron updates. It checks the implications of the submitted rows and bounds directly.
