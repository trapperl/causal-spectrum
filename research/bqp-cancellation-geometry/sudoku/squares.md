# Discovering sums of squares from Sudoku equations

[Research solver](combined.py) · [Search and exact verifier](squares.py) · [Local bounds](rounding.py) · [Replayable certificates](square_certificates.json) · [Previous counting test](capacity.md)

**Result.** A numerical search found a strictly positive quadratic form that would have to vanish under a proposed digit. The integer verifier checked it without trusting the optimizer. On the previous large chained example this worked directly on short equations, without reconstructing the long rows or using the counting rule. On a second family, joining the rows mattered. A further gain came from combining local square proofs with integer rounding.

This is a research implementation and proof draft. No universal polynomial-time solver or novelty claim follows. Ninefold is unchanged.

## 1. What was actually solved?

The solver received blank positions and unordered missing-symbol sets after independent row, column and symbol permutations of the compressed Latin strip. The harness alone knew the answers. The entries count verified recovered digits. All these constructed examples have unique solutions.

| Construction | Blanks | Previous counting with joins | Global square search on short rows | Global square search after joins | Combined pass |
| --- | ---: | ---: | ---: | ---: | ---: |
| 17 demands, 16 slots | 143,465 | all | all | untested | counting suffices |
| 5 demands, 2 pentagons | 20,919 | 0 | 0 | all | all |
| 7 demands, 3 pentagons | 62,134 | 0 | 0 | all | all |
| 10 demands, 4 pentagons | 169,330 | 0 | 0 | all | all |
| 11 demands, 5 pentagons | 256,326 | 0 | untested | see section 5 | all |

A zero is a failed deduction pass. It is not an impossibility theorem. The last joined case has a separate analytical obstruction for the active switch, so that large numerical search was omitted. These counts exclude the enormous filled padding. The new examples use ordinary square boxes. [Run log](square_families.log) · [Board construction](rings.py)

For ordinary 9×9 puzzles the [combined pass](combined.py) applies singles, linear integer projection, binary polynomial reduction, shared pair support, one integer product pass with learned exclusions and then up to eight candidate tests by squares. A certified rejection restarts the cheaper passes. Here is the result before the optional fallback.

| Set | Solved by earlier stages | Additional solves with squares | Unresolved |
| --- | ---: | ---: | ---: |
| Original 57 | 56 | 1 | 0 |
| Same 20 Champagne boards as before | 10 | 9 | 1 |

On the 21-clue board the three square proofs ruled out row 1 column 3 digit 9, row 7 column 4 digit 7 and row 2 column 5 digit 5. Two other attempted proofs were inconclusive. On Champagne file 178698, eight tests left 259 placements. The previous one-step method then finished the board in four trials. A separate follow-up with 24 permitted square tests also solved it. The earlier pair solver with lookahead already solved both sets. This establishes an alternative deduction route and gives no evidence of an overall speedup. The 20 boards are a repeat on known inputs.

[Panel run](square_panel.log) · [Original sample and hashes](external.log) · [Prior results](solving.md)

## 2. How the engine invents the squares

Assume a placement is true. A negative signed literal means the underlying bit is zero. Reuse [integer elimination](arithmetic.py) to write every literal as $a_i^T z$ in a common affine parameterization, with $z_0=1$. The free coordinates need not be Boolean. An inconsistent linear system is already a refutation.

Every indicator times its complement is zero. Two distinct choices in an exact-one group also have zero product. The ordinary solver adds the pairs that [shared support](partners.py) and [integer projection of products](lift.py) have already ruled out. Every resulting equation has the form

$$
(a_i^T z)(b_i^T z)=0.
$$

Choose one integer weight per equation and form

$$
M=\sum_i w_i(a_i b_i^T + b_i a_i^T).
$$

Any completion with the assumed placement satisfies $z^T M z=0$. If $M$ is positive definite this is impossible because $z_0=1$. A positive definite rational matrix has a rational LDLᵀ factorization with positive diagonal. This is a weighted sum of squares of linear forms. Both signs of weights are allowed on the original *zero equations*. Only the final square coefficients must be positive.

The search uses QR to improve conditioning, normalizes the product terms and applies L-BFGS to reduce the squared shortfall of the eigenvalues below one. A strictly positive minimum eigenvalue triggers attempts to scale and round the weights. The natural optimization target is a cone and any positive scale of a valid certificate works. The eigenvalues reported in the log belong to the numerical, rescaled problem. They are never accepted as evidence by themselves. The search has dimension and memory guards and configurable iteration limits. It can miss proofs.

For compressed boards the candidate order favors literals occurring in many equations without a private slack variable. The first test assumes the opposite of the highest-ranked literal. The global tests use one attempt per board. No location of the switch, pentagon membership or desired weights are passed to the solver. The optional joins reuse the existing complementary-literal elimination. Redundant pair exclusions exposed by a longer exact-one row can strengthen the quadratic relaxation even though the set of completed boards is unchanged.

### Exact verification

Rebuild M from integer coordinates and integer weights. Start with $2^{40} M$. At a positive pivot p with trailing block B and off-diagonal vector v, the exact Schur complement is $S=B-vv^T/p$. In dimension r the verifier instead continues with

$$
L=B-\lfloor vv^T/p\rfloor-rI.
$$

The floor is entrywise, including negative entries. The symmetric rounding remainder has entries in $[0,1)$ and spectral norm at most r by the row-sum bound. Consequently $S-L$ is positive semidefinite. If every conservative pivot is positive, backward induction proves that the original matrix is positive definite. All decisions here use Python integers. A rejected matrix may still be positive definite. This test is intentionally one-sided.

Two saved examples replay from the puzzle generators with standard Python only. The chained board uses 9,945 weights in dimension 256. The five-pentagon board uses five local certificates of 1,045 weights each. Replay also checks that zeroed or incomplete certificates are rejected. The checker reuses the project's integer parameterization and the deterministic reconstruction of the groups. It is independent of the floating-point optimizer.

## 3. An obstacle for clique counting

Use the switch and [compilation into Sudoku](uniqueness.md) from the earlier family. With the switch active, each of p demands selects one vertex among m disjoint five-cycles. Two demands cannot select the same vertex or adjacent vertices. An exclusion gets a private slack bit in an exact-one group. With the switch off all selections are zero and the remaining bits are determined. The generator splits long rows into short equations using Boolean carries. The wiring, carry values and colors extend the inactive assignment uniquely.

No pentagon can accommodate three independent vertices. Thus $p>2m$ is impossible in active mode. A pair of nonadjacent vertices per pentagon gives a solution when $p=2m$. This is the balanced control. The earlier clique test sees connected components with compatible alternatives within them, so its check for a clique fails.

For a short analytic example write $u_j$ for the number of demands occupying vertex j of one pentagon. These are Boolean by the same-vertex exclusions. Adjacent occupancies have zero product. Write $C=\sum_j u_j$. For the pentagon adjacency matrix A and all-ones matrix J, put

$$
Q=\tfrac94 I+\tfrac{11}{8}A-J.
$$

The constant direction has eigenvalue zero. On its orthogonal complement the smallest eigenvalue is $9/4-11(1+\sqrt5)/16>0$, by the five-cycle spectrum. Hence

$$
0\le (9/4-C)^2+u^T Q u=\tfrac94(9/4-C).
$$

This proves $C\le 9/4$. Because C is an integer it follows that $C\le2$. This hand derivation explains the phenomenon. The engine does not receive Q or a pentagon detector.

## 4. How the new rule discovers integer bounds

After joining simple complementary chains, take rows sharing a literal. If that literal is false the remaining alternatives must supply one selection per row. Require disjoint alternative lists. Separate alternatives into connected components of conflicts **between** rows, as in the old counting test. Keep all conflicts, including those within a row, when analyzing one component.

For p demanded selections distributed among m components, at least one component must contain $t=\lceil p/m\rceil$ selections. In each component introduce one Boolean variable per alternative and impose only its conflicts and the linear equation that the sum is t. A larger independent set would have a subset of size t, so proving impossibility at exactly t certifies an upper bound of t−1. Components smaller than t need no proof. If every component is certified and $m(t-1)<p$, the shared literal is forced. All original rows remain available for propagation.

For 11 demands the solver found five components of 55 alternatives each. It proved that an independent triple was impossible in every component. This gives a total capacity of 10. The pre-existing integer and two-choice routines translate the resulting forced bit back to Sudoku placements.

## 5. A precise limit of the single global test

There is a stronger reason to combine these methods. For $m\ge5$ and $p=2m+1$, a **single** real degree-two moment relaxation under the active switch is feasible despite the shortage. Here is an explicit witness for the joined equations. The scope is the real quadratic test on the original equalities and conflicts. Integer rounding, further conditioning, new exclusions and higher degrees are outside this claim.

Let $N=5m$ and let $X_{ia}$ denote demand i selecting vertex a. Give every selection first moment $1/N$. Give the within-demand second-moment block $I/N$ and every cross-demand block $K/N$. In the symmetric matrix K use these entries.

* Same vertex or adjacent vertices have weight zero.
* Other distinct vertices in one cycle have weight $b=(m+1)/(4m^2)$.
* Vertices in different cycles have weight $c=(2m+1)/(10m^2)$.

Each row sums to $2b+5(m-1)c=1$. The moment matrix respects all Boolean diagonals, row sums multiplied by any selection, and pair exclusions. The augmented constant coordinate is represented by summing any one demand's indicators, so it preserves positive semidefiniteness.

Splitting the demand index into its constant direction and its orthogonal complement reduces positivity to $I+(p-1)K\succeq0$ and $I-K\succeq0$. Symmetric stochastic K has largest eigenvalue one. On vectors constant inside each cycle with overall sum zero, K has eigenvalue $2b-5c=-1/(2m)$. On within-cycle zero-sum vectors its least eigenvalue is $-b(1+\sqrt5)/2$, since distance-two edges also form a pentagon. For $m\ge5$ this is at least $-1/(2m)$. Both conditions follow. In the tested five-cycle collection, $250K$ uses 0, 15 and 11. The [checker](square_checks.py) verifies both PSD inequalities with integer elimination.

Slack indicators have the affine form $1-X-Y$ for mutually exclusive X,Y. Carries are sums of mutually exclusive alternatives. Their moment columns can therefore be defined by the same affine combinations. In the wiring, each Boolean signal is copied or complemented. Any group slack or tether color is the indicator of a subset of the possible true ports, hence a sum of mutually orthogonal indicators. Each local group is a partition of these alternatives. These linear substitutions preserve the Boolean diagonals and within-group orthogonality, and preserve PSD by congruence. They also handle the constant clues. Equivalently, one can check each local gadget on the possible true ports and use their pairwise zero products. Thus an exact positive definite separator of the specified global form would contradict this witness.

This separation is between two specific approaches. It does not rule out all global algebraic certificates, even on these boards. The extra step of rounding each local bound **before** summing is decisive here.

## 6. Reproduction and scope

Use Python 3.12 from the parent research folder. Discovery was tested with NumPy 2.3.5 and SciPy 1.17.0. Run with assertions enabled. The optional CORPUS directory is the [previously specified Champagne set](capacity.md) of 1,000 files or the 20 selected files. The panel checks their hashes.

~~~sh
export OPENBLAS_NUM_THREADS=1
python -S -m sudoku.square_families --replay
python -m sudoku.square_checks
python -m sudoku.square_families
python -m sudoku.square_panel
python -m sudoku.square_panel "$CORPUS"
~~~

The family run regenerates proofs in memory. Use --save only to replace the two example certificates. Numerical results may differ across machines. [Control results](square_checks.log) include 500 matrix comparisons, 100 small signed systems and 80 partial 4×4 boards checked against all 288 completed boards. The empty-board control exercised the capped parity and shared-state fallback.

~~~python
from sudoku.combined import solve
from sudoku.sudoku_checks import EXAMPLES
status, grid, trace = solve(tuple(map(int, EXAMPLES[2])), fallback=True)
~~~

The optional fallback tries bounded conditional pair checks, the parity compiler and the capped shared exact-cover solver. The last two may enumerate cases. A budget exit is unresolved. The compressed-strip solver is a separate one-pass research interface for the generated examples. A partial result carries no claim of completeness.

[Lovász on the pentagon](https://www.sfu.ca/~mdevos/notes/semidef/lovasz-theta.pdf) gives the classical context for the real relaxation. [Peyrl and Parrilo](https://doi.org/10.1016/j.tcs.2008.09.025) discuss numerical discovery and rational certification of sums of squares. The integer verification, board experiments and proof draft here should be evaluated on their own reasoning. There is no claim that the underlying SDP or rounding ideas are new.

The verifier can check a proposed finite certificate in polynomial work in its explicit size. We have no theorem that a useful certificate must exist at this degree or that the search will find it in polynomial bit time. The next concrete problem is to discover useful subsets when additional cross-conflicts connect the components, without enumerating arbitrary subsets.
