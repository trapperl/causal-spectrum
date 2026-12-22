# When do shared probabilities determine a completed grid?

[Decision boundary](shared_hardness.md) · [Code](global_pairs.py) · [Checks](global_pairs_checks.log) · [Development boards](global_pairs_panel.log) · [Checkpoint](proof_status.md#current-checkpoint)

The [pinned vector test](pinned_vectors.md) allowed different pins to choose incompatible unpinned pair statistics. Here every placement has one probability, every pair has one joint probability and conditionals use the same underlying tables. We can enforce agreement at every fixed order in polynomial time. There is still a gap between agreement and an actual distribution on solutions.

## 1. One shared linear system

Number the Boolean candidates $X_1,\ldots,X_n$ and add $X_0=1$. Use one symmetric nonnegative matrix $M$ intended to equal $\mathbb E[XX^\top]$. For every exact-one group $G$ impose

$$M_{00}=1,\qquad M_{ii}=M_{0i},\qquad
\sum_{i\in G} M_{ij}=M_{0j}\quad(0\le j\le n).$$

Columns include every other placement. Thus conditioning on $X_i=1$ gives $M_{ij}/M_{0i}$, and conditioning on $X_i=0$ uses $(M_{0j}-M_{ij})/(1-M_{0i})$, whenever the denominator is positive. All four cells of a pair are nonnegative. Indeed $1-X_i$ is represented by the sum of the other positions in any group containing $i$, and the identities apply in both coordinates. Count positions with multiplicity. Every variable must occur.

For any fixed order $t$, use one nonnegative table per scope of at most $t$ bits, normalize and equate all one-coordinate projections. Forbid tuples violating any included rule and impose the linear rule identities times events whenever all required moments fit. This is a polynomial-size rational linear program for fixed $t$ and therefore decidable in polynomial time by [rational LP](https://pages.cs.wisc.edu/~cs787-1/AspvallStone.pdf). A supplied rational moment matrix can also be checked for PSD by exact elimination. This is a verification claim only for PSD.

The implementation proposes a pair table using SciPy HiGHS after adding zeros from [pair support](partners.py). For $Ax=b,x\ge0$ it minimizes $t$ with $Ax+bt=b,x,t\ge0$. A rational replay of $Ax=b$ certifies a table. A rational $y$ with $A^\top y\le0$ and $b^\top y>0$ certifies infeasibility. Failure to verify a proposal gives unknown. The practical implementation has caps and uses a floating-point proposal. It carries no worst-case LP runtime claim.

**A selection trap.** Every completed grid gives a feasible integral point. A fractional extreme point of any convex relaxation containing all such points cannot be their mixture. The same holds for a fractional point isolated by setting its zero entries to zero in this LP, which can be tested by linear algebra. So a fractional vertex is already a bad choice for reconstruction, even on a satisfiable puzzle. Rejecting a table alone does not reject the board.

## 2. A polynomial sufficient condition for global consistency

**Reconstruction theorem.** Given a rational pair matrix and exact-one groups, the procedure below either proves this matrix impossible, recovers its unique joint distribution, or returns unknown. Whenever the indicated spans cover at every nontrivial recursive node, it decides extension. It uses polynomial bit time and at most $2\operatorname{rank}(M)-1$ nodes on a valid nonzero root. There is no promise all instances have these spans.

Work with unnormalized masses. Check the identities with total mass $m=M_{00}>0$, symmetry, the four nonnegative pair cells and PSD. In a Gram representation a positive literal has vector $v_j$ and its complement $v_0-v_j$. Try each nonconstant bit $i$. Put a nonconstant literal $Y$ on side $b$ if

$$\Pr(X_i=b,Y=1)=\Pr(Y=1).$$

Here probabilities can equally be submasses. The test uses only the pair matrix. Each side includes its own pivot literal. Let $H_b$ be the span of that side's vectors.

1. Nonorthogonal sides prove impossibility. In any realizing distribution the vectors can be represented by functions in $L^2$, and functions supported on disjoint events are orthogonal.
2. If the two orthogonal spans cover the whole Gram space, project onto each and take the two Gram matrices. Otherwise try a different pivot. If none works, abstain at this node.
3. These child matrices are **forced** in any realization. In the function representation write each coordinate as a sum of its two projected parts. Each part vanishes off its side. Multiplying by the side indicator therefore gives exactly that projection. So the child entries are the moments restricted to $X_i=b$, including the mass. This argument does not require knowing the distribution.
4. Recurse. A rank-one matrix with the diagonal identities forces all bits to be deterministic, since $M_{0j}^2=mM_{0j}$. The group equations validate that assignment. Combine successful children by adding their weighted atoms. Replay the root matrix exactly. A forced invalid child rules out the table. A stalled child leaves the result unknown unless a contradiction was found elsewhere.

Each split gives two positive ranks summing to the parent rank. Thus the number of leaves is at most the root rank and there is no exponential search over successful pivots. Every recovered atom and its mass were forced, proving uniqueness as well as existence. With explicit literal coordinates one can often read off each restricted row directly. For the remaining cases the code projects by successive rational Gram elimination.

**Bit bound.** Let $d=(n+1)(n+2)/2$ and let $D$ be a common denominator of the input. As in the [certificate argument](shared_hardness.md#statement), if a realization exists, some realization has a single common denominator at most $D d!$. Every forced submass is a sum of its weights, so its reduced denominator cannot exceed this bound. Reject beyond a conservative bit-length version of the bound. Within one projection the residual Gram entries are Schur complements on independent literals, hence ratios of minors of a matrix of polynomial bit size. Each node therefore uses polynomial bit time, even on unrealizable inputs.

## 3. A reproducible obstruction

Put a bit on each edge of a cubic graph and prescribe the parity of the three incident bits at each vertex. Give just one vertex odd parity. Summing all the equations modulo two gives $0=1$ since every edge occurs twice.

At each vertex use four flags for the allowed words. At each edge use two value flags summing to one with a false constant. For each incidence and value, the two word flags using that value and the opposite edge flag form an exact-one triple. These imply a unique selected word agreeing with every edge. Force constants with $E(F,F,T)$.

Assign each word flag to its vertex and each edge flag to a fixed endpoint. For any scope of at most three flags sample the incident bits of their owner vertices uniformly subject just to those vertices' parities. Each observed vertex has at least one edge to an unobserved vertex. When adding observed vertices, each new vertex has such a free edge, giving a constant extension count. This proves agreement even when marginalizing across different owners. The program checks every table projection and every triple constraint. It also independently checks the whole pair matrix by exact PSD elimination.

| Graph | Total parity | Source tables through triples, including empty | Pair rank | Strip blanks | Completions | Reconstruction |
|---|---|---:|---:|---:|---:|---|
| Four-clique | Even | 4,526 | 7 | 1,942 | 8 | Unknown |
| Four-clique | Odd | 4,526 | 7 | 1,942 | 0 | Inconsistent table |
| Petersen | Odd | 62,269 | 16 | 4,774 | 0 | Unknown |

The program enumerates all $2^{15}$ edge assignments on the Petersen graph. The Sudoku check is compressed. It compiles the actual strip, recovers the signed aliases of all 9,700 candidate indicators from binary groups and checks all original equations against all source columns. Every Sudoku scope through triples is the pushforward of one of the 62,269 tables on 72 source bits. Signed copies preserve PSD by linear transformation. We never enumerate triples of 9,700 candidates or materialize the full square board. The [strip theorem](strip_theorem.md) gives the completion correspondence.

The parity contradiction itself is easy for modular elimination. Its purpose is to disprove the implication from shared tables plus PSD to a solution. The [separate masking argument](shared_hardness.md) handles arbitrary fixed widths and includes the signed integer follow-up.

## 4. Replay

From the parent directory with Python 3.10+ and SciPy with HiGHS available, run

~~~sh
python -m sudoku.global_pairs_checks
python -m sudoku.global_pairs_panel
python -m sudoku.masked_checks
~~~

Of 200 seeded, realizable laws the extractor recovered 108 and abstained on 92, with no false rejection. It recovered a 32-atom threshold law on 31 variables. The seven archived development grids yielded four completions by singles, two through the shared table and one unknown under the default 30-second LP budget. A separate 150-second retry on board 3 also returned unknown. The wrapper also caps side length at 25 and live candidates at 340. Timing and LP point selection can change these results. The panel exercises correctness on concrete inputs and gives no general complexity bound.

## 5. What is still needed

[The reduction](shared_hardness.md) specifies one table per SAT instance whose global realizability is equivalent to the answer. It avoids asking an algorithm to find a good table first. It also shows a limitation of this particular extraction theorem. Two different satisfying assignments induce the same prescribed moments but have disjoint sets of encodings. Unique recovery is then impossible. A general decision method must tolerate ambiguity. For example, on a satisfiable instance it could select one solution while discarding some of the prescribed numerical statistics, provided its decisions preserve at least one witness. That preservation, its discovery cost and the bound on total work would all need proof.
