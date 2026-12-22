# Can shared calculations close the gap?

[Sudoku index](README.md) · [Previous tree bound](nonlinear.md) · [Shared solver](shared.py) · [Tests](shared_checks.py) · [Results](shared_checks.log) · [Unique family](shared_family.py) · [Family checks](shared_family_checks.py) · [Run](shared_family_checks.log)

**Answer for two specific ways of reusing work.** Keeping one result per remaining set of Sudoku constraints can compress exponentially many histories. Uniqueness alone does not bound this cache by a polynomial. There are unique boards on which even a more general algebraic proof with unrestricted reuse of earlier lines requires superpolynomial size over any one field. On these same boards the project's [integer projection](arithmetic.md) followed by propagation suffices in polynomial time with polynomial-time integer normal form.

This is a proof draft about specified algorithms and proof systems. The new argument uses the previous Sudoku embedding, a three-dimensional network, two charge alphabets and a published size-degree theorem. It does not settle the complexity of finding a completion under a uniqueness promise.

## 1. What information can be forgotten?

Remove the clues and conflicting options. Each remaining candidate $x$ covers a set $M_x$ of four requirements, one each for a cell, row-digit, column-digit and box-digit. At a node store just the set $R$ of uncovered requirements. A move is available precisely when $M_x\subseteq R$. This is true by induction because every previous placement removed all its requirements and candidates are static. Two histories with the same $R$ have the very same suffix problem, including the local names of placements.

Choose any $g\in R$. For the generating polynomial of completions use

$$
F_\varnothing=1,\qquad
F_R=\sum_{x:\,g\in M_x\subseteq R} z_x F_{R\setminus M_x}.
$$

An empty sum means zero. Every completion uses exactly one term's choice for $g$. A cached value describes the suffix only. The caller reattaches its own placement. At all $z_x=1$ the recurrence gives the exact count. To get possible and forced placements, add the chosen placement to each successful child's sets and then take the union and intersection respectively across successful children. An inconsistent node reports count zero and two empty masks by convention.

[The implementation](shared.py) builds one layer for each number of placements. It takes the group with fewest options, breaking ties by group index. It visits every option, merging equal children and including failures in the accounting. With $S$ states and $E$ arcs, $1+E=S+\text{hits}$ for a completed nonempty run of the graph builder. Each state has at most $n$ children on a side-$n$ board. The graph pass costs $(S+E)\,\mathrm{poly}(n)$ including discovery, set comparisons and exact counts of at most $n^{n^2}$. Even a deterministic ordered dictionary needs only logarithmically many comparisons per lookup, with $\log S\le 4n^2$. The prototype uses Python dictionaries.

**What uniqueness does give.** Two distinct histories reaching the same node cannot have the same prefix set of placements. At their first divergence they chose mutually exclusive options of one group. If the common node has a completion, attaching it produces two different grids. Thus on a unique board *every merge is at a dead subproblem*. There is one successful path, but no bound yet on discoveries away from it. This is why counting only successful states can be misleading.

## 2. A polynomial graph with exponentially many histories

Let the box side $b\ge2$ be a power of two, $n=b^2$. Write a row as $(a,i)$ and a column as $(c,j)$, with band $a$ and stack $c$. Fill the cell with the pair $(i\oplus c,a\oplus j)$ using bitwise XOR. In a row, column or box the two free coordinates determine the symbol bijectively.

For each band $a$ and each even $u<b$, erase the four cells with $i,c\in\{u,u+1\}$ and $j=a$. Each affected row, column and box loses exactly two symbols, the pairs $(0,0),(1,0)$. Each rectangle has two alternating fillings and shares no affected requirements with other rectangles. There are $r=n/2$ independent choices, hence $2^r$ completions.

The integer pass cannot remove any of these options since each occurs in a completion. The solver opens one rectangle, then forced moves finish it before the next. The two ways to finish first meet after the fourth placement. There is one starting state, six distinct intermediate states and one shared end per rectangle, with consecutive endpoints identified. Total states are $1+7r$ and peak layer size is two. The [implementation check](shared_checks.log) reaches $2^{128}$ completions in 897 states on side 256. This is a many-solution illustration of reuse.

## 3. A unique family that separates two methods

Use the [previous exact-one to Sudoku construction](uniqueness.md), sections 3–4, with these changes. These are still ordinary square-box Sudoku boards.

**Network.** Take the periodic $m\times m\times m$ grid for $m\ge3$. Replace each site by a directed triangle with ports numbered 0, 1 and 2. Port $j$ also sends an edge one step along axis $j$ to the same port at the next site. Each of the $3m^3$ vertices has two incoming and two outgoing edges. Put charge one at a single vertex and zero elsewhere. The code also allows $m=2$ with oppositely directed edges for the small implementation check.

**Switches.** Add a single exact-one group $(O,G_2,G_3)$. For each $q=2,3$ use an independent copy of the switched network with flag $G_q$. Each edge has a value in $\mathbb Z/q$ when active. The outgoing sum minus incoming sum at vertex $v$ must equal $b_v$, its charge. The positive exact-one implementation uses a dummy complementary to the flag, a choice of dummy or one of the $q^3$ legal tuples at each vertex, and one shared complement for each edge-value pair. At either end the complement plus the tuple indicators using that value must sum to one.

Summing charges rules out either active copy. With both off, all dummies and edge complements are one and all tuples are zero, giving a unique assignment with $O=1$. The earlier wiring, palette and Latin-strip construction extends it uniquely to Sudoku. Select as the **wrong assumption** that the source edge for $O$ uses its false color. That digit remains locally available. It violates the unique completion.

**Size.** Both alphabets are fixed. Total occurrences, including switch fan-out, are $O(m^3)$. The wiring uses $O(m^3)$ vertices and holes with constant maximum palette size. The padded box side is $O(m^3)$, so the explicit grid has $O(m^{12})$ cells. After substituting clues and discarding candidates directly conflicting with them, each hole has constantly many candidates. Every nontrivial group has constant width, since row and column missing sets are bounded by the palettes and the strip's box groups repeat column groups. The remaining exact-one CNF has $N=O(m^3)$ Boolean variables. Use an at-least-one clause and pair exclusions per group and a unit clause for the wrong assumption.

**Positive result.** Weight the tuple marginals on each edge by their values and add the signed vertex equations modulo $q$. They cancel in pairs and give $G_q=0\bmod q$ for every integral solution. The projection for each $G_q$ has period exactly $q$. For a witness at $q$, take one legal tuple per vertex and all $q$ common shifts of its four entries. Balance preserves the charge, and every edge value occurs once at either end. Give the selected tuples weight one, the dummies weight $1-q$ and the edge complements zero. Leave the other copy off and set $O=1-q$. This extends through the wiring by the affine combinations in [the integer proof](arithmetic.md), section 2. The true solution supplies the zero endpoint. For $O$ the two differences are 2 and 3, so its individual period is one.

Projection therefore fixes both active flags at zero simultaneously even though it cannot immediately decide $O$. Single choices force $O$, the dummies, then all tuples and edge complements. The same two-choice paths and splitters as in the earlier construction propagate the flags and all source values. With the true port known at each group its slack and tether colors are forced from the ends. This solves the entire family with polynomial work using a polynomial-bit-complexity integer normal form. The sparse Euclidean implementation has no proved intermediate-bit bound.

In the [compressed run](shared_family_checks.log) the solver received only the holes and unordered missing-symbol sets with row, column and symbol names independently permuted. It detected periods 2 and 3 on the active flags and no direct move on the off flag, then filled all 115,446 holes. The harness checked the answer against the construction. No dense padded grid was materialized.

## 4. Lower bound even when every algebraic line can be reused

We use **polynomial calculus resolution** (PCR) for the reduced CNF just described. Each literal has a variable for its falsity, opposite literals sum to one, and variables are Boolean. Each clause contributes the equation that the product of its literal-falsity variables is zero. Proofs take linear combinations and multiply by individual variables, ending in $1=0$. Any earlier line can be reused arbitrarily. Size counts monomial occurrences in expanded lines, counting each line once irrespective of its number of uses. Degree is the maximum total degree on any line.

**Claim.** On the wrong assumption from section 3, over *any one field* the minimum PCR degree is $\Omega(m^2)$ and size is $\exp(\Omega(m))$. The field may be selected separately for each board. A proof mixing different characteristics is outside the model.

### 4.1 A connected region after small deletions

Deleting fewer than $m^2/6$ whole sites from the base grid leaves a component containing more than half of all original sites. Take independent uniform endpoints and go from one to the other by advancing cyclically along each coordinate in turn. For each of the three segments the two unchanged coordinates are a uniform pair, so it meets a deleted site with probability at most the number deleted divided by $m^2$. By the union bound the whole path avoids deletion with probability greater than one half. The probability of two endpoints lying in the same surviving component is the sum of squared component fractions. This is at most the largest fraction. The claim follows. Each intact site is connected through its triangle, so the region also lifts to the network. After more deletions, as long as this bound holds, the new majority region lies inside the old one.

### 4.2 A map of the low-degree lines

Choose $q$ from 2 and 3 different from the field characteristic, extending scalars if necessary to contain a primitive $q$th root $\omega$. A proof over the original field remains valid over the extension. Force $G_q=1$, the other flag and $O$ zero. Use arbitrary edge labels $x\in(\mathbb Z/q)^E$ in that active network, with no simultaneous charge-satisfaction assumption.

Substitute Boolean functions of these labels for the placement indicators. As in [the locality proof](uniqueness.md), section 4.4, a tuple tests agreement on the four incident edges, a complement tests a single edge, and the inactive copy is constant. Propagate those bits through the deterministic wiring. At a group with no valid unique true port, use the first port's slack coloring by convention. Every edge still has a color in both endpoint palettes. Map each PCR variable to the corresponding literal's falsity. Each is a function of at most one vertex star. Each substituted clause product is zero identically or depends on one star and vanishes when that vertex satisfies its charge equation. In particular the wrong assumption holds under the substitution. Boolean and complementary axioms vanish identically.

Use the characters $\chi_f(x)=\omega^{f\cdot x}$ indexed by edge vectors over $\mathbb Z/q$. They form a basis by character orthogonality because $q$ is invertible in the field. A label is covered by a set of sites if every edge on its support has an endpoint at one of them. A degree-$d$ line expands in characters individually covered by at most $d$ sites. A single star is covered by its site.

Take $d$ with $3d<m^2/6$. Group these short labels modulo gradients $\delta p$, where $(\delta p)_{uv}=p_u-p_v$. For $f-g=\delta p$ choose covers of $f,g$ and delete their union. The potential is constant throughout the lifted majority component since its gradient vanishes on all remaining internal edges. Normalize that constant to zero. The potential is unique up to a constant on the original connected graph, and any two majority regions intersect. Thus the normalization is independent of covers. For three labels in the same class delete all three covers together. The common majority region lies in all three pairwise majority regions, so normalized potentials add exactly.

Give each class a separate formal basis vector and send one representative to it. Extend linearly by the consistent ratios

$$
R(\chi_f)=\omega^{p\cdot b}R(\chi_g),\qquad f-g=\delta p.
$$

Here $b$ is the vertex charge vector. In particular $R(1)\ne0$.

For a star function $H$ vanishing when the local divergence $D_v=b_v$, divide pointwise off that zero set to write

$$
H=J(\omega^{D_v-b_v}-1)
$$

with $J$ supported on the same star in the sense of variable dependence. Each character in $J$ shifts by $\delta e_v$ upon multiplication by $\omega^{D_v}$. The unit potential $e_v$ is already normalized by deleting the vertex's site. The resulting factor $\omega^{b_v}$ cancels the constant phase, hence $R(H)=0$. This handles the input equations.

For a multiplication step from a line of degree at most $d-1$, expand the multiplying variable into single-star characters. For each such character, all old labels shift by the same label and can be covered by adding at most one site. Differences, classes up to translation and normalized potentials are preserved. Indeed the majority region for the enlarged covers lies inside the previous one. Thus all previous cancellations persist. Addition is linear. Induction sends every line of a degree-$d$ proof to zero, contradicting $R(1)\ne0$. This gives the claimed degree bound as $m$ grows.

### 4.3 From degree to shared proof size

The size-degree theorem of [Impagliazzo, Pudlák and Sgall (1999)](https://doi.org/10.1007/s000370050024), in the PCR formulation stated by [Lagarde, Nordström, Sokolov and Swernofsky (2020), pp. 1–2](https://jakobnordstrom.se/docs/publications/TradeoffsSizeDegreePC_ITCS20.pdf), gives a refutation of degree at most $k+O(\sqrt{N\log S})$ if a width-$k$ CNF on $N$ variables has a PCR refutation of size $S$. Here $k=O(1)$ and $N=O(m^3)$ after clue substitution. Consequently

$$
\log S=\Omega((m^2)^2/m^3)=\Omega(m).
$$

This is superpolynomial even in the explicit padded input size. Using three dimensions matters. The same calculation with a degree bound linear in $m$ on a two-dimensional torus with order $m^2$ variables would only give a constant lower bound on the logarithm. The two active modes ensure there is always a charge alphabet of characteristic different from the chosen proof field.

## 5. Why this applies to the exact cache in section 1

Consider a complete graph of the recurrence after only the clue restrictions, with arbitrary group choices. Delete every arc using the **true** placement at the off-switch cell. Under the wrong assumption that placement is forbidden by pair exclusion. Its cell has only two candidates. Retain the reachable graph. It has no accepting path, because the original unique completion needs the deleted placement. Every surviving state still branches on all allowed internal options of its chosen group. If the only option was deleted, this is now a dead end.

Here is a short resolution proof per state if the graph is small. Work with the allowed candidates, removing the forbidden one from input clauses by resolution against its derived negative unit. Let $B_R$ be the disjunction of candidates whose four requirements meet both $R$ and its complement in the root set. We prove $B_R$ as a clause by processing states backwards.

* The chosen group $g$ gives a clause of boundary candidates and internal candidates $x$ with $g\in M_x\subseteq R$. If there are no internal choices, this clause already implies $B_R$.
* For each internal $x$, use the child's clause $B_{R\setminus M_x}$. Every literal there outside $B_R$ covers a requirement in $M_x$ and one still inside the child, so it conflicts with $x$. Resolve each such literal away using the corresponding pair exclusion to obtain a subclause of $B_R\vee\neg x$.
* Resolve away the internal options from the chosen group clause. This yields $B_R$ or a stronger subclause. Weakening to the stated clauses is harmless, or one can keep the stronger clauses and skip unnecessary resolutions.

The root boundary is empty. Each state uses polynomially many resolution steps and can reuse every child proof. Resolution is simulated by PCR with polynomial overhead ([Lagarde et al., section 2.1](https://jakobnordstrom.se/docs/publications/TradeoffsSizeDegreePC_ITCS20.pdf)). The section 4 lower bound therefore forces $\exp(\Omega(m))$ distinct states in this complete graph, even with the best adaptive choice of which remaining requirement to process. If every state has one cached record, this is a lower bound on distinct records, including dead ends.

This argument covers the plain recurrence in a completed run with projection disabled. It does not cover a solver stopping at its first witness, using arbitrary stronger side calculations, storing compact arithmetic circuits instead of expanded PCR lines, or identifying different residuals by transformations beyond equality of $R$. In particular section 3 explains how to bypass this lower bound on these boards.

## 6. Reproduction and next question

Run these commands from the parent research folder with assertions enabled.

~~~sh
python -m sudoku.shared_checks
python -m sudoku.shared_family_checks
~~~

For an ordinary flat grid of integers use the following interface.

~~~python
from sudoku.shared import solve
from sudoku.sudoku import read
from sudoku.sudoku_checks import EXAMPLES

grid = tuple(map(int, EXAMPLES[2]))
report = solve(grid, project=True, limit=100000)
print(report.states, report.hits)
if report.answer is None:
    print("State limit reached")
elif report.answer.count == 1:
    print(read(9, report.answer.forced))
else:
    print(report.answer.count, "completions")
~~~

The limit caps distinct graph states. It does not cap preprocessing time or memory per state. The optional integer pass runs once at the root before compilation. The family check uses the existing compressed integer solver to avoid scanning the padding. It does not attempt to construct the exponentially large graph. The browser game is unchanged.

**Next question.** How much can the solver learn by applying integer projection to products as well as individual indicators? One precise approach is to multiply each exact-one equation by candidate indicators, identify equal Boolean monomials across all equations, and compute the integer projections in the joint system. A useful next theorem would bound which nonlinear deductions this captures simultaneously, including which remain invisible after projection. The one-field lower bound above does not answer that question.
