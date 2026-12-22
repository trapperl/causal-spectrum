# Passing equations between representations without listing every solution

[Path compressor](path_laws.py) · [Integer learner](invent_integer.py) · [Tests](path_law_checks.py) · [Output](path_law_checks.log) · [Sudoku application](census.md)

**Proof draft.** The project previously [learned shared products and modular equations](invention.md) from explicit tables. It also [reused equal subproblems](shared.md), and [passed counts to modular elimination](moments.md). Here is a way for those methods to share information. When an implicit table is represented by paths through a layered graph, we can select a small list of its actual rows that preserves **every additive equation and congruence**, for all moduli at once. Which rows to select depends only on the graph.

The size bound is relative to the graph. A polynomial-size graph for every Sudoku would require a separate proof. The theorem does not require that the graph encode only genuine solutions. If it describes a necessary test, the learned equations hold for every solution passing through that test, but may miss other facts.

## 1. Representative paths

Consider a finite graph with layers $0,\ldots,n$. Edges advance one layer and carry labels. A complete path chooses one label per step. Trim edges and vertices that occur on no complete path. An empty language can be detected by reachability. Assume $n>0$ and at least one path. Several initial and final vertices are allowed.

Choose any one prefix $P_v$ to each remaining vertex and any one suffix $Q_v$ from it. Keep the following complete paths.

* For every edge $e:u\to v$, keep $P_u e Q_v$.
* For every internal vertex $v$, keep $P_v Q_v$.

This gives at most $|E|+|V_{\rm internal}|$ rows before deduplication. Two reachability passes and polynomial work to write the rows suffice. No trial modulus or generating law enters the construction.

**Theorem.** For a path $W$, let $F(W)$ be a sum of arbitrary integer vector contributions from its individual edges, plus any fixed vector. This includes one indicator for each position and label, with an optional constant coordinate. For any complete path $W$,

$$
F(W)=\sum_{e:u\to v\ \mathrm{in}\ W}F(P_u e Q_v)
-\sum_{v\ \mathrm{internal\ in}\ W}F(P_v Q_v).
$$

Each auxiliary prefix and suffix cancels once at the corresponding internal vertex. Only the original edges remain. There are $n$ positive terms and $n-1$ negative terms, preserving the constant. Thus the selected rows and the full set generate exactly the same **integer affine hull**, the set of signed integer combinations whose coefficients sum to one. The reverse inclusion holds because every representative is an actual path.

Consequently an identity of the form

$$
c+\sum_i f_i(\text{label at }i)=0
$$

holds everywhere if and only if it holds on the representatives. The same proof works modulo **any** positive integer, including composite moduli. Using indicators for the individual labels allows an arbitrary function at each position. For a union of graphs, combine their representative lists. Keep distinct labels of a position separate. A graph edge may also emit an already computed product feature, but products between arbitrary distant choices are not automatically additive.

This is stronger than choosing rows that span over the rationals. For example, the possible scalar values 0, 2 and 3 span the same rational affine space as 0 and 2. Keeping only the latter would invent an incorrect parity condition. The integer coefficients in the path identity rule that out. Negative coefficients mean that the method need not preserve inequalities, the convex hull, counts of paths or the set of accepted strings.

### A more general form of the identity

The same reasoning applies to a finite acyclic system of reusable expressions. Each state chooses a production contributing an integer vector and an ordered list of child states, possibly empty. The value is the sum of the contributions in a derivation tree. Repeated occurrences of a state must be free to choose independently. Remove unreachable or unproductive productions.

Choose one default derivation at every state and a context from the root to one occurrence of that state, with all side branches fixed. For each production compare the two complete derivations obtained in its context by using that production with default children or by using the default derivation. The difference in values is the production contribution plus the child default values minus the state's default value. Summing these differences over an arbitrary derivation tree cancels all internal defaults. Adding the root default yields the desired value. Each difference uses one positive and one negative coefficient.

Thus at most one root example and two complete examples per production suffice for all such additive laws. In a shared representation their values can be computed by acyclic evaluation, even if printing the derivations would be costly. This corollary is a mathematical observation. The supplied code implements the layered path case. With synchronized choices between repeated occurrences the replacement argument needs a new justification.

## 2. Using the existing tools

[The count solver](census.py) builds a graph of attainable partial totals. An edge records the total chosen for one column. Its local test discards impossible labels by forward and backward reachability. The optional exchange function then proceeds as follows.

1. Keep the path representatives for each factor and merge lists across alternative totals.
2. Use [the earlier integer learner](invent_integer.py) on those lists. Each column has shared indicator variables for every possible label except a reference label. A learned congruence becomes an equality with an auxiliary integer multiple of its modulus.
3. Combine the equations and test each possible label by pinning **all** its indicators. An inconsistent integer system excludes the label. Repeat the count and integer tests until nothing changes.

By section 1, the learner has the same integer row lattice with a leading one as it would from listing every locally accepted label sequence. The use of negative coefficients is valid here because the learner only extracts equality and congruence tests. The procedure never passes the representative list to a solver that assumes only those assignments are possible.

Every productive iteration loses at least one label. The number of iterations and the number of stored representatives are polynomial in the explicit graph and label data. The project's exact Python integer elimination can experience coefficient growth. No bit-complexity claim about that particular implementation is needed for the representative bound.

### Finite checks

The [tests](path_law_checks.py) enumerate all accepted words of 180 small random layered graphs and check the learned laws. For the larger controls the generator uses an accumulator of the number of ones modulo $m$, accepting remainder zero. It supplies the paths' labels to the learner without naming the modulus. Accepted word counts are calculated separately by summing binomial coefficients.

| 80 binary choices | Accepted strings | Distinct representatives | Recovered equation |
|---|---:|---:|---|
| First control | 604,462,909,807,314,587,353,088 | 158 | Sum zero modulo 2 |
| Second control | 402,975,273,204,876,391,568,725 | 233 | Sum zero modulo 3 |
| Third control | 241,785,184,867,484,394,069,286 | 377 | Sum zero modulo 5 |

These controls test compression and recovery. The graph construction already encodes the law. These numbers are **not** counts of Sudoku completions.

## 3. What exchange can and cannot guarantee

The [seven-column classification](census.md) gives a direct way to test the method. Give a block three fixed full columns and one column of total one. Restrict its other three columns to totals zero or seven, regarded as bits. The only allowed pattern has exactly one of the three bits on. A fixed empty column instead of one port gives the binary exactly-one relation. All these tests below use **count domains**. They have not been compiled into separate Sudoku grids.

Three binary factors on the edges of a triangle leave both values at every vertex under local support. Integer exchange rejects them since the sum of the three equations would give twice an integer equal to three. Add the same third port $x$ to every edge. The transformed system is feasible and still locally ambiguous. Now $2(a+b+c)=3(1-x)$, forcing $x=1$ on the Boolean domain and the other ports to zero. The checker verifies both outcomes.

**Counterexample to universal progress by this exchange.** Introduce a shared bit $o$ for off. At four vertices require $r_i+g_i+b_i+o=1$. Split this into three allowed factors using

$$
r_i+g_i+p_i=1,\qquad p_i+n_i=1,\qquad n_i+b_i+o=1.
$$

For each pair of vertices and each color $c$, impose $c_i+c_j+s_{ijc}=1$ with a private slack. There are 30 factors. If $o=0$, four vertices must use distinct colors from three possibilities. Hence $o=1$, all colors are off and all auxiliaries are uniquely determined.

Nevertheless every local port value has support. The full integer affine hull of a single exactly-one relation on two or three bits is simply its sum equation, since its unit vectors generate every integer point of sum one. With $o=0$ choose one color at each vertex independently, allowing collisions. Define the auxiliaries and slacks by the equations, accepting negative slacks in this integer relaxation. Any desired individual color or split bit can take either value. To realize either Boolean value of a particular slack, use its color at exactly one or neither of its endpoints. The true off assignment supplies the other value of $o$. Therefore every single-label projection survives and exchange is at a fixed point despite the unique Boolean port assignment. This is uniqueness of the port values, not necessarily of the switch patterns inside the partially occupied columns.

**Even a separate nonnegative test can stall.** On this count network the convex hull of each allowed port relation is the nonnegative simplex of sum one. Equating shared label probabilities between factors gives the same equations over nonnegative rationals. Start with the off assignment. For a different witness set off to zero, fix any one vertex to any color, and at each other vertex give the two remaining colors one half each. Use the same formulas to compute all auxiliaries. Each pair now uses at most one unit of any color. Checking these thirteen witnesses gives both zero and one for each of the 39 Boolean ports. Thus even adding these independent single-label feasibility tests makes no deletion. This does not address stronger methods that require the signed and fractional witnesses to share support, or that feed back additional consequences inside each trial.

For a general layered graph, nonnegative unit flow from start to finish, summed by edge label, preserves the full convex hull of the path labels. Every path supplies such a flow. Conversely repeatedly follow a positive path, subtract its minimum flow and remove at least one edge. Acyclicity and conservation ensure this decomposes the flow into a convex combination of paths. Thus preserving all linear inequalities within each factor is already possible with a small extended representation. The example above pinpoints the difficulty in **combining** the factors.

For each color the six pair exclusions imply a Boolean capacity of one across all four vertices. Adding those three joint bounds immediately forces the off setting. A useful next question is when one can discover the needed larger groups from the overlapping factors without enumerating arbitrary subsets.

Run from the parent research directory with assertions enabled.

~~~sh
python -S -m sudoku.path_law_checks
~~~
