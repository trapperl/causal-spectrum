# Deriving and testing the averaging inequality

13 December 2026 · [Prior target and two test families](isolation_limits.md) · [Graph encoding](isolation_reduction.md) · [Checkpoint](proof_status.md#current-checkpoint)

**Result.** The three inequalities as originally stated are equivalent to constructing isolating weights in the same range. A strict inequality at the root can hide a single good vector. Below we derive a bound from local tables for the earlier exponential exchange example, give a composition rule for the probability example, and disprove a candidate universal extension for a prescribed coordinate order. The unrestricted construction remains open here.

## 1. What the root inequality buys

For a solvable instance with $N\ge1$ mask coordinates, let $\mathcal M$ be the [canonical masks of greatest dimension](hidden_support.md). We minimize $w\cdot U$ over $U\in\mathcal M$, identifying masks with their indicator vectors. Put $R=2N$ and let $T(w)$ be 1 if there are at least two minimizers, and 0 otherwise. Use any fixed coordinate order. A prefix $a$ of length $k$ specifies the first $k$ integer weights from $[R]$.

The goal was a nonnegative polynomial-time computable rational function with polynomial bit length such that

$$
B(\varnothing)<1,\qquad
\frac{1}{R}\sum_{v=1}^R B(a,v)\le B(a),\qquad
B(w)\ge T(w).
$$

Here and below the middle inequality applies only at nonterminal prefixes. Write $S=1-B$. We can replace $S$ by $\max(0,S)$, since the average of positive parts is at least the positive part of the average. Thus we can work with

$$
0\le S\le1,\qquad S(\varnothing)>0,\qquad
S(a)\le\frac1R\sum_v S(a,v),\qquad S(w)\le1-T(w).
$$

Always choose a child with largest $S$. This takes at most $NR$ evaluations. The result has $S(w)>0$, so $T(w)=0$. It says nothing yet about the identity of the winning mask.

**Converse.** Suppose we already have an algorithm computing one isolating weight vector $w^*$ in $[R]^N$. For $|a|=k$, set

$$
S(a)=\mathbf 1[a=w^*_{1:k}]\,R^{-(N-k)}.
$$

On the chosen path just one child is positive and it has $R$ times the parent value. Off the path all descendants are zero. The averaging condition holds with equality. The leaf condition follows from the choice of $w^*$. The root value $R^{-N}$ needs only $O(N\log R)$ bits to represent exactly. Hence the converse is polynomial time too. $\square$

This corrects the suggestion that the original three conditions automatically ask for a stronger construction than a single deterministic isolating vector. They are equivalent for that weight range. Requiring $S(\varnothing)\ge\epsilon$ has additional content. Repeated averaging implies that at least an $\epsilon$ fraction of all weight vectors have $S(w)>0$ and are certified good by this computation. The one-vector construction alone supplies no inverse-polynomial margin.

## 2. An explicit estimator from local tables

The construction in this section never starts with known good weights. For any sufficient event $C$ for unique minimization, the identity

$$
S(a)=\Pr[C\mid w_{1:k}=a]
$$

under uniform independent weights gives averaging equality by partitioning the remaining choices according to the next weight. The work lies in finding an event with positive mass whose conditional probabilities we can actually calculate. We only count the event $C$, which may miss many successful weight assignments.

### Overlapping blocks of options

Use the [pair construction](isolation_limits.md#1-one-instance-defeats-even-a-list-of-arbitrarily-large-exchanges). For each unordered pair $i<j$ of $m\ge3$ hidden bits there is one block of four vertex options labeled $00,01,10,11$. Options that disagree on a shared bit conflict. All maximizing masks take one option from each block consistently, and every consistent choice gives a maximum. The private edge coordinates are in every maximum, so their weights add a common constant.

The same proof works with any explicit graph of pairs covering every hidden bit if this description of the maximum masks holds. In the earlier graph encoding, minimum degree at least two of the graph of pairs suffices. Distinct words then change at least two blocks, excluding single-vertex replacements by the [graph lemma](isolation_reduction.md).

Take the weights of each block consecutively, in any order of blocks. Leave the common coordinates to the end. Let $C$ mean that each block has a unique cheapest option and the cheapest options agree on every shared bit. On $C$ these choices are jointly feasible. Any different word is strictly worse in at least one block and no better elsewhere. Thus $C$ certifies isolation.

For an untouched block the probability that one **specified** option is strictly cheapest is

$$
q=\frac{1}{R^4}\sum_{u=1}^{R}(R-u)^3
=\frac{(R-1)^2}{4R^2}.
$$

After whole blocks have been assigned, reject the event if a completed block ties or two cheapest options disagree. Otherwise let $f$ count hidden bits still unspecified by completed blocks and $h$ count untouched blocks. Then

$$
\boxed{S(a)=2^f q^h,\qquad B(a)=1-2^f q^h.}
$$

There are $2^f$ ways to extend the specified bits. Each prescribes one cheapest option in every untouched block. Those events have probability $q^h$ and are disjoint, because every still unspecified bit occurs in an untouched block. In the rejected case use $S(a)=0$.

Inside the next block, average this completed-block formula over all still missing weights of that block. At most three are missing once a proper nonempty part of the block is fixed, so at most $R^3$ cases suffice. The common coordinates do not affect $S$. This defines the function at **every** prefix, including those the algorithm never visits. All denominators can be taken to divide $R^N$, with polynomial bit length.

At the root, for $b$ blocks, $S(\varnothing)=2^m q^b>0$. Repeated averaging therefore constructs isolating weights without enumerating $2^m$ masks or their exchanges. For the complete graph $b=\binom m2$ this margin is exponentially small in $b$. The formula is exact for the sufficient event, not for the probability of unique global minimization.

**Scope check.** The pair construction was already easy to isolate directly. Its value here is that even though the exchange list must be exponential, a computable averaging function exists. The factor $2^f$ depends on every remaining bit pattern being allowed. If an arbitrary circuit restricts the words, that count can become a count of satisfying extensions. Substituting $2^f$ anyway can count an impossible choice at a leaf.

### Extension to overlapping linear constraints

Take $m$ Boolean variables and a nonempty system of linear equations modulo two, of fixed bounded arity. Make a block for each variable with its two values, and a block for each equation with one option per satisfying local tuple. Include isolated variables. Connect incompatible options across blocks and all distinct options within a block. Double every vertex into two independent copies with the same neighbors, then apply the graph encoding.

An independent set takes at most two copies per block. Consistency of the system makes this total bound attainable. Every maximum takes a doubled option per block. No single-vertex swap connects two distinct maxima. By the graph lemma these are exactly the maximum masks, apart from the common private coordinates. In particular there is one per solution of the linear system.

An option now costs the sum of two independent weights. For a block with $d$ options, let $q_d$ be the probability that one specified option is the strict minimum. By symmetry it does not depend on the specified option. It is positive and computable by enumerating at most $R^{2d}$ local weight tuples, polynomial for bounded arity. For $d=1$ take $q_1=1$.

After completing whole blocks, a local tie gives zero. Otherwise append the chosen local values as pins to the linear system. If inconsistent use zero. If consistent let $r$ be the rank of the augmented **coefficient** matrix, including the rows for the pins. Elimination gives

$$
S(a)=2^{m-r}\prod_{j\ \mathrm{untouched}}q_{d_j}.
$$

Each surviving solution specifies one distinct sequence of options in the remaining blocks. Distinct solutions differ in a variable block, and if that block were completed its value would already be pinned. This proves the formula by disjointness. As above, average over the rest of a partially completed block. This gives a polynomial-time estimator with averaging equality for all prefixes. The block structure is part of the construction. Elimination already solves these systems, so the claim concerns the inequality, not a new complexity bound for linear equations.

### Why insisting on compatible local minima would settle SAT

Replace the linear equations by the bounded fan-in [circuit blocks](isolation_reduction.md) for a circuit $F$, including the output-one requirement. Use the doubled option graph without the fallback set. Its exact-one system always has a completion, the empty independent set. When $F$ is satisfiable, its maxima are exactly the doubled choices of consistent accepting computations. Consider the event that every block has a unique cheapest doubled option and the chosen options are jointly consistent, with output one.

The exact probability of that event at the root is

$$
\#\{w:F(w)=1\}\prod_j q_{d_j}.
$$

Each accepting input determines every gate value and gives a disjoint event with that same probability. The product is positive and computable in polynomial time. Thus the exact root formula here recovers the satisfying-input count.

**Even a one-sided construction has a limitation.** Suppose a polynomially clocked procedure on every satisfiable circuit supplied a positive-root $S$ satisfying the averaging inequality and such that $S(w)>0$ at a leaf guaranteed the compatible local choices above. Follow maximum-$S$ children, read the cheapest input choices, and verify them by evaluating the circuit. This accepts every satisfiable circuit. On an unsatisfiable circuit no choice passes verification, regardless of the procedure's behavior within its time bound. This would decide SAT in deterministic polynomial time.

The conclusion uses the extra guarantee that the winning choices can be read locally. The original leaf condition only requires a unique global minimum. That minimum may have to take some expensive local options to satisfy the global constraints. The argument therefore does not rule out a different estimator for the original problem.

## 3. A composition rule for the hard probability example

The [prior SAT construction](isolation_limits.md#2-approximating-the-initial-probability-of-a-tie-already-decides-sat) has a unique fallback when the circuit is unsatisfiable. When it is satisfiable the maxima consist of an old accepting computation and independently one of two pairs in each of $t$ new gadgets. All private edge bits occur in every maximum. Here $N=11t$ and $R=22t$.

For a gadget with left weights $l_1,l_2$ and right weights $r_1,r_2$, compute

$$
s_j(a)=\Pr[l_1+l_2\ne r_1+r_2\mid a].
$$

This uses only the gadget's four weights. Enumerating at most $R^4$ local completions is polynomial. With no conditioning the pair sums have point probabilities at most $1/R$, so the probability of equality is at most $1/R$.

**When the circuit has at most one satisfying input**, set

$$
S(a)=\prod_{j=1}^t s_j(a),\qquad B(a)=1-S(a).
$$

A step changes at most one factor, so the average is exact. If all pair sums differ, a unique accepting computation, when present, has a unique best choice in every gadget. If no accepting computation exists, the fallback is already unique. Consequently $S(w)>0$ certifies isolation in both cases, without knowing which case holds. In particular

$$
S(\varnothing)\ge (1-1/R)^t\ge1-t/R=21/22.
$$

This is a large margin even though the computation never tests whether the switch is active. The zero-or-one promise here is essential to this conclusion.

**For arbitrary circuits**, suppose $S_0$ is a valid success bound for the old graph using the new weight range $[R]$, on the old coordinates. Then $S_0(a_{\rm old})\prod_j s_j(a)$ works for the augmented graph. Use a fixed order whose restriction to the old coordinates is the order of $S_0$. On averaging, only one factor can change. At a full vector, the old winner and each independent gadget winner determine the unique best extension, or the fallback was already unique. The root retains at least $21/22$ of the old margin.

The latter statement is a composition rule. It does not supply $S_0$ on general circuit instances. Omitting that factor fails when there are two accepting computations of equal minimum cost. For example give every old coordinate weight 1 and each gadget a strictly cheaper left pair. All doubled accepting computations have equal size.

## 4. Testing a general extension by fixing every possible suffix

We next try to avoid counting solutions. For a weight prefix $a$ of length $k$, group maximum masks by their identical **mask** suffix on coordinates $k+1,\ldots,N$. Call a prefix safe if in each nonempty group there is exactly one mask of least assigned cost. Future weights contribute a common constant within a group. At $k=0$ every group is a singleton, and at $k=N$ safety is the desired result.

At step $k+1$ two groups may merge, one for each value of that mask bit. In any such merge let $c_0,c_1$ be the previous least costs. A tie occurs at exactly the integer $v=c_0-c_1$ if it lies in $[R]$. From a safe parent the union of these forbidden values over all merges gives exactly the unsafe children.

Suppose every safe prefix at depth $k$ has at most $b_k<R$ unsafe children. If safety and these bounds can be computed efficiently, the following is a valid estimator.

$$
S(a)=\mathbf 1[a\text{ is safe}]\prod_{j=k}^{N-1}(1-b_j/R).
$$

At a safe node, at least $R-b_k$ children retain the remaining product, giving the required averaging inequality. At an unsafe node, nonnegativity suffices. This would avoid finding any particular winning suffix. Unfortunately, the all-suffix requirement can make every path fail.

### Counterexample for a prescribed order

Start with the $b=\binom m2$ pair blocks of section 2. Call these the primary blocks. Add a second block for each primary block. Its ten options are the four singleton and six two-element subsets of the four primary labels. We call such a subset a menu.

Make a graph with the old primary conflicts. Within each menu block make the options pairwise adjacent. Join each menu option to the primary options in its corresponding block whose labels are outside the menu. Finally replace **every** vertex by two nonadjacent copies, replacing each edge by all four cross edges. Translate the graph into the exact-one system of [section 1 of the graph proof](isolation_reduction.md).

An independent set uses at most two vertices per block. Choosing a word and its singleton menus attains the bound $4b$. Every maximum therefore selects both copies of one option per block. There are no single-vertex replacements, so the graph lemma says these choices with all private bits are exactly the maximum masks. The coordinate count $N$ is polynomial in $m$.

Order all primary vertex weights first, with menu and private coordinates afterwards. At the cut after the primary weights, **no assignment of the prefix weights is safe** for sufficiently large $m$.

Indeed, the assigned cost of a word lies between $2b$ and $2bR$. There are $2^m$ words and only polynomially many integer costs, so choose distinct equal-cost words $x,y$. Fix the mask suffix to use in each menu block precisely the set of labels of $x,y$ there. All private bits are included. Both words extend this suffix. They are the only ones. A position where $x$ and $y$ differ forces all pairs incident to that position to follow the same word once its value is chosen, determining every other position. The suffix group therefore has **exactly two tied least-cost masks**. This holds for every prefix assignment. $\square$

If the proposed bound on unsafe children held throughout, one could choose safe children from the root down to this cut, a contradiction. Even a computationally unlimited implementation cannot enforce safety at every step in this order. This also applies to any polynomial numerical weight range in place of $2N$.

Yet give weight 1 to copies of primary $00$ and menu $\{00\}$ in every block and weight 2 to all other option copies. Give private bits weight 1. The zero word with its singleton menus is uniquely cheapest. The forced ties occur in suffix groups that need never win. This disproves preservation of safety as a necessary invariant. It leaves adaptive ordering and estimators that tolerate losing groups open.

## 5. Conclusion for the universal proof

The strict root condition alone admits a circular construction. The local table formula and the gadget product give actual averaging proofs with stated scopes. The counterexample shows why a proof that preserves uniqueness for every possible continuation can be too demanding.

For unrestricted inputs we have no polynomial-time way to give positive guaranteed mass to good weight completions while discounting suffix groups that cannot win. The results do not show that such an estimator is impossible. Even a universal isolating vector would still leave the separate [zero-versus-one SAT decision problem](hidden_support.md) in the project's proposed proof of P = NP.
