# Can we remove randomness from maximum-description isolation?

13 December 2026 · [Exchange theorem](maximum_isolation.md) · [Graph identity and circuit encoding](isolation_reduction.md) · [Research checkpoint](proof_status.md#current-checkpoint)

We want one input-dependent integer score of polynomial numerical range with a unique minimum among the maximum-dimensional canonical masks. Two natural ways to extend the earlier proof give precise obstructions. The second concerns the probability under the original random weights on Boolean exact-one coordinates. Transferring the probability claim to a different encoding would require a separate argument.

## 1. One instance defeats even a list of arbitrarily large exchanges

For $m\ge3$, take one block for every pair $i<j$ of $m$ Boolean input positions. Give the block four options, the possible values $00,01,10,11$ at those two positions. Make a graph whose vertices are options. Join different options of the same block and any two options disagreeing on a shared position. The graph has $4\binom m2$ vertices and $O(m^3)$ edges.

Use one bit per graph vertex and one private bit per edge, with the exact-one equation $E(x_u,x_v,z_{uv})$ for each edge. By [the graph lemma](isolation_reduction.md), the maximum dimension is the maximum independent set size. Whenever no two maximum independent sets differ by just one vertex replacement, the maximum masks consist precisely of all private bits together with the vertex bits of one maximum independent set.

Here an independent set has at most one option per block. Every word $x\in\{0,1\}^m$ meets this bound in every block. Conversely a full choice must give a consistent value to every position and so comes from one word. Changing one or more bits changes at least $m-1$ blocks. Thus the lemma applies. The maximizing masks $U_x$ are in bijection with all $2^m$ words, have equal cardinalities and each has dimension $\binom m2$.

**Lemma.** For any two distinct words $x,y$, the only maximum masks contained in $U_x\cup U_y$ are $U_x$ and $U_y$.

**Proof.** Choose a position $i$ with $x_i\ne y_i$. A third word using only options of $x$ or $y$ must choose either $x_i$ or $y_i$. If it chooses $x_i$, every block containing $i$ must take the option of $x$. These blocks determine every other input position. The word is $x$. The other case gives $y$. $\square$

Three consequences follow.

1. **Every pair can be the only two minimum-score maxima.** Give weight 1 to the coordinates of the union and 2 elsewhere. Equal cardinality and the lemma prove the claim. One cannot discard pairs merely because they could never tie at the minimum under small weights.
2. **No proper exchange is possible between two distinct maxima.** The [component exchange lemma](maximum_isolation.md) produces maximum masks contained in their union. A swap changing some but not all differing bits would create a third such maximum. Hence every component swap that changes support exchanges the entire difference. This also rules out finer swaps satisfying the same containment and optimality requirements.
3. **The list of changes must be exponential.** Even just the pairs $U_{0^m},U_y$ require $2^m-1$ distinct changes up to sign. Each full difference from the fixed first mask determines the other mask, and opposite nonzero signs cannot both arise relative to a fixed binary vector. Moreover, making every such exchange nonzero for *all* pairs forces all $2^m$ scores to be different. The system size is polynomial in $m$.

The containment argument also applies to the [three-symbol strip image](strip_theorem.md). The [bijection on maximum masks](isolation_reduction.md) and the true placements of the source edges recover the same containment for vertex options. Thus the exchange-list obstruction transfers. The weight assignments given here are stated in the original Boolean coordinates.

**Yet isolation on this example is easy.** Give every private bit weight 1. Give a block option $(a,b)$ weight $1+a+b$. Then

$$
W(U_x)=|E(G)|+\binom m2+(m-1)\sum_{i=1}^m x_i .
$$

The sole minimum is $0^m$. There are only $m+1$ score levels on the maxima. Many ties above the minimum survive. This disproves the necessity of the exchange-list hypothesis, even when the list may depend on the entire input.

## 2. Approximating the initial probability of a tie already decides SAT

Let $N$ be the number of Boolean mask coordinates. Choose all their weights independently and uniformly in $\{1,\ldots,2N\}$. Define $p(I)$ as the probability that **two or more maximum-dimensional canonical masks attain the least score among those masks**. The [random isolation argument](hidden_support.md) gives $p(I)\le 1/2$ on solvable systems.

**Theorem.** A deterministic polynomial-time algorithm estimating $p(I)$ to additive error at most $1/100$ on every solvable positive exact-one system would imply P = NP. This holds with a supplied completion common to all maximum masks.

**Proof.** Start with the [doubled circuit graph](isolation_reduction.md) for any Boolean circuit $F$. Recall its construction. Each input, gate and output requirement gives a block, with a vertex per legal local assignment. Conflict edges forbid incompatible choices and two choices in one block. Double each vertex into two nonadjacent copies with identical neighbors. Add an independent fallback set $B$ of size $2K-1$, where $K$ counts the blocks, adjacent to every option copy. The option side can achieve $2K$ vertices precisely when $F$ is satisfiable. Otherwise it has at most $2K-2$. Hence the old maximum sets are either just $B$ or all doubled accepting computations, with no single-vertex replacements between distinct maxima.

Write $t=|V_0|+|E_0|$ for the number of coordinates in the old graph encoding. Choose a vertex $b\in B$. Attach $t$ separate gadgets. Each gadget has two pairs of new vertices $L_j,R_j$. Add all four edges between the pairs and both edges from $b$ to $R_j$. No other edges are added.

Every old independent set extends by taking every left pair. A gadget contributes at most two vertices. Thus every maximum restricts to an old maximum and takes a whole pair in each gadget.

* If $F$ is unsatisfiable, the old maximum contains $b$. Every gadget must take its left pair. The maximum is unique.
* If $F$ is satisfiable, no old maximum contains $b$. Whichever accepting computation is chosen, every gadget independently permits either pair.

Two distinct maxima still cannot differ by one vertex replacement. Each gadget change replaces two vertices, and changes of old maxima already had this property. Consequently all maximum masks have the graph lemma's form. All private bits occur in every maximum mask and add the same score. The empty independent set gives a completion common to all these masks.

There are four new vertices and six new edges per gadget. Thus $N=11t$ and each weight is uniform on $1,\ldots,R$ with $R=2N=22t$.

In the unsatisfiable case $p(I)=0$. In the satisfiable case, minimize first over the old accepting sets and independently minimize each gadget's pair score. A tie between the two pair sums in **any** gadget forces a tie at the global minimum, even if the old minimum is unique.

For a single gadget the two sums are independent draws from the same distribution $(q_s)$ on $2R-1$ values. By Cauchy–Schwarz,

$$
\Pr[\text{equal sums}]=\sum_s q_s^2\ge \frac1{2R-1}>\frac1{44t}.
$$

These events are independent across gadgets because they use disjoint vertex weights. Shared private-bit contributions cancel. Therefore

$$
p(I)\ \ge\ 1-\left(1-\frac1{44t}\right)^t
\ \ge\ 1-e^{-1/44}\ \ge\ \frac1{45}.
$$

The last inequality uses $e^u\ge 1+u$. The midpoint $1/90$ separates estimates within $1/100$ of zero from those within $1/100$ of any value at least $1/45$. The construction is polynomial. Comparing the estimate against this threshold decides circuit satisfiability. $\square$

**Scope.** The probability concerns a tie at the minimum, not just a collision between two arbitrary scores. The proof uses independent weights on the original graph-based exact-one coordinates. It establishes an implication for deterministic approximation and makes no unconditional time lower bound. A procedure estimating the failure probability at *every* prefix of assigned weights includes this empty-prefix case. A procedure that only chooses a good next weight need never output those estimates.

## 3. A narrower mathematical target

**Follow-up.** The [averaging proof](isolation_estimator.md) shows that with only strict root slack the conditions below are also necessary for an efficient isolating-vector algorithm in this range. It gives explicit constructions and tests two attempted extensions.

A one-sided bound can be much looser than a numerical approximation. Fix a coordinate order and put $R=2N$. For a prefix $a$ of weights, let $T(a)$ at a **full** assignment be 1 for a tie at the minimum and 0 otherwise. Seek a nonnegative polynomial-time computable rational function $B$ of the instance and prefix, with polynomial bit length and

$$
B(\varnothing)<1,\qquad
\frac1R\sum_{v=1}^R B(a,v)\le B(a),\qquad
B(w)\ge T(w)\ \text{at every full assignment }w.
$$

The middle condition applies to every nonterminal prefix. Such a function is called a pessimistic estimator. At each step evaluate the $R$ children and take one of smallest bound. After at most $2N^2$ evaluations the bound remains strictly below one, so the tie indicator is zero. This is a sufficient condition for deterministic small-weight isolation.

The true conditional failure probability satisfies these inequalities with equality in the averaging step, but section 2 shows the cost of computing it accurately. The constant $1/2$ from random isolation works at the root and fails at a tied leaf. The missing proof is an efficiently computable upper bound that **stays below one along a chosen path and reaches a valid guarantee at its end**. An upper bound can take the same loose value on both families in section 2.

Even if that construction succeeds, the winning score and mask would still be unknown. The earlier reduction to the zero-versus-one SAT promise would then be deterministic. A deterministic polynomial-time algorithm for that promise problem would still be needed to finish that route to P = NP.

These are mathematical proof drafts. No change to the frozen solver or claim of a complexity-class separation is involved.
