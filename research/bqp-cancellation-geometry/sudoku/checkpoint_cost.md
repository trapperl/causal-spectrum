# What a polynomial cost at greedy halving points would require

[Previous interval theorem](greedy_windows.md) · [History bounds](greedy_history.md) · [Independent checks](checkpoint_cost_checks.py)

**Research draft.** The universal bound from an empty start remains open. This note audits the proposed proof without changing the solver or the allowed columns. It proves a necessary condition at every step, gives bounds using the actual selected columns, and rules out any argument using only a long history of exact greedy choices following an arbitrary fitted start.

## 1. Keep the two costs distinct

Use Euclidean norm with no division by the cube size. An impossible input is a cover by $m$ failures $g_i=A_iB_i$ with binary affine factors on $n$ bits. Write $P_s$ for projection onto the selected column span, $Q_s=I-P_s$, $r_s=Q_s1$, $U_s=\|r_s\|^2$, and $e_s=r_s/\sqrt{U_s}$ when $U_s>0$. Greedy maximizes the drop after a complete least-squares refit. Start empty and mark the first time the previous marked error has at least halved. Stop at $U<1$. Only marks at which work remains require bounds. Use a fixed lexicographic tie rule on signed column vectors in binary assignment order, or quantify over all ties consistently.

Let $\mathcal F$ contain all unit quadratic signs on affine flats, with zeros elsewhere. A member of $\mathcal F$ is legal if its flat lies in one named failure. Consider two finite dictionaries in the orthogonal complement of the old span.

* The original coefficient cost $A_s(\eta)$ uses $D_s=\{Q_sf:f\in\mathcal F\}$, without renormalizing the projections.
* The projected legal cost $B_s(\eta)$ uses $D_s=\{Q_sf/\|Q_sf\|: f\text{ legal},\,Q_sf\ne0\}$.

In both cases define the cost to be the minimum of $\sum_j |a_j|$ subject to

$$
\left\|e_s-\sum_j a_j d_j\right\|\le\eta,\qquad d_j\in D_s .
$$

Use $\eta=1/3$ unless specified. The projected cost explicitly discounts the part of each legal term already accounted for. The [failure-parity identity](greedy_windows.md#why-unrestricted-flats-suffice) gives $B_s\le m A_s$ by decomposing each unit signed flat into unit legal columns with absolute coefficient sum at most $m$, then projecting. Neither cost charges for discovering a list.

**Quantifiers.** On empty-start greedy runs a polynomial bound in $n,m$ at all marked starts is equivalent to the proposed estimate $C_s^2\le K(n,m)(s+1)^{1-\delta}$ for the same cost $C=A$ or $B$, some fixed $\delta>0$ at most one and polynomial $K\ge1$. One direction takes $\delta=1$. For the other, the interval theorem gives an increase of at most $5m^2 K(s+1)^{1-\delta}$ in the index at each mark, also valid for $B$. By concavity $(s+1)^\delta$ increases by at most $5\delta m^2K$. There are at most $n+1$ intervals, so $s$ and then the cost are polynomial. A polynomial bound merely in $n,m,s$ with arbitrary exponent on $s$ is insufficient.

## 2. A checkpoint bound implies a stronger single-step condition

For a unit vector $z$ orthogonal to the selected columns define

$$
h_s(z)=\max_{d\in D_s}|\langle z,d\rangle|.
$$

Use the dictionary corresponding to the cost under discussion. For $B$ the actual greedy fractional drop is $\gamma_s=h_s(e_s)^2$. For $A$ the overlap is taken with all unit signed flats before projection, since $z$ is already orthogonal to the selected span. We have $h^A_s(z)\le m h^B_s(z)$.

**Exact dual formula.** For either cost,

$$
C_s(\eta)=\max_{\|z\|=1,\;P_sz=0}
\frac{(|\langle z,e_s\rangle|-\eta)_+}{h_s(z)}.
$$

All denominators are positive because singleton columns are legal on a cover. Indeed the permitted approximations of cost at most $a$ form the sum of $a$ times the symmetric convex hull of the dictionary and an error ball of radius $\eta$ in the complement. Its support function in direction $z$ is $a h_s(z)+\eta$. A point outside this compact convex set is strictly separated by the direction from its nearest point. Testing both signs of every unit direction gives the formula.

**Transfer along the actual history.** Let $s$ be a marked start and $t$ any step before the next mark or termination. Write $\lambda=\sqrt{U_t/U_s}>1/\sqrt2$. For every unit $z$ orthogonal to the columns at $t$,

$$
\boxed{h_t(z)\ge
\frac{(\lambda|\langle z,e_t\rangle|-\eta)_+}{C_s(\eta)}.}
$$

Nesting gives $\langle z,e_s\rangle=\lambda\langle z,e_t\rangle$. For $A$, $h_t(z)=h_s(z)$ on these vectors. For $B$, each numerator against an original legal column stays fixed and the length of its projection can only decrease. A column projected to zero has zero numerator. Hence $h_t(z)\ge h_s(z)$ in either case, which proves the claim.

In particular at $\eta=1/3$ the original coefficient hypothesis forces

$$
\gamma_t\ge\frac{(1/\sqrt2-1/3)^2}{m^2 A_s(1/3)^2}
$$

at **every** unfinished step. For $B$ replace $m A_s$ by $B_s$. This recovers the earlier pointwise progress requirement with the same exponent on $t+1$, since $s\le t$. It even forces inverse-polynomial overlap for every unit direction in the complement with $|\langle z,e_t\rangle|\ge1/2$, using the smaller positive constant $1/(2\sqrt2)-1/3$. Such directions test the same selected span. They need not be residuals reached on other inputs.

Equivalently, projecting a marked approximation forward and rescaling gives $C_t(\sqrt2/3)\le\sqrt2 C_s(1/3)$. The interval method reduces how often a description is needed. It cannot accommodate a superpolynomially small fractional gain followed by rapid recovery. A bound only on the sum of gains need not have that limitation.

## 3. Bounds from the actual past and future

### What follows from the number of earlier columns

For $A_s$ the constant function gives $A_s(0)^2\le 2^n/U_s$. A second bound uses [Sinha and Lovitz, *Improved bounds on stabilizer extent and Clifford rank*, Corollary 3.6 and Lemma A.1](https://arxiv.org/pdf/2610.06819). They give an upper bound $2^{O(\sqrt{k\log(k+1)})}$ on the stabilizer extent of a unit vector of stabilizer rank at most $k$. Extent is the square of the least absolute coefficient sum in a decomposition into complex unit stabilizer states.

Here $e_s$ itself is a sum of at most $s+1$ real signed flats, including the constant. Each is a stabilizer state after normalization, by preparing a uniform affine flat and applying a quadratic sign. Conversely the cited normal form writes a complex stabilizer on its support as a constant phase times a uniform magnitude times $i^{\ell(x)}(-1)^{q(x)}$, with $\ell$ a binary affine bit and $q$ quadratic. The parity of the exponent modulo four gives $\ell$ and the next bit is quadratic by the pairwise carry formula. Taking the real part of a weighted term splits it on $\ell=0,1$. If the relative support fractions are $p,1-p$ and the coefficient after absorbing the phase is $a+ib$, the normalized real coefficient cost is $|a|\sqrt p+|b|\sqrt{1-p}\le |a+ib|$. Project this real decomposition by $Q_s$, which fixes $e_s$. Consequently

$$
A_s(1/3)^2\le A_s(0)^2\le
\min\left\{2^n/U_s,\;2^{O(\sqrt{(s+1)\log(s+2)})}\right\}.
$$

This applies at every state. It is polynomial for $s=O(\log^2(n+m)/\log\log(n+m))$ or while $U_s/2^n$ is inverse polynomial. The estimate need not be polynomial for later marks. No claim about the sharpness of the cited bound is needed.

### A necessary dichotomy for failure of the checkpoint proof

Continue greedy past termination for this analysis. At a marked start $s$ let $l$ be the number of further choices until $U_{s+l}\le U_s/9$. Form the matrix $H$ with these $l$ future legal columns, each normalized **before** applying $Q_s$, then projected by $Q_s$. Put $G=H^\top H$. The columns are independent because every greedy step with positive residual has positive gain. For the projected cost $B_s$, instead normalize each column **after** applying $Q_s$.

For the matching cost $C_s$, set $x=G^{-1}H^\top e_s$. Orthogonal projection gives $\|e_s-Hx\|\le1/3$ and $\|Hx\|\le1$. Thus

$$
C_s(1/3)^2\le\|x\|_1^2\le
\frac{l}{\lambda_{\min}(G)}.
$$

This is an upper bound from selected columns. Bad conditioning of this particular matrix alone does not prove expensive approximation. Other columns are available.

Suppose the step count to $U<1$ were universally polynomial for the empty start. Then $l$ would also be polynomial, even near the last mark. Add four unused bits. Every maximizing column is independent of those bits by the [averaging invariant](greedy_reach.md#2-an-invariant-of-actual-greedy-runs). Indeed averaging preserves a signed flat up to scale or zero, and removes a strictly positive error term for any maximizing column that varies on those bits. Appending the unused bits as least significant preserves lexicographic ties. The unpadded trajectory is repeated with all squared errors multiplied by sixteen. Stopping on the padded input requires $U<1/16$, which is sufficient for the ninefold reduction at any unfinished mark. This also works under an all-ties guarantee.

It follows that failure of a universal polynomial bound on $A_s(1/3)$ entails at least one of the following.

1. The true number of selections from empty to $U<1$ has no uniform polynomial bound.
2. On polynomial-length runs, there are normalized residuals with stabilizer rank polynomial in the input size and stabilizer extent exceeding every fixed polynomial along a sequence. Their future projected Gram matrices above must also have superpolynomial inverse minimum eigenvalue along that sequence.

The second implication uses $A_s(1/3)^2\le\xi(e_s)$, where $\xi$ is stabilizer extent, and $l$ polynomial by padding. The same dichotomy holds for $B_s$ since $B_s\le mA_s$. Neither alternative has been established here. In particular the coefficient claim can demand more than a short greedy run.

## 4. Even a long stretch of exact greedy choices is insufficient on its own

The [earlier slow fitted start](greedy_windows.md#2-a-long-interval-is-possible-from-a-fitted-list) used many more initial columns than later greedy steps. It could not test the exponent on $s$ in the proposed bound. Here we reduce the initial length enough to test that exponent. The construction stays outside the empty-start hypothesis. It is an obstruction to arguments discarding the early history.

**Theorem.** With six fixed checks there are independent initial lists of length $s_0=O(R\,\mathrm{poly}(n))$ for exponentially large $R$ such that **every** greedy continuation takes $R/2$ steps to the next halving. There, at $s=s_0+R/2$,

$$
\boxed{A_s(\eta)^2=B_s(\eta)^2=(1-\eta)^2 R/2}
\qquad(0\le\eta<1).
$$

This violates $K(n,6)(s+1)^{1-\delta}$ for every fixed polynomial $K$ and $\delta>0$. The initial columns may be taken disjoint with constant sign. Starting empty, the identical checks finish in two steps.

### Many disjoint affine graphs

Choose a sufficiently large integer $p$. Set $k=\lceil10\log_2 p\rceil$, $M=2^k$, $R=2^p$ and $q=3p$. Use a block index $(x,y)$ where $x=(i,u)$ has $p+k$ bits and $y$ has $q$ bits. Let $d=p+k+q$ and add a two-bit category $c$, so $n=d+2$. The failures are the six indicators of category pairs, each affine.

Choose independent uniform affine maps $L_i:\mathbb F_2^k\to\mathbb F_2^q$. The $R$ graph pieces

$$
T_i=\{(i,u,L_i(u)):u\in\mathbb F_2^k\}
$$

are disjoint, of size $M$. Their union $T$ has exactly one point above each $x$. We can simultaneously arrange the following two properties.

* Distinct direction spaces intersect only at zero. For each pair and each nonzero $u$ the linear parts agree on $u$ with probability $2^{-q}$. The union bound is at most $R^2M2^{-q}=o(1)$.
* Every affine flat $D$ of block indices meets at most $8(d^2+|D|2^{-q})$ pieces. Indeed the meeting indicators are independent across $i$ and their mean sum is at most the expected number of graph points in $D$, which is $|D|2^{-q}$. For their sum $X$, $\mathbb E 2^X\le\exp(|D|2^{-q})$. Apply Markov's inequality and union bound over at most $2^{d(d+1)}$ flats.

Fix such a choice and write $a=|D\cap T|$, $t=\dim D$. The following estimates are uniform as $p$ grows.

* For $t\le k$, $a\le M$ with equality only if $D=T_i$ for some $i$. For $k<t\le3k/2$, $a\le(1+o(1))M$. Indeed at most one intersection can have dimension greater than $t/2$, since the direction spaces are pairwise disjoint off zero. All others contribute $O(d^2 2^{3k/4})=o(M)$ in total. A proper intersection inside a graph piece contributes at most $M/2$.
* For $t>3k/2$, the meeting count gives $a^2/|D|=O(d^4 M^2/|D|+M^2 2^{d-2q})=o(M)$.

In particular $|D|-a\ge |D|/3$ whenever $|D|\ge2M$ for all sufficiently large $p$.

### A shorter fitted start

For each $x=(i,u)$ call $y_*=L_i(u)$ the graph address. At $(x,y_*)$ include the three singleton columns at categories $1,2,3$. Partition the other $y$ by the first bit differing from $y_*$. This gives $q$ disjoint affine cells for each $x$. For each cell independently choose a uniform unordered category pair. Include the indicator of that cell times the chosen pair and a second indicator for the complementary pair. The full list consists of disjoint legal columns, with

$$
s_0=(3+2q)RM,\qquad r_{s_0}=\mathbf1_{T\times\{0\}},\qquad U_{s_0}=RM.
$$

This is where the number of starting columns is saved. One choice now covers an entire cell, and there are only $q$ cells per $x$.

For the proof only, enlarge the starting span off the graph. At each individual off-graph block with chosen pair $\{a_1,a_2\}$, include its pair indicator and both individual singleton indicators at the complementary categories. This contains the actual cell span and leaves the same residual. The surviving direction in that block is the normalized difference of the two chosen coordinates. Projection away from the enlarged span can only **decrease** the projected norm, giving an upper bound on the possible gain for the actual span when the numerator is fixed.

### Simultaneous control despite shared pairs

A candidate signed flat $\phi$ with nonempty support projects onto a flat $D$ of block indices. In each block of $D$ its four category values are nonconstant because its named check allows only two categories. A uniform pair has unequal values with probability at least $1/2$. Unequal values give squared norm at least $1/2$ on the surviving difference direction.

We only need a simultaneous estimate for $|D|\ge2M$ and $a\ge M$. There are at least $a$ distinct $x$ in the projection of $D$ since $T$ is a graph. All nonempty fibers of $D$ over $x$ have the same size $F$, hence $F\le |D|/M$. Let $Y_x$ count the unequal off-graph pairs in this fiber, with the same random pair reused within each cell. The variables $Y_x$ are independent across $x$, lie in $[0,F]$, and $\sum_x\mathbb E Y_x\ge (|D|-a)/2$.

For $u_0=|D|-a$ the probability that $\sum_xY_x<u_0/4$ is at most $\exp[-u_0^2/(8|D|F)]\le\exp(-M/72)$. To see the estimate directly, a variable in $[0,F]$ has centered log moment generating function at most $\lambda^2F^2/8$, by integrating the tilted variance bound $F^2/4$ twice. Multiply the moment bounds on $|D|/F$ fibers and optimize the exponential Markov bound. The candidate count is at most $6\cdot2^{n(n+1)+1+n+\binom n2}$, so one common choice of pairs works for every candidate. The off-graph squared projected norm is then at least $u_0/8$.

### Every continuation and both approximation costs

Suppose the previous greedy additions have removed whole graph pieces. Write $b$ for the number of nonzero positions of $\phi$ in the remaining residual support. Its numerator before squaring is at most $b$ in magnitude. Its projected squared norm is at least $b$ since these coordinates are untouched. The drop is at most $b$, with zero drop if $b=0$.

For $|D|\ge2M$ and $a\ge M$ the extra off-graph estimate improves this to

$$
\frac{b^2}{b+(|D|-a)/8}\le
\frac{a^2}{a+(|D|-a)/8}< M.
$$

For $k<t\le3k/2$ the upper ratio to $M$ is at most $8/9+o(1)$. For larger $t$ use $a^2/|D|=o(M)$. For $a<M$ the simpler bound already suffices. For $|D|\le M$, achieving $M$ requires $D$ to equal an entire remaining graph piece with constant sign on its residual positions. Projection removes the other categories there. Every such indicator is legal and attains $M$, proving the induction. After $j$ steps of actual greedy continuation, $U=(R-j)M$.

With $J=R-j>0$ remaining pieces, the projected legal maximum correlation with $e_s$ is $1/\sqrt J$. For an unrestricted unit signed flat, the original support has size at least $|D|$. Thus its correlation with the unnormalized residual is at most $a/\sqrt{|D|}\le\sqrt M$ by the same geometry, including the small-flat case. Both dictionaries attain these bounds using the individual graph indicators at category zero. The dual formula at $z=e_s$ gives cost at least $(1-\eta)\sqrt J$. Summing those $J$ normalized indicators with equal coefficients and scaling the total by $1-\eta$ attains it. Taking $j=R/2$ proves the theorem.

This construction has exponentially many consecutive **maximizing** choices before the expensive halving point. The entire initial list still came from outside the greedy rule. From the empty list a first maximizer must have a constant sign on a full half cube by Cauchy–Schwarz. The complementary check then finishes the fit. Discarding the history before the long stretch would give a false counterexample to the empty-start claim.

## 5. Verdict and checks

A bound on checkpoint cost would recover the previous single-step bound and also control nearby directions in the same orthogonal complement. It is therefore stronger than a proof that only limits the length of slow intervals. The graph construction closes the option of using an arbitrarily long greedy continuation as a substitute for the entire empty-start hypothesis. Neither the dual formula nor the rank and conditioning estimates decide whether such a bound holds on the required runs.

Run `OPENBLAS_NUM_THREADS=1 python -B -m sudoku.checkpoint_cost_checks` from `research/bqp-cancellation-geometry`. NumPy and SciPy are used for the numerical checks. The greedy decisions are exact rational comparisons. The checks evaluate projection and dual certificates on small actual trajectories, compare continuations under padding, check the two Gram bounds and test the block geometry and compressed spans. They do not construct an asymptotically large simultaneous choice or certify the universal conjecture.
