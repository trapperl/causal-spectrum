# Progress over a whole interval of greedy choices

[What a bound at halving points would require](checkpoint_cost.md) · [Checks](checkpoint_cost_checks.py)

[Exact checks](greedy_windows_checks.py) · [Previous history bounds](greedy_history.md) · [Reachability](greedy_reach.md)

**Research draft.** One approximate description at the start of an interval suffices to control the time until the squared error halves. We also give an obstruction. Even when two columns solve an input exactly, greedy refitting from an arbitrary independent list can take exponentially many further steps to halve its error. Every run starting empty on those inputs solves them in two steps. The universal bound for the empty start remains open.

## 1. An interval theorem

Use the ordinary Euclidean norm, with no division by cube size. A failure $g_i$ is a product of two binary affine bits. Assume the $m$ failures cover the $n$-bit cube. A legal column is a quadratic sign restricted to an affine flat contained in one named failure. A unit signed flat is the unit normalization of such a sign on **any** nonempty affine flat, with no label required.

Write $P_s$ for the orthogonal projector onto the span of the first $s$ columns, $r_s=(I-P_s)1$ and $U_s=\|r_s\|^2$. Greedy chooses a legal column maximizing the drop after all coefficients are refitted. For an interval starting at $s$ with $U_s>0$, suppose we have

$$
\left\|r_s-(I-P_s)\sum_j a_j f_j\right\|\le\eta\sqrt{U_s},
\qquad \sum_j |a_j|\le A\sqrt{U_s},
$$

where each $f_j$ is a unit signed flat and $0\le\eta<1/\sqrt2$. There is no bound on the number of summands. The projection allows free adjustments using the columns already chosen. The estimate concerns the cost of the particular residual, including its cancellations.

**Theorem.** In at most

$$
\boxed{\left\lceil m^2 A^2/(1-\sqrt2\,\eta)^2\right\rceil}
$$

further greedy steps, $U$ is at most $U_s/2$, or the algorithm has already stopped. If all $f_j$ are legal up to scaling, the factor $m^2$ can be dropped. In particular $\eta=1/3$ gives a bound of $\lceil 4m^2 A^2\rceil$. Every tie rule is allowed.

### Why unrestricted flats suffice

For each subset $S$ of the failure indices put $\chi_S=(-1)^{\sum_{i\in S}g_i}$. At every point some check fails, so the uniform average of $\chi_S$ over the $2^m$ subsets is zero. Telescope in index order as in the [earlier parity construction](overlap_accuracy.md):

$$
f=2\,\mathbb E_S\sum_{i\in S} f g_i\chi_{S\cap\{1,\ldots,i-1\}}.
$$

For a unit signed flat $f$ each nonzero summand inside the expectation is a scaled legal column of norm at most one. The support is an affine intersection, and the added phase is quadratic. The total absolute weight after normalizing these columns is at most $2\mathbb E|S|=m$. This is a proof of a norm bound, with no need to enumerate the subsets in the proof. It gives no efficient search for an optimal column.

### Proof for a fixed starting description

Let $D_t=U_t-U_{t+1}$ be the maximum absolute drop. The one-column formula gives, for every unit legal column $v$,

$$
|\langle r_t,v\rangle|\le\sqrt{D_t}\,\|(I-P_t)v\|\le\sqrt{D_t}.
$$

The inequality includes already spanned columns by orthogonality. The parity identity bounds the same quantity for any unit signed flat by $m\sqrt{D_t}$. For every later time $t\ge s$, nesting gives $\langle r_t,r_s\rangle=U_t$ and $r_t\perp\operatorname{im}P_s$. Using the same description chosen at time $s$ therefore yields

$$
U_t\le m A\sqrt{U_sD_t}+\eta\sqrt{U_s U_t}.
$$

As long as $U_t>U_s/2$ this gives

$$
D_t\ge\frac{(1-\sqrt2\,\eta)^2 U_t^2}{m^2 A^2 U_s}.
$$

If $U_{t+1}=0$ we are done. Otherwise $1/U_{t+1}-1/U_t\ge D_t/U_t^2$. Sum until the reciprocal doubles. This proves the theorem. In particular the approximation does not have to persist as a good description of each new residual. The estimate still enforces a lower bound on each gain while the error remains above half. It does not by itself explain an arbitrarily small gain followed by a large one.

**A stronger version using previous cancellations.** When using legal columns $v_j$ at arbitrary scales, one can charge only the lengths of their parts outside the starting span. Replace the weight condition by $\sum_j|a_j|\|(I-P_s)v_j\|\le A\sqrt{U_s}$ and keep the same projected approximation condition. The bound is then $\lceil A^2/(1-\sqrt2\eta)^2\rceil$ without $m^2$. Indeed $\|(I-P_t)v_j\|\le\|(I-P_s)v_j\|$ at every later time. This version keeps cancellations against previous columns in both the approximation and its price. It can be checked for a proposed list using inner products, with rational upper bounds on square roots when needed.

### What this proves unconditionally and what would suffice

The constant function itself represents $r_s$ modulo the old span. The sharper reciprocal calculation with $\eta=0$ holds for every later step. Starting empty, for all steps before termination,

$$
\boxed{\frac{U_t}{2^n}\le\frac{m^2}{m^2+t}.}
$$

This only guarantees inverse-polynomial **mean** error in polynomially many steps. The certificate requires **total** error below one.

Now start empty and mark the first state where the previous marked error has at least halved, until $U<1$. There are at most $n+1$ such intervals. It would suffice to show, at the starts of these intervals only, that the displayed approximation with $\eta=1/3$ is available with

$$
A^2\le K(n,m)(s+1)^{1-\delta}
$$

for a fixed polynomial $K\ge1$ and fixed $0<\delta\le1$. Indeed the next index would increase by at most $5m^2K(s+1)^{1-\delta}$, so by concavity $(s+1)^\delta$ would increase by at most $5\delta m^2K$. This would bound the total list length by a polynomial. Existence of such approximations on reachable histories has not been proved. Even a positive result would leave the cost of finding good legal columns as a separate question.

The earlier [dimension argument](greedy_history.md#6-why-bounding-the-ranks-alone-cannot-finish-the-proof) forces large projected ranks at some states. It does not force large approximate coefficient cost at these specified times. Conversely the interval theorem does not assume that a short exact certificate has small coefficient cost relative to a late residual.

## 2. A long interval is possible from a fitted list

**Theorem.** For arbitrarily large $n$ there are six checks with an exact two-column certificate and an independent starting list of legal columns such that every sequence of maximum-drop choices from that list requires $2^{n/2-O(\log n)}$ additional steps to halve the error. At each of those steps the absolute drop is exactly the same. The initial list has exponential length. It is unreachable from the empty list.

The result strengthens the [single-step obstruction](greedy_reach.md#3-a-counterexample-to-the-stronger-assertion) to a whole interval. It rules out a polynomial-in-$n$ recovery time independent of the starting list. It does not rule out a bound that also grows as a power of the list length, including the sufficient condition in Section 1.

### Parameters and geometry

Write $n=d+2$. A point consists of a block index $z\in\mathbb F_2^d$ and a two-bit category $c\in\{0,1,2,3\}$. Take the six indicators of pairs of categories. Each pair is a line in two bits so its indicator is affine. The complement of every check is another check.

For sufficiently large $d$, put

$$
N=2^d,\qquad k=\lceil10\log_2 d\rceil,\qquad M=2^k,\qquad
R=\left\lfloor\sqrt N/M^2\right\rfloor.
$$

Choose $R$ disjoint affine $k$-flats of block indices, with direction spaces intersecting pairwise only at zero. Call their union $A$. We also require that every affine flat $D$ of block indices meets at most

$$
8(d^2+RM|D|/N)
$$

of the chosen flats. Such a choice exists. Take independent uniform affine $k$-flats. For a pair, the expected number of common points is $M^2/N$ and the expected number of common nonzero directions is $(M-1)^2/(N-1)$. Summing over pairs gives $O(1/M^2)$. For fixed $D$ the count $X$ of meeting flats has mean at most $\mu=RM|D|/N$ and $\mathbb E 2^X\le e^\mu$ by independence. The probability of violating the bound is at most $e^\mu 2^{-8(d^2+\mu)}$. There are at most $2^{d(d+1)}$ nonempty affine flats by affine equations. The union bound proves the assertion.

Here are two consequences for $a=|D\cap A|$, writing $t=\dim D$.

* If $t\le k$ then $a\le M$, with equality only when $D$ is a chosen flat. If $k<t\le3k/2$, then $a\le(1+o(1))M$. Indeed only $O(d^2)$ chosen flats meet $D$ in this range. At most one intersection can have dimension greater than $t/2$, since two such direction spaces in $D$ would intersect nontrivially. All the smaller intersections together contain $O(d^2 2^{3k/4})=o(M)$ points. For $t=k$, unless $D$ equals a chosen flat, the largest contribution is at most $M/2$.
* If $t>3k/2$, then $a^2/|D|=o(M)$ uniformly. Multiply the meeting count by $M$ and square to bound this ratio by $O(d^4 M^2/|D|+R^2 M^4 |D|/N^2)=O(d^4\sqrt M+1)=o(M)$.

In particular every $D$ with $|D|\ge 2M$ has at least $|D|/3$ indices outside $A$ for all sufficiently large $d$.

### The starting span

For each block in $A$, include the three singleton columns at categories $1,2,3$. For every other block choose an independent uniform unordered pair $\{p,q\}$ of categories. Include the line indicator of those two points and the two singleton columns at the remaining categories. All $3N$ columns are legal and independent. Write $P$ for their span projector.

In a block in $A$, the orthogonal complement is the coordinate at category zero. Outside $A$ it is the difference direction $(e_p-e_q)/\sqrt2$, where $e_p$ denotes a category coordinate vector. Hence $(I-P)1$ is exactly the indicator of $A\times\{0\}$. The starting squared error is $RM$.

Fix a candidate signed flat $\phi$. Its effective support projects onto an affine flat $D$ of block indices. Ignore empty columns. In each block of $D$ the four values are nonconstant, since at least one is nonzero and a named check permits only two categories. Outside $A$, a uniform pair has different values with probability at least $1/2$. On that event the squared norm after projection on the difference direction is at least $1/2$.

There is a simultaneous choice of all the pairs such that **every** candidate with $|D|\ge2M$ has projected squared norm outside $A$ at least $(|D|-a)/8$. Indeed for $u=|D|-a$ and the number $Y$ of unequal pairs, $\mathbb E 2^{-Y}\le(3/4)^u$. Thus $\Pr(Y<u/4)\le [2^{1/4}(3/4)]^u$. Here $u\ge |D|/3\ge 2M/3$, and there are at most $6\cdot2^{n(n+1)+1+n+\binom n2}$ labelled candidate descriptions allowing arbitrary supports and quadratic phases. The union bound tends to zero. Fix a successful choice before running greedy selection.

### Every maximizing update removes exactly one chosen flat

Inductively suppose the added projected directions are indicators of already removed chosen flats at category zero. These directions are disjoint and orthogonal to the starting span. The residual is the indicator of the remaining chosen flats at category zero. Each remaining flat gives a legal column with absolute drop $M$.

For any proposed column $\phi$, let $b$ count the nonzero coordinates of $\phi$ in the current residual support, so $b\le a$. Its inner product with the residual has magnitude at most $b$. The projected squared norm is at least $b$, since previous removals leave those coordinates untouched. It also retains the contribution on blocks outside $A$. Consequently for $|D|\ge2M$ the absolute gain is at most

$$
\frac{b^2}{b+(|D|-a)/8}\le\frac{a^2}{a+(|D|-a)/8}<M.
$$

The strict inequality follows in the first dimension range from $a\le(1+o(1))M$ and $|D|\ge2M$, giving a limiting upper ratio at most $8/9$. In the second range use $|D|-a\ge |D|/3$ and $a^2/|D|=o(M)$.

For $|D|<2M$, powers of two give $|D|\le M$. The gain is at most $b\le M$, with zero gain if $b=0$. Attaining $M$ requires an entire remaining chosen flat and constant sign on its category-zero positions. The projected direction is exactly its indicator up to sign. This proves the induction for every tie rule. After $j\le R$ additional choices the squared error is $(R-j)M$.

Both legal-column versions of Section 1 are sharp in order here. At the start, the $R$ disjoint indicators give $A_{\rm cost}^2=R$ for exact representation after normalizing by the residual norm. No cheaper exact legal representation modulo the old span exists, since the first fractional gain $1/R$ bounds every unit legal correlation and implies $A_{\rm cost}^2\ge R$. This use of $A_{\rm cost}$ distinguishes the coefficient bound from the set of block indices $A$.

From the empty list, a first optimal column must be a constant sign on a full half cube by Cauchy–Schwarz. Its complementary check completes the fit. The exponential interval therefore gives no counterexample to the original greedy trajectory. The distinction is essential.

## 3. Reproduction and status

Run `python -B -m sudoku.greedy_windows_checks` from `research/bqp-cancellation-geometry`. The checks use exact arithmetic for the telescope, the reciprocal inequality, the projected block formula and refits after removals. They check finite parameter estimates for the probabilistic construction. They do not enumerate a large simultaneous random choice or establish the asymptotic theorem.

The interval result only needs control of actual residuals at a small number of halving times. The outstanding task is to establish that control for runs beginning empty, or to construct a slow run from that required start. Neither probability argument about an arbitrary initial span nor a worst-case span-rank bound accomplishes this. No complexity-class equality follows.
